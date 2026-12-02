"""CPU regression probes for the R5 audit. Run kernel cases under TRITON_INTERPRET=1."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import os
import threading
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from test_foreach_exm import optimizer
from test_prefetch_and_dpo_speed import transport
from toolkit.memory_management import manager_modules as mm
from toolkit.memory_management.manager import MemoryManager, trim_active_prefetch_on_oom
from toolkit.util import convrot_quant as cr, dynamic_fp8_quant as fp
from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer


interpret = pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="run with TRITON_INTERPRET=1")


def quant_chain():
    layers = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in layers:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    return layers


@pytest.mark.parametrize("lookahead", [False, True])
def test_reserved_weight_survives_four_interleaved_demands(transport, monkeypatch, lookahead):
    ring = mm._WeightRing(4, torch.cuda.Stream())
    compute = transport.compute
    values = [torch.full((3, 3), i) for i in range(5)]
    copy = lambda sources, *_: sources[0].clone()
    observed, slots = {}, {}
    normal_wait = compute.wait_event

    def interleave(event):
        # The outer demand hasn't even read its selected weight yet.
        monkeypatch.setattr(compute, "wait_event", normal_wait)
        for i in range(1, 5):
            with ring.demand(copy, (values[i],), None, False, compute) as (slot, value):
                slots[i] = slot
                observed[i] = value.clone()
        normal_wait(event)

    monkeypatch.setattr(compute, "wait_event", interleave)
    args = copy, (values[0],), None, False, compute
    entry = Mock(index=0, plan=[None, None])
    with (ring.lookahead(*args, entry) if lookahead else ring.demand(*args)) as (slots[0], value):
        observed[0] = value.clone()
    assert slots == {0: 0, 1: 1, 2: 2, 3: 3, 4: None}
    assert all(torch.equal(observed[i], values[i]) for i in range(5))
    assert not ring._reserved and ring.free[0].writer is compute


def test_recursive_ostris_forward_stages_original_masters(transport, monkeypatch):
    monkeypatch.setenv("AITK_COALESCED_OSTRIS_H2D", "0")
    model = quant_chain()
    MemoryManager.attach(model, transport.device)
    layer = model[0]
    manager = layer._layer_memory_manager
    manager.native_quant = None  # generic quantizer
    host = layer.weight_fp8
    bias_storage = layer.bias.data_ptr()
    seen = []
    original = manager._original_forward

    def reenter(x):
        seen.append((layer.weight_fp8, manager.staged_cpu_buffers["weight_fp8"]))
        if len(seen) == 1:
            nested = layer(x)
            assert layer.weight_fp8 is seen[0][0]
            torch.testing.assert_close(nested, original(x))
        return original(x)

    manager._original_forward = reenter
    layer(torch.ones(1, 32))
    assert len(seen) == 2 and all(master is host for staged, master in seen)
    assert seen[0][0] is not seen[1][0]
    assert layer.weight_fp8 is host and layer.bias.data_ptr() == bias_storage
    assert not hasattr(manager, "staged_cpu_buffers")


def test_concurrent_generic_forward_waits_for_buffer_restoration(transport, monkeypatch):
    entered, competing = threading.Event(), threading.Event()
    caller = threading.local()
    class ObservedLock:
        def __init__(self):
            self.lock = threading.RLock()

        def __enter__(self):
            if getattr(caller, "second", False):
                competing.set()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    model = quant_chain()
    mm._get_device_state(transport.device)  # only instrument the per-layer lock
    monkeypatch.setattr(mm, "RLock", ObservedLock)
    monkeypatch.setenv("AITK_COALESCED_OSTRIS_H2D", "0")
    MemoryManager.attach(model, transport.device)
    layer = model[0]
    manager = layer._layer_memory_manager
    manager.native_quant = None
    host, bias = layer.weight_fp8, layer.bias.data_ptr()

    def original(x, inspect_masters=False):
        if inspect_masters:
            return layer.weight_fp8 is host and layer.bias.data_ptr() == bias
        assert layer.weight_fp8 is not host
        entered.set()
        assert competing.wait(10), "the other caller did not reach buffer observation"
        return x

    manager._original_forward = original
    x = torch.ones(1, 32)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(layer, x)
        assert entered.wait(10)
        caller.second = True
        assert layer(x, inspect_masters=True)
        torch.testing.assert_close(first.result(), x)


@pytest.mark.parametrize("idx", [0, None])
def test_d2h_records_exact_post_layout_sources(transport, monkeypatch, idx):
    state = mm._get_device_state(transport.device)
    w, b = nn.Parameter(torch.zeros(2, 3)), nn.Parameter(torch.zeros(3))
    raw_w = torch.ones(3, 2).T
    raw_b = torch.ones(6, dtype=torch.float64)[::2]
    copies, records = [], []
    to = torch.Tensor.to

    def copy(t, *args, **kw):
        if args == ("cpu",) and kw.get("non_blocking"):
            copies.append(t)
        return to(t, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "to", copy)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, stream: records.append((t, stream)))
    mm._stage_grads_to_cpu(state, idx, raw_w, raw_b, w, b, transport.compute)
    assert len(records) == len(copies) == 2
    for (source, stream), copied, raw, param in zip(records, copies, (raw_w, raw_b), (w, b)):
        assert source is copied and source is not raw and stream is state["transfer_grad_stream"]
        assert source.dtype == param.dtype and source.stride() == param.stride()


@pytest.mark.parametrize("allocation_pressure", [True, False])
def test_adaptive_trim_and_explicit_depth(transport, monkeypatch, allocation_pressure):
    monkeypatch.setattr(mm, "PIPELINE_DEPTH", 2)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    stats = {"num_alloc_retries": 4}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_: stats)
    empty = torch.empty

    def allocate(*args, **kw):
        result = empty(*args, **kw)
        if allocation_pressure and len(transport.slots) == 2:
            stats["num_alloc_retries"] = 5
        return result

    monkeypatch.setattr(torch, "empty", allocate)
    model = quant_chain()
    MemoryManager.attach(model, transport.device)
    manager = model._memory_manager
    pool = manager.slab_ring
    assert manager.state["forward"].depth == pool.depth == 2
    model(torch.ones(1, 32))
    released = pool.free[1]
    wait = Mock(wraps=pool.stream.wait_event)
    monkeypatch.setattr(pool.stream, "wait_event", wait)
    if allocation_pressure:
        pool.finish_step()
    else:
        trim_active_prefetch_on_oom()
    manager.trim_prefetch_on_oom()
    assert pool.depth == len(pool.slots) == 1 and pool.pending is None
    wait.assert_any_call(released)
    MemoryManager.detach(model)


def test_attach_retry_after_middle_child_pin_failure(transport, monkeypatch):
    monkeypatch.setenv("AITK_COALESCED_OSTRIS_H2D", "0")
    model = quant_chain()
    original = [m.forward for m in model]
    x = torch.randn(1, 32)
    reference = model(x)
    pin = mm._pinned_ostris_source
    def fail_middle(t):
        if t is model[1].weight_scale:
            assert not hasattr(model, "_memory_manager") and type(model) is nn.Sequential
            raise RuntimeError("injected pin failure")
        return pin(t)
    with monkeypatch.context() as mp:
        mp.setattr(mm, "_pinned_ostris_source", fail_middle)
        with pytest.raises(RuntimeError, match="injected pin failure"):
            MemoryManager.attach(model, transport.device)
    assert not hasattr(model, "_memory_manager") and type(model) is nn.Sequential
    assert all(m.forward == f and not hasattr(m, "_layer_memory_manager") for m, f in zip(model, original))
    assert all(not getattr(p, "_is_memory_managed", False) for p in model.parameters())
    MemoryManager.attach(model, transport.device)
    assert all(m._layer_memory_manager.manager is model._memory_manager for m in model)
    assert torch.equal(model(x), reference)


@pytest.mark.parametrize("mode,final_depth", [("auto", 1), ("1", 2)])
def test_oom_inside_packed_consumer_waits_for_free(transport, monkeypatch, mode, final_depth):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", mode)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    model = quant_chain()
    MemoryManager.attach(model, transport.device)
    layer = model[0]._layer_memory_manager
    pool = layer.slab_ring
    for index in range(2):
        with pool.stage(pool.demand, layer.copy_slab, layer.packed, None, False,
                        transport.compute, reusable=True) as (slot, _):
            assert slot == index
            if slot == 1:
                free = pool.free[slot]
                trim_active_prefetch_on_oom()
                assert pool.depth == 2
    assert free.writer is transport.compute and pool.depth == final_depth
    MemoryManager.detach(model)


@interpret
@pytest.mark.parametrize("expanded", [False, True])
def test_epilogue_noncontiguous_inputs(expanded):
    m, n = 17, 259
    acc = torch.arange(m*n, dtype=torch.int32).reshape(n, m).T
    a, w = torch.ones(m * 2)[::2], torch.ones(n * 2)[::2]
    bias = torch.tensor([7.]).expand(n) if expanded else torch.arange(2*n, dtype=torch.float32)[::2]
    assert bias.stride() == ((0,) if expanded else (2,))
    got = cr._launch_int8_epilogue(acc, a, w, bias, torch.float32)
    assert torch.equal(got, acc.float() + bias)


def test_epilogue_large_m_flat_grid(monkeypatch):
    m, n = 1_048_561, 259
    kernel = Mock()
    class Launch:
        def __getitem__(self, grid):
            assert grid == (65_536 * 2,)
            return kernel
    monkeypatch.setattr(cr, "_get_int8_kernels", lambda: (None, Launch()))
    acc = torch.empty(m, n, dtype=torch.int32, device="meta")
    assert cr._launch_int8_epilogue(acc, acc.new_empty(m), None, None, torch.float32).shape == (m, n)
    kernel.assert_called_once()


@interpret
@pytest.mark.parametrize("width,group", [(32, 32), (96, 32), (28_672, 32_768)])
def test_convrot_gradient_nan_group(width, group):
    g = torch.ones(2, width)
    g[0, -1] = torch.nan
    q, scales = cr.convrot_int8_grad_quant(g, torch.ones(width), group_size=group if width == 96 else None)
    scales = scales[:2].reshape(2, -1)
    expected = torch.zeros_like(scales, dtype=torch.bool)
    expected[0, -1] = True
    assert torch.equal(scales.isnan(), expected)
    if width != 96:
        dx = torch._int_mm(q, torch.ones(width, 32, dtype=torch.int8))[:2] * scales
        assert dx[0].isnan().all() and dx[1].isfinite().all()
        fallback = cr._int8_dx(g, torch.ones(width, 32, dtype=torch.int8), torch.ones(width), 1)
        torch.testing.assert_close(dx, fallback, equal_nan=True)


def test_fp8_cached_gradient_after_weight_copy(monkeypatch):
    layer = nn.Linear(32, 32, bias=False).requires_grad_(False)
    convert_linear_to_ostris(layer, fp.DynamicFP8Quantizer())
    eye = torch.eye(32)
    layer.weight_fp8.copy_(eye)
    layer.weight_scale.fill_(1.)
    x = torch.ones_like(eye, requires_grad=True)
    monkeypatch.setenv("AITK_FP8_CACHE_WT", "1")
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8")
    monkeypatch.setattr(fp, "_can_use_scaled_mm", lambda *_: True)
    def scaled_mm(a, b, *, scale_a, scale_b, out_dtype, **kwargs):
        return ((a.float() @ b.float()) * (scale_a * scale_b)).to(out_dtype)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    for scale in (1., 2.):
        if scale == 2.:
            layer.weight_fp8.copy_(2 * eye)
        y = layer(x)
        torch.testing.assert_close(y, x * scale)
        torch.testing.assert_close(torch.autograd.grad(y.sum(), x)[0], torch.full_like(x, scale))


def test_fp8_cache_layout_storage_stream_and_unversioned(monkeypatch):
    w = torch.arange(16.).reshape(4, 4)
    first = fp._resident_fp8_transpose(w)
    assert fp._resident_fp8_transpose(w).data_ptr() == first.data_ptr()
    w.data = w.T
    assert torch.equal(fp._resident_fp8_transpose(w), w.T)
    w.data = w.clone() + 10
    assert torch.equal(fp._resident_fp8_transpose(w), w.T)
    with torch.inference_mode():
        u = w.clone()
        fp._resident_fp8_transpose(u)
        u.add_(1)
        assert torch.equal(fp._resident_fp8_transpose(u), u.T)
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda t: t is w))
        streams = iter([object(), object()])
        mp.setattr(torch.cuda, "current_stream", lambda _: next(streams))
        mp.setattr(fp, "transpose_fp8_2d", lambda t: t.T.clone())
        a, b = fp._resident_fp8_transpose(w), fp._resident_fp8_transpose(w)
        assert a.data_ptr() != b.data_ptr()


def test_implicit_exm_legacy_fp32_resume_is_lossless():
    p = nn.Parameter(torch.zeros(17, dtype=torch.bfloat16))
    old = optimizer([p], state_storage_dtype="fp32")
    p.grad = torch.arange(17, dtype=p.dtype)
    old.step()
    saved = deepcopy(old.state_dict())
    # The parent serialized its old BF16 tag after an explicit FP32 resume.
    saved["param_groups"][0]["state_storage_dtype"] = torch.bfloat16
    avg = saved["state"][0]["exp_avg"]
    assert not torch.equal(avg, avg.bfloat16().float())
    resumed = optimizer([p])
    resumed.load_state_dict(saved)
    assert resumed.state_storage_dtype == resumed.param_groups[0]["state_storage_dtype"] == torch.float32
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(resumed.state[p][key], saved["state"][0][key])


@pytest.mark.parametrize("corruption", ["missing_avg", "missing_var", "shape", "signedness", "missing_scale",
                                        "scale_dtype", "scale_count", "missing_step", "zero_step"])
def test_bad_exm_group_rejected_before_install(corruption):
    params = [nn.Parameter(torch.ones(257)) for _ in range(2)]
    opt = optimizer([{"params": [p]} for p in params], state_storage_dtype="int8")
    for p in params:
        p.grad = torch.ones_like(p)
    opt.step()
    before = opt.state
    saved = deepcopy(opt.state_dict())
    group = saved["param_groups"][-1]
    state = saved["state"][group["params"][0]]
    if corruption == "missing_avg":
        del state["exp_avg"]
    elif corruption == "missing_var":
        del state["exp_avg_sq"]
    elif corruption == "shape":
        state["exp_avg"] = state["exp_avg"][:, None]
    elif corruption == "signedness":
        state["exp_avg_sq"] = state["exp_avg_sq"].to(torch.int8)
    elif corruption == "missing_scale":
        del state["exp_avg_scale"]
    elif corruption == "scale_dtype":
        state["exp_avg_scale"] = state["exp_avg_scale"].half()
    elif corruption == "scale_count":
        state["exp_avg_scale"] = state["exp_avg_scale"][:1]
    elif corruption == "missing_step":
        del group["step"]
    else:
        group["step"] = 0
    with pytest.raises(ValueError, match="ExM"):
        opt.load_state_dict(saved)
    assert opt.state is before and opt.param_groups[-1]["step"] == 1


@interpret
def test_exm_nan_tail_block_keeps_nan_scales():
    from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton
    p = nn.Parameter(torch.ones(17))
    opt = optimizer([p], state_storage_dtype="int8", use_stable_spam_clipping=False, use_newton_schulz=False)
    opt._triton_backend = lambda *_: exm_triton
    p.grad = torch.ones_like(p)
    p.grad[-1] = torch.nan
    opt.step()
    for key in ("exp_avg_scale", "exp_avg_sq_scale"):
        assert opt.state[p][key].shape == (1,) and opt.state[p][key].isnan().all()


def test_moss_math_first_replayed_and_checkpoint_count(monkeypatch):
    from test_moss_sdpa_cudnn import _model, _padded_batch, moss
    m = _model(True)
    m.checkpoint_blocks_ratio = .5
    policy = [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
              SDPBackend.CUDNN_ATTENTION, SDPBackend.OVERRIDEABLE]
    seen = []
    real = moss.F.scaled_dot_product_attention
    def spy(*args, **kwargs):
        seen.append(torch.nn.attention._cur_sdpa_kernel_backends(True))
        return real(*args, **kwargs)
    monkeypatch.setattr(moss.F, "scaled_dot_product_attention", spy)
    with sdpa_kernel(policy, set_priority=True):
        y = m(*_padded_batch([3]))
    assert m.last_checkpointed_blocks == 2
    forward = len(seen)
    y.sum().backward()
    assert len(seen) > forward and all(order == policy for order in seen)
    m.checkpoint_blocks_ratio = .01
    m(*_padded_batch([3]))
    assert m.last_checkpointed_blocks == 0


@pytest.mark.parametrize("registry", ["_global_forward_pre_hooks", "_global_forward_hooks",
                                      "_global_backward_pre_hooks", "_global_backward_hooks"])
def test_global_norm_hooks_disable_fusion(monkeypatch, registry):
    from extensions_built_in.diffusion_models.krea2.src import mmdit
    norm = nn.Identity()
    assert mmdit._plain_norm(norm, nn.Identity)
    monkeypatch.setitem(getattr(nn.modules.module, registry), 1, lambda *args: None)
    assert not mmdit._plain_norm(norm, nn.Identity)


@pytest.mark.parametrize("tag", [-2, 3, 4])
def test_h3_invalid_tag_rejected_before_projection(tag, monkeypatch):
    from test_h3_krea_compile_opt import model_and_inputs
    model, inputs = model_and_inputs("h3", 1)
    batch = inputs(4)
    batch["token_tags"][0, 0] = tag
    monkeypatch.setattr(model.video_patch_proj, "forward", Mock(side_effect=AssertionError("entered model")))
    with pytest.raises(ValueError, match="modality"):
        model(**batch)


@pytest.mark.parametrize("case", ["wide_mask", "narrow_mask", "empty_device_mask", "device_lengths"])
def test_moss_invalid_lengths_are_recoverable(case, monkeypatch):
    from test_moss_sdpa_cudnn import _model, _padded_batch
    model = _model(False)
    x, t, ctx, mask = _padded_batch([3])
    if case.endswith("device_mask"):
        mask.zero_()
    lengths = torch.tensor([4])
    inp = {"encoder_attention_mask": mask}
    if case == "device_lengths":
        inp = {"text_lengths": lengths}
    elif case in {"wide_mask", "narrow_mask"}:
        inp = {"encoder_attention_mask": torch.ones(1, 4 if case == "wide_mask" else 2, dtype=torch.bool)}
    device = torch.Tensor.device
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda")
                   if self is lengths or self is mask else device.__get__(self)))
        with pytest.raises(ValueError, match="width|valid text token|invalid text lengths"):
            model(x, t, ctx, **inp)
    assert model(x, t, ctx).isfinite().all()


def test_invalid_dpo_inputs_raise_before_backward_and_next_pair_runs(monkeypatch):
    from test_moss_dpo_training import _make_latent_batch, _make_model, _make_network, _make_trainer
    from toolkit import diffusion_dpo as dpo

    class DeviceInput(torch.Tensor):
        # Exercise the accelerator guard with CPU storage.
        is_cuda = True

    model, transformer = _make_model()
    network, cfg = _make_network(model, transformer)
    trainer = _make_trainer(model, transformer, network, cfg)
    batch = _make_latent_batch()
    with monkeypatch.context() as mp:
        mp.setattr(torch, "_assert_async", Mock(side_effect=AssertionError("destructive assertion")))
        with pytest.raises(ValueError, match="finite and nonnegative"):
            dpo.pair_weights(torch.ones(2), torch.tensor([1., -1.]).as_subclass(DeviceInput))
        real = dpo.composite_loss
        mp.setattr(dpo, "composite_loss", lambda *args: (real(*args) * torch.nan).as_subclass(DeviceInput))
        with pytest.raises(FloatingPointError, match="Non-finite DPO loss"):
            dpo.train_dpo_accumulation(trainer, batch, 1.)
    assert trainer.accelerator.calls == 0
    assert dpo.train_dpo_accumulation(trainer, batch, 1.).isfinite()
    assert trainer.accelerator.calls == 1
