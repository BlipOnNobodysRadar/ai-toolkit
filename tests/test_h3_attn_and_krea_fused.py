"""CPU contracts for attention dispatch, compact RoPE, and the actual SM89 kernel."""
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from extensions_built_in.diffusion_models.krea2.src import mmdit as krea
from extensions_built_in.diffusion_models.minimax_h3.src import transformer as h3
from test_activation_offload import build, make_inputs
from test_h3_krea_compile_opt import Network
from toolkit.lora_special import LoRAModule
from toolkit.memory_management.manager import MemoryManager
from toolkit.regional_compile import regional_backend


def strict(actual, expected, tol):
    error = (actual.float() - expected.float()).abs().max().item()
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert error < tol, (error, tol, actual.shape)
    return error


@pytest.mark.parametrize("mode", ["auto", "flash", "cudnn", "sdpa"])
@pytest.mark.parametrize("padded", [False, True])
def test_h3_dense_dispatch_and_packing(monkeypatch, mode, padded):
    monkeypatch.setenv("AITK_H3_ATTN_BACKEND", mode)
    model = build(num_layers=1)
    model.disable_gradient_checkpointing()
    inputs = make_inputs(model.params, pad_rows=int(padded))
    calls = []
    original = h3.dense_attention

    def capture(q, k, v, mask, policy, flash_func):
        calls.append((mask, policy, v.stride()))
        out = original(q, k, v, mask, policy, flash_func)
        ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                             v.transpose(1, 2), attn_mask=mask).transpose(1, 2)
        grad = torch.randn_like(ref)
        torch.testing.assert_close(out, ref)
        torch.testing.assert_close(torch.autograd.grad(out, (q, k, v), grad, retain_graph=True),
                                   torch.autograd.grad(ref, (q, k, v), grad))
        return out

    monkeypatch.setattr(h3, "dense_attention", capture)
    model(**inputs, has_padding=padded)
    assert len(calls) == 2
    for mask, policy, strides in calls:
        assert policy == ("flash" if mode == "auto" else mode)
        assert strides[-1] == 1
        if padded:
            assert mask is not None and not mask.all()
        else:
            assert mask is None


def test_nested_policy_after_fullgraph_warmup(monkeypatch):
    torch.compiler.reset()
    monkeypatch.setenv("AITK_H3_ATTN_BACKEND", "flash")
    monkeypatch.setattr(krea, "_flash_eligible", lambda *_: True)
    model = build(num_layers=1, token_refiner_num_layers=0)
    model.disable_gradient_checkpointing()
    calls = []

    def flash(q, k, v, **kwargs):
        # Distinct FX target so the test can detect an illicit FA2 trace.
        return torch.sin(q) + k + v

    model.blocks[0].attn.flash_func = flash

    def capture(graph, examples):
        calls.append(any(n.target == torch.sin for n in graph.graph.nodes))
        return graph.forward

    model.blocks[0].forward = torch.compile(model.blocks[0].forward, backend=capture, fullgraph=True, dynamic=True)
    inputs = make_inputs(model.params)
    model(**inputs, has_padding=False)
    before = torch._C._get_sdp_priority_order()
    with sdpa_kernel(SDPBackend.MATH):
        inner = torch._C._get_sdp_priority_order()
        model(**inputs, has_padding=False)
        assert torch._C._get_sdp_priority_order() == inner
        assert not torch.backends.cuda.flash_sdp_enabled()
    model(**inputs, has_padding=False)
    assert torch._C._get_sdp_priority_order() == before
    assert calls == [True, False]
    torch.compiler.reset()


@pytest.mark.parametrize("mode", ["auto", "cudnn", "flash", "sdpa"])
def test_krea_honors_restrictions_and_native_gqa(monkeypatch, mode):
    q = torch.randn(2, 4, 9, 8)
    k, v = torch.randn(2, 2, 9, 8), torch.randn(2, 2, 9, 8)
    real_sdpa = F.scaled_dot_product_attention
    observed = []

    def spy(*args, **kwargs):
        observed.append((torch.backends.cuda.cudnn_sdp_enabled(), kwargs["enable_gqa"]))
        return real_sdpa(*args, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", spy)
    with sdpa_kernel(SDPBackend.MATH):
        order = torch._C._get_sdp_priority_order()
        out = krea.attention(q, k, v, gqa=True, policy=krea.attention_policy(mode))
        assert torch._C._get_sdp_priority_order() == order
    ref = real_sdpa(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1))
    torch.testing.assert_close(out, ref.transpose(1, 2).flatten(2))
    assert observed == [(False, True)]


def test_explicit_full_priority_and_error_exit(monkeypatch):
    custom = [SDPBackend.MATH, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.OVERRIDEABLE,
              SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION]
    original = torch._C._get_sdp_priority_order()
    q = torch.randn(1, 3, 2, 16)
    seen = []

    def fail(*args, **kwargs):
        seen.append(torch._C._get_sdp_priority_order())
        raise RuntimeError("injected")

    monkeypatch.setattr(F, "scaled_dot_product_attention", fail)
    with sdpa_kernel(custom, set_priority=True):
        with pytest.raises(RuntimeError, match="injected"):
            krea.dense_attention(q, q, q, None, krea.attention_policy("flash"))
        assert torch._C._get_sdp_priority_order() == seen[-1] == [int(b) for b in custom]
    with pytest.raises(RuntimeError, match="injected"):
        krea.dense_attention(q, q, q, None, krea.attention_policy("cudnn"))
    assert seen[-1][:4] == [int(b) for b in krea._CUDNN_FIRST]
    assert torch._C._get_sdp_priority_order() == original

    subset = [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION]
    with sdpa_kernel(subset, set_priority=True):
        saved = krea.attention_policy("flash")
    with pytest.raises(RuntimeError, match="injected"):
        krea.dense_attention(q, q, q, None, saved)
    assert seen[-1][:2] == [int(b) for b in subset]
    assert torch._C._get_sdp_priority_order() == original


def test_krea_1024_raw_packing():
    from extensions_built_in.diffusion_models.krea2.src.pipeline import pad_text_features, prepare

    text, text_mask = pad_text_features([torch.zeros(37, 16)], torch.device("cpu"), torch.float32)
    img, pos, mask = prepare(torch.zeros(1, 16, 128, 128), text.shape[1], 2, text_mask)
    assert img.shape[1] == 4096 and pos.shape[1] == 4133
    assert mask.all() and (-mask.shape[1]) % 256 == 219


@pytest.mark.parametrize("lengths", [(5,), (5, 5), (3, 5)])
def test_raw_trainer_carries_host_lengths(lengths):
    from test_krea_dpo import _make_model
    from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds

    wrapper, transformer = _make_model()
    seen = []
    transformer.register_forward_pre_hook(
        lambda m, args, kw: seen.append(kw["mask"]), with_kwargs=True)
    features = AdvancedPromptEmbeds(text_embeds=[torch.randn(n, 16) for n in lengths])
    with patch.object(torch.Tensor, "__bool__", side_effect=AssertionError("unexpected tensor readback")):
        result = wrapper.get_noise_prediction(torch.randn(len(lengths), 4, 4, 4), torch.ones(1), features)
    assert result.shape == (len(lengths), 4, 4, 4)
    if len(set(lengths)) == 1:
        assert seen == [None]
    else:
        assert len(seen) == 1 and not seen[0][0, 3:5].any()


def test_krea_dense_and_holey_sequences(monkeypatch):
    config = krea.SingleMMDiTConfig(32, 8, 16, 2, 2, 1, 1, 4, txtheads=1, txtkvheads=1)
    model = krea.SingleStreamDiT(config)
    seen = []
    model.blocks[0].register_forward_pre_hook(lambda m, args: seen.append((args[0].shape[1], args[3])))
    data = dict(img=torch.randn(1, 9, 4), context=torch.randn(1, 3, 1, 16),
                t=torch.ones(1), pos=torch.randn(1, 12, 3))
    mask = torch.ones(1, 12, dtype=torch.bool)
    torch.testing.assert_close(model(**data, mask=mask), model(**data))
    # Include real masked padding explicitly as an independent pre-change reference.
    padded = dict(data, img=F.pad(data["img"], (0, 0, 0, 244)),
                  pos=F.pad(data["pos"], (0, 0, 0, 244)))
    ref = model(**padded, mask=F.pad(mask, (0, 244)))[:, :9]
    torch.testing.assert_close(model(**data), ref, atol=1e-5, rtol=1e-5)
    mask[:, -1] = False
    holey = model(**data, mask=mask)
    assert not holey[:, -1].any()
    assert [s for s, _ in seen] == [12, 12, 256, 12, 256]
    assert seen[0][1] is None and not seen[-1][1][..., 11].any()


def test_optional_dependencies_and_norm_hooks(monkeypatch):
    with patch.dict(sys.modules, flash_attn=None):
        assert krea._load_flash.__wrapped__() is None
    with patch.object(krea, "triton", None):
        assert not krea.fused_pointwise_enabled(True)
    monkeypatch.setenv("AITK_KREA_ATTN_BACKEND", "wrong")
    with pytest.raises(ValueError, match="AITK_KREA_ATTN_BACKEND"):
        krea.Attention(32, 2)
    monkeypatch.setenv("AITK_KREA_ATTN_BACKEND", "flash")
    attn = krea.Attention(32, 2)
    x, freqs = torch.randn(1, 7, 32), torch.randn(1, 7, 8, 2)
    attn.qknorm.qnorm.register_forward_hook(lambda module, args, out: out * 2)
    ref = attn(x, freqs)
    attn.fused_pointwise = True
    monkeypatch.setattr(krea, "_can_fuse_qk", lambda *_: True)
    torch.testing.assert_close(attn(x, freqs), ref)


def test_external_flash_eligibility_without_device_access(monkeypatch):
    device = torch.device("cuda", 0)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    for capability, expected in (((7, 5), "cudnn"), ((8, 9), "flash")):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, cc=capability: cc)
        assert krea.attention_policy("flash", device) == expected
    q = SimpleNamespace(device=device, is_cuda=True, dtype=torch.bfloat16, shape=(1, 9, 4, 128))
    kv = SimpleNamespace(device=device, is_cuda=True, dtype=torch.bfloat16, shape=(1, 9, 2, 128))
    assert krea._flash_eligible(q, kv, kv)
    kv.dtype = torch.float16
    assert not krea._flash_eligible(q, kv, kv)
    kv.dtype = q.dtype
    q.shape = kv.shape = (1, 9, 4, 264)
    assert not krea._flash_eligible(q, kv, kv)


@pytest.mark.parametrize("family", ["h3", "krea"])
def test_paged_training_block_dispatches_pointwise(monkeypatch, family):
    # Use real CPU paging and change only the pointwise dispatch predicate's
    # device observation. The spy runs the exact math at each compilation site.
    pytest.importorskip("triton")
    monkeypatch.setenv("AITK_H3_ATTN_BACKEND", "sdpa")
    monkeypatch.setenv("AITK_KREA_ATTN_BACKEND", "sdpa")
    if family == "h3":
        model = build(num_layers=1)
        model.disable_gradient_checkpointing()
        inputs = make_inputs(model.params)
        expected = {"_norm_modulate", "_swiglu", "_qk_norm_rope", "_gate_residual"}
    else:
        model = krea.SingleStreamDiT(krea.SingleMMDiTConfig(32, 8, 16, 2, 2, 1, 1, 4,
                                                            txtheads=1, txtkvheads=1))
        inputs = dict(img=torch.randn(1, 9, 4), context=torch.randn(1, 3, 1, 16),
                      pos=torch.randn(1, 12, 3), t=torch.ones(1))
        expected = {"_norm_modulate", "_swiglu", "_sigmoid_gate", "_gate_residual"}
    MemoryManager.attach(model, torch.device("cpu"), offload_percent=1,
                         ignore_modules=model.get_offload_ignore_modules() or [])
    assert any(hasattr(m, "_layer_memory_manager") for m in model.blocks[0].modules())
    model.set_fused_pointwise(True)
    seen = set()

    def pick(fn):
        seen.add(fn.__name__)
        return fn

    with patch.object(krea, "_compiled_pointwise", pick), patch.object(krea, "_can_fuse_qk", lambda *_: False):
        with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
            model(**inputs)
        assert seen == expected
        seen.clear()
        model.set_fused_pointwise(False)
        with patch.object(torch.Tensor, "is_cuda", property(lambda _: True)):
            model(**inputs)
        assert not seen


@pytest.mark.skipif(os.getenv("AITK_TEST_NATIVE_INDUCTOR") != "1", reason="opt-in native CPU toolchain")
@pytest.mark.parametrize("dtype,tol", [(torch.bfloat16, 1e-3), (torch.float32, 1e-5)])
def test_native_offloaded_helpers(dtype, tol):
    torch.manual_seed(427)
    torch.compiler.reset()
    maxima = {}
    for length in (7, 19, 7):
        # Eager paging visits distinct module instances with the same structure.
        norm = krea.RMSNorm(32).to(dtype)
        x, h = (torch.randn(1, length, 32, dtype=dtype, requires_grad=True) for _ in range(2))
        scale, shift = (torch.randn(1, 1, 32, dtype=dtype, requires_grad=True) for _ in range(2))
        for fn, args, params in (
            (krea._norm_modulate, (x, norm, scale, shift), (x, norm.scale, scale, shift)),
            (krea._swiglu, (x, h), (x, h)),
            (krea._sigmoid_gate, (x, h), (x, h)),
            (krea._gate_residual, (x, scale, h), (x, scale, h)),
        ):
            ref = fn(*args)
            mode = "fail_on_recompile" if fn.__name__ in maxima else "default"
            with torch.compiler.set_stance(mode):
                out = krea._compiled_pointwise(fn)(*args)
            grad = torch.randn_like(ref)
            errors = [strict(out, ref, tol)]
            for a, b in zip(torch.autograd.grad(out, params, grad), torch.autograd.grad(ref, params, grad)):
                errors.append(strict(a, b, tol))
            maxima[fn.__name__] = max(maxima.get(fn.__name__, 0.), *errors)
    print(f"Native CPU fused helpers {dtype} max absolute errors {maxima}")
    torch.compiler.reset()


@pytest.mark.skipif(os.getenv("AITK_TEST_NATIVE_INDUCTOR") != "1", reason="opt-in native CPU toolchain")
def test_native_h3_offloaded_helpers():
    torch.manual_seed(728)
    torch.compiler.reset()
    maxima = {}
    for s in (11, 29, 11):
        x, h = (torch.randn(1, s, 32, requires_grad=True) for _ in range(2))
        scale, shift = (torch.randn(6, 32, requires_grad=True) for _ in range(2))
        ix = torch.randint(6, (1, s))
        norm = torch.nn.RMSNorm(32, eps=1e-5)
        q_norm, k_norm = (torch.nn.RMSNorm(16, eps=1e-5) for _ in range(2))
        cos, sin = (torch.randn(1, s, 12) for _ in range(2))
        for fn, args, params in (
            (h3._norm_modulate, (x, norm, scale, shift, ix), (x, norm.weight, scale, shift)),
            (h3._swiglu, (x,), (x,)),
            (h3._gate_residual, (x, h, scale, ix), (x, h, scale)),
            (h3._qk_norm_rope, (x.view(1, s, 2, 16), h.view(1, s, 2, 16), q_norm, k_norm, cos, sin),
             (x, h, q_norm.weight, k_norm.weight)),
        ):
            ref = fn(*args)
            with torch.compiler.set_stance("fail_on_recompile" if fn in maxima else "default"):
                out = krea._compiled_pointwise(fn)(*args)
            if not isinstance(ref, tuple):
                ref, out = (ref,), (out,)
            grad = tuple(torch.randn_like(v) for v in ref)
            ref = (*ref, *torch.autograd.grad(ref, params, grad))
            out = (*out, *torch.autograd.grad(out, params, grad))
            maxima[fn] = max(maxima.get(fn, 0.), *(strict(a, b, 1e-5) for a, b in zip(out, ref)))
    print("Native CPU H3 paged helpers max absolute errors", {fn.__name__: v for fn, v in maxima.items()})
    torch.compiler.reset()


@pytest.fixture
def cpu_flash_ops():
    """Stand in only for the two extension kernels; trace FA2's shipped autograd and fake ops."""
    if krea._load_flash() is None:
        pytest.skip("optional compile-capable flash-attn package is absent")

    def projections(q, k, v):
        repeat = q.shape[2] // k.shape[2]
        return (q.transpose(1, 2), k.transpose(1, 2).repeat_interleave(repeat, 1),
                v.transpose(1, 2).repeat_interleave(repeat, 1))

    def forward(q, k, v, dropout, scale, *args):
        qh, kh, vh = projections(q, k, v)
        score = (qh @ kh.transpose(-1, -2)) * scale
        out = torch.empty_like(q)
        out.copy_((score.softmax(-1) @ vh).transpose(1, 2))
        return out, score.logsumexp(-1), q.new_empty(0), q.new_zeros(2, dtype=torch.int64)

    def backward(grad, q, k, v, out, lse, dq, dk, dv, dropout, scale, *args):
        qh, kh, vh = projections(q, k, v)
        prob = ((qh @ kh.transpose(-1, -2)) * scale).softmax(-1)
        grad = grad.transpose(1, 2)
        dp = grad @ vh.transpose(-1, -2)
        ds = prob * (dp - (dp * prob).sum(-1, keepdim=True)) * scale

        def sum_groups(x):
            return x.unflatten(1, (k.shape[2], -1)).sum(2).transpose(1, 2)

        dq.copy_((ds @ kh).transpose(1, 2))
        dk.copy_(sum_groups(ds.transpose(-1, -2) @ qh))
        dv.copy_(sum_groups(prob.transpose(-1, -2) @ grad))
        return q.new_empty(q.shape[0], q.shape[2], ((q.shape[1] + 127) // 128) * 128)

    lib = torch.library.Library("flash_attn", "IMPL", "CPU")
    lib.impl("_flash_attn_forward", forward)
    lib.impl("_flash_attn_backward", backward)
    yield
    lib._destroy()


@pytest.mark.parametrize("family", ["h3", "krea"])
def test_fa2_real_wrapper_fullgraph_short_long_short(monkeypatch, cpu_flash_ops, family):
    from functorch.compile import make_boxed_func
    from torch._inductor import compile_fx

    monkeypatch.setenv("AITK_H3_ATTN_BACKEND", "flash")
    monkeypatch.setenv("AITK_KREA_ATTN_BACKEND", "flash")
    monkeypatch.setattr(krea, "_flash_eligible", lambda *_: True)
    torch.manual_seed(242)
    if family == "h3":
        block = build(num_layers=1).blocks[0]
    else:
        block = krea.SingleStreamBlock(32, 2, 2, kvheads=1)
    graphs, partitions, counts = [], [], []
    native_lower = compile_fx.compile_fx_inner

    def lower(gm, examples, **kwargs):
        partitions.append(str(gm.graph))
        if os.getenv("AITK_TEST_NATIVE_INDUCTOR") == "1":
            return native_lower(gm, examples, **kwargs)
        return make_boxed_func(gm.forward)

    monkeypatch.setattr(compile_fx, "compile_fx_inner", lower)
    fallback = []
    aot = regional_backend("default", fallback.append)

    def count(gm, examples):
        graphs.append(gm)
        return aot(gm, examples)

    torch.compiler.reset()
    compiled = torch.compile(block.forward, backend=count, dynamic=True, fullgraph=True)
    for s in (11, 259, 11):
        x = torch.randn(1, s, 32, requires_grad=True)
        if family == "h3":
            angle = torch.randn(1, s, 12)
            args = (x, torch.randn(2, 16), torch.randint(6, (1, s)), (angle.cos(), angle.sin()))
        else:
            angle = torch.randn(1, s, 8)
            args = (x, torch.randn(1, 1, 192), torch.stack((angle.cos(), angle.sin()), -1))
        ref = block(*args, policy="sdpa")
        with torch.compiler.set_stance("fail_on_recompile" if graphs else "default"):
            out = compiled(*args, policy="flash")
        params = (x, *block.parameters())
        grad = torch.randn_like(out)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(torch.autograd.grad(out, params, grad), torch.autograd.grad(ref, params, grad),
                                   atol=1e-5, rtol=1e-5)
        counts.append(len(graphs))
    assert counts[0] > 0 and counts == [counts[0]] * 3
    assert any("flash_attn._flash_attn_forward" in graph for graph in partitions)
    assert any("flash_attn._flash_attn_backward" in graph for graph in partitions)
    assert not fallback
    print(f"{family} FA2 CPU stand-ins: cumulative full graphs {counts}, fwd and bwd op targets traced")
    torch.compiler.reset()


def test_offline_sm89(tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    variants = 0
    for dtype, heads in product(("fp32", "fp16", "bf16"), (48, 12)):
        for weight, (backward, dw) in product(dict.fromkeys((dtype, "fp32")),
                                               ((False, False), (True, False), (True, True))):
            const = dict(heads=heads, dim=128, eps=1e-5, BACKWARD=backward, DW=dw, R=8, D=128)
            sig = dict(X="*" + dtype, W="*" + weight, FREQ="*fp32", DY="*" + dtype,
                       OUT="*" + dtype, PARTIAL="*fp32" if dw else "*" + dtype, rows="i32")
            sig.update(dict.fromkeys(const, "constexpr"))
            binary = triton.compile(ASTSource(krea._norm_rope_kernel, sig, constexprs=const),
                                    target=GPUTarget("cuda", 89, 32), options={"enable_fp_fusion": False})
            assert ".target sm_89" in binary.asm["ptx"] and binary.asm["cubin"][:4] == b"\x7fELF"
            variants += 1
    print(f"SM89 PTX and ELF CUBIN verified for {variants} specializations")
    assert not torch.cuda.is_initialized()


def old_rope(x, angles):
    """Independent 2x2 matrix form used at 108d50fa, BSHD input."""
    c, s = angles.double().cos(), angles.double().sin()
    matrix = torch.stack((c, -s, s, c), -1).unflatten(-1, (2, 2)).float()[:, :, None]
    pairs = x.float().unflatten(-1, (-1, 2))
    return (matrix * pairs.unsqueeze(-2)).sum(-1).flatten(-2).to(x.dtype)


def test_compact_three_axis_frequencies_and_position_gradient():
    torch.manual_seed(928)
    pos = torch.randn(2, 17, 3, requires_grad=True)
    axes = (4, 6, 6)
    freq = krea.PositionalEncoding(16, axes, theta=1000)(pos)
    angles = torch.cat([
        pos[..., i, None].double() * (1 / (1000 ** (torch.arange(0, d, 2).double() / d)))
        for i, d in enumerate(axes)
    ], -1)
    assert freq.shape == (2, 17, 8, 2)
    x = torch.randn(2, 17, 3, 16, requires_grad=True)
    ref = old_rope(x, angles)
    out, _ = krea.ropeapply(x.transpose(1, 2), x.transpose(1, 2), freq)
    out = out.transpose(1, 2)
    grad = torch.randn_like(x)
    torch.testing.assert_close(out, ref)
    torch.testing.assert_close(torch.autograd.grad(out, (x, pos), grad),
                               torch.autograd.grad(ref, (x, pos), grad), atol=1e-5, rtol=0)


def interpreted():
    torch.manual_seed(328)
    for dtype, tol in ((torch.bfloat16, 1e-3), (torch.float32, 1e-5)):
        maxima = [0., 0., 0.]
        for heads, dim, train_scale in ((3, 22, True), (2, 128, False), (1, 16, True)):
            x = torch.randn(2, 7, heads, dim).to(dtype).requires_grad_()
            w = torch.randn(dim).requires_grad_(train_scale)
            angle = torch.randn(2, 7, dim // 2)
            freq = torch.stack((angle.double().cos(), angle.double().sin()), -1).float()
            ref = old_rope(F.rms_norm(x.float(), (dim,), w + 1, 1e-5).to(dtype), angle)
            actual = krea._norm_rope_forward(x, w, freq, 1e-5)
            grad = torch.randn_like(actual)
            params = (x, w) if train_scale else (x,)
            expected = (ref, *torch.autograd.grad(ref, params, grad))
            observed = (actual, *torch.autograd.grad(actual, params, grad))
            for i, (a, b) in enumerate(zip(observed, expected)):
                maxima[i] = max(maxima[i], strict(a, b, tol))
        print(f"Interpreter {dtype} max absolute (output, dX, dScale) {maxima}", flush=True)
        interpreted_block(dtype, tol)
    assert not torch.cuda.is_initialized()


def interpreted_block(dtype, tol):
    # Quantization/offload integration is covered by test_h3_krea_compile_opt.
    # Here the real fused op and its registered gradient execute on CPU.
    from torch._dynamo.backends.registry import lookup_backend

    block = krea.SingleStreamBlock(32, heads=2, kvheads=1, multiplier=2).to(dtype=dtype)
    net = Network()
    lora = LoRAModule("test", block.attn.wq, network=net, lora_dim=4, alpha=4).to(dtype=dtype)
    torch.nn.init.normal_(lora.lora_up.weight, std=.05)
    lora.apply_to()
    graphs, counts = [], []
    aot = lookup_backend("aot_eager")

    def count(gm, examples):
        graphs.append(gm)
        return aot(gm, examples)

    torch.compiler.reset()
    compiled = torch.compile(block.forward, dynamic=True, fullgraph=True, backend=count)
    maxima = [0., 0., 0., 0.]
    for length in (7, 19, 7):
        x = torch.randn(1, length, 32, dtype=dtype, requires_grad=True)
        vec = torch.randn(1, 1, 192, dtype=dtype, requires_grad=True)
        angles = torch.randn(1, length, 8)
        freq = torch.stack((angles.cos(), angles.sin()), -1)
        args = (x, vec, freq)
        grad = torch.randn_like(x)
        params = (x, vec, *block.parameters(), *lora.parameters())
        block.attn.fused_pointwise = False
        ref = block(*args)
        expected = torch.autograd.grad(ref, params, grad)
        block.fused_pointwise = block.mlp.fused_pointwise = block.attn.fused_pointwise = True
        with patch.object(krea, "_can_fuse_qk", lambda *_: True), torch.compiler.set_stance(
            "fail_on_recompile" if graphs else "default"
        ):
            out = compiled(*args)
            actual = torch.autograd.grad(out, params, grad)
        maxima[0] = max(maxima[0], strict(out, ref, tol))
        for idx, (a, b) in enumerate(zip(actual, expected)):
            kind = 1 if idx == 0 else (3 if idx >= len(params) - 2 else 2)
            maxima[kind] = max(maxima[kind], strict(a, b, tol))
        counts.append(len(graphs))
    assert counts[0] > 0 and counts == [counts[0]] * 3
    assert any("aitk_krea2.norm_rope" in str(gm.graph) for gm in graphs)
    print(f"Full Krea GQA block {dtype} graphs={counts} max abs (out, dX, dW, LoRA) {maxima}", flush=True)
    torch.compiler.reset()


def test_triton_interpreter():
    pytest.importorskip("triton")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TRITON_INTERPRET="1",
                            PYTHONPATH=os.pathsep.join(sys.path)))


if __name__ == "__main__":
    interpreted()
