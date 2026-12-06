"""RL-005 (Dec 2026): the rewritten activation offloader and the Wan training block loop. CPU only; every GPU-free
path is exercised with bit-identity assertions (torch.equal) against the plain or stock diffusers computation.

Run with CUDA_VISIBLE_DEVICES=-1. Inductor's CPU backend needs a C++ compiler, so the regional-compile tests stub
compile_fx_inner the way tests/test_h3_krea_compile_opt.py does: real Dynamo tracing and AOT partitioning, no codegen.
"""
import gc
import inspect
import os
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from toolkit.memory_management import activation_offload as ao
from toolkit.memory_management.activation_offload import ActivationOffloader, fresh_block_input, owns_whole_storage
from toolkit.models.v2.diffusion_models.wan import (
    DiffusersWanTransformer3DModel,
    WanTransformer3DModel,
    install_wan_block_forward,
)


# ---------------------------------------------------------------------------------------------------------------
# a generic checkpointed block stack (what any block-loop model does with the offloader)
# ---------------------------------------------------------------------------------------------------------------
class ToyBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, 2 * dim)
        self.fc2 = nn.Linear(2 * dim, dim)
        self.fail = False

    def forward(self, x, scale):
        if self.fail:
            raise RuntimeError("injected block failure")
        return x + self.fc2(F.gelu(self.fc1(self.norm(x) * scale)))


class ToyStack(nn.Module):
    def __init__(self, dim=16, layers=5):
        super().__init__()
        self.embed = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(ToyBlock(dim) for _ in range(layers))
        self.head = nn.Linear(dim, dim)
        self.gradient_checkpointing = True
        self.checkpoint_every_n = 1
        self.activation_offloading = False
        self.prefetch = True
        self.last_offloader = None

    def forward(self, x, scale):
        x = self.embed(x)  # a Linear over a 3-D input returns a view of its matmul output
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        ratio = checkpoint_ratio(self.checkpoint_every_n) if checkpointing else None
        offloader = ActivationOffloader(prefetch=self.prefetch) if checkpointing and self.activation_offloading else None
        self.last_offloader = offloader
        if offloader is not None:
            assert not owns_whole_storage(x)
            x = fresh_block_input(x)
            assert owns_whole_storage(x)
        for index, block in enumerate(self.blocks):
            if checkpointing and checkpoint_block(index, ratio):
                out = checkpoint(block, x, scale, use_reentrant=False)
                if offloader is not None:
                    offloader.stash(x, out)
                x = out
            else:
                x = block(x, scale)
        return self.head(x)


def toy_inputs(batch=2, seq=7, dim=16, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, seq, dim, generator=g), torch.rand(dim, generator=g) + 0.5


def run_stack(model, batches, offload, retain_twice=False):
    model.activation_offloading = offload
    model.zero_grad(set_to_none=True)
    outs = []
    for x, scale in batches:
        y = model(x, scale)
        loss = (y * torch.linspace(-1, 1, y.shape[-1])).sum()
        if retain_twice:
            loss.backward(retain_graph=True)
        loss.backward()
        outs.append(y.detach().clone())
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    return outs, grads


def assert_identical(a, b):
    outs_a, grads_a = a
    outs_b, grads_b = b
    assert len(outs_a) == len(outs_b)
    for ya, yb in zip(outs_a, outs_b):
        assert torch.equal(ya, yb)
    assert grads_a.keys() == grads_b.keys() and len(grads_a) > 0
    for name in grads_a:
        assert torch.equal(grads_a[name], grads_b[name]), name


def build_stack(**kw):
    torch.manual_seed(0)
    return ToyStack(**kw)


@pytest.fixture
def host_log(monkeypatch):
    """Weak references to every host buffer the offloader allocates (so lifetimes can be checked)."""
    refs = []
    orig = ActivationOffloader._host_buffer

    def recording(self, t):
        buf, pinned = orig(self, t)
        refs.append(weakref.ref(buf))
        return buf, pinned

    monkeypatch.setattr(ActivationOffloader, "_host_buffer", recording)
    return refs


@pytest.mark.parametrize("prefetch", [True, False], ids=["double-buffered", "serial"])
def test_stack_offload_matches_plain(prefetch, host_log):
    model = build_stack()
    model.prefetch = prefetch
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    assert model.last_offloader is None and host_log == []
    offloaded = run_stack(model, batches, offload=True)
    assert_identical(plain, offloaded)
    off = model.last_offloader
    assert off.num_offloaded == len(model.blocks) and off.num_skipped == 0
    assert off.pending == 0 and all(s.done and s.storage is None and s.host is None for s in off._stashes)
    gc.collect()
    assert all(r() is None for r in host_log)  # every host buffer released once its refill ran


def test_frozen_prefix_blocks_are_not_offloaded():
    """LoRA-style: the first blocks have no trainable parameters and their inputs carry no grad, so their outputs do
    not require grad and nothing is stashed for them; the trainable tail is offloaded and the math is unchanged."""
    model = build_stack(layers=6)
    for block in list(model.blocks)[:3]:
        block.requires_grad_(False)
    model.embed.requires_grad_(False)
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    offloaded = run_stack(model, batches, offload=True)
    assert_identical(plain, offloaded)
    assert model.last_offloader.num_offloaded == 3 and model.last_offloader.num_skipped == 0


def test_gradient_accumulation_and_retain_graph():
    model = build_stack()
    batches = [toy_inputs(seed=1), toy_inputs(seed=2, seq=5), toy_inputs(seed=3)]
    assert_identical(run_stack(model, batches, offload=False), run_stack(model, batches, offload=True))
    one = [toy_inputs()]
    assert_identical(run_stack(model, one, offload=False, retain_twice=True),
                     run_stack(model, one, offload=True, retain_twice=True))


@pytest.mark.parametrize("setting", [2, "2/3", 3])
def test_selective_checkpointing_stashes_only_checkpointed_blocks(setting):
    model = build_stack(layers=6)
    model.checkpoint_every_n = setting
    expected = sum(checkpoint_block(i, checkpoint_ratio(setting)) for i in range(6))
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    offloaded = run_stack(model, batches, offload=True)
    assert_identical(plain, offloaded)
    assert model.last_offloader.num_offloaded == expected


def test_backward_never_run_releases_host_buffers(host_log):
    model = build_stack()
    model.activation_offloading = True
    x, scale = toy_inputs()
    y = model(x, scale)
    off = model.last_offloader
    assert off.num_offloaded == len(model.blocks) and off.pending == len(model.blocks)
    assert len(host_log) == len(model.blocks) and all(r() is not None for r in host_log)
    del y, off
    model.last_offloader = None
    gc.collect()
    assert all(r() is None for r in host_log)  # the graph died, and the hooks (and host buffers) with it


def test_exception_mid_forward_unwinds_cleanly(host_log):
    model = build_stack(layers=6)
    model.activation_offloading = True
    model.blocks[4].fail = True
    x, scale = toy_inputs()
    with pytest.raises(RuntimeError, match="injected"):
        model(x, scale)
    assert len(host_log) == 4  # blocks 0..3 were stashed before the failure
    off = model.last_offloader
    assert off.pending == 4
    del off
    model.last_offloader = None
    gc.collect()
    assert all(r() is None for r in host_log)
    # the model is still usable afterwards
    model.blocks[4].fail = False
    plain = run_stack(model, [(x, scale)], offload=False)
    assert_identical(plain, run_stack(model, [(x, scale)], offload=True))


def test_refill_and_prefetch_order(monkeypatch):
    """Backward visits blocks in reverse: block i's hook refills i and prefetches i-1; the next hook finds its refill
    already issued and only waits."""
    issued, refilled = [], []
    orig_issue, orig_refill = ActivationOffloader._issue, ActivationOffloader._refill

    def issue(self, stash):
        if not stash.issued and not stash.done:
            issued.append(self._stashes.index(stash))
        return orig_issue(self, stash)

    def refill(self, stash):
        if not stash.done:
            refilled.append(self._stashes.index(stash))
        return orig_refill(self, stash)

    monkeypatch.setattr(ActivationOffloader, "_issue", issue)
    monkeypatch.setattr(ActivationOffloader, "_refill", refill)
    model = build_stack(layers=5)
    run_stack(model, [toy_inputs()], offload=True)
    assert refilled == [4, 3, 2, 1, 0]
    assert issued == [4, 3, 2, 1, 0]  # 4 by its own hook, then each one prefetched by the hook before it
    issued.clear(); refilled.clear()
    model.prefetch = False
    run_stack(model, [toy_inputs()], offload=True)
    assert refilled == [4, 3, 2, 1, 0] and issued == [4, 3, 2, 1, 0]


def test_refilled_inputs_live_block_by_block(monkeypatch):
    """At each refill at most two block inputs hold memory (the one just refilled and the prefetched one), and none
    after backward: the offloader never pins a refilled input past its block's backward."""
    refs, alive_at_refill = [], []
    orig = ActivationOffloader.stash

    def recording(self, block_input, block_output):
        before = self.num_offloaded
        orig(self, block_input, block_output)
        if self.num_offloaded > before:
            refs.append(weakref.ref(block_input))

            def count(_grad):  # registered after the refill hook on the same tensor, so it runs right after it
                alive_at_refill.append(
                    sum(1 for r in refs if r() is not None and r().untyped_storage().nbytes() > 0))

            block_output.register_hook(count)

    monkeypatch.setattr(ActivationOffloader, "stash", recording)
    model = build_stack(layers=6)
    model.activation_offloading = True
    x, scale = toy_inputs()
    y = model(x, scale)
    assert len(refs) == 6 and all(r() is None or r().untyped_storage().nbytes() == 0 for r in refs)
    y.sum().backward()
    assert len(alive_at_refill) == 6 and max(alive_at_refill) <= 2, alive_at_refill
    del y
    gc.collect()
    assert all(r() is None or r().untyped_storage().nbytes() == 0 for r in refs)


@pytest.mark.parametrize("make", [
    lambda b: b[:, :4], lambda b: b.view_as(b), lambda b: b.detach(), lambda b: b.transpose(0, 1),
    lambda b: b[None].expand(2, *b.shape), lambda b: b.flatten(0, 1),
], ids=["slice", "full-size-alias", "detached-alias", "transposed", "expanded", "flattened-view"])
def test_ownership_rejects_views_and_aliases(make):
    base = torch.randn(4, 8)
    assert not owns_whole_storage(make(base))
    assert owns_whole_storage(base) and owns_whole_storage(base.contiguous().clone())
    assert not owns_whole_storage(torch.empty(0)) and not owns_whole_storage("not a tensor")


def test_ownership_without_use_count_falls_back_to_structure(monkeypatch):
    base = torch.randn(4, 8)
    assert not owns_whole_storage(base.detach())  # the use count catches the one structurally invisible alias
    monkeypatch.setattr(ao, "_storage_use_count", None)
    assert owns_whole_storage(base)
    assert not owns_whole_storage(base[:, :4]) and not owns_whole_storage(base.view_as(base))  # views carry _base
    # a detached alias cannot be told apart structurally; the loop contract (stash fresh outputs) covers it
    assert owns_whole_storage(base.detach())
    assert fresh_block_input(base) is base and fresh_block_input(base[:, :4]) is not base


def test_side_stream_only_on_cuda(monkeypatch):
    assert ActivationOffloader._side_stream(torch.device("cpu")) is None
    assert not ActivationOffloader.side_stream_enabled(torch.device("cpu"))
    monkeypatch.setenv("AITK_ACT_OFFLOAD_STREAM", "0")
    assert not ActivationOffloader.side_stream_enabled(torch.device("cuda", 0))
    monkeypatch.setenv("AITK_ACT_OFFLOAD_STREAM", "auto")
    assert ActivationOffloader.side_stream_enabled(torch.device("cuda", 0))


# ---------------------------------------------------------------------------------------------------------------
# regional block compile + offloading (real Dynamo/AOT, stubbed Inductor lowering)
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture
def stub_inductor(monkeypatch):
    from functorch.compile import make_boxed_func
    from torch._inductor import compile_fx

    lowered = []

    def lower(graph, args, **kwargs):
        lowered.append("backward" if kwargs.get("is_backward") else "forward")
        return make_boxed_func(graph.forward)

    monkeypatch.setattr(compile_fx, "compile_fx_inner", lower)
    torch.compiler.reset()
    yield lowered
    torch.compiler.reset()


def test_regional_compile_block_with_offload(stub_inductor):
    from toolkit.regional_compile import compile_block, regional_backend

    model = build_stack(layers=4)
    batches = [toy_inputs()]
    reference = run_stack(model, batches, offload=False)
    failures = []
    backend = regional_backend("default", failures.append)
    originals = [block.forward for block in model.blocks]
    assert all(compile_block(block, f"blocks.{i}", mode="default", dynamic=True, fullgraph=True, backend=backend)
               for i, block in enumerate(model.blocks))
    assert all(block.forward is not orig for block, orig in zip(model.blocks, originals))
    compiled_plain = run_stack(model, batches, offload=False)
    compiled_offloaded = run_stack(model, batches, offload=True)
    assert not failures, [str(e) for e in failures]
    assert set(stub_inductor) == {"forward", "backward"}
    # offloading changes nothing about what the compiled blocks compute: bit-identical to the compiled run without it
    assert_identical(compiled_plain, compiled_offloaded)
    assert model.last_offloader.num_offloaded == 4 and model.last_offloader.num_skipped == 0
    # the AOT-partitioned graph itself is only close to eager (decomposed norms/gelu), as in test_h3_krea_compile_opt
    torch.testing.assert_close(compiled_plain[0], reference[0], rtol=2e-4, atol=2e-5)
    for k in reference[1]:
        torch.testing.assert_close(compiled_plain[1][k], reference[1][k], rtol=2e-4, atol=2e-5)


# ---------------------------------------------------------------------------------------------------------------
# Wan training loop vs diffusers' stock forward
# ---------------------------------------------------------------------------------------------------------------
TINY_WAN = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4, out_channels=4,
                text_dim=8, freq_dim=16, ffn_dim=32, num_layers=4, cross_attn_norm=True,
                qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=32)


def build_wan(**overrides):
    cfg = dict(TINY_WAN, **overrides)
    torch.manual_seed(0)
    model = WanTransformer3DModel(**cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.2)
    return model


def wan_inputs(model, batch=1, frames=3, size=8, text=6, per_token_t=False, image_tokens=0, seed=1):
    g = torch.Generator().manual_seed(seed)
    c = model.config.in_channels
    x = torch.randn(batch, c, frames, size, size, generator=g)
    t = torch.rand(batch, generator=g) * 1000
    if per_token_t:
        tokens = frames * (size // 2) ** 2
        t = t[:, None].expand(batch, tokens).clone()
        t[:, : (size // 2) ** 2] = 0  # first latent frame clean (ti2v conditioning)
    kwargs = dict(hidden_states=x, timestep=t, encoder_hidden_states=torch.randn(batch, text, model.config.text_dim, generator=g),
                  return_dict=False)
    if image_tokens:
        kwargs["encoder_hidden_states_image"] = torch.randn(batch, image_tokens, model.config.image_dim, generator=g)
    return kwargs


def stock_forward(model, **kwargs):
    return DiffusersWanTransformer3DModel.forward(model, **kwargs)[0]


def wan_run(model, fn, inputs, offload=False, every=1):
    model.zero_grad(set_to_none=True)
    model.activation_offloading = offload
    model.checkpoint_every_n = every
    y = fn(model, **inputs)
    (y.float() * torch.linspace(-1, 1, y.shape[-1])).sum().backward()
    return y.detach().clone(), {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}


def assert_wan_identical(a, b):
    assert torch.equal(a[0], b[0])
    assert a[1].keys() == b[1].keys() and len(a[1]) > 0
    for k in a[1]:
        assert torch.equal(a[1][k], b[1][k]), k


def test_wan_init_signature_and_from_config():
    assert inspect.signature(WanTransformer3DModel.__init__) == inspect.signature(DiffusersWanTransformer3DModel.__init__)
    model = build_wan(num_layers=3, ffn_dim=40)
    again = WanTransformer3DModel.from_config(model.config)
    assert len(again.blocks) == 3 and again.config.ffn_dim == 40 and again.checkpoint_every_n == 1
    assert all(getattr(b, "_aitk_block_forward", False) for b in again.blocks)
    assert again.activation_offloading is False and again.attn_backend in ("flash", "cudnn", "sdpa")
    assert again.state_dict().keys() == model.state_dict().keys()


@pytest.mark.parametrize("variant", ["t2v", "batch2", "per-token-t", "no-cross-norm", "i2v-36ch"])
def test_wan_eval_matches_stock(variant):
    overrides = {"no-cross-norm": dict(cross_attn_norm=False), "i2v-36ch": dict(in_channels=36)}.get(variant, {})
    model = build_wan(**overrides).eval()
    inputs = wan_inputs(model, batch=2 if variant == "batch2" else 1, per_token_t=variant == "per-token-t")
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock_forward(model, **inputs))
    if variant == "no-cross-norm":
        assert isinstance(model.blocks[0].norm2, nn.Identity)


def test_wan_image_conditioned_cross_attention_matches_stock():
    """Wan 2.1 I2V layout (add_k_proj, image embeds): the fast path leaves cross-attention to diffusers' processor.
    added_kv_proj_dim is the inner dim (the image embedder projects image_dim to it), as in the released I2V configs."""
    model = build_wan(image_dim=16, added_kv_proj_dim=24).eval()
    inputs = wan_inputs(model, text=512, image_tokens=5)
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock_forward(model, **inputs))
    model.train()
    model.enable_gradient_checkpointing()
    assert_wan_identical(wan_run(model, stock_forward, inputs), wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=True))


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "offloaded"])
@pytest.mark.parametrize("variant", ["t2v", "batch2", "per-token-t"])
def test_wan_checkpointed_training_matches_stock(variant, offload):
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    assert model.gradient_checkpointing
    inputs = wan_inputs(model, batch=2 if variant == "batch2" else 1, per_token_t=variant == "per-token-t")
    reference = wan_run(model, stock_forward, inputs)
    ours = wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=offload)
    assert_wan_identical(reference, ours)


def test_wan_offload_covers_every_block(monkeypatch):
    stashed = []
    orig = ActivationOffloader.stash

    def recording(self, block_input, block_output):
        before = self.num_offloaded
        orig(self, block_input, block_output)
        stashed.append(self.num_offloaded > before)

    monkeypatch.setattr(ActivationOffloader, "stash", recording)
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    wan_run(model, lambda m, **k: m(**k)[0], wan_inputs(model), offload=True)
    # block 0's input is the patchify output, made contiguous so it is a fresh tensor and offloads too
    assert stashed == [True] * model.config.num_layers


def test_wan_without_checkpointing_matches_stock_and_stashes_nothing(monkeypatch):
    stash = ActivationOffloader.stash
    calls = []
    monkeypatch.setattr(ActivationOffloader, "stash", lambda self, a, b: (calls.append(1), stash(self, a, b)))
    model = build_wan()
    model.train()
    assert not model.gradient_checkpointing
    inputs = wan_inputs(model)
    assert_wan_identical(wan_run(model, stock_forward, inputs), wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=True))
    assert calls == []


@pytest.mark.parametrize("setting,expected", [(2, [0, 2]), ("2/3", [0, 2, 3]), (3, [0, 3])])
def test_wan_selective_checkpointing(setting, expected, monkeypatch):
    from toolkit.models.v2.diffusion_models import wan as wan_module

    selected = []
    real = wan_module.checkpoint

    def record(block, *args, **kwargs):
        selected.append(list(model.blocks).index(block))
        return real(block, *args, **kwargs)

    monkeypatch.setattr(wan_module, "checkpoint", record)
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    inputs = wan_inputs(model)
    reference = wan_run(model, stock_forward, inputs)
    selected.clear()
    ours = wan_run(model, lambda m, **k: m(**k)[0], inputs, every=setting)
    assert selected == expected
    assert torch.equal(reference[0], ours[0])
    for k in reference[1]:
        torch.testing.assert_close(ours[1][k], reference[1][k], rtol=1e-5, atol=1e-6)


def test_wan_fused_pointwise_flag_is_eager_on_cpu_and_exact():
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    enabled = model.set_fused_pointwise(True)  # True when triton imports; the CUDA check happens per call
    assert all(b.fused_pointwise == enabled for b in model.blocks) and model.fused_pointwise == enabled
    inputs = wan_inputs(model, batch=2)
    assert_wan_identical(wan_run(model, stock_forward, inputs), wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=True))
    assert model.set_fused_pointwise(False) is False


def test_wan_stock_forward_escape_hatch(monkeypatch):
    model = build_wan().eval()
    inputs = wan_inputs(model)
    calls = []
    monkeypatch.setattr(ActivationOffloader, "stash", lambda self, a, b: calls.append(1))
    monkeypatch.setenv("AITK_WAN_STOCK_FORWARD", "1")
    model.train()
    model.enable_gradient_checkpointing()
    model.activation_offloading = True
    y = model(**wan_inputs(model))[0]
    y.sum().backward()
    assert calls == []  # the stock loop ran: nothing stashed
    monkeypatch.delenv("AITK_WAN_STOCK_FORWARD")
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock_forward(model, **inputs))


def test_wan_regional_block_compile_with_offload(stub_inductor):
    from toolkit.regional_compile import compile_transformer_blocks

    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    inputs = wan_inputs(model)
    reference = wan_run(model, stock_forward, inputs)
    originals = [b.forward for b in model.blocks]
    installed = compile_transformer_blocks(model, model.get_transformer_block_names(), mode="default", dynamic=True,
                                           fullgraph=True)
    assert len(installed) == model.config.num_layers
    assert all(b.forward is not o for b, o in zip(model.blocks, originals))
    compiled_plain = wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=False)
    compiled_offloaded = wan_run(model, lambda m, **k: m(**k)[0], inputs, offload=True)
    assert set(stub_inductor) == {"forward", "backward"}
    # offloading under regional compile: bit-identical to the compiled run without it (same graphs, same recompute)
    assert_wan_identical(compiled_plain, compiled_offloaded)
    # the AOT-partitioned graph is only close to eager (decomposed norms/gelu), as in test_h3_krea_compile_opt
    torch.testing.assert_close(compiled_plain[0], reference[0], rtol=2e-4, atol=2e-5)
    for k in reference[1]:
        torch.testing.assert_close(compiled_plain[1][k], reference[1][k], rtol=2e-4, atol=2e-5)


# ---------------------------------------------------------------------------------------------------------------
# the wan22_14b dual wrapper and the trainer-facing config
# ---------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wan22():
    pytest.importorskip("extensions_built_in.diffusion_models.wan22.wan22_14b_model")
    from extensions_built_in.diffusion_models.wan22 import wan22_14b_model
    return wan22_14b_model


def test_dual_wrapper_block_names_and_forwarding(wan22, stub_inductor):
    from toolkit.regional_compile import compile_transformer_blocks

    t1, t2 = build_wan(), build_wan()
    dual = wan22.DualWanTransformer3DModel(t1, t2, torch_dtype=torch.float32, device=torch.device("cpu"))
    names = wan22.Wan2214bModel.get_transformer_block_names(None)
    assert names == ["transformer_1.blocks", "transformer_2.blocks"]
    # the inherited ['blocks'] matched nothing on the wrapper (the silent no-op the audit found)
    assert compile_transformer_blocks(dual, ["blocks"], mode="default", dynamic=True, fullgraph=True) == []
    installed = compile_transformer_blocks(dual, names, mode="default", dynamic=True, fullgraph=True)
    assert len(installed) == 2 * TINY_WAN["num_layers"]

    dual.checkpoint_every_n = "2/3"
    assert t1.checkpoint_every_n == "2/3" and t2.checkpoint_every_n == "2/3" and dual.checkpoint_every_n == "2/3"
    dual.activation_offloading = True
    assert t1.activation_offloading and t2.activation_offloading and dual.activation_offloading
    dual.enable_gradient_checkpointing()
    assert t1.gradient_checkpointing and t2.gradient_checkpointing
    dual.disable_gradient_checkpointing()
    assert not t1.gradient_checkpointing and not t2.gradient_checkpointing
    dual.set_fused_pointwise(False)
    assert not t1.fused_pointwise and not t2.fused_pointwise


def test_dual_wrapper_routes_by_timestep(wan22):
    t1, t2 = build_wan(), build_wan(ffn_dim=40)
    dual = wan22.DualWanTransformer3DModel(t1, t2, torch_dtype=torch.float32, device=torch.device("cpu")).eval()
    inputs = wan_inputs(t1)
    with torch.no_grad():
        inputs["timestep"] = torch.tensor([950.0])
        assert torch.equal(dual(**inputs)[0], stock_forward(t1, **inputs))
        inputs["timestep"] = torch.tensor([300.0])
        assert torch.equal(dual(**inputs)[0], stock_forward(t2, **inputs))


def test_model_config_guard_and_defaults():
    from toolkit.config_modules import ModelConfig, TrainConfig

    assert ModelConfig(name_or_path="x").activation_offloading is False
    cfg = ModelConfig(name_or_path="x", activation_offloading=True, block_compile=True)
    assert cfg.compile and cfg.block_compile and cfg.activation_offloading
    with pytest.raises(ValueError, match="whole-model compile"):
        ModelConfig(name_or_path="x", activation_offloading=True, compile=True, block_compile=False)
    assert TrainConfig(checkpoint_every_n="2/3").checkpoint_every_n == "2/3"
    assert TrainConfig(compile_blocks=True).compile_blocks is True


PORTFOLIO_CONFIGS = [
    "E:/ai_training/portfolio-2026-12/configs/03a_fpv_flythrough_wan22_i2v_local24gb.yaml",
    "E:/ai_training/portfolio-2026-12/configs/01c_mara_vance_wan22_t2v_local24gb.yaml",
]


@pytest.mark.parametrize("path", PORTFOLIO_CONFIGS)
def test_portfolio_wan22_configs_parse_with_new_options(path):
    if not os.path.exists(path):
        pytest.skip(f"portfolio config not on this machine: {path}")
    import yaml
    from toolkit.config_modules import ModelConfig, TrainConfig

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    process = raw["config"]["process"][0]
    model = dict(process["model"])
    model["activation_offloading"] = True
    model["block_compile"] = True
    model["model_kwargs"] = dict(model.get("model_kwargs", {}), fused_pointwise=True)
    mc = ModelConfig(**model)
    assert mc.arch in ("wan22_14b", "wan22_14b_i2v") and mc.quantize and mc.low_vram
    assert mc.activation_offloading and mc.block_compile and mc.compile
    assert mc.model_kwargs["fused_pointwise"] is True and mc.model_kwargs["train_high_noise"]
    assert mc.qtype == "uint4" and mc.accuracy_recovery_adapter.startswith("ostris/")
    train = dict(process["train"])
    train["checkpoint_every_n"] = "2/3"
    tc = TrainConfig(**train)
    assert tc.gradient_checkpointing and tc.checkpoint_every_n == "2/3" and tc.batch_size == 1
