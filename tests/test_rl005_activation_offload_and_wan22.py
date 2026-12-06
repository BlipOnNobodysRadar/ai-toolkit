"""RL-005 (Dec 2026): the rewritten activation offloader and the Wan training block loop. CPU only; every GPU-free
path is exercised with bit-identity assertions (torch.equal) against the plain computation or against an
*independent* stock diffusers ``WanTransformer3DModel`` loaded with the same weights (``stock_twin``), never against
the patched instance itself (Astra 6.2 P1-4).

Run with CUDA_VISIBLE_DEVICES=-1. Inductor's CPU backend needs a C++ compiler, so the regional-compile tests stub
compile_fx_inner the way tests/test_h3_krea_compile_opt.py does: real Dynamo tracing and AOT partitioning, no codegen.
"""
import copy
import gc
import inspect
import os
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers.models.transformers.transformer_wan import WanAttnProcessor, WanTransformerBlock

from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from toolkit.memory_management import activation_offload as ao
from toolkit.memory_management.activation_offload import (
    ActivationOffloader,
    boundary_escapes,
    fresh_block_input,
    owns_whole_storage,
)
from toolkit.models.v2.diffusion_models import wan as wan_module
from toolkit.models.v2.diffusion_models.wan import (
    DiffusersWanTransformer3DModel,
    WanTrainingAttnProcessor,
    WanTrainingTransformerBlock,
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
            x = fresh_block_input(x)
        previous = None
        for index, block in enumerate(self.blocks):
            if checkpointing and checkpoint_block(index, ratio):
                out = checkpoint(block, x, scale, use_reentrant=False)
                if offloader is not None:
                    offloader.stash(x, out, producer=previous, consumer=block)
                x = out
            else:
                x = block(x, scale)
            previous = block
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


def test_fresh_block_input_copies_views_only():
    base = torch.randn(4, 8)
    assert owns_whole_storage(base) and fresh_block_input(base) is base
    view = base[:, :4]
    assert not owns_whole_storage(view)
    assert not owns_whole_storage(base)  # a live view shares the storage: no longer the sole owner
    fresh = fresh_block_input(view)
    assert fresh is not view and owns_whole_storage(fresh) and torch.equal(fresh, view)
    del view
    assert owns_whole_storage(base)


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

    def recording(self, block_input, block_output, *args, **kwargs):
        before = self.num_offloaded
        orig(self, block_input, block_output, *args, **kwargs)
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


# ---------------------------------------------------------------------------------------------------------------
# Astra 6.2 P0: storage safety
# ---------------------------------------------------------------------------------------------------------------
def test_detached_alias_keeps_its_bytes_when_stashed():
    """P0-1 (a): an alias sharing the input's storage is structurally invisible; the use count sees it and the stash
    is skipped, so the alias is never emptied."""
    x = torch.randn(3, 4, requires_grad=True) * 1.0
    alias = x.detach()
    before = alias.clone()
    off = ActivationOffloader()
    off.stash(x, x * 2)
    assert off.num_offloaded == 0
    assert off.skipped_by_reason == {"not sole owner of a resizable storage": 1}
    assert alias.untyped_storage().nbytes() == alias.numel() * alias.element_size()
    assert torch.equal(alias, before)


def test_without_use_count_offloading_fails_closed(monkeypatch):
    """P0-1 (a): with torch._C._storage_Use_Count missing nothing is offloaded (the pre-fix structural fallback let a
    detached alias lose its storage), the math is untouched and the skip is counted with its reason."""
    monkeypatch.setattr(ao, "_storage_use_count", None)
    base = torch.randn(4, 8)
    assert ao.unsupported_reason() is not None
    assert not owns_whole_storage(base) and not owns_whole_storage(base.detach()) and not owns_whole_storage(base[:, :4])
    assert fresh_block_input(base) is base and fresh_block_input(base[:, :4]) is not base  # no pointless copy
    alias = base.detach()
    model = build_stack()
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    offloaded = run_stack(model, batches, offload=True)
    assert_identical(plain, offloaded)
    off = model.last_offloader
    assert off.num_offloaded == 0 and off.skipped_by_reason == {"use count unavailable": len(model.blocks)}
    assert alias.untyped_storage().nbytes() == 128
    ActivationOffloader._logged = False
    off.log_once()  # the one-line log names the reason


def _global_forward_hook(kept):
    return nn.modules.module.register_module_forward_hook(lambda m, args, out: kept.append(out) if isinstance(m, ToyBlock) else None)


@pytest.mark.parametrize("where", ["producer-forward-hook", "consumer-pre-hook", "consumer-forward-hook-args", "global-forward-hook"])
def test_hook_visible_boundaries_stay_on_device(where, host_log):
    """P0-1 (b): a module hook that keeps the exact boundary tensor (block 2's output = block 3's saved input) must
    never see it emptied: after the forward, after the backward, and when the graph is dropped without a backward.
    That boundary is left on the device (counted, with its reason); every other boundary still offloads and the math
    is unchanged. A full-size alias check cannot catch this (same tensor object), so the hooks are inspected."""
    model = build_stack(layers=5)
    kept = []
    if where == "producer-forward-hook":
        handle = model.blocks[2].register_forward_hook(lambda m, args, out: kept.append(out))
        expected_skips = 2  # a forward hook also receives its block's args: block 2's input escapes as well
    elif where == "consumer-pre-hook":
        handle = model.blocks[3].register_forward_pre_hook(lambda m, args: kept.append(args[0]))
        expected_skips = 1
    elif where == "consumer-forward-hook-args":
        handle = model.blocks[3].register_forward_hook(lambda m, args, out: kept.append(args[0]))
        expected_skips = 2  # block 3's input and (its output =) block 4's input both escape through this hook
    else:
        handle = _global_forward_hook(kept)
        expected_skips = 5
    try:
        batches = [toy_inputs()]
        plain = run_stack(model, batches, offload=False)
        reference = [t.detach().clone() for t in kept]
        kept.clear()
        offloaded = run_stack(model, batches, offload=True)
        assert_identical(plain, offloaded)
        off = model.last_offloader
        assert off.num_skipped == expected_skips and off.num_offloaded == 5 - expected_skips
        assert off.skipped_by_reason == {"module hooks on the block boundary": expected_skips}
        assert len(kept) == len(reference)
        for seen, ref in zip(kept, reference):
            assert seen.untyped_storage().nbytes() == seen.numel() * seen.element_size()
            assert torch.equal(seen.detach(), ref)
        # the graph is dropped before any backward: the hook's tensor still has its bytes
        kept.clear()
        model.activation_offloading = True
        x, scale = toy_inputs()
        y = model(x, scale)
        del y
        model.last_offloader = None
        gc.collect()
        for seen, ref in zip(kept, reference):
            assert seen.untyped_storage().nbytes() > 0 and torch.equal(seen.detach(), ref)
    finally:
        handle.remove()
    # with the hook gone the boundary is private again
    assert not boundary_escapes(model.blocks[2], model.blocks[3])
    run_stack(model, [toy_inputs()], offload=True)
    assert model.last_offloader.num_skipped == 0 and model.last_offloader.num_offloaded == 5


def test_boundary_escapes_semantics():
    a, b = ToyBlock(4), ToyBlock(4)
    assert not boundary_escapes(a, b) and not boundary_escapes(None, b) and not boundary_escapes(a, None)
    h = a.register_forward_pre_hook(lambda m, args: None)  # the producer's input is not the boundary
    assert not boundary_escapes(a, b)
    h.remove()
    h = a.register_forward_hook(lambda m, args, out: None)
    assert boundary_escapes(a, b) and boundary_escapes(a, None) and not boundary_escapes(None, b)
    h.remove()
    h = b.register_full_backward_hook(lambda m, gi, go: None)
    assert boundary_escapes(a, b) and boundary_escapes(None, b)
    h.remove()
    h = nn.modules.module.register_module_forward_pre_hook(lambda m, args: None)
    assert boundary_escapes(None, None)
    h.remove()
    assert not boundary_escapes(a, b)


def test_non_resizable_storage_is_skipped_without_raising(monkeypatch):
    """P0-2: CUDA Graph Trees reconstructs replay outputs on raw-pointer storages that cannot be resized;
    torch.from_numpy is the CPU analogue (fresh, contiguous, sole owner, but not resizable). The old check accepted it
    and ``resize_(0)`` raised inside stash; now the input is skipped cleanly."""
    x = torch.from_numpy(np.ones((3, 4), dtype=np.float32)).requires_grad_()
    assert x._base is None and x.is_contiguous() and not x.untyped_storage().resizable()
    assert not owns_whole_storage(x)
    off = ActivationOffloader()
    off.stash(x, x * 2)
    assert off.num_offloaded == 0 and off.skipped_by_reason == {"not sole owner of a resizable storage": 1}
    assert x.untyped_storage().nbytes() == 48
    # a storage that merely reports itself non-resizable (mock) is rejected before anything is copied
    fresh = torch.randn(3, 4)
    assert owns_whole_storage(fresh)
    monkeypatch.setattr(torch.UntypedStorage, "resizable", lambda self: False)
    assert not owns_whole_storage(fresh)


def test_regional_backend_can_drop_cudagraphs(monkeypatch):
    """P0-2: offloaded regions must not be CUDA-graph captured; the mode's other Inductor options stay."""
    from torch._inductor import compile_fx as cfx
    from toolkit.regional_compile import regional_backend, uses_cudagraphs

    seen = []

    def fake_compile_fx(graph, inputs, inner_compile=None, config_patches=None, **kw):
        seen.append(dict(config_patches))
        return graph.forward

    monkeypatch.setattr(cfx, "compile_fx", fake_compile_fx)
    graph = torch.fx.symbolic_trace(lambda x: x * 2)
    for mode, flag, expect in [("reduce-overhead", True, True), ("reduce-overhead", False, False),
                               ("max-autotune", True, True), ("max-autotune", False, False), ("default", False, False)]:
        regional_backend(mode, cudagraphs=flag)(graph, [torch.ones(1)])
        assert seen[-1].get("triton.cudagraphs", False) is expect, (mode, flag, seen[-1])
    assert seen[-2]["max_autotune"] is True and seen[-2]["coordinate_descent_tuning"] is True
    assert uses_cudagraphs("reduce-overhead") and uses_cudagraphs("max-autotune")
    assert not uses_cudagraphs("default") and not uses_cudagraphs("max-autotune-no-cudagraphs")


def test_failed_refill_is_retryable_and_never_returns_stale_bytes(monkeypatch):
    """P0-3: an H2D failure after the destination was partially written (42s) leaves the stash un-issued with its
    host copy and an empty storage; a retry re-runs the refill and backward produces the plain gradients, never the
    garbage. The old code marked the stash issued first and a retry returned the 42s as the recomputed input."""
    model = build_stack(layers=3)
    x, scale = toy_inputs()
    plain = run_stack(model, [(x, scale)], offload=False)
    model.activation_offloading = True
    model.zero_grad(set_to_none=True)
    y = model(x, scale)
    off = model.last_offloader
    loss = (y * torch.linspace(-1, 1, y.shape[-1])).sum()
    real = ao._h2d_copy
    failures = {"left": 2}

    def flaky(alias, host, stream, pinned):
        if failures["left"]:
            failures["left"] -= 1
            alias.fill_(42.0)  # what a half-done DMA leaves behind
            raise RuntimeError("injected H2D failure")
        return real(alias, host, stream, pinned)

    monkeypatch.setattr(ao, "_h2d_copy", flaky)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="injected"):
            loss.backward(retain_graph=True)
        last = off._stashes[-1]
        assert not last.issued and not last.done and last.host is not None and last.storage.nbytes() == 0
        assert off.pending == 3
    model.zero_grad(set_to_none=True)
    loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_identical(plain, ([y.detach().clone()], grads))
    assert off.pending == 0 and failures["left"] == 0


def test_refill_uses_the_stream_recorded_at_forward(monkeypatch):
    """Stream-consistency edge: the copy stream is chosen at forward time and stored in the stash; backward never
    re-reads AITK_ACT_OFFLOAD_STREAM, so flipping it between the passes cannot break the D2H -> H2D ordering."""
    model = build_stack(layers=2)
    model.activation_offloading = True
    x, scale = toy_inputs()
    y = model(x, scale)
    off = model.last_offloader
    assert all(s.stream is None for s in off._stashes)  # CPU: the compute stream
    monkeypatch.setattr(ActivationOffloader, "_side_stream", classmethod(
        lambda cls, device: pytest.fail("backward re-read the stream setting")))
    monkeypatch.setenv("AITK_ACT_OFFLOAD_STREAM", "0")
    used = []
    real = ao._h2d_copy
    monkeypatch.setattr(ao, "_h2d_copy", lambda alias, host, stream, pinned: used.append(stream) or real(alias, host, stream, pinned))
    y.sum().backward()
    assert used == [None, None] and off.pending == 0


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


def test_regional_compile_block_with_offload(stub_inductor, monkeypatch):
    from torch._inductor import compile_fx as cfx
    from toolkit.regional_compile import compile_block, regional_backend

    patches = []
    real_compile_fx = cfx.compile_fx

    def recording(graph, inputs, **kwargs):
        patches.append(dict(kwargs.get("config_patches") or {}))
        return real_compile_fx(graph, inputs, **kwargs)

    monkeypatch.setattr(cfx, "compile_fx", recording)
    model = build_stack(layers=4)
    batches = [toy_inputs()]
    reference = run_stack(model, batches, offload=False)
    failures = []
    # the trainer passes cudagraphs=False with activation offloading: no graph capture, fusion options intact
    backend = regional_backend("reduce-overhead", failures.append, cudagraphs=False)
    originals = [block.forward for block in model.blocks]
    assert all(compile_block(block, f"blocks.{i}", mode="reduce-overhead", dynamic=True, fullgraph=True, backend=backend)
               for i, block in enumerate(model.blocks))
    assert all(block.forward is not orig for block, orig in zip(model.blocks, originals))
    compiled_plain = run_stack(model, batches, offload=False)
    compiled_offloaded = run_stack(model, batches, offload=True)
    assert not failures, [str(e) for e in failures]
    assert set(stub_inductor) == {"forward", "backward"}
    outer = [p for p in patches if p]  # compile_fx re-enters itself once with the patches applied and none passed
    assert outer and all(p.get("triton.cudagraphs") is False for p in outer)
    # offloading changes nothing about what the compiled blocks compute: bit-identical to the compiled run without it
    assert_identical(compiled_plain, compiled_offloaded)
    assert model.last_offloader.num_offloaded == 4 and model.last_offloader.num_skipped == 0
    # the AOT-partitioned graph itself is only close to eager (decomposed norms/gelu), as in test_h3_krea_compile_opt
    torch.testing.assert_close(compiled_plain[0], reference[0], rtol=2e-4, atol=2e-5)
    for k in reference[1]:
        torch.testing.assert_close(compiled_plain[1][k], reference[1][k], rtol=2e-4, atol=2e-5)


# ---------------------------------------------------------------------------------------------------------------
# Wan training loop vs an independent stock diffusers model
# ---------------------------------------------------------------------------------------------------------------
TINY_WAN = dict(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=4, out_channels=4,
                text_dim=8, freq_dim=16, ffn_dim=32, num_layers=4, cross_attn_norm=True,
                qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=32)
LINEARS_PER_BLOCK = 10  # attn1 q/k/v/out, attn2 q/k/v/out, ffn in/out


def build_wan(**overrides):
    cfg = dict(TINY_WAN, **overrides)
    torch.manual_seed(0)
    model = WanTransformer3DModel(**cfg)
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim >= 2:
                p.normal_(std=0.2)
    return model


def peft_config():
    from peft import LoraConfig

    # random B (init_lora_weights=False) so the adapter actually changes the output and a scale is visible
    return LoraConfig(r=4, lora_alpha=4, init_lora_weights=False,
                      target_modules=["to_q", "to_k", "to_v", "to_out.0", "net.0.proj", "net.2"])


def add_peft_lora(model, seed=3):
    torch.manual_seed(seed)
    model.add_adapter(peft_config())
    return model


def stock_twin(model, peft=False, checkpointing=None):
    """An independent, unpatched diffusers WanTransformer3DModel with the same weights (and adapter), the
    ground-truth reference for every parity assertion."""
    stock = DiffusersWanTransformer3DModel.from_config(model.config)
    assert type(stock) is DiffusersWanTransformer3DModel
    assert all(type(b) is WanTransformerBlock and type(b.attn1.processor) is WanAttnProcessor for b in stock.blocks)
    if peft:
        stock.add_adapter(peft_config())
    missing, unexpected = stock.load_state_dict(model.state_dict(), strict=True)
    assert not missing and not unexpected
    stock.train(model.training)
    if checkpointing is None:
        checkpointing = model.gradient_checkpointing
    if checkpointing:
        stock.enable_gradient_checkpointing()
    return stock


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


def wan_run(model, inputs, offload=False, every=1):
    model.zero_grad(set_to_none=True)
    if isinstance(model, WanTransformer3DModel):
        model.activation_offloading = offload
        model.checkpoint_every_n = every
    y = model(**inputs)[0]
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
    assert all(type(b) is WanTrainingTransformerBlock for b in again.blocks)
    assert all(isinstance(b.attn1.processor, WanTrainingAttnProcessor) for b in again.blocks)
    assert all(type(b.attn2.processor) is WanAttnProcessor for b in again.blocks)  # cross-attention: diffusers' own
    assert again.activation_offloading is False and again.attn_backend in ("flash", "cudnn", "sdpa")
    assert again.state_dict().keys() == model.state_dict().keys()
    # the block body is a class method, not a closure over the instance
    assert "forward" not in again.blocks[0].__dict__ and again.blocks[0].forward.__self__ is again.blocks[0]
    with pytest.raises(TypeError):
        install_wan_block_forward(nn.Linear(2, 2))


@pytest.mark.parametrize("variant", ["t2v", "batch2", "per-token-t", "no-cross-norm", "i2v-36ch"])
def test_wan_eval_matches_stock(variant):
    overrides = {"no-cross-norm": dict(cross_attn_norm=False), "i2v-36ch": dict(in_channels=36)}.get(variant, {})
    model = build_wan(**overrides).eval()
    stock = stock_twin(model)
    inputs = wan_inputs(model, batch=2 if variant == "batch2" else 1, per_token_t=variant == "per-token-t")
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock(**inputs)[0])
    if variant == "no-cross-norm":
        assert isinstance(model.blocks[0].norm2, nn.Identity)


def test_wan_image_conditioned_cross_attention_matches_stock():
    """Wan 2.1 I2V layout (add_k_proj, image embeds): the fast path leaves cross-attention to diffusers' processor.
    added_kv_proj_dim is the inner dim (the image embedder projects image_dim to it), as in the released I2V configs."""
    model = build_wan(image_dim=16, added_kv_proj_dim=24).eval()
    inputs = wan_inputs(model, text=512, image_tokens=5)
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock_twin(model)(**inputs)[0])
    model.train()
    model.enable_gradient_checkpointing()
    assert_wan_identical(wan_run(stock_twin(model), inputs), wan_run(model, inputs, offload=True))


@pytest.mark.parametrize("offload", [False, True], ids=["resident", "offloaded"])
@pytest.mark.parametrize("variant", ["t2v", "batch2", "per-token-t"])
def test_wan_checkpointed_training_matches_stock(variant, offload):
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    assert model.gradient_checkpointing
    inputs = wan_inputs(model, batch=2 if variant == "batch2" else 1, per_token_t=variant == "per-token-t")
    reference = wan_run(stock_twin(model), inputs)
    ours = wan_run(model, inputs, offload=offload)
    assert_wan_identical(reference, ours)


def test_wan_offload_covers_every_block(monkeypatch):
    stashed = []
    orig = ActivationOffloader.stash

    def recording(self, block_input, block_output, *args, **kwargs):
        before = self.num_offloaded
        orig(self, block_input, block_output, *args, **kwargs)
        stashed.append(self.num_offloaded > before)
        assert kwargs["consumer"] is not None

    monkeypatch.setattr(ActivationOffloader, "stash", recording)
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    wan_run(model, wan_inputs(model), offload=True)
    # block 0's input is the patchify output, made contiguous so it is a fresh tensor and offloads too
    assert stashed == [True] * model.config.num_layers


def test_wan_without_checkpointing_matches_stock_and_stashes_nothing(monkeypatch):
    stash = ActivationOffloader.stash
    calls = []
    monkeypatch.setattr(ActivationOffloader, "stash", lambda self, *a, **k: (calls.append(1), stash(self, *a, **k)))
    model = build_wan()
    model.train()
    assert not model.gradient_checkpointing
    inputs = wan_inputs(model)
    assert_wan_identical(wan_run(stock_twin(model), inputs), wan_run(model, inputs, offload=True))
    assert calls == []


def test_wan_fused_pointwise_flag_is_eager_on_cpu_and_exact():
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    enabled = model.set_fused_pointwise(True)  # True when triton imports; the CUDA check happens per call
    assert all(b.fused_pointwise == enabled for b in model.blocks) and model.fused_pointwise == enabled
    inputs = wan_inputs(model, batch=2)
    assert_wan_identical(wan_run(stock_twin(model), inputs), wan_run(model, inputs, offload=True))
    assert model.set_fused_pointwise(False) is False


# ---------------------------------------------------------------------------------------------------------------
# Astra 6.2 P1: training and API correctness
# ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("scale", [0.0, 0.5, 1.0])
def test_wan_peft_lora_scale_matches_stock(scale):
    """P1-2: attention_kwargs={"scale": s} reaches diffusers' @apply_lora_scale (once, by keyword) and matches the
    stock model with the same adapter; 0 switches the adapter off, 1 differs from 0."""
    model = add_peft_lora(build_wan()).eval()
    stock = stock_twin(model, peft=True)
    inputs = wan_inputs(model)
    with torch.no_grad():
        ours = model(**inputs, attention_kwargs={"scale": scale})[0]
        ref = stock(**inputs, attention_kwargs={"scale": scale})[0]
        assert torch.equal(ours, ref)
        base = DiffusersWanTransformer3DModel.from_config(model.config).eval()
        # PEFT wraps the targeted linears (to_q.base_layer.weight); the plain model keeps the original names
        base.load_state_dict({k.replace(".base_layer", ""): v for k, v in model.state_dict().items() if "lora_" not in k})
        no_adapter = base(**inputs)[0]
        full = model(**inputs)[0]  # no attention_kwargs: scale 1
        assert torch.equal(model(**inputs, attention_kwargs={"scale": 1.0})[0], full)
        assert not torch.equal(full, no_adapter)
        if scale == 0.0:
            assert torch.equal(ours, no_adapter)
        elif scale == 1.0:
            assert torch.equal(ours, full)
        else:
            assert not torch.equal(ours, full) and not torch.equal(ours, no_adapter)
    # the scale never leaks past the call
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], full)


def test_wan_peft_scale_survives_checkpoint_replay():
    """P1-2: with gradient checkpointing the stock forward replays blocks at scale 1 (diffusers unscales the adapters
    after the forward); the training loop re-applies the scale for the replay, so checkpointed (and offloaded)
    gradients equal the un-checkpointed stock gradients at that scale."""
    model = add_peft_lora(build_wan())
    model.train()
    model.enable_gradient_checkpointing()
    inputs = dict(wan_inputs(model), attention_kwargs={"scale": 0.5})
    reference = wan_run(stock_twin(model, peft=True, checkpointing=False), inputs)
    ours = wan_run(model, inputs, offload=True)
    assert_wan_identical(reference, ours)
    assert_wan_identical(reference, wan_run(model, inputs, offload=False, every="2/3"))
    stock_replayed = wan_run(stock_twin(model, peft=True, checkpointing=True), inputs)
    assert torch.equal(stock_replayed[0], reference[0])
    assert any(not torch.equal(stock_replayed[1][k], reference[1][k]) for k in reference[1])  # the stock replay bug
    # adapters are back at their configured scale afterwards
    from peft.tuners.tuners_utils import BaseTunerLayer
    layers = [m for m in model.modules() if isinstance(m, BaseTunerLayer)]
    assert layers and all(m.scaling["default"] == 1.0 for m in layers)


def test_wan_attn1_hooks_and_installed_processors_match_stock():
    """P1-3: self-attention runs through block.attn1 like the stock block, so forward hooks fire exactly as on the
    stock model and an explicitly installed processor or attention backend is honoured (diffusers' route)."""
    model = build_wan().eval()
    stock = stock_twin(model)
    inputs = wan_inputs(model)
    fired = {"ours": 0, "stock": 0}
    for m, key in ((model, "ours"), (stock, "stock")):
        for b in m.blocks:
            b.attn1.register_forward_hook(lambda mod, args, out, key=key: fired.__setitem__(key, fired[key] + 1))
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock(**inputs)[0])
    assert fired == {"ours": TINY_WAN["num_layers"], "stock": TINY_WAN["num_layers"]}
    model.blocks[0].attn1.set_processor(WanAttnProcessor())  # somebody else's processor: left alone
    model.blocks[1].attn1.set_attention_backend("native")  # an explicit backend on ours: diffusers' dispatch
    assert isinstance(model.blocks[1].attn1.processor, WanTrainingAttnProcessor)
    assert model.blocks[1].attn1.processor._attention_backend == "native"
    with torch.no_grad():
        assert torch.equal(model(**inputs)[0], stock(**inputs)[0])
    # under checkpointing the hook fires on the forward and on the replay, on both models
    model.train(); stock.train()
    model.enable_gradient_checkpointing(); stock.enable_gradient_checkpointing()
    fired["ours"] = fired["stock"] = 0
    assert_wan_identical(wan_run(stock, inputs), wan_run(model, inputs, offload=True))
    assert fired == {"ours": 2 * TINY_WAN["num_layers"], "stock": 2 * TINY_WAN["num_layers"]}


@pytest.mark.parametrize("env", [("AITK_WAN_STOCK_FORWARD", "1"), ("AITK_WAN_CUSTOM_LOOP", "0")])
def test_wan_stock_route_runs_the_unpatched_block_body(monkeypatch, env):
    """P1-4: the stock escape route runs diffusers' forward *and* diffusers' block body (also for the backward
    replay), stashes nothing, passes attention_kwargs by keyword, and matches the independent stock model."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    inputs = wan_inputs(model)
    reference = wan_run(stock_twin(model), inputs)
    stashes = []
    with monkeypatch.context() as m:
        m.setattr(wan_module, "wan_block_forward",
                  lambda *a, **k: pytest.fail("the training block body ran on the stock route"))
        m.setattr(ActivationOffloader, "stash", lambda self, *a, **k: stashes.append(1))
        m.setenv(*env)
        ours = wan_run(model, inputs, offload=True)
        assert all(b._aitk_stock for b in model.blocks)
    assert_wan_identical(reference, ours) and stashes == []
    # PEFT scale on the stock route: diffusers' own decorator, attention_kwargs by keyword
    peft_model = add_peft_lora(build_wan()).eval()
    peft_inputs = dict(wan_inputs(peft_model), attention_kwargs={"scale": 0.0})
    with monkeypatch.context() as m, torch.no_grad():
        m.setenv(*env)
        assert torch.equal(peft_model(**peft_inputs)[0], stock_twin(peft_model, peft=True)(**peft_inputs)[0])
    # back on the training route the flag is cleared and the same numbers come out
    ours_again = wan_run(model, inputs, offload=True)
    assert not any(b._aitk_stock for b in model.blocks)
    assert_wan_identical(reference, ours_again)


def test_wan_deepcopy_trains_its_own_blocks():
    """P1-5: the block body is a class method (no closure over the instance), so a deep copy trains the copy's
    parameters and leaves the original's gradients untouched."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    clone = copy.deepcopy(model)
    assert type(clone.blocks[0]) is WanTrainingTransformerBlock and clone.blocks[0].forward.__self__ is clone.blocks[0]
    assert clone.blocks[0].attn1.processor is not model.blocks[0].attn1.processor
    inputs = wan_inputs(model)
    reference = wan_run(stock_twin(model), inputs)
    ours = wan_run(clone, inputs, offload=True)
    assert_wan_identical(reference, ours)
    assert all(p.grad is None for p in model.parameters())
    assert clone.blocks[0].attn1.to_q.weight.grad is not None
    assert_wan_identical(reference, wan_run(model, inputs))


def test_wan_uses_the_configured_checkpoint_callback():
    """P1-6: enable_gradient_checkpointing(fn) is honoured for the selected blocks (the stock model calls fn once per
    block too), composes with activation offloading, and an incompatible callback is refused up front."""
    calls = []

    def counting(module, *args):
        # the offload compatibility probe runs the callback once on a tiny probe module; only blocks are counted
        if isinstance(module, WanTransformerBlock):
            calls.append(module)
        return checkpoint(module.__call__, *args, use_reentrant=False)

    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing(counting)
    stock = stock_twin(model, checkpointing=False)
    stock.enable_gradient_checkpointing(counting)
    inputs = wan_inputs(model)
    reference = wan_run(stock, inputs)
    assert len(calls) == TINY_WAN["num_layers"]
    calls.clear()
    ours = wan_run(model, inputs, offload=True)
    assert_wan_identical(reference, ours)
    assert [list(model.blocks).index(c) for c in calls] == [0, 1, 2, 3]
    for setting, expected in [(2, [0, 2]), ("2/3", [0, 2, 3]), (3, [0, 3])]:
        calls.clear()
        selected = wan_run(model, inputs, offload=True, every=setting)
        assert [list(model.blocks).index(c) for c in calls] == expected
        assert torch.equal(selected[0], reference[0])
        for k in reference[1]:
            torch.testing.assert_close(selected[1][k], reference[1][k], rtol=1e-5, atol=1e-6)
    # a reentrant callback replays on the saved tensors as well (its backward accumulates the gradients of inputs
    # shared by every block, the text embeddings, in a different order: equal up to float rounding)
    model.enable_gradient_checkpointing(lambda module, *args: checkpoint(module.__call__, *args, use_reentrant=True))
    reentrant = wan_run(model, inputs, offload=True)
    assert torch.equal(reentrant[0], reference[0]) and reentrant[1].keys() == reference[1].keys()
    for k in reference[1]:
        torch.testing.assert_close(reentrant[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
    # one that replays on copies, or never replays, cannot be combined with offloading
    def on_copies(module, *args):
        return checkpoint(lambda *a: module(*[t.clone() if isinstance(t, torch.Tensor) else t for t in a]), *args,
                          use_reentrant=False)

    for bad, why in [(on_copies, "on a copy"), (lambda module, *args: module(*args), "did not replay")]:
        model.enable_gradient_checkpointing(bad)
        with pytest.raises(ValueError, match=why):
            wan_run(model, inputs, offload=True)
        without = wan_run(model, inputs, offload=False)  # fine without offloading (accumulation order may differ)
        assert torch.equal(without[0], reference[0]) and without[1].keys() == reference[1].keys()
        for k in reference[1]:
            torch.testing.assert_close(without[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
    # gradient_checkpointing set by hand (no callback configured) gets the default
    model.enable_gradient_checkpointing()
    model._gradient_checkpointing_func = None
    assert_wan_identical(reference, wan_run(model, inputs, offload=True))


def test_wan_regional_block_compile_with_offload(stub_inductor):
    from toolkit.regional_compile import compile_transformer_blocks

    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    inputs = wan_inputs(model)
    reference = wan_run(stock_twin(model), inputs)
    originals = [b.forward for b in model.blocks]
    installed = compile_transformer_blocks(model, model.get_transformer_block_names(), mode="default", dynamic=True,
                                           fullgraph=True, cudagraphs=False)
    assert len(installed) == model.config.num_layers
    assert all(b.forward is not o for b, o in zip(model.blocks, originals))
    compiled_plain = wan_run(model, inputs, offload=False)
    compiled_offloaded = wan_run(model, inputs, offload=True)
    assert set(stub_inductor) == {"forward", "backward"}
    # offloading under regional compile: bit-identical to the compiled run without it (same graphs, same recompute)
    assert_wan_identical(compiled_plain, compiled_offloaded)
    # the AOT-partitioned graph is only close to eager (decomposed norms/gelu), as in test_h3_krea_compile_opt
    torch.testing.assert_close(compiled_plain[0], reference[0], rtol=2e-4, atol=2e-5)
    for k in reference[1]:
        torch.testing.assert_close(compiled_plain[1][k], reference[1][k], rtol=2e-4, atol=2e-5)


# ---------------------------------------------------------------------------------------------------------------
# the wan22_14b dual wrapper, LoRA discovery, quantization exclusions and the trainer-facing config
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
        assert torch.equal(dual(**inputs)[0], stock_twin(t1)(**inputs)[0])
        inputs["timestep"] = torch.tensor([300.0])
        assert torch.equal(dual(**inputs)[0], stock_twin(t2)(**inputs)[0])


class _Wan22Holder:
    """The parts of Wan2214bModel the LoRA network builder reads."""
    arch = "wan22_14b"
    use_old_lokr_format = False

    def __init__(self, wan22):
        self._wan22 = wan22

    def get_transformer_block_names(self):
        return self._wan22.Wan2214bModel.get_transformer_block_names(self)


def _build_lora_names(root, targets, holder):
    from toolkit.config_modules import NetworkConfig
    from toolkit.lora_special import LoRASpecialNetwork

    net = LoRASpecialNetwork(
        None, root, lora_dim=4, alpha=4, train_text_encoder=False, target_lin_modules=targets, is_transformer=True,
        transformer_only=True, base_model=holder, network_config=NetworkConfig(type="lora", linear=4, linear_alpha=4),
    )
    return [m.lora_name for m in net.unet_loras]


def test_wan22_lora_discovery_selects_modules_for_dual_and_single_stage(wan22):
    """P1-1: the real network builder, rooted at the dual wrapper (both stages) and at each single DiT (high-only /
    low-only, Wan2214bModel.get_model_to_train), selects every block linear; before the fix the single-stage roots
    selected 0 modules because the dotted wrapper paths never matched a child-rooted name."""
    from toolkit.lora_special import resolve_block_names_for_root

    holder = _Wan22Holder(wan22)
    t1, t2 = build_wan(), build_wan()
    dual = wan22.DualWanTransformer3DModel(t1, t2, torch_dtype=torch.float32, device=torch.device("cpu"))
    per_stage = TINY_WAN["num_layers"] * LINEARS_PER_BLOCK
    names = _build_lora_names(dual, ["DualWanTransformer3DModel"], holder)
    assert len(names) == 2 * per_stage
    assert sum("transformer_1$$blocks$$" in n for n in names) == per_stage
    assert sum("transformer_2$$blocks$$" in n for n in names) == per_stage
    for root in (t1, t2):  # train_high_noise only / train_low_noise only
        single = _build_lora_names(root, ["WanTransformer3DModel"], holder)
        assert len(single) == per_stage and all("$$blocks$$" in n for n in single)
        assert not any("condition_embedder" in n or "proj_out" in n for n in single)
    declared = ["transformer_1.blocks", "transformer_2.blocks"]
    assert resolve_block_names_for_root(declared, dual) == declared  # compilation / ARA quantization: dotted
    assert resolve_block_names_for_root(declared, t1) == ["blocks"]  # child-rooted adapter discovery
    assert resolve_block_names_for_root(["blocks"], t1) == ["blocks"]
    assert resolve_block_names_for_root(["model.language_model.layers"], t1) == ["model.language_model.layers"]
    assert resolve_block_names_for_root(None, t1) is None


@pytest.mark.parametrize("qtype", ["qint8", "qfloat8"])
def test_wan22_per_dit_load_keeps_protected_modules_unquantized(wan22, qtype, monkeypatch):
    """P1-7: the 14B holder protects condition_embedder* and proj_out* but used to load each DiT without passing
    them on, so fresh qint8/qfloat8 loads quantized the modulation path. The holder now passes them as
    exclude_quant_modules, and a real CPU quantization with them leaves those linears in full precision."""
    holder = wan22.Wan2214bModel.__new__(wan22.Wan2214bModel)
    exclusions = holder.get_quantization_exclude_modules()
    assert exclusions == ["condition_embedder*", "proj_out*"]
    captured = []
    monkeypatch.setattr(WanTransformer3DModel, "load", classmethod(
        lambda cls, path, subfolder=None, **kw: captured.append(dict(kw, subfolder=subfolder)) or build_wan()))
    holder.model_config = SimpleNamespace(
        split_model_over_gpus=False, assistant_lora_path=None, inference_lora_path=None, lora_path=None,
        accuracy_recovery_adapter=None, quantize=True, qtype=qtype, quantize_te=False, qtype_te=None,
        layer_offloading=False, layer_offloading_transformer_percent=0.0, low_vram=False, model_kwargs={},
    )
    holder.torch_dtype = torch.float32
    holder.device_torch = torch.device("cpu")
    holder.print_and_status_update = lambda msg: None
    dual = holder.load_wan_transformer("Wan-AI/Wan2.2-T2V-A14B-Diffusers", subfolder="transformer")
    assert isinstance(dual, wan22.DualWanTransformer3DModel)
    assert [kw["subfolder"] for kw in captured] == ["transformer", "transformer_2"]
    assert all(kw["exclude_quant_modules"] == exclusions and kw["qtype"] == qtype for kw in captured)
    # the component's own post-load with those exclusions (what .load() runs after building the module)
    protected = build_wan()
    protected.aitk_post_load(qtype=qtype, device=torch.device("cpu"), dtype=torch.float32,
                             exclude_quant_modules=exclusions)
    assert type(protected.blocks[0].attn1.to_q).__name__ == "QLinear"
    assert type(protected.proj_out) is nn.Linear
    embed_linears = [m for m in protected.condition_embedder.modules() if isinstance(m, nn.Linear)]
    assert len(embed_linears) == 5 and all(type(m) is nn.Linear for m in embed_linears)
    # without them (the old per-DiT load) the protected linears were converted
    leaky = build_wan()
    leaky.aitk_post_load(qtype=qtype, device=torch.device("cpu"), dtype=torch.float32)
    assert type(leaky.proj_out).__name__ == "QLinear"
    assert type(leaky.condition_embedder.time_proj).__name__ == "QLinear"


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
