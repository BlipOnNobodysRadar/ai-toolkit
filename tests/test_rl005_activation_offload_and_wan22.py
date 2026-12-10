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
import types
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor, WanTransformerBlock

from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from toolkit.memory_management import activation_offload as ao
from toolkit.memory_management.activation_offload import ActivationOffloader, Boundary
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


def default_toy_ckpt(module, *args):
    return checkpoint(module, *args, use_reentrant=False)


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
        # the gradient-checkpointing callable (diffusers' default shape: fn(module, *args)); tests swap it
        self.ckpt = default_toy_ckpt

    def forward(self, x, scale):
        x = self.embed(x)  # a Linear over a 3-D input returns a view of its matmul output
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        ratio = checkpoint_ratio(self.checkpoint_every_n) if checkpointing else None
        offloader = ActivationOffloader(prefetch=self.prefetch) if checkpointing and self.activation_offloading else None
        self.last_offloader = offloader
        for index, block in enumerate(self.blocks):
            if checkpointing and checkpoint_block(index, ratio):
                if offloader is None:
                    out = self.ckpt(block, x, scale)
                else:
                    boundary = offloader.boundary(x)
                    with boundary:
                        out = self.ckpt(block, x, scale)
                    offloader.stash(boundary, out)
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


def full_bytes(t):
    """True when ``t``'s storage still holds every byte of ``t``."""
    return t.untyped_storage().nbytes() == t.numel() * t.element_size()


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


@pytest.fixture
def boundary_log(monkeypatch):
    """Weak references to (live input, private saved tensor) of every stashed boundary, in order."""
    refs = []
    orig = ActivationOffloader.stash

    def recording(self, boundary, block_output):
        refs.append((weakref.ref(boundary.live), weakref.ref(boundary.saved)))
        orig(self, boundary, block_output)

    monkeypatch.setattr(ActivationOffloader, "stash", recording)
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
    assert off.num_offloaded == len(model.blocks)
    assert off.pending == 0 and all(s.done and s.storage is None and s.host is None for s in off._stashes)
    gc.collect()
    assert all(r() is None for r in host_log)  # every host buffer released once its refill ran


def test_frozen_prefix_blocks_are_not_offloaded():
    """LoRA-style: the first blocks have no trainable parameters and their inputs carry no grad, so their outputs do
    not require grad, nothing will ever replay, and no host copy is made for them (the private tensor is released);
    the trainable tail is offloaded and the math is unchanged."""
    model = build_stack(layers=6)
    for block in list(model.blocks)[:3]:
        block.requires_grad_(False)
    model.embed.requires_grad_(False)
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    offloaded = run_stack(model, batches, offload=True)
    assert_identical(plain, offloaded)
    assert model.last_offloader.num_offloaded == 3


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


def test_refilled_inputs_live_block_by_block(boundary_log):
    """At each refill at most two private block inputs hold memory (the one just refilled and the prefetched one), and
    none after backward: the offloader never pins a refilled input past its block's backward (the checkpoint frame
    owns the private tensor and releases it with the block's saved tensors)."""
    alive_at_refill = []
    model = build_stack(layers=6)
    model.activation_offloading = True
    x, scale = toy_inputs()
    saved = []
    orig = ActivationOffloader.stash

    def counting(self, boundary, block_output):
        saved.append(weakref.ref(boundary.saved))
        orig(self, boundary, block_output)

        def count(_grad):  # registered after the refill hook on the same tensor, so it runs right after it
            alive_at_refill.append(sum(1 for r in saved if r() is not None and r().untyped_storage().nbytes() > 0))

        block_output.register_hook(count)

    ActivationOffloader.stash = counting
    try:
        y = model(x, scale)
    finally:
        ActivationOffloader.stash = orig
    assert len(saved) == 6 and all(r() is not None and r().untyped_storage().nbytes() == 0 for r in saved)
    y.sum().backward()
    assert len(alive_at_refill) == 6 and max(alive_at_refill) <= 2, alive_at_refill
    del y
    gc.collect()
    assert all(r() is None or r().untyped_storage().nbytes() == 0 for r in saved)


# ---------------------------------------------------------------------------------------------------------------
# Astra 6.2 P0 (review + re-audit): storage safety. The offloader never resizes a storage it did not allocate.
# ---------------------------------------------------------------------------------------------------------------
def test_live_inputs_are_freed_once_the_loop_moves_on(boundary_log):
    """The memory saving: after the forward every real block input is gone (nothing holds it: the checkpoint saved
    the private tensor, whose storage is empty), so the device memory is back in the allocator without any storage
    having been resized under a possible holder. After backward the private tensors are released with their frames."""
    model = build_stack(layers=5)
    model.activation_offloading = True
    x, scale = toy_inputs()
    y = model(x, scale)
    gc.collect()
    assert len(boundary_log) == 5
    assert all(live() is None for live, _ in boundary_log)
    assert all(saved() is not None and saved().untyped_storage().nbytes() == 0 for _, saved in boundary_log)
    plain = run_stack(build_stack(layers=5), [(x, scale)], offload=False)
    (y * torch.linspace(-1, 1, y.shape[-1])).sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_identical(plain, ([y.detach().clone()], grads))
    del y
    gc.collect()
    assert all(saved() is None for _, saved in boundary_log)


@pytest.mark.parametrize("make", [
    lambda b: b, lambda b: b[:, :4], lambda b: b.view_as(b), lambda b: b.detach(), lambda b: b.transpose(0, 1),
    lambda b: b[None].expand(2, *b.shape), lambda b: b.flatten(0, 1),
], ids=["fresh", "slice", "full-size-alias", "detached-alias", "transposed", "expanded", "flattened-view"])
def test_any_block_input_is_offloaded_and_its_base_untouched(make):
    """Views, aliases and non-contiguous inputs all offload (through the private copy); the base tensor and the alias
    keep every byte and their values, and the gradient equals the plain computation."""
    base = (torch.randn(2, 4, 8) * 1).requires_grad_(True)
    base_before = base.detach().clone()
    base_bytes = base.untyped_storage().nbytes()
    view = make(base)
    view_before = view.detach().clone()
    w = torch.ones(view.shape[-1], requires_grad=True)
    plain = (view * w).sum(dim=-1, keepdim=True)
    (plain * torch.arange(plain.numel(), dtype=plain.dtype).view_as(plain)).sum().backward()
    ref_grads = None if base.grad is None else base.grad.clone(), w.grad.clone()  # a detached alias feeds no grad back
    base.grad = w.grad = None
    off = ActivationOffloader()
    boundary = off.boundary(view)
    with boundary:
        out = checkpoint(lambda v, w: (v * w).sum(dim=-1, keepdim=True), view, w, use_reentrant=False)
    off.stash(boundary, out)
    assert off.num_offloaded == 1 and boundary.live is None and boundary.captured
    assert boundary.saved.untyped_storage().nbytes() == 0 and boundary.saved.shape == view.shape
    assert full_bytes(base) and torch.equal(base.detach(), base_before)
    assert view.untyped_storage().nbytes() == base_bytes and torch.equal(view.detach(), view_before)
    assert torch.equal(out, plain)
    (out * torch.arange(out.numel(), dtype=out.dtype).view_as(out)).sum().backward()
    assert (base.grad is None) == (ref_grads[0] is None)
    if ref_grads[0] is not None:
        assert torch.equal(base.grad, ref_grads[0])
    assert torch.equal(w.grad, ref_grads[1])
    assert off.pending == 0 and torch.equal(boundary.saved.detach(), view_before)  # refilled, never resized again


def test_detached_alias_keeps_its_bytes_when_stashed():
    """P0-1 (a): an alias sharing the input's storage is structurally invisible; it is simply never touched now (and
    the input is still offloaded, where the old sole-owner check had to skip it)."""
    leaf = torch.randn(3, 4, requires_grad=True)
    x = leaf * 1.0  # a non-leaf, like a block input
    alias = x.detach()
    before = alias.clone()
    off = ActivationOffloader()
    boundary = off.boundary(x)
    with boundary:
        out = checkpoint(lambda t: t * 2, x, use_reentrant=False)
    off.stash(boundary, out)
    assert off.num_offloaded == 1
    assert full_bytes(alias) and torch.equal(alias, before) and full_bytes(x)
    out.sum().backward()
    assert torch.equal(leaf.grad, torch.full_like(leaf, 2.0)) and full_bytes(alias) and torch.equal(alias, before)


def test_non_resizable_input_is_offloaded_through_the_private_copy():
    """P0-2: CUDA Graph Trees hands replay outputs out on storages that cannot be resized (torch.from_numpy is the CPU
    analogue). The old code had to skip them; now the input is never resized at all, so it offloads like any other."""
    x = torch.from_numpy(np.ones((3, 4), dtype=np.float32)).requires_grad_()
    assert not x.untyped_storage().resizable()
    off = ActivationOffloader()
    boundary = off.boundary(x)
    assert boundary.saved.untyped_storage().resizable()
    with boundary:
        out = checkpoint(lambda t: t.sin(), x, use_reentrant=False)
    off.stash(boundary, out)
    assert off.num_offloaded == 1 and x.untyped_storage().nbytes() == 48
    out.sum().backward()
    assert torch.equal(x.grad, torch.cos(torch.ones(3, 4))) and off.pending == 0


@pytest.fixture
def deterministic_fill():
    """Astra's probe setting: uninitialised memory is filled with NaN, so reading a private tensor before its refill
    cannot go unnoticed."""
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = True
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(False)


def test_saved_input_is_valid_before_output_refill(deterministic_fill, boundary_log, monkeypatch):
    h = torch.arange(1., 5., requires_grad=True)
    offloader = ActivationOffloader()
    boundary = offloader.boundary(h)
    with boundary:
        aux = h.square()
        assert torch.equal(torch.autograd.grad(aux.sum(), h, retain_graph=True)[0], 2 * h)
        out = checkpoint(torch.sin, h, use_reentrant=False)
    offloader.stash(boundary, out)
    assert offloader.pending == 1 and boundary.saved.untyped_storage().nbytes() == 0
    # Read through the auxiliary graph before the checkpoint output's hook has run.
    assert full_bytes(aux.grad_fn._saved_self)
    assert torch.equal(torch.autograd.grad(aux.sum(), h)[0], 2 * h)
    assert offloader.pending == 0
    assert torch.equal(torch.autograd.grad(out.sum(), h)[0], h.cos())

    boundary = offloader.boundary(h)
    with boundary:
        aux = h.square()
    offloader.stash(boundary, h.detach())
    assert torch.equal(torch.autograd.grad(aux.sum(), h)[0], 2 * h)

    notices, inner_grads = [], []
    monkeypatch.setattr(wan_module, "print_acc", notices.append)

    def callback(module, h, enc, temb, rot):
        inner_grads.append(torch.autograd.grad(h.square().sum(), h)[0])
        return checkpoint(module, h, enc, temb, rot, use_reentrant=False)

    model = build_wan().train()
    model.enable_gradient_checkpointing(callback)
    stock = stock_twin(model, checkpointing=False)
    stock.enable_gradient_checkpointing(callback)
    inputs = wan_inputs(model, frames=2, size=4)
    reference = wan_run(stock, inputs)
    expected = inner_grads[:]
    for _ in range(2):
        inner_grads.clear()
        boundary_log.clear()
        assert_wan_identical(reference, wan_run(model, inputs, offload=True))
        assert not boundary_log and len(inner_grads) == len(expected) == len(model.blocks)
        assert all(torch.equal(g, ref) for g, ref in zip(inner_grads, expected))
    assert len(notices) == 1 and "custom checkpoint callback" in notices[0]


def test_detached_pack_replays_without_leaking_activations():
    for reentrant in (False, True):
        def run(offload):
            inputs, outputs = [], []
            for _ in range(10):
                x = torch.tensor([1., 2.], requires_grad=True)
                scale = torch.tensor(2., requires_grad=True)
                h = x * 1.
                offloader = ActivationOffloader()
                boundary = offloader.boundary(h) if offload else None

                def callback():
                    sigmoid = h.sigmoid()
                    sigmoid.mean().item()
                    inputs.append(weakref.ref(h))
                    outputs.append(weakref.ref(sigmoid))
                    return checkpoint(lambda a, b: a.sin() * b, h, scale, use_reentrant=reentrant)

                if boundary is None:
                    out = callback()
                else:
                    with boundary:
                        out = callback()
                    offloader.stash(boundary, out)
                out.sum().backward()
                assert torch.equal(x.grad, x.detach().cos() * scale.detach())
                assert torch.equal(scale.grad, x.detach().sin().sum())
            return inputs, outputs

        for offload in (False, True):
            inputs, outputs = run(offload)
            gc.collect()
            assert sum(ref() is not None for ref in inputs) == 0
            assert sum(ref() is not None for ref in outputs) == 0


def test_pack_detects_inplace_changes_to_checkpoint_inputs():
    for reentrant in (False, True):
        for offload in (False, True):
            h = torch.tensor(1., requires_grad=True) * 1.
            coefficient = torch.tensor(2.)
            if offload:
                offloader = ActivationOffloader()
                boundary = offloader.boundary(h)
                with boundary:
                    out = checkpoint(lambda h, c: h.sin() * c, h, coefficient, use_reentrant=reentrant)
                offloader.stash(boundary, out)
            else:
                out = checkpoint(lambda h, c: h.sin() * c, h, coefficient, use_reentrant=reentrant)
            coefficient.fill_(3.)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                out.backward()

    # The private payload must track mutations through a detached alias after the original object is gone.
    h = torch.tensor([1., 2.], requires_grad=True) * 1.
    original, alias = weakref.ref(h), h.detach()
    offloader = ActivationOffloader()
    boundary = offloader.boundary(h)
    with boundary:
        out = checkpoint(torch.sin, h, use_reentrant=False)
    offloader.stash(boundary, out)
    del h
    assert original() is None
    alias.add_(1.)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        out.sum().backward()


def test_callback_that_copies_its_input_before_checkpointing_is_exact(deterministic_fill, boundary_log):
    """Astra sign-off P0, generic form: the gradient-checkpointing callback receives the real block input (never the
    offloader's private tensor), so a callback that keeps it and checkpoints a clone of it (``checkpoint(module,
    h.clone(), ...)``) is exact: the clone holds real values, the kept tensor keeps all its bytes, and the gradients
    equal the plain computation. The checkpoint then saved the clone, not the input, so that block is simply not
    offloaded (``captured`` is False, nothing is stashed) and the log says so."""
    kept = []

    def cloning(module, h, *rest):
        kept.append(h)
        return checkpoint(module, h.clone(), *rest, use_reentrant=False)

    model = build_stack(layers=4)
    batches = [toy_inputs()]
    plain = run_stack(model, batches, offload=False)
    model.ckpt = cloning
    kept.clear()
    with_copies = run_stack(model, batches, offload=True)
    assert_identical(plain, with_copies)
    assert all(torch.isfinite(g).all() for g in with_copies[1].values())
    assert len(kept) == 4 and all(full_bytes(t) for t in kept)
    off = model.last_offloader
    assert off.num_offloaded == 0 and off.num_not_captured == 4 and off.pending == 0
    # nothing saved the private tensors, so they were released at stash time (or are already gone)
    assert len(boundary_log) == 4
    assert all(saved() is None or saved().untyped_storage().nbytes() == 0 for _, saved in boundary_log)
    # the default callback on the same model still offloads every block and frees every real input
    model.ckpt = default_toy_ckpt
    boundary_log.clear()
    model.zero_grad(set_to_none=True)
    x, scale = toy_inputs()
    y = model(x, scale)
    gc.collect()
    assert model.last_offloader.num_offloaded == 4 and model.last_offloader.num_not_captured == 0
    assert all(live() is None for live, _ in boundary_log)
    (y * torch.linspace(-1, 1, y.shape[-1])).sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_identical(plain, ([y.detach().clone()], grads))


def _global_forward_hook(kept):
    return nn.modules.module.register_module_forward_hook(lambda m, args, out: kept.append(out) if isinstance(m, ToyBlock) else None)


HOOK_CASES = [
    "producer-forward-hook", "consumer-pre-hook", "consumer-forward-hook-args", "global-forward-hook",
    "one-shot-producer-hook", "nested-submodule-pre-hook",
]


def _register_hook(model, where, kept):
    """A hook that keeps the exact boundary tensor (block 2's output = block 3's saved input, or the input norm sees)."""
    if where == "producer-forward-hook":
        return model.blocks[2].register_forward_hook(lambda m, args, out: kept.append(out))
    if where == "consumer-pre-hook":
        return model.blocks[3].register_forward_pre_hook(lambda m, args: kept.append(args[0]))
    if where == "consumer-forward-hook-args":
        return model.blocks[3].register_forward_hook(lambda m, args, out: kept.append(args[0]))
    if where == "global-forward-hook":
        return _global_forward_hook(kept)
    if where == "one-shot-producer-hook":
        # Astra re-audit reproducer (a): keeps the output and removes itself inside the hook, so no registry
        # inspection after the block ran could ever see it
        handles = []

        def one_shot(m, args, out):
            kept.append(out)
            handles[0].remove()

        handles.append(model.blocks[2].register_forward_hook(one_shot))
        return handles[0]
    if where == "nested-submodule-pre-hook":
        # Astra re-audit reproducer (b): a pre-hook on a child of the consuming block sees the block input itself
        return model.blocks[3].norm.register_forward_pre_hook(lambda m, args: kept.append(args[0]))
    raise AssertionError(where)


@pytest.mark.parametrize("where", HOOK_CASES)
def test_hooks_keep_their_tensors_and_every_boundary_is_still_offloaded(where):
    """P0-1 (b) and the re-audit P0: a module hook anywhere (on the producing block, the consuming block, a nested
    submodule, a one-shot hook that removed itself, a global hook) keeps the exact boundary tensor and must never see
    it emptied: after the forward, after the backward, and when the graph is dropped without a backward. Nothing is
    skipped for it any more: every block is offloaded, the math is unchanged, and the kept tensors keep all their
    bytes and values because the offloader only ever resizes its own private tensors."""
    model = build_stack(layers=5)
    kept = []
    batches = [toy_inputs()]
    handle = _register_hook(model, where, kept)
    plain = run_stack(model, batches, offload=False)
    handle.remove()
    reference = [t.detach().clone() for t in kept]
    assert reference
    kept.clear()
    handle = _register_hook(model, where, kept)
    offloaded = run_stack(model, batches, offload=True)
    handle.remove()
    assert_identical(plain, offloaded)
    assert model.last_offloader.num_offloaded == 5 and model.last_offloader.pending == 0
    assert len(kept) == len(reference)
    for seen, ref in zip(kept, reference):
        assert full_bytes(seen) and torch.equal(seen.detach(), ref)
    # the graph is dropped before any backward: the hook's tensors still have their bytes
    kept.clear()
    handle = _register_hook(model, where, kept)
    model.activation_offloading = True
    x, scale = toy_inputs()
    y = model(x, scale)
    handle.remove()
    del y
    model.last_offloader = None
    gc.collect()
    assert len(kept) >= 1
    for seen, ref in zip(kept, reference):
        assert full_bytes(seen) and torch.equal(seen.detach(), ref)


def test_stash_api_is_strict():
    off = ActivationOffloader()
    with pytest.raises(TypeError, match="Boundary"):
        off.stash(torch.ones(2), torch.ones(2, requires_grad=True))
    with pytest.raises(TypeError, match="tensor"):
        off.boundary("not a tensor")
    # a boundary whose output needs no grad is just released (inference / frozen range), nothing is stashed
    x = torch.randn(2, 3)
    boundary = off.boundary(x)
    assert isinstance(boundary, Boundary) and boundary.saved.shape == x.shape and not boundary.saved.requires_grad
    off.stash(boundary, x * 2)
    assert off.num_offloaded == 0 and boundary.saved.untyped_storage().nbytes() == 0 and boundary.live is None
    with torch.no_grad():
        boundary = off.boundary(x.requires_grad_())
        off.stash(boundary, x * 2)
    assert off.num_offloaded == 0 and boundary.saved.untyped_storage().nbytes() == 0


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
    assert model.last_offloader.num_offloaded == 4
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


def wan_loss(y):
    return (y.float() * torch.linspace(-1, 1, y.shape[-1])).sum()


def wan_run(model, inputs, offload=False, every=1):
    model.zero_grad(set_to_none=True)
    if isinstance(model, WanTransformer3DModel):
        model.activation_offloading = offload
        model.checkpoint_every_n = every
    y = model(**inputs)[0]
    wan_loss(y).backward()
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


def test_wan_offload_covers_every_block_and_frees_every_live_input(boundary_log):
    """Every checkpointed block is offloaded, block 0's input included (the patchify output is a transposed view; it
    needs no copy now), and after the forward no real block input is alive any more."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    model.activation_offloading = True
    inputs = wan_inputs(model)
    y = model(**inputs)[0]
    gc.collect()
    assert len(boundary_log) == model.config.num_layers
    assert all(live() is None for live, _ in boundary_log)
    assert all(saved() is not None and saved().untyped_storage().nbytes() == 0 for _, saved in boundary_log)
    wan_loss(y).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_wan_identical(wan_run(stock_twin(model), inputs), (y.detach().clone(), grads))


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


@pytest.mark.parametrize("where", ["one-shot-producer-hook", "nested-norm1-pre-hook", "consumer-pre-hook"])
def test_wan_hooks_keep_the_boundary_tensor_with_offloading(where):
    """Astra re-audit P0, on the real model in fp32 (where ``hidden_states.float()`` is the block input itself): a
    one-shot forward hook on block 1 that keeps its output and removes itself, and a pre-hook on block 2's ``norm1``
    that keeps its input, both hold a (1, 8, 24) boundary tensor. Before the fix both ended with 0 of 768 bytes after
    the forward; now they keep every byte and value, after the forward and after the backward, every block is still
    offloaded and the gradients match the stock model."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    inputs = wan_inputs(model, frames=2, size=4)  # 2 x 2 x 2 = 8 tokens x 24 = (1, 8, 24)
    reference = wan_run(stock_twin(model), inputs)
    kept = []
    if where == "one-shot-producer-hook":
        handles = []

        def one_shot(m, args, out):
            kept.append(out)
            handles[0].remove()

        handles.append(model.blocks[1].register_forward_hook(one_shot))
        handle = handles[0]
    elif where == "nested-norm1-pre-hook":
        handle = model.blocks[2].norm1.register_forward_pre_hook(lambda m, args: kept.append(args[0]))
    else:
        handle = model.blocks[2].register_forward_pre_hook(lambda m, args: kept.append(args[0]))
    try:
        model.zero_grad(set_to_none=True)
        model.activation_offloading = True
        y = model(**inputs)[0]
        assert kept and kept[0].shape == (1, 8, 24) and kept[0].requires_grad
        assert all(full_bytes(t) for t in kept) and kept[0].untyped_storage().nbytes() == 768
        snapshot = [t.detach().clone() for t in kept]
        wan_loss(y).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        assert_wan_identical(reference, (y.detach().clone(), grads))
        for t, before in zip(kept, snapshot):
            assert full_bytes(t) and torch.equal(t.detach(), before)
    finally:
        handle.remove()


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
    replay), stashes nothing, passes attention_kwargs by keyword, and matches the independent stock model. The route
    leaves no state behind on the blocks or the model."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    configured = model._gradient_checkpointing_func
    inputs = wan_inputs(model)
    reference = wan_run(stock_twin(model), inputs)
    stashes = []
    with monkeypatch.context() as m:
        m.setattr(wan_module, "wan_block_forward",
                  lambda *a, **k: pytest.fail("the training block body ran on the stock route"))
        m.setattr(ActivationOffloader, "stash", lambda self, *a, **k: stashes.append(1))
        m.setenv(*env)
        ours = wan_run(model, inputs, offload=True)
    assert_wan_identical(reference, ours) and stashes == []
    assert wan_module._stock_route_depth == 0 and model._gradient_checkpointing_func is configured
    assert not any("_aitk_stock" in b.__dict__ for b in model.blocks)
    # PEFT scale on the stock route: diffusers' own decorator, attention_kwargs by keyword
    peft_model = add_peft_lora(build_wan()).eval()
    peft_inputs = dict(wan_inputs(peft_model), attention_kwargs={"scale": 0.0})
    with monkeypatch.context() as m, torch.no_grad():
        m.setenv(*env)
        assert torch.equal(peft_model(**peft_inputs)[0], stock_twin(peft_model, peft=True)(**peft_inputs)[0])
    # gradient_checkpointing set by hand (no callback configured): the route installs the default for the call only
    del model._gradient_checkpointing_func
    with monkeypatch.context() as m:
        m.setenv(*env)
        assert_wan_identical(reference, wan_run(model, inputs, offload=True))
    assert "_gradient_checkpointing_func" not in model.__dict__
    # back on the training route the same numbers come out
    assert_wan_identical(reference, wan_run(model, inputs, offload=True))


def test_wan_route_is_captured_per_checkpoint_invocation(monkeypatch):
    """Astra re-audit P1 (new regression), exact probe: forward #1 on the training route with PEFT scale 0.5, then an
    intervening stock-route no_grad forward, then forward #1's backward. The old per-block ``_aitk_stock`` flag made
    the replay run the stock body at scale 1 (output unchanged, max parameter-gradient error 0.300394). The route now
    travels with each checkpoint invocation, so the gradients equal the clean single-forward reference exactly.
    The other direction holds too: a stock-route forward replays the stock body after a training-route forward."""
    model = add_peft_lora(build_wan())
    model.train()
    model.enable_gradient_checkpointing()
    model.activation_offloading = True
    inputs = dict(wan_inputs(model), attention_kwargs={"scale": 0.5})
    reference = wan_run(stock_twin(model, peft=True, checkpointing=False), inputs)
    model.zero_grad(set_to_none=True)
    y = model(**inputs)[0]
    with monkeypatch.context() as m, torch.no_grad():
        m.setenv("AITK_WAN_STOCK_FORWARD", "1")
        intervening = model(**inputs)[0]
    assert torch.equal(intervening, reference[0]) and wan_module._stock_route_depth == 0
    wan_loss(y).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert torch.equal(y, reference[0])
    assert max((grads[k] - reference[1][k]).abs().max().item() for k in reference[1]) == 0.0
    assert_wan_identical(reference, (y.detach().clone(), grads))
    # stock-route forward #1, training-route forward #2, backward #1: the replay must still be the stock body
    model.zero_grad(set_to_none=True)
    with monkeypatch.context() as m:
        m.setenv("AITK_WAN_STOCK_FORWARD", "1")
        y_stock = model(**inputs)[0]
    y_train = model(**inputs)[0]
    with monkeypatch.context() as m:
        m.setattr(wan_module, "wan_block_forward",
                  lambda *a, **k: pytest.fail("a stock-route forward replayed with the training body"))
        wan_loss(y_stock).backward()
    stock_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_wan_identical(wan_run(stock_twin(model, peft=True, checkpointing=True), inputs),
                         (y_stock.detach().clone(), stock_grads))
    model.zero_grad(set_to_none=True)
    wan_loss(y_train).backward()  # and the training graph still replays its own body at its own scale
    train_grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_wan_identical(reference, (y_train.detach().clone(), train_grads))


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


def test_wan_deepcopy_after_post_load_routes_every_gradient_to_the_copy():
    """Astra re-audit P1 (loaded-model defect): after ``aitk_post_load()`` the patch-embedding GEMM forward used to
    close over the original Conv3d, so a deep copy's backward wrote the patch-embedding gradient into the original.
    The forward is now bound to the receiving conv; the copy owns all of its gradients. The holder-level
    ``time_text_monkeypatch`` binding (wan22) is checked the same way."""
    from extensions_built_in.diffusion_models.wan22.wan22_5b_model import time_text_monkeypatch

    model = build_wan()
    model.aitk_post_load(dtype=torch.float32, device=torch.device("cpu"))
    assert model.patch_embedding.forward.__func__ is wan_module._patch_embedding_gemm_forward
    assert model.patch_embedding.forward.__self__ is model.patch_embedding
    model.condition_embedder.forward = types.MethodType(time_text_monkeypatch, model.condition_embedder)
    model.train()
    model.enable_gradient_checkpointing()
    clone = copy.deepcopy(model)
    assert clone.patch_embedding.forward.__self__ is clone.patch_embedding
    assert clone.condition_embedder.forward.__self__ is clone.condition_embedder
    inputs = wan_inputs(model)
    ours = wan_run(clone, inputs, offload=True)
    assert clone.patch_embedding.weight.grad is not None and clone.condition_embedder.time_proj.weight.grad is not None
    assert clone.blocks[0].attn1.to_q.weight.grad is not None
    assert all(p.grad is None for p in model.parameters()), [n for n, p in model.named_parameters() if p.grad is not None]
    # same patched math on the original: identical numbers, and the GEMM patchify is a faithful conv
    assert_wan_identical(wan_run(model, inputs), ours)
    stock = wan_run(stock_twin(model), inputs)
    torch.testing.assert_close(ours[0], stock[0], rtol=1e-5, atol=1e-5)
    for k in stock[1]:
        torch.testing.assert_close(ours[1][k], stock[1][k], rtol=1e-4, atol=1e-5)


def test_wan_uses_the_configured_checkpoint_callback():
    """P1-6: enable_gradient_checkpointing(fn) is honoured for the selected blocks (the stock model calls fn once per
    block too), including when activation offloading is requested."""
    calls = []

    def counting(module, *args):
        calls.append(getattr(module, "block", module))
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
    # the clones change the accumulation order of the shared text-embedding gradient
    def on_copies(module, *args):
        return checkpoint(lambda *a: module(*[t.clone() if isinstance(t, torch.Tensor) else t for t in a]), *args,
                          use_reentrant=False)

    model.enable_gradient_checkpointing(on_copies)
    copied = wan_run(model, inputs, offload=True)
    assert torch.equal(copied[0], reference[0]) and copied[1].keys() == reference[1].keys()
    for k in reference[1]:
        torch.testing.assert_close(copied[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
    # a callback that never replays also works with the offloading setting enabled
    model.enable_gradient_checkpointing(lambda module, *args: module(*args))
    without = wan_run(model, inputs, offload=False)
    assert_wan_identical(without, wan_run(model, inputs, offload=True))
    assert torch.equal(without[0], reference[0]) and without[1].keys() == reference[1].keys()
    for k in reference[1]:
        torch.testing.assert_close(without[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
    # gradient_checkpointing set by hand (no callback configured) gets the default
    model.enable_gradient_checkpointing()
    model._gradient_checkpointing_func = None
    assert_wan_identical(reference, wan_run(model, inputs, offload=True))


@pytest.mark.parametrize("reentrant", [False, True], ids=["non-reentrant", "reentrant"])
def test_wan_checkpoint_callback_keeps_diffusers_five_argument_shape(reentrant, boundary_log):
    """Astra re-audit P1: a callback written against diffusers' exact signature
    ``fn(module, hidden_states, encoder_hidden_states, temb, rotary_emb)`` (Python raises TypeError for any other
    arity) completes forward and backward with and without activation offloading and matches the stock model running
    the same callback. The fork used to pass seven arguments in training and two in its offload probe."""
    seen = []

    def strict(module, hidden_states, encoder_hidden_states, temb, rotary_emb):
        seen.append(module)
        return checkpoint(module.__call__, hidden_states, encoder_hidden_states, temb, rotary_emb,
                          use_reentrant=reentrant)

    with pytest.raises(TypeError):
        strict(None, 1, 2, 3, 4, 5, 6)
    with pytest.raises(TypeError):
        strict(None, 1)
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing(strict)
    stock = stock_twin(model, checkpointing=False)
    stock.enable_gradient_checkpointing(strict)
    inputs = wan_inputs(model)
    reference = wan_run(stock, inputs)
    assert len(seen) == TINY_WAN["num_layers"] and all(type(m) is WanTransformerBlock for m in seen)
    for offload in (False, True):
        seen.clear()
        boundary_log.clear()
        ours = wan_run(model, inputs, offload=offload)
        if reentrant:
            assert torch.equal(ours[0], reference[0])
            for k in reference[1]:
                torch.testing.assert_close(ours[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
        else:
            assert_wan_identical(reference, ours)
        calls = [m for m in seen if type(m) is wan_module._BlockCall]
        assert len(calls) == TINY_WAN["num_layers"] and [c.block for c in calls] == list(model.blocks)
        assert all(not c.stock and c.policy is not None for c in calls)
        # the callback saw the block itself (isinstance, attributes), never an offload wrapper or a private tensor
        assert all(isinstance(c, WanTransformerBlock) and c.attn1 is c.block.attn1 for c in calls)
        assert not boundary_log


def test_dual_wrapper_forwards_a_custom_checkpoint_callback(wan22):
    """Astra re-audit P1: DualWanTransformer3DModel.enable_gradient_checkpointing(fn) accepts diffusers' optional
    callback and wires it into both DiTs; a strict five-argument callback then trains through the wrapper."""
    def strict(module, hidden_states, encoder_hidden_states, temb, rotary_emb):
        return checkpoint(module.__call__, hidden_states, encoder_hidden_states, temb, rotary_emb, use_reentrant=False)

    t1, t2 = build_wan(), build_wan(ffn_dim=40)
    dual = wan22.DualWanTransformer3DModel(t1, t2, torch_dtype=torch.float32, device=torch.device("cpu"))
    dual.enable_gradient_checkpointing(strict)
    assert t1.gradient_checkpointing and t2.gradient_checkpointing
    assert t1._gradient_checkpointing_func is strict and t2._gradient_checkpointing_func is strict
    dual.train()
    dual.activation_offloading = True
    for dit, t in ((t1, 950.0), (t2, 300.0)):
        inputs = dict(wan_inputs(dit), timestep=torch.tensor([t]))
        stock = stock_twin(dit, checkpointing=False)
        stock.enable_gradient_checkpointing(strict)
        reference = wan_run(stock, inputs)
        dual.zero_grad(set_to_none=True)
        y = dual(**inputs)[0]
        wan_loss(y).backward()
        grads = {n: p.grad.clone() for n, p in dit.named_parameters() if p.grad is not None}
        assert_wan_identical(reference, (y.detach().clone(), grads))
    dual.enable_gradient_checkpointing()  # the default still works and replaces the callback
    assert t1._gradient_checkpointing_func is not strict and t1.gradient_checkpointing


# ---------------------------------------------------------------------------------------------------------------
# Astra 6.2 sign-off pass: the callback never sees a private tensor, module.forward works, nested stock forwards
# ---------------------------------------------------------------------------------------------------------------
def test_wan_callback_that_clones_its_input_before_checkpointing_is_exact(deterministic_fill, boundary_log):
    """Astra sign-off P0, exact probe: a valid five-argument callback that keeps ``hidden_states`` and checkpoints
    ``hidden_states.clone()``. The old design handed the callback the offloader's uninitialised private tensor, so the
    clone was garbage (65 of 69 parameter gradients nonfinite under NaN fill) and the kept tensor ended with 0 of 768
    bytes. The callback now receives the real input: 0 nonfinite gradients, bit-identical to the same callback with
    offloading off and to the independent stock model running it, and the kept (1, 8, 24) tensors keep all 768 bytes
    and their values. The custom callback keeps its inputs resident, and the default callback on the same model
    still offloads every block and frees every real input."""
    kept = []

    def cb(module, h, enc, temb, rot):
        kept.append(h)
        return checkpoint(module, h.clone(), enc, temb, rot, use_reentrant=False)

    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing(cb)
    stock = stock_twin(model, checkpointing=False)
    stock.enable_gradient_checkpointing(cb)
    inputs = wan_inputs(model, frames=2, size=4)  # (1, 8, 24) block inputs, 768 bytes
    reference = wan_run(stock, inputs)
    kept.clear()
    resident = wan_run(model, inputs, offload=False)
    assert_wan_identical(reference, resident)
    kept.clear()
    boundary_log.clear()
    model.zero_grad(set_to_none=True)
    model.activation_offloading = True
    y = model(**inputs)[0]
    assert len(kept) == TINY_WAN["num_layers"] and all(t.shape == (1, 8, 24) and full_bytes(t) for t in kept)
    snapshot = [t.detach().clone() for t in kept]
    assert not boundary_log
    wan_loss(y).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    nonfinite = sum(1 for g in grads.values() if not torch.isfinite(g).all())
    assert nonfinite == 0, f"{nonfinite} of {len(grads)} parameter gradients nonfinite"
    assert_wan_identical(reference, (y.detach().clone(), grads))
    assert_wan_identical(resident, (y.detach().clone(), grads))
    for t, before in zip(kept, snapshot):
        assert full_bytes(t) and t.untyped_storage().nbytes() == 768 and torch.equal(t.detach(), before)
    # the default callback: every block offloaded, every real input freed once the loop moved on
    model.enable_gradient_checkpointing()
    boundary_log.clear()
    model.zero_grad(set_to_none=True)
    y = model(**inputs)[0]
    gc.collect()
    assert len(boundary_log) == TINY_WAN["num_layers"] and all(live() is None for live, _ in boundary_log)
    assert all(saved() is not None and saved().untyped_storage().nbytes() == 0 for _, saved in boundary_log)
    wan_loss(y).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_wan_identical(reference, (y.detach().clone(), grads))


@pytest.mark.parametrize("reentrant", [False, True], ids=["non-reentrant", "reentrant"])
def test_wan_callback_may_checkpoint_module_forward(reentrant):
    """Astra sign-off P1: diffusers-style callbacks checkpoint ``module.forward`` and look at ``module`` as the block.
    The per-invocation wrapper exposes ``forward``, delegates attributes to the real block and passes ``isinstance``,
    so such a callback completes forward and backward with offloading off and on and matches the stock model running
    the same callback (the old wrapper raised AttributeError on ``.forward``)."""
    seen = []

    def cb(module, hidden_states, encoder_hidden_states, temb, rotary_emb):
        assert isinstance(module, nn.Module)
        seen.append(module)
        return checkpoint(module.forward, hidden_states, encoder_hidden_states, temb, rotary_emb,
                          use_reentrant=reentrant)

    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing(cb)
    stock = stock_twin(model, checkpointing=False)
    stock.enable_gradient_checkpointing(cb)
    inputs = wan_inputs(model)
    reference = wan_run(stock, inputs)
    assert len(seen) == TINY_WAN["num_layers"] and all(type(m) is WanTransformerBlock for m in seen)
    for offload in (False, True):
        seen.clear()
        ours = wan_run(model, inputs, offload=offload)
        if reentrant:
            assert torch.equal(ours[0], reference[0])
            for k in reference[1]:
                torch.testing.assert_close(ours[1][k], reference[1][k], rtol=1e-6, atol=1e-5)
        else:
            assert_wan_identical(reference, ours)
        calls = [m for m in seen if type(m) is wan_module._BlockCall]
        assert len(calls) == TINY_WAN["num_layers"] and [c.block for c in calls] == list(model.blocks)
        # what the callback saw: the block, by isinstance and by attribute
        assert all(isinstance(c, WanTransformerBlock) and isinstance(c.attn1, WanAttention) for c in calls)
        assert all(c.training and c.norm1 is c.block.norm1 for c in calls)
        assert all(list(c.parameters()) == list(c.block.parameters()) for c in calls)
        assert "training route" in repr(calls[0])


def test_wan_callback_block_attributes_and_forward_hooks_match_diffusers():
    def reads_attention(module, h, enc, temb, rot):
        assert module.attn1.training
        return checkpoint(module, h, enc, temb, rot, use_reentrant=False)

    def checkpoints_forward(module, h, enc, temb, rot):
        return checkpoint(module.forward, h, enc, temb, rot, use_reentrant=False)

    hook_calls = []

    def changes_output(module, args, out):
        hook_calls.append(module)
        return out + 1

    model = build_wan().train()
    stock = stock_twin(model, checkpointing=False)
    inputs = wan_inputs(model)
    handles = [block.register_forward_hook(changes_output) for candidate in (model, stock) for block in candidate.blocks]
    try:
        for callback, expected_hooks in ((reads_attention, len(model.blocks)), (checkpoints_forward, 0)):
            stock.enable_gradient_checkpointing(callback)
            model.enable_gradient_checkpointing(callback)
            reference = wan_run(stock, inputs)
            assert len(hook_calls) == expected_hooks
            hook_calls.clear()
            for offload in (False, True):
                assert_wan_identical(reference, wan_run(model, inputs, offload=offload))
                assert len(hook_calls) == expected_hooks
                hook_calls.clear()
    finally:
        for handle in handles:
            handle.remove()


def test_wan_stock_route_view_wraps_each_block_once():
    """The stock route never mutates the model: diffusers' loop runs on a ``_StockRouteView`` whose checkpoint
    callback hands the configured function one ``_BlockCall(block, stock=True)`` per block and passes an existing
    wrapper through unchanged, so nested routes cannot stack wrappers."""
    model = build_wan()
    model.train()
    calls = []
    configured = lambda module, *args: calls.append(module) or checkpoint(module, *args, use_reentrant=False)  # noqa: E731
    model.enable_gradient_checkpointing(configured)
    view = wan_module._StockRouteView(model)
    assert view.blocks is model.blocks and view.config is model.config and view.gradient_checkpointing
    routed = view._gradient_checkpointing_func
    assert routed is not configured and model._gradient_checkpointing_func is configured
    block = model.blocks[0]
    tokens, dim = 8, model.config.num_attention_heads * model.config.attention_head_dim
    h = torch.randn(1, tokens, dim, requires_grad=True)
    enc = torch.randn(1, 3, dim)
    temb = torch.randn(1, 6, dim)
    rot = model.rope(torch.randn(1, model.config.in_channels, 2, 4, 4))
    routed(block, h, enc, temb, rot).sum().backward()
    assert type(calls[0]) is wan_module._BlockCall and calls[0].block is block and calls[0].stock
    inner = wan_module._BlockCall(block, stock=False)
    routed(inner, h, enc, temb, rot)
    assert calls[1] is inner and not calls[1].stock  # passed through: an explicit route is never re-wrapped
    # without a configured callback the view installs the default for its own call only
    del model._gradient_checkpointing_func
    assert wan_module._StockRouteView(model)._gradient_checkpointing_func(block, h, enc, temb, rot).shape == h.shape
    assert "_gradient_checkpointing_func" not in model.__dict__


@pytest.mark.parametrize("outer", ["stock", "training"])
def test_wan_nested_forward_from_a_hook_does_not_stack_wrappers(monkeypatch, outer):
    """Astra sign-off P1, exact probe: a block pre-hook runs a nested, checkpointed (grad-enabled) stock-route forward
    of the same model in the middle of an outer checkpointed forward, then the outer forward's backward runs. With
    the stock route both outside and inside (``AITK_WAN_CUSTOM_LOOP=0`` for the whole test) the old code wrapped the
    callback twice (``TypeError: unexpected keyword argument 'policy'``) in the forward. Now the model's callback is
    never replaced, the nested forwards match the stock model, and the outer forward and its gradients match the
    clean reference; the second case nests the stock forward inside a training-route forward.

    The hook stays registered so the recompute repeats the nested forward: torch's non-reentrant checkpoint requires
    the recompute to save the same tensors as the forward, so a *one-shot* hook doing grad-enabled work inside a
    checkpointed block raises CheckpointError in backward on the stock diffusers model too (pinned below as parity);
    a one-shot hook that runs its nested forward under no_grad (a monitoring hook) is also exact."""
    model = build_wan()
    model.train()
    model.enable_gradient_checkpointing()
    configured = model._gradient_checkpointing_func
    inputs = wan_inputs(model)
    reference = wan_run(stock_twin(model), inputs)
    if outer == "stock":
        monkeypatch.setenv("AITK_WAN_CUSTOM_LOOP", "0")
    nested_out, callback_untouched, busy = [], [], []

    def nested_stock_forward():
        if busy:  # the nested forward runs block 1 too; nest one level only
            return
        busy.append(1)
        callback_untouched.append(model.__dict__.get("_gradient_checkpointing_func") is configured)
        previous = os.environ.get("AITK_WAN_STOCK_FORWARD")
        os.environ["AITK_WAN_STOCK_FORWARD"] = "1"
        try:
            nested_out.append(model(**inputs)[0].detach())
        finally:
            if previous is None:
                del os.environ["AITK_WAN_STOCK_FORWARD"]
            else:
                os.environ["AITK_WAN_STOCK_FORWARD"] = previous
            busy.clear()
        callback_untouched.append(model.__dict__.get("_gradient_checkpointing_func") is configured)

    handle = model.blocks[1].register_forward_pre_hook(lambda m, args: nested_stock_forward())
    try:
        model.zero_grad(set_to_none=True)
        model.activation_offloading = True
        y = model(**inputs)[0]
        assert callback_untouched == [True, True] and wan_module._stock_route_depth == 0
        assert len(nested_out) == 1 and torch.equal(nested_out[0], reference[0])
        wan_loss(y).backward()  # the recompute of block 1 runs the nested stock forward again
        assert len(nested_out) == 2 and torch.equal(nested_out[1], reference[0]) and all(callback_untouched)
    finally:
        handle.remove()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert_wan_identical(reference, (y.detach().clone(), grads))
    assert model._gradient_checkpointing_func is configured and wan_module._stock_route_depth == 0
    # a one-shot monitoring hook (nested forward under no_grad) is exact as well
    nested_out.clear()
    handles = []

    def one_shot(m, args):
        handles[0].remove()
        with torch.no_grad():
            nested_stock_forward()

    handles.append(model.blocks[1].register_forward_pre_hook(one_shot))
    model.zero_grad(set_to_none=True)
    y = model(**inputs)[0]
    wan_loss(y).backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert len(nested_out) == 1 and torch.equal(nested_out[0], reference[0])
    assert_wan_identical(reference, (y.detach().clone(), grads))
    # parity on torch's contract: a one-shot hook doing grad-enabled work inside a checkpointed block changes what
    # the recompute saves; the stock diffusers model raises the same CheckpointError in backward
    from torch.utils.checkpoint import CheckpointError

    for candidate in (model, stock_twin(model)):
        handles.clear()

        def grad_one_shot(m, args, candidate=candidate):
            handles[0].remove()
            candidate(**inputs)

        handles.append(candidate.blocks[1].register_forward_pre_hook(grad_one_shot))
        candidate.zero_grad(set_to_none=True)
        y = candidate(**inputs)[0]
        with pytest.raises(CheckpointError, match="different number of tensors"):
            wan_loss(y).backward()
        assert handles[0].id not in candidate.blocks[1]._forward_pre_hooks


def test_wan_repeated_blocks_name_the_training_block(monkeypatch):
    """Astra re-audit P1 (new regression): the block class swap left diffusers' ``_repeated_blocks`` and
    ``_no_split_modules`` naming only WanTransformerBlock, so ``compile_repeated_blocks()`` (which matches on the
    concrete class name) raised ValueError. Both lists now name the training block as well."""
    model = build_wan()
    for attr in ("_repeated_blocks", "_no_split_modules"):
        names = getattr(model, attr)
        assert "WanTrainingTransformerBlock" in names and "WanTransformerBlock" in names, attr
    compiled = []
    monkeypatch.setattr(nn.Module, "compile", lambda self, *a, **k: compiled.append(self))
    model.compile_repeated_blocks(mode="default")  # diffusers' own discovery, over the live module tree
    assert compiled == list(model.blocks)
    assert "WanTrainingTransformerBlock" in model._get_no_split_modules("auto")
    # the inherited list alone misses every block (the regression)
    monkeypatch.setattr(WanTransformer3DModel, "_repeated_blocks", ["WanTransformerBlock"])
    with pytest.raises(ValueError, match="not found"):
        model.compile_repeated_blocks()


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


def _holder_model_config(qtype):
    return SimpleNamespace(
        split_model_over_gpus=False, assistant_lora_path=None, inference_lora_path=None, lora_path=None,
        accuracy_recovery_adapter=None, quantize=True, qtype=qtype, quantize_te=False, qtype_te=None,
        layer_offloading=False, layer_offloading_transformer_percent=0.0, low_vram=False, model_kwargs={},
    )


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
    holder.model_config = _holder_model_config(qtype)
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


@pytest.mark.parametrize("qtype", ["qint8", "qfloat8"])
def test_wan22_5b_load_passes_protected_modules_through_the_shared_loader(qtype, monkeypatch):
    """Astra re-audit P1 (loaded-model defect): the 5B holder declares the same protected modules but went through
    the shared Wan21 loader, which never passed them, so both qint8 and qfloat8 still converted proj_out and
    condition_embedder.time_proj to QLinear. The shared loader now passes the holder's exclusions; the real CPU
    quantization inside the (stubbed-source) load leaves them as nn.Linear."""
    from extensions_built_in.diffusion_models.wan22 import wan22_5b_model
    from toolkit.models.wan21 import wan21 as wan21_module

    holder = wan22_5b_model.Wan225bModel.__new__(wan22_5b_model.Wan225bModel)
    exclusions = holder.get_quantization_exclude_modules()
    assert exclusions == ["condition_embedder*", "proj_out*"]
    captured = []

    def fake_load(cls, path, subfolder=None, **kw):
        captured.append(dict(kw, subfolder=subfolder))
        # the real post-load half of .load(): quantize on CPU with whatever exclusions the loader passed
        return build_wan().aitk_post_load(qtype=kw["qtype"], device=torch.device("cpu"), dtype=torch.float32,
                                          exclude_quant_modules=kw.get("exclude_quant_modules"))

    monkeypatch.setattr(WanTransformer3DModel, "load", classmethod(fake_load))
    holder.model_config = _holder_model_config(qtype)
    holder.torch_dtype = torch.float32
    holder.device_torch = torch.device("cpu")
    holder.print_and_status_update = lambda msg: None
    transformer = holder.load_wan_transformer("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder="transformer")
    assert captured[0]["subfolder"] == "transformer" and captured[0]["qtype"] == qtype
    assert captured[0]["exclude_quant_modules"] == exclusions
    assert type(transformer.blocks[0].attn1.to_q).__name__ == "QLinear"
    assert type(transformer.proj_out) is nn.Linear
    assert type(transformer.condition_embedder.time_proj) is nn.Linear
    embed_linears = [m for m in transformer.condition_embedder.modules() if isinstance(m, nn.Linear)]
    assert len(embed_linears) == 5 and all(type(m) is nn.Linear for m in embed_linears)
    # Wan 2.1 declares no exclusions: the shared loader passes an empty list and quantizes as before
    plain = wan21_module.Wan21.__new__(wan21_module.Wan21)
    plain.model_config = _holder_model_config(qtype)
    plain.torch_dtype = torch.float32
    plain.device_torch = torch.device("cpu")
    plain.print_and_status_update = lambda msg: None
    captured.clear()
    unprotected = plain.load_wan_transformer("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", subfolder="transformer")
    assert captured[0]["exclude_quant_modules"] == [] and type(unprotected.proj_out).__name__ == "QLinear"


def test_model_config_guard_and_defaults():
    from toolkit.config_modules import ModelConfig, TrainConfig

    assert ModelConfig(name_or_path="x").activation_offloading is False
    cfg = ModelConfig(name_or_path="x", activation_offloading=True, block_compile=True)
    assert cfg.compile and cfg.block_compile and cfg.activation_offloading
    with pytest.raises(ValueError, match="whole-model compile"):
        ModelConfig(name_or_path="x", activation_offloading=True, compile=True, block_compile=False)
    assert TrainConfig(checkpoint_every_n="2/3").checkpoint_every_n == "2/3"
    assert TrainConfig(compile_blocks=True).compile_blocks is True


# local Wan 2.2 14B (t2v + i2v) job YAMLs to re-parse with the new options; set AITK_RL005_PORTFOLIO_CONFIGS to an
# os.pathsep-separated list of paths to run that test
PORTFOLIO_CONFIGS = [p for p in os.environ.get("AITK_RL005_PORTFOLIO_CONFIGS", "").split(os.pathsep) if p]


@pytest.mark.parametrize("path", PORTFOLIO_CONFIGS or [""])
def test_portfolio_wan22_configs_parse_with_new_options(path):
    if not path or not os.path.exists(path):
        pytest.skip("AITK_RL005_PORTFOLIO_CONFIGS not set to local Wan 2.2 job configs")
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


def test_auxiliary_stream_unpack_waits_for_h2d_event_after_output_refill(monkeypatch):
    """After _on_output_grad refills on stream A, a subsequent unpack on stream B must still wait on the H2D event."""
    from toolkit.memory_management import activation_offload as offload_module

    waits = []

    class FakeStream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            ev = (self.name, len(waits))
            recorded.append(ev)
            return ev

        def wait_event(self, event):
            waits.append((self.name, event))

    recorded = []
    stream_a = FakeStream("stream_a")
    stream_b = FakeStream("stream_b")
    active = [stream_a]

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: active[0])
    monkeypatch.setenv("AITK_ACT_OFFLOAD_STREAM", "0")
    monkeypatch.setattr(
        ActivationOffloader,
        "_host_buffer",
        lambda self, t: (torch.empty(t.shape, dtype=t.dtype, device="cpu"), True),
    )

    offloader = ActivationOffloader(prefetch=False)
    x = torch.randn(2, 4, requires_grad=True)
    expected = x.detach().clone()
    boundary = offloader.boundary(x)
    packed = boundary._pack(x)
    y = x * 2.0
    offloader.stash(boundary, y)

    # Forward D2H records a completion event on stream A; an auxiliary stream triggering refill waits on D2H before H2D.
    assert len(recorded) == 1
    d2h_event = recorded[0]
    active[0] = stream_b
    offloader._on_output_grad(0)
    assert len(recorded) == 2
    h2d_event = recorded[1]
    assert waits == [("stream_b", d2h_event), ("stream_b", h2d_event)]
    assert offloader._stashes[0].done is True
    assert offloader._stashes[0].storage is None and offloader._stashes[0].host is None

    # A later unpack on stream A must still wait on the recorded H2D completion event.
    active[0] = stream_a
    unpacked = boundary._unpack(packed)
    assert torch.equal(unpacked, expected)
    assert waits == [("stream_b", d2h_event), ("stream_b", h2d_event), ("stream_a", h2d_event)]
