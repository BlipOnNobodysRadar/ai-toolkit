"""CPU contracts for stream ownership, quantized DMA, DPO provenance and resident compile."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
import re
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.memory_management import MemoryManager, sync_grad_transfers
from toolkit.memory_management import manager_modules as mm
from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer
from training_extras import toolkit_validation as validation


@pytest.fixture
def transport(monkeypatch):
    """CPU tensor math, with distinct CUDA streams, events, DMA copies and pinned storage."""
    cuda = torch.device("cuda:0")
    waits, reads, pins, calls, events = [], [], {}, [], []
    monkeypatch.delenv("AITK_OFFLOAD_PREFETCH", raising=False)
    monkeypatch.delenv("AITK_COALESCED_OSTRIS_H2D", raising=False)
    class Stream:
        def __init__(self, device=None):
            pass

        def wait_event(self, event):
            waits.append((self, event.writer))

        def synchronize(self):
            pass

    current = Stream()

    class Event:
        writer = None

        def __init__(self):
            events.append(self)

        def record(self, stream=None):
            self.writer = current if stream is None else stream

        def synchronize(self):
            assert self.writer is not None

    @contextmanager
    def stream_scope(stream):
        nonlocal current
        old, current = current, stream
        try:
            yield
        finally:
            current = old

    def pin(t):
        result = t.clone()
        pins[result.untyped_storage()._cdata] = result
        return result

    empty, to, copy_ = torch.empty, torch.Tensor.to, torch.Tensor.copy_
    slots = {}
    def allocate(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        if kwargs.get("device") == cuda:
            kwargs["device"] = "cpu"
            result = empty(*args, **kwargs)
            slots[result.untyped_storage()._cdata] = result
            return result
        result = empty(*args, **kwargs)
        return pin(result) if pinned else result

    def into(t, src, *args, **kwargs):
        if t.untyped_storage()._cdata in slots:
            assert kwargs.get("non_blocking")
            reads.append((current, src.is_pinned(), src.nbytes))
        return copy_(t, src, *args, **kwargs)

    def copy(t, *args, **kwargs):
        if args and args[0] == cuda:
            reads.append((current, t.is_pinned(), t.nbytes))
            return t.clone()
        return to(t, *args, **kwargs)

    put = mm._WeightRing.put
    def track(ring, copy, sources, dtype, backward):
        calls.append((getattr(getattr(copy, "__self__", None), "module", None), backward))
        return put(ring, copy, sources, dtype, backward)

    compute = current
    monkeypatch.setattr(mm, "_DEVICE_STATE", {})
    # The registry is shared by both manager files.
    from toolkit.memory_management import manager
    monkeypatch.setattr(manager, "_DEVICE_STATE", mm._DEVICE_STATE)
    monkeypatch.setattr(mm._WeightRing, "put", track)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", stream_scope)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: current)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_: {"num_alloc_retries": 0})
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "to", copy)
    monkeypatch.setattr(torch.Tensor, "copy_", into)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t.untyped_storage()._cdata in pins)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    return SimpleNamespace(device=cuda, compute=compute, waits=waits, reads=reads, calls=calls,
                           events=events, slots=slots)


class Chain(nn.Module):
    def __init__(self, replay=False):
        super().__init__()
        self.conv = nn.Conv2d(1, 1, 1)
        self.layers = nn.Sequential(nn.Linear(16, 16), nn.SiLU(), nn.Linear(16, 16))
        self.replay = replay

    def forward(self, x):
        x = self.conv(x).flatten(1)
        return checkpoint(self.layers, x, use_reentrant=False) if self.replay else self.layers(x)


@pytest.mark.parametrize("replay", [False, True])
def test_grad_accum_exact_and_ring_lifetime(transport, monkeypatch, replay):
    device = transport.device
    torch.manual_seed(124)
    original = Chain(replay)
    inputs = [torch.randn(2, 1, 4, 4) for _ in range(4)]

    def run(enabled):
        monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", str(int(enabled)))
        model = deepcopy(original)
        MemoryManager.attach(model, device)
        results = []
        for x in inputs:
            x = x.clone().requires_grad_()
            out = model(x)
            (out.square().mean() / 4).backward()
            results.extend((out.detach(), x.grad.clone()))
            for key in ("forward", "backward"):
                ring = mm._DEVICE_STATE[device][key]
                assert ring.pending is None and len(ring.values) == 4
            assert not model._forward_pre_hooks and not model._forward_hooks
        sync_grad_transfers()
        return results + [p.grad.clone() for p in model.parameters()]

    baseline, ahead = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(ahead, baseline))
    transfer = mm._DEVICE_STATE[device]["transfer_stream"]
    assert (transport.compute, transfer) in transport.waits
    assert (transfer, transport.compute) in transport.waits
    assert all(pinned for stream, pinned, _ in transport.reads if stream is transfer)


def test_warm_forward_and_reverse_hit_every_successor(transport, monkeypatch):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    # Exercise the real cutoff: a 1024 x 1024 fp32 weight is exactly 4 MiB.
    model = nn.Sequential(*(nn.Linear(1024, 1024).requires_grad_(False) for _ in range(4)))
    arrivals = []
    stage = mm._WeightRing.lookahead
    @contextmanager
    def observe(ring, copy, sources, dtype, backward, compute, entry=None):
        arrivals.append((copy.__self__.module, backward, ring.pending is entry))
        with stage(ring, copy, sources, dtype, backward, compute, entry) as result:
            yield result
    monkeypatch.setattr(mm._WeightRing, "lookahead", observe)
    MemoryManager.attach(model, transport.device)
    x = torch.randn(2, 1024, requires_grad=True)
    model(x).sum().backward()
    transport.calls.clear()
    arrivals.clear()
    initial_events = len(transport.events)
    model(x).sum().backward()
    expected = [(m, False) for m in model] + [(m, True) for m in reversed(model)]
    assert transport.calls == expected
    assert [entry[:2] for entry in arrivals] == expected
    assert [hit for _, _, hit in arrivals] == [False, True, True, True] * 2
    state = mm._DEVICE_STATE[transport.device]
    assert all(len(state[key].values) == 4 and state[key].pending is None for key in ("forward", "backward"))
    assert len(transport.events) == initial_events == 24
    assert not model._forward_pre_hooks and not model._forward_hooks


@pytest.mark.parametrize("qtype", ["convrot8", "dynamic_fp8"])
def test_quantized_pinning_dma_and_checkpoint_gradient(transport, monkeypatch, qtype):
    from toolkit.util import convrot_quant as cr
    monkeypatch.setattr(cr, "_int8_gemm_supported", lambda device: True)
    torch.manual_seed(31)
    original = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in original:
        convert_linear_to_ostris(layer, get_ostris_quantizer(qtype))
    sample = torch.randn(17, 32)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1024)
    def run(coalesced, prefetch):
        monkeypatch.setenv("AITK_COALESCED_OSTRIS_H2D", str(coalesced))
        monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", str(prefetch))
        model = deepcopy(original)
        MemoryManager.attach(model, transport.device)
        for layer in model:
            assert all(t.is_pinned() for t in (*layer.buffers(), layer.bias))
            assert (layer._layer_memory_manager.packed is not None) == bool(coalesced)
        results = []
        assert all((m._layer_memory_manager.ahead_forward is not None) == bool(prefetch) for m in model)
        events = len(transport.events)
        probe = sample.clone().requires_grad_()
        replay_ends = []

        def segment(x):
            out = model(x)
            # Non-reentrant checkpoint stops replay once its last saved tensor exists.
            out = out.sin()
            replay_ends.append(True)
            return out

        for _ in range(4):
            y = checkpoint(segment, probe, use_reentrant=False)
            (y.sum() / 4).backward()
            results.append((y.detach(), probe.grad.clone()))
        assert len(replay_ends) == 4
        assert len(transport.events) == events
        transport.reads.clear()
        with torch.no_grad():
            model(sample)
        stream = mm._DEVICE_STATE[transport.device]["transfer_stream"]
        copies = [pin for s, pin, _ in transport.reads if s is stream]
        assert all(copies)
        expected_calls = len(model) if coalesced else sum(len(list(m.buffers())) + 1 for m in model)
        assert len(copies) == expected_calls
        return results
    baseline = run(0, 0)
    for candidate in (run(1, 0), run(1, 1)):
        for a, b in zip(baseline, candidate):
            assert all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize(("coalesced", "ahead"), [(0, 0), (1, 0), (1, 1)])
@pytest.mark.parametrize("fail_at", ["copy", "compute"])
def test_required_oom_retries_on_another_compute_stream(transport, monkeypatch, coalesced, ahead, fail_at):
    monkeypatch.setenv("AITK_COALESCED_OSTRIS_H2D", str(coalesced))
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", str(ahead))
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1024)
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    x = torch.randn(2, 32, requires_grad=True)

    def forward_backward():
        y = model(x)
        return y.detach(), torch.autograd.grad(y.sum(), x)[0]

    baseline = forward_backward()
    reader = torch.cuda.Stream()
    ring = model._memory_manager.slab_ring or model._memory_manager.state["forward"]
    initial_events = len(transport.events)

    def fail(*args, **kwargs):
        raise torch.OutOfMemoryError("required operation")

    with monkeypatch.context() as fault:
        if fail_at == "copy":
            fault.setattr(mm._WeightRing, "put", fail)
        else:
            fault.setattr(nn.functional, "linear", fail)
        with pytest.raises(torch.OutOfMemoryError, match="required operation"):
            model(x)
    assert ring.pending is None
    with torch.cuda.stream(reader):
        actual = forward_backward()
    assert all(torch.equal(a, b) for a, b in zip(actual, baseline))
    assert (reader, ring.stream) in transport.waits
    # Fill enough slots to observe the copy stream waiting for this new consumer.
    with torch.cuda.stream(reader):
        model(x)
        model(x)
    assert (ring.stream, reader) in transport.waits
    assert len(ring.values) == ((2 if ahead else 1) if coalesced else 4)
    assert len(transport.events) == initial_events


def test_cutoff_excludes_bias_and_trainable_weights(transport, monkeypatch):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    small = nn.Linear(1023, 1024).requires_grad_(False)
    exact = nn.Linear(1024, 1024).requires_grad_(False)
    trainable = nn.Linear(1024, 1024)
    model = nn.ModuleList([small, exact, trainable])
    MemoryManager.attach(model, transport.device)
    assert small.weight.nbytes + small.bias.nbytes == mm.PREFETCH_MIN_BYTES
    for name in ("ahead_forward", "ahead_backward"):
        assert getattr(exact._layer_memory_manager, name) is not None
        assert getattr(small._layer_memory_manager, name) is None
        assert getattr(trainable._layer_memory_manager, name) is None


def test_default_is_single_pinned_dma_without_lookahead(transport, monkeypatch):
    model = nn.Sequential(nn.Linear(32, 32).requires_grad_(False))
    convert_linear_to_ostris(model[0], get_ostris_quantizer("dynamic_fp8"))
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    # Default enables large-weight lookahead (proven faster on 350W H3 & Krea);
    # explicit AITK_OFFLOAD_PREFETCH=0 restores single-layer demand staging.
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "0")
    MemoryManager.attach(model, transport.device)
    layer = model[0]._layer_memory_manager
    assert layer.packed.is_pinned() and layer.ahead_forward is layer.ahead_backward is None
    model(torch.ones(1, 32, requires_grad=True)).sum().backward()
    xfer = mm._DEVICE_STATE[transport.device]["transfer_stream"]
    assert [pinned for stream, pinned, _ in transport.reads if stream is xfer] == [True, True]


def test_default_enables_large_weight_prefetch(transport, monkeypatch):
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(2)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    monkeypatch.delenv("AITK_OFFLOAD_PREFETCH", raising=False)
    MemoryManager.attach(model, transport.device)
    layer = model[0]._layer_memory_manager
    assert layer.packed.is_pinned() and layer.ahead_forward is not None and layer.ahead_backward is not None


@pytest.mark.parametrize("mode,depth", [("0", 1), ("auto", 2), ("1", 2)])
def test_convrot_pool_delayed_backward_and_higher_order(transport, monkeypatch, mode, depth):
    from toolkit.util import convrot_quant as cr
    monkeypatch.setattr(cr, "_int8_gemm_supported", lambda device: True)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", mode)
    torch.manual_seed(621)
    model = nn.Sequential(*(nn.Linear(i, o).requires_grad_(False) for i, o in
                            ((32, 64), (64, 32), (32, 32), (32, 32))))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("convrot8"))
    ref = deepcopy(model)
    MemoryManager.attach(model, transport.device)
    pool = model._memory_manager.slab_ring
    assert len(transport.slots) == pool.depth == depth
    assert all(s.nbytes == max(l._layer_memory_manager.packed.nbytes for l in model) for s in pool.slots)
    x = torch.randn(19, 32, requires_grad=True)
    host = {l._layer_memory_manager.packed.untyped_storage()._cdata for l in model}
    saved = []

    def pack(t):
        saved.append(t.untyped_storage()._cdata)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        a, b = model(x), model(-x)
    assert saved and set(saved) == host
    reader = torch.cuda.Stream()
    with torch.cuda.stream(reader):
        dx = torch.autograd.grad(b.sum() + a.sum(), x, retain_graph=True)[0]
    assert torch.equal(dx, torch.autograd.grad(ref(x).sum() + ref(-x).sum(), x)[0])
    transfer = model._memory_manager.state["transfer_stream"]
    assert sum(s is transfer for s, _, _ in transport.reads) == 4 * len(model)
    assert (reader, transfer) in transport.waits and (transfer, reader) in transport.waits
    g = torch.randn_like(a, requires_grad=True)
    first = torch.autograd.grad(a, x, g, create_graph=True)[0]
    model(x)  # overwrite every forward slot before differentiating dX
    second = torch.autograd.grad(first.sum(), g)[0]
    expected = torch.autograd.grad(ref(x), x, g, create_graph=True)[0]
    torch.testing.assert_close(second, torch.autograd.grad(expected.sum(), g)[0], rtol=0, atol=0)
    assert len(transport.slots) == depth


def test_auto_pool_oom_uses_single_demand_slot(transport, monkeypatch):
    allocate = torch.empty
    def tight(*args, **kwargs):
        if kwargs.get("device") == transport.device and transport.slots:
            raise torch.OutOfMemoryError("second fixed slot")
        return allocate(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", tight)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    with pytest.warns(RuntimeWarning, match="reserved 1 slots"):
        MemoryManager.attach(model, transport.device)
    assert model._memory_manager.slab_ring.depth == 1
    assert all(l._layer_memory_manager.ahead_forward is None for l in model)
    x = torch.randn(3, 32, requires_grad=True)
    model(x).sum().backward()
    assert torch.isfinite(x.grad).all() and len(transport.slots) == 1


@pytest.mark.parametrize("mode,depth", [("auto", 1), ("1", 2)])
def test_live_allocator_retry_and_detach(transport, monkeypatch, mode, depth):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", mode)
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    stats = {"num_alloc_retries": 8}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda *_: stats)
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    pool = model._memory_manager.slab_ring
    x = torch.randn(3, 32, requires_grad=True)
    expected = model(x)
    sync_grad_transfers()
    assert pool.depth == 2
    stats["num_alloc_retries"] += 1
    sync_grad_transfers()
    assert pool.depth == len(pool.slots) == depth
    actual = model(x)
    assert torch.equal(actual, expected)
    assert torch.equal(torch.autograd.grad(actual.sum(), x)[0], torch.autograd.grad(expected.sum(), x)[0])
    MemoryManager.detach(model)
    assert not pool.slots and not pool.values and pool.pending is None


def test_prediction_survives_interleaved_demand_slot(transport, monkeypatch):
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1)
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    host = model[1].weight_fp8
    x = torch.randn(3, 32)
    model[0](x)  # predict layer 1 into slot B
    layer = model[0]._layer_memory_manager
    pool = layer.slab_ring
    with pool.demand(layer.copy_slab, (layer.packed,), x.dtype, False, transport.compute):
        pass  # occupy slot A, leaving cursor at B again
    expected = nn.functional.linear(x, model[1].weight, model[1].bias)
    assert torch.equal(model[1](x), expected)
    assert model[1].weight_fp8 is host


def test_pageable_replacement_fails_before_dma_when_pin_unavailable(transport, monkeypatch):
    model = nn.Sequential(nn.Linear(32, 32).requires_grad_(False))
    convert_linear_to_ostris(model[0], get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    model[0].weight_scale = model[0].weight_scale.clone()
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda t: t)
    with pytest.raises(RuntimeError, match="requires pinned CPU memory"):
        model(torch.ones(1, 32))
    xfer = mm._DEVICE_STATE[transport.device]["transfer_stream"]
    assert all(ok for stream, ok, _ in transport.reads if stream is xfer)


def test_pack_allocation_falls_back_to_individually_pinned_dma(transport, monkeypatch):
    model = nn.Sequential(nn.Linear(32, 32).requires_grad_(False))
    convert_linear_to_ostris(model[0], get_ostris_quantizer("convrot8"))
    allocate = torch.empty

    def no_slab(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise torch.OutOfMemoryError("no contiguous slab")
        return allocate(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", no_slab)
    with pytest.warns(RuntimeWarning, match="individual pinned copies"):
        MemoryManager.attach(model, transport.device)
    assert model[0]._layer_memory_manager.packed is None
    assert all(t.is_pinned() for t in (*model[0].buffers(), model[0].bias))
    model(torch.ones(1, 32))
    xfer = mm._DEVICE_STATE[transport.device]["transfer_stream"]
    assert [ok for stream, ok, _ in transport.reads if stream is xfer] == [True] * 3


def test_phase_branch_oom_and_weight_replacement(transport, monkeypatch):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 64)  # real boundary tested separately
    class Conditional(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.c = [nn.Linear(4, 4) for _ in range(3)]
            self.cut = False
            self.fail = False

        def forward(self, x):
            x = self.a(x)
            if self.fail:
                raise torch.OutOfMemoryError("current op")
            if self.training and not self.cut:
                x = self.b(x)
            return self.c(x)

    model = Conditional().requires_grad_(False)
    MemoryManager.attach(model, transport.device)
    x = torch.randn(1, 4)
    expected = model(x)
    ring = mm._DEVICE_STATE[transport.device]["forward"]
    b = model.b._layer_memory_manager
    materialize = b.materialize
    attempts = []
    def oom_once(*args):
        if not attempts:
            attempts.append(True)
            raise torch.OutOfMemoryError("speculative")
        return materialize(*args)
    monkeypatch.setattr(b.ahead_forward, "copy", oom_once)
    assert torch.equal(model(x), expected) and attempts
    model.fail = True
    with pytest.raises(torch.OutOfMemoryError, match="current op"):
        model(x)
    # An abandoned copy is evictable. The next step boundary discards its ticket.
    sync_grad_transfers()
    assert ring.pending is None and len(ring.values) == 4
    model.fail, model.cut = False, True
    assert torch.equal(model(x), model.c(model.a(x)))
    model.eval()
    with torch.no_grad():
        assert torch.equal(model(x), model.c(model.a(x)))
    assert ring.pending is None
    model.train()
    model.cut = False
    model(x)
    # Replace the predicted weight after its prefetch, before consumption.
    handle = model.b.register_forward_pre_hook(lambda m, _: setattr(m, "weight", nn.Parameter(m.weight.detach() + 2)))
    actual = model(x)
    handle.remove()
    assert torch.equal(actual, model.c(model.b(model.a(x))))
    assert not torch.equal(actual, expected)


def test_reference_cache_toggle_full_provenance_and_values(tmp_path, monkeypatch, capsys):
    from test_dpo_validation import _PolicyTrainer, _paired_cache
    trainer = _PolicyTrainer(tmp_path)
    cfg = trainer.train_config.validation_config
    cfg.seed, cfg.datasets, cfg.max_batches = 8, [{"folder_path": "first"}], 2
    trainer.model_config = SimpleNamespace(name_or_path="base", qtype="dynamic_fp8", quantize=True)
    batch = _paired_cache(tmp_path)
    trainer._validation_cache = {"paired": True, "native_batches": [batch]}
    draws = []
    def predict(noisy, timesteps, conditioning):
        draws.append(trainer.network.is_active)
        base = trainer.sd.unet.dummy + torch.rand_like(noisy)
        return base + int(trainer.network.is_active)
    trainer.predict_noise = predict

    def run():
        draws.clear()
        validation.validate(trainer)
        line = capsys.readouterr().out.strip().splitlines()[-1]
        count = len(cfg.validation_sigmas)
        assert re.fullmatch(rf"\[val\] step=17 dpo_ref_cache_hits={count-draws.count(False)}/{count} wall_s=\d+\.\d{{2}}", line)
        metrics = dict(trainer.additional_logs)
        with (tmp_path / "validation.jsonl").open() as f:
            raw = json.loads(f.readlines()[-1])["raw_metrics"]
        return metrics, raw, draws.count(False), draws.count(True)

    monkeypatch.setenv("AITK_DPO_VAL_REF_CACHE", "0")
    baseline = run()
    assert run() == baseline and "reference_errors" not in batch
    monkeypatch.setenv("AITK_DPO_VAL_REF_CACHE", "1")
    assert run() == baseline
    warm = run()
    assert warm[:2] == baseline[:2] and warm[2:] == (0, 2)
    assert all(t.device.type == "cpu" and t.shape == (4,) for t in batch["reference_errors"].values())
    for mutate in (lambda: setattr(cfg, "seed", 17), lambda: cfg.datasets[0].update(folder_path="second"),
                   lambda: setattr(cfg, "max_batches", 1), lambda: setattr(trainer.model_config, "qtype", "float8"),
                   lambda: setattr(trainer.model_config, "name_or_path", "next"),
                   lambda: setattr(trainer, "_merged_base_generation", 1),
                   lambda: batch["latents"].add_(1), lambda: batch["embeds"]["text_embeds"][0].add_(1),
                   lambda: cfg.validation_sigmas.append(.9)):
        mutate()
        n = len(cfg.validation_sigmas)
        fresh = run()
        assert fresh[2:] == (n, n)
        assert run() == (*fresh[:2], 0, n)
    monkeypatch.setenv("AITK_DPO_VAL_REF_CACHE", "0")
    assert run() == fresh


def test_resident_moss_fp8_dpo_reuses_warm_graphs_after_fused_step(monkeypatch, tmp_path):
    from torch._dynamo.backends.registry import lookup_backend
    from test_moss_dpo_training import _make_model, _make_network, _make_trainer, _make_latent_batch
    from toolkit import regional_compile
    from toolkit.diffusion_dpo import train_dpo_accumulation
    from toolkit.util.quantize import quantize_module

    model, base = _make_model()
    model.model_config.quantize = model.model_config.compile = model.model_config.block_compile = True
    model.model_config.layer_offloading = False
    model.model_config.qtype = "dynamic_fp8"
    quantize_module(base.requires_grad_(False), "dynamic_fp8", device="cpu",
                    exclude=model.get_quantization_exclude_modules())
    assert any(getattr(m, "is_ostris_quantized", False) for m in base.layers.modules())
    network, config = _make_network(model, base)
    trainer = _make_trainer(model, base, network, config)
    params = [p for p in network.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=.003, fused=True)
    batch = _make_latent_batch()
    def step():
        optimizer.zero_grad(set_to_none=True)
        torch.manual_seed(12)
        loss = train_dpo_accumulation(trainer, batch, 1.)
        return loss.clone(), [None if p.grad is None else p.grad.clone() for p in params]

    def compare(actual, expected):
        torch.testing.assert_close(actual[0], expected[0])
        for g, ref in zip(actual[1], expected[1]):
            if ref is None:
                assert g is None
            else:
                torch.testing.assert_close(g, ref, atol=1e-6, rtol=1e-5)

    eager = step()
    aot = lookup_backend("aot_eager")
    graphs = []
    def count(gm, inputs):
        graphs.append(gm)
        return aot(gm, inputs)
    monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: count)
    torch.compiler.reset()
    try:
        installed = regional_compile.compile_transformer_blocks(base, model.get_transformer_block_names(), mode="default",
                                                               dynamic=True, fullgraph=False)
        assert len(installed) == len(base.layers)
        compare(step(), eager)
        warm = len(graphs)
        assert warm >= 1
        optimizer.step()
        with torch.compiler.set_stance("fail_on_recompile"):
            updated = step()
            compare(step(), updated)
        assert len(graphs) == warm and not torch.equal(eager[0], updated[0])
        for block, original in installed:
            block.forward = original
        compare(updated, step())

        trainer.train_config.validation_config = SimpleNamespace(validation_sigmas=[.3, .7], seed=43)
        trainer._validation_cache = dict(paired=True, native_batches=[dict(
            latents=torch.cat((batch.latents, batch.rejected_latents)), noise=torch.randn_like(batch.latents),
            embeds=batch.prompt_embeds, chosen_image_ids=["first", "second"])])
        trainer.save_root, trainer.step_num = str(tmp_path), 1
        calls = []
        predict = trainer.predict_noise
        def counted(*args):
            calls.append(network.is_active)
            return predict(*args)
        trainer.predict_noise = counted
        validation.validate(trainer)
        assert calls.count(False) == 2
        optimizer.step()
        calls.clear()
        validation.validate(trainer)
        assert calls == [True, True]
        cached = dict(trainer.additional_logs)
        monkeypatch.setenv("AITK_DPO_VAL_REF_CACHE", "0")
        validation.validate(trainer)
        assert trainer.additional_logs == cached
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize("abort", [False, True])
def test_partial_or_failed_backward_cancels_prediction(transport, monkeypatch, abort):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 64)
    layers = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4))
    layers.requires_grad_(False)
    MemoryManager.attach(layers, transport.device)
    cut = []
    def capture(_module, _inputs, out):
        cut.append(out)
    handle = layers[1].register_forward_hook(capture)
    out = layers(torch.randn(2, 4, requires_grad=True))
    handle.remove()
    if abort:
        def fail(_):
            raise torch.OutOfMemoryError("another node failed")
        cut[0].register_hook(fail)
        with pytest.raises(torch.OutOfMemoryError):
            out.sum().backward()
    else:
        torch.autograd.grad(out.sum(), cut)
    sync_grad_transfers()
    assert mm._DEVICE_STATE[transport.device]["backward"].pending is None
    layers(torch.randn(2, 4, requires_grad=True)).sum().backward()


def test_checkpointed_lora_gradients_with_large_base_predictions(transport, monkeypatch):
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 256)
    from toolkit.lora_special import LoRAModule
    class Network(nn.Module):
        is_lorm = is_merged_in = False
        is_active = True
        network_type = "lora"
        _multiplier = 1
        torch_multiplier = torch.ones(1)
        network_config = SimpleNamespace(compute_dtype=None, layer_offloading=True)

    def run(prefetch):
        torch.manual_seed(199)
        monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", str(int(prefetch)))
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8)).requires_grad_(False)
        network = Network()
        MemoryManager.attach(model, transport.device)
        for i, layer in enumerate(model):
            adapter = LoRAModule(str(i), layer, network=network, lora_dim=2, alpha=2)
            nn.init.normal_(adapter.lora_up.weight)
            network.add_module(str(i), adapter)
            adapter.apply_to()
        MemoryManager.attach(network, transport.device)
        for _ in range(4):
            x = torch.randn(2, 8, requires_grad=True)
            checkpoint(model, x, use_reentrant=False).square().mean().backward()
        sync_grad_transfers()
        assert not model._forward_hooks and not network._forward_hooks
        assert all((layer._layer_memory_manager.ahead_forward is not None) == prefetch for layer in model)
        grads = [p.grad.clone() for p in network.parameters() if p.requires_grad]
        assert grads and all(g.norm() > 0 for g in grads)
        return grads
    baseline, actual = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(actual, baseline))


def test_fixed_32_batches_three_sigmas_skip_96_references(tmp_path, capsys, monkeypatch):
    times = iter([0.0, 2.375, 3.0, 4.25, 5.0, 6.5])
    monkeypatch.setattr(validation, "perf_counter", lambda: next(times))
    from test_dpo_validation import _PolicyTrainer, _paired_cache
    trainer = _PolicyTrainer(tmp_path)
    trainer.train_config.validation_config.validation_sigmas = [.25, .5, .75]
    trainer._validation_cache = dict(paired=True, native_batches=[_paired_cache(tmp_path) for _ in range(32)])
    calls = []
    predict = trainer.predict_noise
    def counted(*args):
        calls.append(trainer.network.is_active)
        return predict(*args)
    trainer.predict_noise = counted
    validation.validate(trainer)
    assert capsys.readouterr().out.splitlines().count("[val] step=17 dpo_ref_cache_hits=0/96 wall_s=2.38") == 1
    assert calls.count(False) == calls.count(True) == 96
    cold = dict(trainer.additional_logs)
    calls.clear()
    validation.validate(trainer)
    assert capsys.readouterr().out.splitlines().count("[val] step=17 dpo_ref_cache_hits=96/96 wall_s=1.25") == 1
    assert calls == [True] * 96
    assert trainer.additional_logs == cold
    trainer._validation_cache["native_batches"][9]["latents"].add_(1)
    calls.clear()
    validation.validate(trainer)
    assert capsys.readouterr().out.splitlines().count("[val] step=17 dpo_ref_cache_hits=93/96 wall_s=1.50") == 1
    assert calls.count(False) == 3 and calls.count(True) == 96


def test_disk_dataset_changes_rebuild_fixed_inputs(tmp_path, monkeypatch):
    from test_dpo_validation import _PolicyTrainer, _paired_cache
    trainer = _PolicyTrainer(tmp_path)
    cfg = trainer.train_config.validation_config
    root = tmp_path / "chosen"
    root.mkdir()
    caption = root / "sample.txt"
    caption.write_text("old", encoding="utf8")
    cfg.datasets, cfg.seed, cfg.max_batches = [{"folder_path": str(root)}], 1, 1
    setups = []
    def setup(trainer):
        batch = _paired_cache(tmp_path)
        batch["latents"].fill_(len(caption.read_bytes()))
        trainer._validation_cache = dict(paired=True, native_batches=[batch],
                                         setup_revision=validation._setup_revision(cfg))
        setups.append(True)
    monkeypatch.setattr(validation, "setup", setup)
    setup(trainer)
    validation.validate(trainer)
    validation.validate(trainer)
    assert len(setups) == 1
    caption.write_text("changed caption", encoding="utf8")
    validation.validate(trainer)
    assert len(setups) == 2
    assert trainer._validation_cache["native_batches"][0]["latents"].min() == len(caption.read_bytes())


def test_fp8_reverse_hits_and_replaced_pageable_scale(transport, monkeypatch):
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 1024)
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for i in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    hits = []
    stage = mm._WeightRing.lookahead
    @contextmanager
    def probe(ring, copy, sources, dtype, backward, compute, entry=None):
        if backward:
            hits.append(entry is not None and ring.pending is entry)
        with stage(ring, copy, sources, dtype, backward, compute, entry) as slot:
            yield slot
    monkeypatch.setattr(mm._WeightRing, "lookahead", probe)
    MemoryManager.attach(model, transport.device)
    sample = torch.randn(3, 32, requires_grad=True)
    initial = model(sample)
    initial.sum().backward()
    assert hits == [False, True, True]
    def replace_scale(layer, args):
        layer.weight_scale = layer.weight_scale * 2
    handle = model[1].register_forward_pre_hook(replace_scale)
    transport.reads.clear()
    actual = model(sample)
    handle.remove()
    with torch.no_grad():
        expected = sample
        for layer in model:
            expected = nn.functional.linear(expected, layer.weight, layer.bias)
    assert torch.equal(actual, expected) and not torch.equal(actual, initial)
    assert model[1]._layer_memory_manager.packed is None
    assert model[1].weight_scale.is_pinned()
    ts = mm._DEVICE_STATE[transport.device]["transfer_stream"]
    assert all(pinned for stream, pinned, _ in transport.reads if stream is ts)


def test_pageable_shared_view_keeps_alias_and_stages_only_pinned_dma(transport):
    model = nn.Sequential(nn.Linear(32, 32).requires_grad_(False))
    convert_linear_to_ostris(model[0], get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    scale = model[0].weight_scale.clone()
    # Distinct registered tensor identities with the same underlying bytes.
    model.register_buffer("shared_scale", scale.detach())
    model[0].weight_scale = scale
    x = torch.ones(1, 32)
    before = model(x)
    model.shared_scale.mul_(2)
    after = model(x)
    assert model[0].weight_scale.data_ptr() == model.shared_scale.data_ptr()
    assert not torch.equal(before, after)
    assert torch.equal(after, nn.functional.linear(x, model[0].weight, model[0].bias))
    transfer = model._memory_manager.state["transfer_stream"]
    assert all(ok for stream, ok, _ in transport.reads if stream is transfer)


def test_model_plans_and_detach_are_isolated_on_shared_device(transport, monkeypatch):
    from collections import defaultdict
    from weakref import WeakSet
    monkeypatch.setattr(MemoryManager, "_cuda_managers", defaultdict(WeakSet))
    monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", "1")
    monkeypatch.setattr(mm, "PREFETCH_MIN_BYTES", 64)
    first, second = [nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)).requires_grad_(False) for _ in range(2)]
    for model in (first, second):
        MemoryManager.attach(model, transport.device)
    x = torch.randn(3, 4, requires_grad=True)
    for model in (first, second, first):
        model(x)
        entries = model[0]._layer_memory_manager.ahead_forward.plan
        assert [e.copy.__self__.module for e in entries[:-1]] == list(model)
    state = mm._DEVICE_STATE[transport.device]
    out = second(x)
    MemoryManager.detach(first)
    assert mm._DEVICE_STATE[transport.device] is state
    out.sum().backward()
    assert torch.equal(second(x), out)
    MemoryManager.detach(second)
    assert transport.device not in mm._DEVICE_STATE
