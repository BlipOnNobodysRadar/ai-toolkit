"""CPU contracts for stream ownership, quantized DMA, DPO provenance and resident compile."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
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
    waits, reads, pins, calls = [], [], {}, []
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

        def record(self):
            self.writer = current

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

    empty, to = torch.empty, torch.Tensor.to
    def allocate(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        result = empty(*args, **kwargs)
        return pin(result) if pinned else result

    def copy(t, *args, **kwargs):
        if args and args[0] == cuda:
            reads.append((current, t.is_pinned(), t.nbytes))
            return t.clone()
        return to(t, *args, **kwargs)

    enqueue = mm._PrefetchRing.enqueue
    def track(ring, layer, backward, sources, dtype, stream):
        calls.append((layer.module, backward))
        return enqueue(ring, layer, backward, sources, dtype, stream)

    compute = current
    monkeypatch.setattr(mm, "_DEVICE_STATE", {})
    # The registry is shared by both manager files.
    from toolkit.memory_management import manager
    monkeypatch.setattr(manager, "_DEVICE_STATE", mm._DEVICE_STATE)
    monkeypatch.setattr(mm._PrefetchRing, "enqueue", track)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", stream_scope)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: current)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "empty", allocate)
    monkeypatch.setattr(torch.Tensor, "to", copy)
    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t.untyped_storage()._cdata in pins)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    return SimpleNamespace(device=cuda, compute=compute, waits=waits, reads=reads, calls=calls)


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
            ring = mm._DEVICE_STATE[device].get("prefetch")
            if enabled:
                assert ring.pending is None and len(ring.payload) == 2
                assert mm._ACTIVE_ORDER.get() is None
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
    model = nn.Sequential(*(nn.Linear(8, 8) for _ in range(4)))
    MemoryManager.attach(model, transport.device)
    x = torch.randn(2, 8, requires_grad=True)
    model(x).sum().backward()
    transport.calls.clear()
    arrivals = []
    use = mm._PrefetchRing.use
    @contextmanager
    def observe(ring, layer, backward, *args):
        arrivals.append((layer.module, backward, ring.pending is not None and ring.pending[0][:2] == (layer, backward)))
        with use(ring, layer, backward, *args) as result:
            yield result
    monkeypatch.setattr(mm._PrefetchRing, "use", observe)
    model(x).sum().backward()
    expected = [(m, False) for m in model] + [(m, True) for m in reversed(model)]
    assert transport.calls == expected
    assert [entry[:2] for entry in arrivals] == expected
    assert [hit for _, _, hit in arrivals] == [False, True, True, True] * 2
    state = mm._DEVICE_STATE[transport.device]
    assert state["prefetch"].payload == [None, None]
    # The warmed optimized path uses no additional legacy device-weight ring.
    assert not any(state["w_buffers"]) and not any(state["w_bwd_buffers"])


@pytest.mark.parametrize("qtype", ["convrot8", "dynamic_fp8"])
def test_quantized_pinning_dma_and_checkpoint_gradient(transport, monkeypatch, qtype):
    torch.manual_seed(31)
    original = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for _ in range(3)))
    for layer in original:
        convert_linear_to_ostris(layer, get_ostris_quantizer(qtype))
    sample = torch.randn(4, 32)
    def run(enabled):
        monkeypatch.setenv("AITK_OFFLOAD_PREFETCH", str(int(enabled)))
        model = deepcopy(original)
        MemoryManager.attach(model, transport.device)
        for layer in model:
            assert all(t.is_pinned() for t in (*layer.buffers(), layer.bias))
            assert (layer._layer_memory_manager.packed is not None) == enabled
        results = []
        for _ in range(2):
            x = sample.clone().requires_grad_()
            y = checkpoint(model, x, use_reentrant=False)
            results.append((y.detach(), torch.autograd.grad(y.sum(), x)[0]))
        transport.reads.clear()
        with torch.no_grad():
            model(sample)
        stream = mm._DEVICE_STATE[transport.device]["transfer_stream"]
        copies = [pin for s, pin, _ in transport.reads if s is stream]
        assert all(copies)
        expected_calls = len(model) if enabled else sum(len(list(m.buffers())) + 1 for m in model)
        assert len(copies) == expected_calls
        return results
    baseline, ahead = run(False), run(True)
    for a, b in zip(baseline, ahead):
        assert all(torch.equal(x, y) for x, y in zip(a, b))


def test_phase_branch_oom_and_weight_replacement(transport, monkeypatch):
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

    model = Conditional()
    MemoryManager.attach(model, transport.device)
    x = torch.randn(1, 4)
    expected = model(x)
    ring = mm._DEVICE_STATE[transport.device]["prefetch"]
    b = model.b._layer_memory_manager
    materialize = b.materialize
    attempts = []
    def oom_once(*args):
        if not attempts:
            attempts.append(True)
            raise torch.OutOfMemoryError("speculative")
        return materialize(*args)
    monkeypatch.setattr(b, "materialize", oom_once)
    assert torch.equal(model(x), expected) and attempts
    model.fail = True
    with pytest.raises(torch.OutOfMemoryError, match="current op"):
        model(x)
    assert ring.pending is None and ring.payload == [None, None]
    assert not model._memory_manager.order.plans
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


def test_reference_cache_toggle_full_provenance_and_values(tmp_path, monkeypatch):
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
def test_partial_or_failed_backward_cancels_prediction(transport, abort):
    layers = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(4, 4))
    MemoryManager.attach(layers, transport.device)
    cut = []
    def capture(_module, _inputs, out):
        cut.append(out)
    handle = layers[1].register_forward_hook(capture)
    out = layers(torch.randn(2, 4))
    handle.remove()
    if abort:
        def fail(_):
            raise torch.OutOfMemoryError("another node failed")
        cut[0].register_hook(fail)
        with pytest.raises(torch.OutOfMemoryError):
            out.sum().backward()
    else:
        torch.autograd.grad(out.sum(), cut)
    ring = mm._DEVICE_STATE[transport.device]["prefetch"]
    assert ring.pending is None and ring.payload == [None, None]
    layers(torch.randn(2, 4)).sum().backward()


def test_external_lora_factors_participate_in_base_order(transport, monkeypatch):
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
        if prefetch:
            trace = next(iter(model._memory_manager.order.plans.values()))
            assert [l.module for l, _ in trace] == [
                m for i, layer in enumerate(model) for m in (layer, network._modules[str(i)].lora_down,
                                                            network._modules[str(i)].lora_up)]
        grads = [p.grad.clone() for p in network.parameters() if p.requires_grad]
        assert grads and all(g.norm() > 0 for g in grads)
        return grads
    baseline, actual = run(False), run(True)
    assert all(torch.equal(a, b) for a, b in zip(actual, baseline))


def test_fixed_32_batches_three_sigmas_skip_96_references(tmp_path):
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
    assert calls.count(False) == calls.count(True) == 96
    cold = dict(trainer.additional_logs)
    calls.clear()
    validation.validate(trainer)
    assert calls == [True] * 96
    assert trainer.additional_logs == cold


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
    model = nn.Sequential(*(nn.Linear(32, 32).requires_grad_(False) for i in range(3)))
    for layer in model:
        convert_linear_to_ostris(layer, get_ostris_quantizer("dynamic_fp8"))
    MemoryManager.attach(model, transport.device)
    sample = torch.randn(3, 32, requires_grad=True)
    initial = model(sample)
    hits = []
    use = mm._PrefetchRing.use
    @contextmanager
    def probe(ring, layer, backward, *args):
        if backward:
            hits.append(ring.pending is not None and ring.pending[0][:2] == (layer, True))
        with use(ring, layer, backward, *args) as slot:
            yield slot
    monkeypatch.setattr(mm._PrefetchRing, "use", probe)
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
    ts = mm._DEVICE_STATE[transport.device]["transfer_stream"]
    assert all(pinned for stream, pinned, _ in transport.reads if stream is ts)


def test_model_plans_and_detach_are_isolated_on_shared_device(transport, monkeypatch):
    from collections import defaultdict
    from weakref import WeakSet
    monkeypatch.setattr(MemoryManager, "_cuda_managers", defaultdict(WeakSet))
    first, second = [nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4)) for _ in range(2)]
    for model in (first, second):
        MemoryManager.attach(model, transport.device)
    x = torch.randn(3, 4)
    for model in (first, second, first):
        model(x)
        trace = next(iter(model._memory_manager.order.plans.values()))
        assert [layer.module for layer, dtype in trace] == list(model)
    state = mm._DEVICE_STATE[transport.device]
    out = second(x)
    MemoryManager.detach(first)
    assert mm._DEVICE_STATE[transport.device] is state
    out.sum().backward()
    assert torch.equal(second(x), out)
    MemoryManager.detach(second)
    assert transport.device not in mm._DEVICE_STATE
