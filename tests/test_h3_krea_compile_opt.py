"""Tiny real blocks, real Dynamo/AOT and the layer manager's CPU path."""
import json
import os
from fnmatch import fnmatchcase
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from extensions_built_in.diffusion_models.krea2.src import mmdit as krea
from extensions_built_in.diffusion_models.minimax_h3.src import transformer as h3
from test_activation_offload import build as build_h3, make_inputs
from toolkit.config_modules import TrainConfig
from toolkit.lora_special import LoRAModule
from toolkit.memory_management.manager import MemoryManager
from toolkit import regional_compile
from toolkit.regional_compile import compile_block, regional_backend
from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer


def model_and_inputs(family, layers=6):
    torch.manual_seed(739)
    if family == "h3":
        model = build_h3(num_layers=layers, adaln_t_table_size=16, time_embed_dim=8)
        model.adaln_t_table.normal_(std=.1)
        model.set_fused_pointwise(True)

        def inputs(length):
            return make_inputs(model.params, video=length, audio=length // 3)
    else:
        config = krea.SingleMMDiTConfig(features=16, tdim=8, txtdim=16, heads=1, multiplier=2,
                                         layers=layers, patch=1, channels=4, txtheads=1, txtkvheads=1)
        model = krea.SingleStreamDiT(config)
        model.enable_gradient_checkpointing()

        def inputs(length):
            g = torch.Generator().manual_seed(812)
            mask = torch.ones(1, length + 2, dtype=torch.bool)
            mask[:, 1] = False
            return dict(img=torch.randn(1, length, 4, generator=g),
                        context=torch.randn(1, 2, 1, 16, generator=g), t=torch.ones(1),
                        pos=torch.randn(1, length + 2, 3, generator=g), mask=mask)
    return model, inputs


def forward_backward(model, inputs, adapters=()):
    x = inputs.get("hidden_states", inputs.get("img"))
    x = x.detach().requires_grad_()
    inputs = dict(inputs, **{"hidden_states" if "hidden_states" in inputs else "img": x})
    outputs = model(**inputs)
    if isinstance(outputs, torch.Tensor):
        outputs = (outputs,)
    params = [p for module in (model, *adapters) for p in module.parameters() if p.requires_grad]
    grads = torch.autograd.grad(sum(y.square().mean() for y in outputs), (x, *params))
    assert all(torch.isfinite(g).all() for g in grads)
    return tuple(y.detach() for y in outputs), grads


@pytest.mark.parametrize("setting,indices", [(1, range(6)), (2, [0, 2, 4]), (3, [0, 3]),
                                             ("2/3", [0, 2, 3, 5])])
@pytest.mark.parametrize("family", ["h3", "krea"])
def test_checkpoint_outputs_gradients_and_selected_blocks(family, setting, indices, monkeypatch):
    model, inputs = model_and_inputs(family)
    data = inputs(12)
    reference = forward_backward(model, data)
    module = h3 if family == "h3" else krea
    real_checkpoint = module.checkpoint
    selected = []

    def record(block, *args, **kwargs):
        if block in model.blocks:
            selected.append(list(model.blocks).index(block))
        return real_checkpoint(block, *args, **kwargs)

    monkeypatch.setattr(module, "checkpoint", record)
    model.checkpoint_every_n = TrainConfig(checkpoint_every_n=setting).checkpoint_every_n
    torch.testing.assert_close(forward_backward(model, data), reference)
    assert selected == list(indices)


@pytest.mark.parametrize("setting", [True, 0, -1, "0/3", "3/2", "2/0", "two", 0.5])
def test_invalid_schedule(setting):
    with pytest.raises(ValueError, match="checkpoint_every_n"):
        TrainConfig(checkpoint_every_n=setting)


class Network:
    is_active = True
    is_lorm = is_merged_in = False
    network_type = "lora"
    _multiplier = 1
    torch_multiplier = torch.ones(1)
    _uniform_multiplier = 1.0
    _uniform_multiplier_src = torch_multiplier
    network_config = SimpleNamespace(compute_dtype="bf16", layer_offloading=False)


@pytest.mark.parametrize("family,larger", [("h3", 36), ("krea", 270)])
def test_resident_convrot_regions_share_dynamic_graph(family, larger, monkeypatch):
    from functorch.compile import make_boxed_func
    from torch._inductor import compile_fx

    model, inputs = model_and_inputs(family, layers=16)
    quantizer = get_ostris_quantizer("convrot8")
    excluded = model.get_quantization_exclude_modules()
    for name, layer in model.named_modules():
        if isinstance(layer, nn.Linear) and not any(fnmatchcase(name, pattern) for pattern in excluded):
            convert_linear_to_ostris(layer, quantizer)
    MemoryManager.attach(model, torch.device("cpu"), offload_percent=0.5,
                         ignore_modules=model.get_offload_ignore_modules() or [])
    managed = [any(hasattr(child, "_layer_memory_manager") for child in b.modules()) for b in model.blocks]
    assert any(managed) and managed.count(False) >= 2
    network = Network()
    adapters = []
    for block in model.blocks:
        layer = block.attn.qkv_proj if family == "h3" else block.attn.wq
        assert layer.is_ostris_quantized
        adapter = LoRAModule("test", layer, network=network, lora_dim=4, alpha=4 if family == "h3" else 8)
        nn.init.normal_(adapter.lora_up.weight, std=.02)
        adapter.apply_to()
        adapters.append(adapter)
    paged_index = next(i for i, a in enumerate(adapters)
                       if hasattr(a.org_module[0], "_layer_memory_manager") and i % 3 == 0)
    visits = []
    adapters[paged_index].org_module[0].register_forward_pre_hook(lambda *_: visits.append(paged_index))
    data = [inputs(length) for length in (12, larger)]
    expected = [forward_backward(model, item, adapters) for item in data]
    partitions = []
    native_lower = compile_fx.compile_fx_inner

    def lower(graph, args, **kwargs):
        partitions.append("backward" if kwargs.get("is_backward") else "forward")
        if os.getenv("AITK_TEST_NATIVE_INDUCTOR") == "1":
            return native_lower(graph, args, **kwargs)
        return make_boxed_func(graph.forward)

    monkeypatch.setattr(compile_fx, "compile_fx_inner", lower)
    fallback = []
    backend = regional_backend("default", fallback.append)
    graphs = []

    def counted(graph, examples):
        graphs.append(graph)
        return backend(graph, examples)

    torch.compiler.reset()
    try:
        model.checkpoint_every_n = "2/3"
        monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: counted)
        original = [block.forward for block in model.blocks]
        installed = regional_compile.compile_transformer_blocks(
            model, model.get_transformer_block_names(), mode="default", dynamic=True, fullgraph=True)
        assert [b for b, _ in installed] == [b for b, paged in zip(model.blocks, managed) if not paged]
        for block, forward, paged in zip(model.blocks, original, managed):
            assert (block.forward == forward) == paged
        counts = []
        for shape in (0, 1, 0):
            visits.clear()
            torch.testing.assert_close(forward_backward(model, data[shape], adapters), expected[shape],
                                       rtol=2e-4, atol=2e-5)
            assert not fallback, [str(e) for e in fallback]
            assert visits == [paged_index, paged_index]  # forward and checkpoint replay
            counts.append(len(graphs))
        print(f"{family}: {managed.count(False)} resident blocks, cumulative full graphs {counts}")
        assert counts[0] <= 2 and counts == [counts[0]] * 3
        assert set(partitions) == {"forward", "backward"}
    finally:
        torch.compiler.reset()


def test_checkpoint_partition_fallback_can_recompute(monkeypatch):
    from torch._inductor import compile_fx
    from torch.utils.checkpoint import checkpoint

    def fail(*args, **kwargs):
        raise RuntimeError("injected lowering failure")

    monkeypatch.setattr(compile_fx, "compile_fx_inner", fail)
    failures = []
    block = nn.Sequential(nn.Linear(8, 8), nn.Sigmoid())
    x = torch.randn(3, 8, requires_grad=True)
    targets = (x, *block.parameters())
    ref = torch.autograd.grad(block(x).sum(), targets)
    assert compile_block(block, "test", mode="default", dynamic=True, fullgraph=True,
                         backend=regional_backend("default", failures.append))
    result = torch.autograd.grad(checkpoint(block, x, use_reentrant=False).sum(), targets)
    torch.testing.assert_close(result, ref)
    assert failures and all("injected" in str(e) for e in failures)


def test_imported_convrot8_custom_op_and_backward(monkeypatch):
    from toolkit.util import convrot_quant
    from toolkit.util.comfy_quant_import import import_comfy_quantized_layers

    # Use the same packed state importer as Comfy checkpoints. Exercise the
    # registered STE and its AOT gradient using ATen's CPU int8 matmul.
    model = nn.Sequential(nn.Linear(64, 32, bias=False))
    marker = json.dumps(dict(format="int8_tensorwise", convrot=True, convrot_groupsize=16))
    state = {"0.comfy_quant": torch.tensor(list(marker.encode()), dtype=torch.uint8),
             "0.weight": torch.randint(-127, 128, (32, 64), dtype=torch.int8),
             "0.weight_scale": torch.rand(32) * .03}
    remaining, converted = import_comfy_quantized_layers(model, state, orig_dtype=torch.float32)
    assert not remaining and converted == 1
    monkeypatch.setattr(convrot_quant, "_int8_gemm_supported", lambda device: True)
    from torch._dynamo.backends.registry import lookup_backend
    aot = lookup_backend("aot_eager")
    graphs = []

    def backend(gm, examples):
        graphs.append(gm)
        return aot(gm, examples)

    original = model.forward
    assert compile_block(model, "imported", mode="default", dynamic=True, fullgraph=True, backend=backend)
    for rows in (37, 91, 37):
        x = torch.randn(rows, 64, requires_grad=True)
        expected, actual = original(x), model(x)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual.sum(), x), torch.autograd.grad(expected.sum(), x))
    assert len(graphs) == 1
    assert any(node.target == torch.ops.ostris.convrot_int8_linear_ste.default for node in graphs[0].graph.nodes)


def test_krea_selective_checkpoint_preserves_reference_cache():
    model, inputs = model_and_inputs("krea", layers=3)
    model.checkpoint_every_n = 2
    data = inputs(5)
    capture = []
    model(**data, reflen=1, isolate_refs=True, ref_kv_capture=capture).sum().backward()
    assert len(capture) == len(model.blocks)
    cache = [(k.detach(), v.detach()) for k, v in capture], data["mask"][:, -1:]
    reuse = dict(inputs(4), ref_kv_cache=cache)
    model.disable_gradient_checkpointing()
    expected = forward_backward(model, reuse)
    model.enable_gradient_checkpointing()
    torch.testing.assert_close(forward_backward(model, reuse), expected)


def test_paged_convrot_releases_slot_on_checkpoint_early_stop(monkeypatch):
    from torch.utils.checkpoint import checkpoint
    from toolkit.memory_management import manager_modules as mm

    layer = nn.Linear(64, 32, bias=False)
    convert_linear_to_ostris(layer, get_ostris_quantizer("convrot8"))
    MemoryManager.attach(layer, torch.device("cpu"))
    manager = layer._layer_memory_manager
    host = layer.cr8_qdata
    # Exercise the manager's actual swap/finally with CPU copies standing in
    # for H2D and event spies standing in for CUDA streams.
    device = torch.device("cuda:0")
    manager.manager.process_device = device
    transfer, compute = Mock(), Mock()
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    manager.forward_ring = mm._WeightRing(4, transfer)
    manager.stage_forward = manager.forward_ring.demand
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: compute)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    real_to = torch.Tensor.to

    def copy_to(tensor, *args, **kwargs):
        if args and isinstance(args[0], torch.device) and args[0] == device:
            return tensor.clone()
        return real_to(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", copy_to)
    original = manager._original_forward
    entered, returned, released = [], [], []

    def observe(x):
        entered.append(layer.cr8_qdata is not host)
        out = original(x)
        returned.append(True)
        return out

    manager._original_forward = observe
    for event in manager.forward_ring.free:
        event.record.side_effect = lambda stream: released.append(layer.cr8_qdata is host)
    x = torch.randn(7, 64, requires_grad=True)
    checkpoint(layer, x, use_reentrant=False).sum().backward()
    assert entered == [True, True] and returned == [True]  # real non-reentrant early stop
    assert released == [True, True]
    assert sum(e.record.call_count for e in manager.forward_ring.ready) == 2
    assert transfer.wait_event.call_count == compute.wait_event.call_count == 2
    assert layer.cr8_qdata is host and not hasattr(manager, "staged_cpu_buffers")
