"""Regional compile uses the actual MOSS blocks and dynamic_fp8 CPU linear VJP."""
import copy
import os
import shutil

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from extensions_built_in.diffusion_models.moss_image.src import transformer as moss
from toolkit import regional_compile
from toolkit.util.quantize import quantize_module


def test_selective_checkpoint_exact_gradients_and_graph_reuse(monkeypatch):
    from torch._dynamo.backends.registry import lookup_backend

    torch.manual_seed(72)
    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=42))
    model.gradient_checkpointing = True
    compiled_graphs, checkpointed = [], []
    lower = lookup_backend("aot_eager")
    original = model._ckpt

    def backend(graph, inputs):
        compiled_graphs.append(graph)
        return lower(graph, inputs)

    def record(module, *args, **kwargs):
        if module in model.layers:
            checkpointed.append(list(model.layers).index(module))
        return original(module, *args, **kwargs)

    monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: backend)
    monkeypatch.setattr(model, "_ckpt", record)
    torch._dynamo.reset()
    try:
        regional_compile.compile_transformer_blocks(model, ["layers"], mode="default", dynamic=True, fullgraph=True)
        x = torch.randn(2, 8, 3, 5, requires_grad=True)
        ctx = torch.randn(2, 7, 16, requires_grad=True)
        differentiable = (x, ctx, *model.parameters())
        for ratio, expected in [(1., list(range(42))), (.5, list(range(0, 42, 2)))]:
            checkpointed.clear()
            model.checkpoint_blocks_ratio = ratio
            output = model(x, torch.ones(2), ctx)
            grads = torch.autograd.grad(output.square().sum(), differentiable, allow_unused=True)
            assert checkpointed == expected
            assert len(compiled_graphs) == 1
            if ratio == 1.:
                ref, ref_grads = output.detach(), grads
            else:
                assert torch.equal(output, ref)
                for actual, reference in zip(grads, ref_grads):
                    if reference is None:
                        assert actual is None
                    else:
                        assert torch.equal(actual, reference)
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("depth,compiler", [(2, "aot_eager"), (42, "aot_eager"), (2, "inductor"), (42, "inductor")])
def test_fullgraph_dynamic_fp8_short_long_short(depth, compiler, monkeypatch):
    from torch._dynamo.backends.registry import lookup_backend

    torch.manual_seed(39)
    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=depth))
    model.layers.requires_grad_(False)
    quantize_module(model.layers, "dynamic_fp8")
    assert all(hasattr(block.proj["qkv"], "weight_fp8") for block in model.layers)
    model.gradient_checkpointing = depth == 2
    for block in model.layers:
        block.fused_pointwise = True
    reference = copy.deepcopy(model)
    for block in reference.layers:
        block.fused_pointwise = False
    graphs = []
    if compiler == "inductor":
        if os.name == "nt" and shutil.which("cl") is None:
            pytest.skip("CPU Inductor requires the Visual Studio developer environment")
        lower = regional_compile.regional_backend("default", lambda error: pytest.fail(f"Inductor fallback: {error}"))
    else:
        lower = lookup_backend(compiler)

    def backend(graph, inputs):
        graphs.append(graph)
        return lower(graph, inputs)

    monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: backend)
    torch._dynamo.reset()
    try:
        compiled = regional_compile.compile_transformer_blocks(
            model, model.get_transformer_block_names(), mode="default", dynamic=True, fullgraph=True)
        assert len(compiled) == depth
        count = None
        for h, w, caption in [(3, 5, 7), (5, 7, 13), (3, 5, 7)]:
            x = torch.randn(2, 8, h, w, requires_grad=True)
            t, ctx = torch.tensor([900., 400.]), torch.randn(2, caption, 16)
            kw = dict(text_lengths=(caption, caption - 2))
            result, expected = model(x, t, ctx, **kw), reference(x, t, ctx, **kw)
            torch.testing.assert_close(result, expected)
            torch.testing.assert_close(torch.autograd.grad(result.sum(), x)[0],
                                       torch.autograd.grad(expected.sum(), x)[0])
            assert len(graphs) > 0
            if count is None:
                count = len(graphs)
            assert len(graphs) == count
        print(f"{compiler}: {depth} dynamic_fp8 blocks, {count} full graphs, 0 shape recompiles")
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("backend,first", [
    ("cudnn", SDPBackend.CUDNN_ATTENTION), ("flash", SDPBackend.FLASH_ATTENTION),
    ("auto", None), ("sdpa", None)])
def test_backend_selector_and_restricted_replay(monkeypatch, backend, first):
    monkeypatch.setenv("AITK_MOSS_ATTN_BACKEND", backend)
    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=2))
    assert (model.sdpa_priority[0] if model.sdpa_priority else None) == first
    model.gradient_checkpointing = True
    real = moss.F.scaled_dot_product_attention
    seen = []

    def spy(*args, **kw):
        seen.append(torch.nn.attention._cur_sdpa_kernel_backends(True))
        return real(*args, **kw)

    monkeypatch.setattr(moss.F, "scaled_dot_product_attention", spy)
    order = torch._C._get_sdp_priority_order()
    with sdpa_kernel(SDPBackend.MATH):
        output = model(torch.randn(2, 8, 3, 5), torch.ones(2), torch.randn(2, 7, 16))
    output.sum().backward(retain_graph=True)
    output.sum().backward()
    assert len(seen) == 12 and all(backends == [SDPBackend.MATH] for backends in seen)
    assert torch._C._get_sdp_priority_order() == order


@pytest.mark.parametrize("references", [False, True])
def test_device_only_holey_mask_matches_trimmed_batch(monkeypatch, references):
    # Emulate only the mask's placement; all actual operators execute on CPU.
    torch.manual_seed(49)
    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=2))
    mask = torch.tensor([[0, 1, 0, 1, 1, 0, 0], [0, 0, 1, 0, 0, 0, 1]], dtype=torch.bool)
    x = torch.randn(2, 8, 3, 5, requires_grad=True)
    t, ctx = torch.ones(2), torch.randn(2, 7, 16, requires_grad=True)
    kw = dict(ref_latents=[[torch.randn(8, 2, 2)], []], isolate_refs=True) if references else {}
    expected = model(x, t, ctx, mask, **kw)
    device = torch.Tensor.device
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda") if self is mask
                                                    else device.__get__(self)))
        # The recoverable device validation reads one scalar, without copying
        # the lengths vector or branching on individual token values.
        scalar_reads = []
        original_item = torch.Tensor.item
        def read_scalar(t):
            scalar_reads.append((t.shape, t.dtype))
            return original_item(t)
        mp.setattr(torch.Tensor, "item", read_scalar)
        for attr in ("tolist", "__bool__"):
            mp.setattr(torch.Tensor, attr, lambda *a: pytest.fail("unexpected host scalar read"))
        result = model(x, t, ctx, mask, **kw)
        assert scalar_reads == [((), torch.bool)]
    torch.testing.assert_close(result, expected)
    for actual, ref in zip(torch.autograd.grad(result.sum(), (x, ctx)), torch.autograd.grad(expected.sum(), (x, ctx))):
        torch.testing.assert_close(actual, ref)


def test_warm_compiled_blocks_follow_live_restrictions(monkeypatch):
    from torch.fx import Interpreter

    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=2))
    seen, graphs = [], []

    class ObserveSDPA(Interpreter):
        def call_function(self, target, args, kwargs):
            if target is moss.F.scaled_dot_product_attention:
                seen.append(tuple(torch.nn.attention._cur_sdpa_kernel_backends(True)))
            return super().call_function(target, args, kwargs)

    def backend(graph, inputs):
        graphs.append(graph)
        return ObserveSDPA(graph).run

    monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: backend)
    torch._dynamo.reset()
    try:
        regional_compile.compile_transformer_blocks(model, ["layers"], mode="default", dynamic=True, fullgraph=True)
        inputs = torch.randn(2, 8, 3, 5), torch.ones(2), torch.randn(2, 7, 16)
        initial = torch._C._get_sdp_priority_order()
        model(*inputs)
        with sdpa_kernel(SDPBackend.MATH):
            model(*inputs)
            assert torch.nn.attention._cur_sdpa_kernel_backends(True) == [SDPBackend.MATH]
        model(*inputs)
        assert seen == [moss.CUDNN_FIRST] * 2 + [(SDPBackend.MATH,)] * 2 + [moss.CUDNN_FIRST] * 2
        assert torch._C._get_sdp_priority_order() == initial
        assert len(graphs) == 2
    finally:
        torch._dynamo.reset()


@torch.no_grad()
def test_device_length_and_cfg_indices_match_host_metadata(monkeypatch):
    torch.manual_seed(35)
    model = moss.MossImageTransformer(moss.MossImageParams(
        dim=32, num_heads=2, ffn_dim=64, freq_dim=16, text_dim=16, latent_channels=8, num_layers=2))
    inputs = torch.randn(2, 8, 3, 5), torch.ones(2), torch.randn(2, 7, 16)
    expected = model(*inputs, text_lengths=(5, 3), skip_layers=(1,), skip_layers_items=[1])
    lengths, skip = torch.tensor([5, 3]), torch.tensor([1])
    device = torch.Tensor.device
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "device", property(lambda self: torch.device("cuda") if self is lengths
                                                    else device.__get__(self)))
        # The recoverable device validation reads one scalar, without copying
        # the lengths vector or branching on individual token values.
        scalar_reads = []
        original_item = torch.Tensor.item
        def read_scalar(t):
            scalar_reads.append((t.shape, t.dtype))
            return original_item(t)
        mp.setattr(torch.Tensor, "item", read_scalar)
        for attr in ("tolist", "__int__", "__bool__"):
            mp.setattr(torch.Tensor, attr, lambda *a: pytest.fail("unexpected host scalar read"))
        got = model(*inputs, text_lengths=lengths, skip_layers=(1,), skip_layers_items=skip)
        assert scalar_reads == [((), torch.bool)]
    torch.testing.assert_close(got, expected)


def test_compiled_dynamic_fp8_dpo_policy_and_reference(monkeypatch):
    from test_moss_dpo_training import _make_latent_batch, _make_model, _make_network, _make_trainer
    from torch._dynamo.backends.registry import lookup_backend

    model, transformer = _make_model()
    transformer.requires_grad_(False)
    quantize_module(transformer.layers, "dynamic_fp8")
    network, config = _make_network(model, transformer)
    trainer = _make_trainer(model, transformer, network, config)
    modes = set()
    lower = lookup_backend("aot_eager")

    def backend(graph, inputs):
        modes.add((torch.is_grad_enabled(), network.is_active))
        return lower(graph, inputs)

    monkeypatch.setattr(regional_compile, "regional_backend", lambda mode: backend)
    torch._dynamo.reset()
    try:
        installed = regional_compile.compile_transformer_blocks(
            transformer, ["layers"], mode="default", dynamic=True, fullgraph=True)
        assert len(installed) == len(transformer.layers)
        loss = trainer.train_single_accumulation(_make_latent_batch(), accum_scale=1.)
        assert loss.item() == pytest.approx(0.69314718, abs=1e-6)
        assert (True, True) in modes and (False, False) in modes
        assert any(p.grad is not None and p.grad.isfinite().all() and p.grad.count_nonzero()
                   for p in network.parameters())
    finally:
        torch._dynamo.reset()
