"""Real two-block CPU fixtures. Count Dynamo graphs around native Inductor."""
from fnmatch import fnmatchcase

import pytest
import torch
from torch import nn

from toolkit.regional_compile import compile_block, regional_backend
from toolkit.util import convrot_quant
from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer


@pytest.mark.parametrize("family", ["moss", "h3", "krea"])
def test_native_dynamic_quant_blocks(family, monkeypatch):
    from test_h3_krea_compile_opt import model_and_inputs, forward_backward
    from extensions_built_in.diffusion_models.moss_image.src import transformer as moss

    torch.manual_seed(143)
    if family == "moss":
        blocks = nn.ModuleList([moss._Block(32, 64, 2) for _ in range(2)])
        # The model's supported sdpa_cudnn=False configuration. The default
        # policy queries global cuDNN flags inside forward (Dynamo GB0208).
        for block in blocks:
            block.sdpa_priority = None
        excluded = []

        def inputs(length):
            return (torch.randn(2, length, 32), torch.randn(2, length, 16),
                    torch.randn(2, 6, 32) * .1)

        def step(data):
            x, rope, modulation = data
            x = x.detach().requires_grad_()
            y = x
            for block in blocks:
                y = block(y, rope, modulation, None)
            return y.detach(), torch.autograd.grad(y.square().mean(), x)[0]
    else:
        model, inputs = model_and_inputs(family, layers=2)
        model.requires_grad_(False)
        blocks = model.blocks
        excluded = model.get_quantization_exclude_modules()
        # Exercise the registered training operators using the real CPU
        # aten::_int_mm. CUDA is hidden throughout.
        monkeypatch.setattr(convrot_quant, "_int8_gemm_supported", lambda device: True)

        def step(data):
            return forward_backward(model, data)

    blocks.requires_grad_(False)
    name = "dynamic_fp8" if family == "moss" else "convrot8"
    quantizer = get_ostris_quantizer(name)
    for path, layer in blocks.named_modules():
        if isinstance(layer, nn.Linear) and not any(fnmatchcase("blocks." + path, p) for p in excluded):
            convert_linear_to_ostris(layer, quantizer)

    batches = [inputs(length) for length in (12, 36)]
    expected = [step(data) for data in batches]
    torch.compiler.reset()
    graphs = []
    def fail_on_fallback(error):
        pytest.fail(f"native partition fell back: {error}")

    inductor = regional_backend("default", fail_on_fallback)
    from torch._inductor import compile_fx
    lower = compile_fx.compile_fx_inner
    partitions = []

    def counted_lower(*args, **kwargs):
        partitions.append("bw" if kwargs.get("is_backward") else "fw")
        return lower(*args, **kwargs)

    monkeypatch.setattr(compile_fx, "compile_fx_inner", counted_lower)
    monkeypatch.setattr(torch.compiler.config, "force_disable_caches", True)

    def counted(gm, examples):
        graphs.append(gm)
        return inductor(gm, examples)

    try:
        for index, block in enumerate(blocks):
            assert compile_block(block, str(index), mode="default", dynamic=True,
                                 fullgraph=True, backend=counted)
        counts, native_counts = [], []
        for index in (0, 1, 0):
            torch.testing.assert_close(step(batches[index]), expected[index], rtol=2e-4, atol=2e-5)
            counts.append(len(graphs))
            native_counts.append(len(partitions))
        target = (torch.ops.ostris.frozen_fp8_linear.default if family == "moss"
                  else torch.ops.ostris.convrot_int8_linear_ste.default)
        assert any(node.target == target for gm in graphs for node in gm.graph.nodes)
        print(f"{family} native Inductor, cumulative full graphs {counts}, "
              f"native lowerings {native_counts} {partitions}")
        assert 0 < counts[0] <= 2 and counts == [counts[0]] * 3
        assert set(partitions) == {"fw", "bw"} and native_counts == [native_counts[0]] * 3
    finally:
        torch.compiler.reset()
