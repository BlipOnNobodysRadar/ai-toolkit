"""RL-017: FullModule.forward must trace as one Dynamo graph on an unquantized base weight.

Stock ``FullModule.forward`` always routed the base weight through ``_dequantize_if_needed``, whose
``'torchao' in type(t).__module__`` test is a graph break for Dynamo (6 breaks / 12 subgraphs per MOSS block, a crash
under ``compile_fullgraph: true``). The guard reads the static ``weight_is_quantized`` flag captured in ``__init__``
instead, so ``network.all_layers: true`` (RMSNorm ``.diff`` modules) compiles whole.
"""
import inspect
import textwrap

import pytest
import torch

import toolkit.lora_special as ls
from toolkit.config_modules import NetworkConfig

tr = pytest.importorskip("extensions_built_in.diffusion_models.moss_image.src.transformer")
from extensions_built_in.diffusion_models.moss_image.moss_image import MossImageModel  # noqa: E402

GUARDED = "base_weight = _dequantize_if_needed(orig_weight) if self.weight_is_quantized else orig_weight"
STOCK = "base_weight = _dequantize_if_needed(orig_weight)"


def _stock_forward():
    """The pre-RL-017 forward, rebuilt from the live source so the test documents what the guard fixes."""
    src = textwrap.dedent(inspect.getsource(ls.FullModule.forward))
    assert GUARDED in src, "the RL-017 guard is missing from FullModule.forward"
    namespace = dict(ls.__dict__)
    exec(src.replace(GUARDED, STOCK, 1), namespace)
    return namespace["forward"]


def _all_layers_network(dit):
    mock = MossImageModel.__new__(MossImageModel)
    mock.lora_keys_use_comfy_prefix = True
    mock.use_old_lokr_format = False
    mock.is_transformer = True
    mock.target_lora_modules = ["MossImageTransformer"]
    cfg = NetworkConfig(type="lora", linear=8, linear_alpha=16, respect_alpha=True, all_layers=True,
                        transformer_only=True, network_kwargs={"use_scalar": True, "scalar_init_value": 0.0})
    net = ls.LoRASpecialNetwork(
        text_encoder=None, unet=dit, lora_dim=8, alpha=16, train_unet=True, train_text_encoder=False,
        network_config=cfg, network_type="lora", transformer_only=True, is_transformer=True, base_model=mock,
        target_lin_modules=mock.target_lora_modules, use_scalar=True, scalar_init_value=0.0,
    )
    net.force_to(torch.device("cpu"), dtype=torch.float32)
    net._update_torch_multiplier()
    net.apply_to(None, dit, False, True)
    net.prepare_grad_etc(None, dit)
    net.is_active = True
    return net


def _tiny_moss():
    torch.manual_seed(0)
    params = tr.MossImageParams(dim=64, ffn_dim=128, num_heads=4, num_layers=2, text_dim=32, freq_dim=32,
                                latent_channels=16)
    dit = tr.MossImageTransformer(params).to(dtype=torch.bfloat16)
    dit.set_fused_pointwise(False)
    inputs = (torch.randn(2, 12, 64, dtype=torch.bfloat16), torch.randn(2, 12, 16, dtype=torch.float32),
              torch.randn(2, 6, 64, dtype=torch.bfloat16))
    return dit, inputs


def _swap_forward(net, forward):
    ls.FullModule.forward = forward
    for module in net.unet_loras:
        if isinstance(module, ls.FullModule):
            module.org_module[0].forward = module.forward


def test_all_layers_fullmodule_compiles_as_one_graph_and_the_stock_forward_did_not():
    dit, (x, rope, mod) = _tiny_moss()
    net = _all_layers_network(dit)
    full = [m for m in net.unet_loras if isinstance(m, ls.FullModule)]
    assert full and all(m.weight_is_quantized is False for m in full)
    original = ls.FullModule.forward
    try:
        torch._dynamo.reset()
        guarded = torch._dynamo.explain(dit.layers[0].forward)(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
        assert guarded.graph_count == 1, f"breaks: {guarded.break_reasons}"
        assert guarded.break_reasons == []

        compiled = torch.compile(dit.layers[0].forward, backend="eager", fullgraph=True, dynamic=True)
        out = compiled(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
        out.float().square().mean().backward()
        norm1 = next(m for m in full if m.lora_name.endswith("layers$$0$$norm1"))
        assert norm1.diff.grad is not None and torch.isfinite(norm1.diff.grad).all()

        # the guard is exactly what changed: the pre-patch forward breaks the graph on the same block
        _swap_forward(net, _stock_forward())
        torch._dynamo.reset()
        stock = torch._dynamo.explain(dit.layers[0].forward)(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
        assert len(stock.break_reasons) > 0
    finally:
        _swap_forward(net, original)
        torch._dynamo.reset()


def test_guard_keeps_eager_outputs_identical_to_the_stock_forward():
    dit, (x, rope, mod) = _tiny_moss()
    net = _all_layers_network(dit)
    with torch.no_grad():
        for m in net.unet_loras:
            if isinstance(m, ls.FullModule):
                m.diff.add_(0.01 * torch.randn_like(m.diff))
    original = ls.FullModule.forward
    try:
        guarded = dit.layers[0].forward(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
        _swap_forward(net, _stock_forward())
        stock = dit.layers[0].forward(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
    finally:
        _swap_forward(net, original)
    assert torch.equal(guarded, stock)


def test_quantized_flag_still_routes_through_dequantize(monkeypatch):
    """With ``weight_is_quantized`` set the guard is inert: the base weight is dequantized as before."""
    dit, (x, rope, mod) = _tiny_moss()
    net = _all_layers_network(dit)
    full = [m for m in net.unet_loras if isinstance(m, ls.FullModule)]
    calls = []

    def fake_dequantize(t):
        calls.append(t)
        return t

    monkeypatch.setattr(ls, "_dequantize_if_needed", fake_dequantize)
    with torch.no_grad():
        dit.layers[0].forward(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
    assert calls == []
    for m in full:
        m.weight_is_quantized = True
    with torch.no_grad():
        dit.layers[0].forward(x, rope, mod, None, sdpa_priority=dit.sdpa_priority)
    block_norms = [m for m in full if "layers$$0$$" in m.lora_name]
    assert block_norms and len(calls) == len(block_norms)
    assert all(any(c is m.org_module[0].weight for c in calls) for m in block_norms)
