"""CPU coverage for frozen FP8, static packing, and optimizer stream ownership."""
import copy
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from extensions_built_in.diffusion_models.minimax_h3.src import packing
from extensions_built_in.diffusion_models.minimax_h3.src import transformer as h3
from extensions_built_in.diffusion_models.minimax_h3.minimax_h3 import MinimaxH3Model
from extensions_built_in.diffusion_models.minimax_h3.src.transformer import (
    MiniMaxH3Transformer, MiniMaxH3TransformerParams,
)
from extensions_built_in.diffusion_models.moss_image.src.transformer import MossImageParams, MossImageTransformer
from toolkit.lora_special import LoRAModule
from toolkit.memory_management.manager import MemoryManager
from toolkit.util import dynamic_fp8_quant as fp8
from toolkit.util.ostris_quant import OstrisLinear, load_quantized_layers, save_quantized_layers
from toolkit.util.quantize import quantize, quantize_module
from training_extras.vendor.LoraEasyCustomOptimizer.ademamix import SimplifiedAdEMAMixExM


@pytest.mark.parametrize("pre_attached", [False, True])
def test_fp8_two_lora_blocks_and_offload(pre_attached):
    torch.manual_seed(81)
    blocks = nn.Sequential(nn.Linear(32, 48), nn.Linear(48, 32)).requires_grad_(False)
    dense = copy.deepcopy(blocks)
    class Network:
        is_lorm = is_merged_in = False
        is_active = True
        network_type = "lora"
        _multiplier = 1
        torch_multiplier = torch.ones(1)

    network = Network()
    if not pre_attached:
        quantize_module(blocks, "dynamic_fp8")
        MemoryManager.attach(blocks, torch.device("cpu"))
    adapters = [LoRAModule(str(i), m, network=network, lora_dim=4, alpha=4, is_ara=pre_attached)
                for i, m in enumerate(blocks)]
    for adapter in adapters:
        # A trained adapter (the usual zero B would legitimately give zero dA).
        nn.init.normal_(adapter.lora_up.weight, std=.05)
        adapter.apply_to()
    if pre_attached:
        quantize_module(blocks, "dynamic_fp8")
        assert all(a.org_forward.__func__ is OstrisLinear.forward for a in adapters)
        MemoryManager.attach(blocks, torch.device("cpu"))
    assert all(isinstance(m, OstrisLinear) for m in blocks)
    assert blocks._memory_manager.offloaded_bytes == sum(
        m.weight_fp8.numel() + 4 + m.bias.numel() * m.bias.element_size() for m in blocks
    )
    x = torch.randn(2, 7, 32, requires_grad=True)
    actual = blocks(x)
    upstream = torch.randn_like(actual)
    targets = [x] + [w for a in adapters for w in (a.lora_down.weight, a.lora_up.weight)]
    grads = torch.autograd.grad(actual, targets, upstream)

    def reference(weights):
        h = x
        for layer, w, adapter in zip(blocks, weights, adapters):
            h = F.linear(h, w, layer.bias) + adapter.lora_up(adapter.lora_down(h))
        return h

    expected = reference([m.dequantize_weight() for m in blocks])
    torch.testing.assert_close(actual, expected)
    for g, expected_g in zip(grads, torch.autograd.grad(expected, targets, upstream)):
        assert torch.isfinite(g).all() and g.norm() > 0
        torch.testing.assert_close(g, expected_g)
    baseline = reference([m.weight for m in dense])
    baseline_dx, = torch.autograd.grad(baseline, x, upstream)
    for got, ref in ((actual, baseline), (grads[0], baseline_dx)):
        assert (got - ref).norm() / ref.norm() < .07


@pytest.mark.parametrize("shape", [(32,), (3, 32), (2, 3, 4, 32), (0, 32)])
def test_fallback_shapes_and_bf16_dx(shape):
    layer = nn.Linear(32, 16, bias=False).to(torch.bfloat16).requires_grad_(False)
    quantize(layer, weights="dynamic_fp8")
    x = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    grad = torch.randn_like(y)
    torch.testing.assert_close(y, F.linear(x, layer.weight))
    torch.testing.assert_close(torch.autograd.grad(y, x, grad)[0], grad @ layer.weight)


@pytest.mark.parametrize("input_grad", [False, True])
def test_frozen_fp8_trainable_bias(input_grad):
    layer = nn.Linear(32, 16).requires_grad_(False)
    quantize(layer, weights="dynamic_fp8")
    assert isinstance(layer, OstrisLinear)
    layer.bias.requires_grad_(True)
    x = torch.randn(2, 3, 32, requires_grad=input_grad)
    y = layer(x)
    grad = torch.randn_like(y)
    y.backward(grad)
    torch.testing.assert_close(layer.bias.grad, grad.sum((0, 1)))
    if input_grad:
        torch.testing.assert_close(x.grad, grad @ layer.weight)


@pytest.mark.parametrize("te", [False, True])
def test_dynamic_fp8_rejects_only_training_the_quantized_component(te):
    from toolkit.config_modules import ModelConfig, SaveConfig, TrainConfig, validate_configs

    model = ModelConfig(name_or_path="fixture", quantize=not te, quantize_te=te,
                        qtype="dynamic_fp8", qtype_te="dynamic_fp8")
    train = TrainConfig(train_unet=not te, train_text_encoder=te)
    with pytest.raises(ValueError, match="dynamic_fp8 stores frozen weights"):
        validate_configs(train, model, SaveConfig(), [], is_fine_tuning=True)
    validate_configs(train, model, SaveConfig(), [], is_fine_tuning=False)
    train.train_unet, train.train_text_encoder = te, not te
    validate_configs(train, model, SaveConfig(), [], is_fine_tuning=True)


def test_scaled_mm_contract_and_fallback(monkeypatch):
    # Exercise the forward scaled_mm contract with the dense reference VJP.
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "bf16")
    torch.manual_seed(4)
    layer = nn.Linear(32, 16).to(torch.bfloat16).requires_grad_(False)
    quantize(layer, weights="dynamic_fp8")
    calls = []

    def scaled_mm(a, b, *, scale_a, scale_b, bias, out_dtype, use_fast_accum):
        assert a.dtype == b.dtype == torch.float8_e4m3fn
        assert a.is_contiguous() and b.t().is_contiguous()
        assert scale_a.dtype == scale_b.dtype == torch.float32 and scale_a > 0
        assert torch.isfinite(a.float()).all() and use_fast_accum
        calls.append(a.shape)
        return ((a.float() * scale_a) @ (b.float() * scale_b) + bias.float()).to(out_dtype)

    monkeypatch.setattr(fp8, "_can_use_scaled_mm", lambda *args: True)
    monkeypatch.setattr(torch, "_scaled_mm", scaled_mm)
    for x in (torch.zeros(2, 3, 32), torch.randn(2, 3, 32), torch.full((2, 3, 32), 1e-30)):
        x = x.to(torch.bfloat16).requires_grad_()
        y = layer(x)
        expected = F.linear(x, layer.weight, layer.bias)
        assert (y.float() - expected).norm() / expected.float().norm() < .06
        g = torch.randn_like(y)
        torch.testing.assert_close(torch.autograd.grad(y, x, g)[0], g @ layer.weight)
    assert calls == [(6, 32)] * 3
    monkeypatch.setattr(torch, "_scaled_mm", Mock(side_effect=NotImplementedError))
    torch.testing.assert_close(layer(x), expected)
    monkeypatch.setattr(torch, "_scaled_mm", Mock(side_effect=torch.OutOfMemoryError("OOM")))
    with pytest.raises(torch.OutOfMemoryError):
        layer(x)


def test_fp8_policy_casts_and_checkpoint(tmp_path):
    root = nn.Module()
    root.blocks = nn.ModuleList([nn.Linear(32, 32), nn.Linear(32, 32)])
    root.adaln_proj = nn.Linear(32, 32)
    root.odd_in, root.odd_out = nn.Linear(17, 32), nn.Linear(32, 17)
    root.requires_grad_(False)
    root.trainable = nn.Linear(32, 32)
    quantize_module(root, "dynamic_fp8", block_names=["blocks"], device="cpu",
                    exclude=MiniMaxH3Transformer.get_quantization_exclude_modules() + ["blocks.1"])
    assert [n for n, m in root.named_modules() if isinstance(m, OstrisLinear)] == ["blocks.0"]
    layer = root.blocks[0]
    x = torch.randn(4, 32)
    y = layer(x)
    root.to(torch.bfloat16)
    assert layer.weight_fp8.dtype == torch.float8_e4m3fn and layer.weight_scale.dtype == torch.float32
    root.float()
    # Bias passed through BF16. Only quantized payload and scale have fixed dtype.
    torch.testing.assert_close(layer(x), y, atol=.001, rtol=.002)
    buf = io.BytesIO()
    torch.save(layer.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)
    assert set(sd) == {"weight", "bias"} and type(sd["weight"]) is torch.Tensor
    plain = nn.Linear(32, 32)
    plain.load_state_dict(sd)
    torch.testing.assert_close(layer(x), plain(x))
    layer.load_state_dict({"weight": torch.zeros_like(sd["weight"]), "bias": sd["bias"]})
    torch.testing.assert_close(layer(x), sd["bias"].expand(4, -1))
    layer.load_state_dict(sd)
    path = str(tmp_path / "quantized.safetensors")
    save_quantized_layers({"blocks.0": layer}, path)
    restored = nn.Module()
    restored.blocks = nn.ModuleList([nn.Linear(32, 32)])
    assert load_quantized_layers(restored, path) == 1
    torch.testing.assert_close(restored.blocks[0](x), plain(x))


def test_geometry_cache_and_prompt_specific_tags():
    cache = packing.make_geometry_cache(entries=2)
    device = torch.device("cpu")
    def get(tags, grid=(2, 4, 6), audio=2, anchors=(), refs=(), target=device):
        key = (tuple(t.numel() for t in tags), grid, audio, anchors, refs, target)
        geo = cache(*key)
        if target.type == "cpu":
            layouts = [packing.build_packed_sequence(t, *grid, audio, keyframe_anchors=anchors,
                                                     ref_blocks=refs) for t in tags]
            pos, expected_tags, video, aud, text, pads = packing.pad_layouts_to_batch(layouts)
            for a, b in zip((geo.position_ids, geo.token_tags(tags), geo.video_indices,
                             geo.audio_indices, geo.text_indices), (pos, expected_tags, video, aud, text)):
                assert torch.equal(a, b)
            assert (geo.num_condition_video_rows, geo.num_condition_audio_rows, geo.has_padding) == (
                layouts[0].num_condition_video_rows, layouts[0].num_condition_audio_rows, any(pads))
        return geo
    tags = [torch.tensor([0, 1, 1]), torch.tensor([1])]
    first = get(tags)
    second = get(tags, grid=(3, 4, 6))
    assert first is not second and first is get([torch.tensor([1, 1, 0]), tags[1]])
    for kwargs in ({"audio": 3}, {"anchors": ("first", "last")}, {"refs": ((1, 4, 4, 2),)},
                   {"grid": (2, 6, 4)}, {"target": torch.device("meta")}):
        assert get(tags, **kwargs) is not first
    get([tags[1], tags[0]])
    assert cache.cache_info().hits == 1 and cache.cache_info().misses == 8


@pytest.mark.parametrize("sizes", [(2, 2), (1, 3)])
def test_h3_joint_block_cache_and_eager_fusion(sizes, monkeypatch):
    torch.manual_seed(3)
    model = MiniMaxH3Transformer(MiniMaxH3TransformerParams(
        hidden_size=32, num_layers=2, token_refiner_num_layers=1, num_attention_heads=2,
        attention_head_dim=16, rope_inv_freq_len=2, ffn_hidden_size=32, text_dim=16,
        time_embed_dim=16, time_embed_hidden_size=16, timestep_input_dim=16,
    ))
    with torch.inference_mode():
        geo = packing.make_geometry_cache()(sizes, (1, 4, 4), 2, (), (), torch.device("cpu"))
    tags = geo.token_tags([torch.ones(n, dtype=torch.long) for n in sizes])
    args = (torch.randn(2, 4, 96), torch.randn(2, 4, 32), torch.randn(2, max(sizes), 16),
            torch.rand(2, 1).expand_as(tags), tags, geo.position_ids,
            geo.video_indices, geo.audio_indices, geo.text_indices)
    output = model(*args)
    model.set_fused_pointwise(True)
    monkeypatch.setattr(torch, "compile", Mock(side_effect=AssertionError("CPU must stay eager")))
    new = model(*args, has_padding=geo.has_padding)
    for got, baseline in zip(new, output):
        torch.testing.assert_close(got, baseline)
    new[0].sum().backward()
    assert model.blocks[0].mlp.fc1.weight.grad.norm() > 0
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.blocks[0].adaln_proj(torch.randn(1, 16))[0].dtype == torch.float32

    # Exercise the actual training entry point with just a tiny loaded DiT.
    holder = MinimaxH3Model.__new__(MinimaxH3Model)
    holder.model = model
    holder.device_torch, holder.torch_dtype = torch.device("cpu"), torch.float32
    holder.max_text_length = 512
    holder._packing_geometry = packing.make_geometry_cache()
    holder._num_audio_latents = lambda frames: 2
    inputs = SimpleNamespace(text_embeds=[torch.randn(n, 16) for n in sizes],
                             text_token_tags=[torch.ones(n, dtype=torch.long) for n in sizes])
    video, timestep = torch.randn(2, 24, 1, 4, 4), torch.tensor([200., 600.])
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "__bool__", Mock(side_effect=AssertionError("padding readback")))
        a = holder.get_noise_prediction(video, timestep, inputs)
        b = holder.get_noise_prediction(video, timestep, inputs)
    assert a.shape == b.shape == video.shape and holder._packing_geometry.cache_info().hits == 1

    from toolkit.dto import DTO
    holder.torch_dtype = torch.bfloat16
    captured = []
    def capture(module, args, kwargs):
        captured.append(kwargs["hidden_states"])
    hook = model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            holder.get_noise_prediction(DTO(video.bfloat16(), extra=torch.zeros(7)), timestep, inputs)
    finally:
        hook.remove()
    expected = packing.patchify_video_latents(video.bfloat16().float()).bfloat16()
    assert captured[0].dtype == expected.dtype and torch.equal(captured[0], expected)


def test_h3_pointwise_training_graph_capture():
    norm = nn.RMSNorm(16, eps=1e-5)
    def updates(x, table, indices, projection):
        scale, shift, gate = table.unbind()
        h = h3._norm_modulate(x, norm, scale, shift, indices)
        return h3._gate_residual(h, h3._swiglu(projection), gate, indices)

    compiled = torch.compile(updates, backend="aot_eager", fullgraph=True, dynamic=True)
    for length in (3, 7):
        x = torch.randn(2, length, 16, requires_grad=True)
        table = torch.randn(3, 4, 16, requires_grad=True)
        projection = torch.randn(2, length, 32, requires_grad=True)
        args = (x, table, torch.randint(4, (2, length)), projection)
        ref, got = updates(*args), compiled(*args)
        torch.testing.assert_close(got, ref)
        params = (x, table, projection, norm.weight)
        for a, b in zip(torch.autograd.grad(ref.sum(), params), torch.autograd.grad(got.sum(), params)):
            torch.testing.assert_close(a, b)


@pytest.mark.parametrize("sizes,refs", [((4, 4), False), ((1, 4), False), ((1, 4), True), ((4, 4), True)])
def test_moss_host_lengths_match_holey_masks_without_scalar_reads(sizes, refs, monkeypatch):
    torch.manual_seed(7)
    model = MossImageTransformer(MossImageParams(dim=32, ffn_dim=64, num_heads=2, num_layers=2,
                                                text_dim=16, freq_dim=16, latent_channels=8))
    context = torch.randn(2, 4, 16)
    mask = torch.arange(4) >= (4 - torch.tensor(sizes)[:, None])
    compact = torch.stack([F.pad(c[m], (0, 0, 0, 4 - n)) for c, m, n in zip(context, mask, sizes)])
    x, t = torch.randn(2, 8, 2, 2), torch.tensor([200., 600.])
    kwargs = {"ref_latents": [[torch.randn(8, 1, 2)], []], "isolate_refs": True} if refs else {}
    baseline = model(x, t, context, mask, **kwargs)
    cache = {} if refs else None
    with monkeypatch.context() as mp:
        for name in ("item", "__bool__", "tolist"):
            mp.setattr(torch.Tensor, name, Mock(side_effect=AssertionError("unexpected host read")))
        got = model(x, t, compact, text_lengths=sizes, ref_kv_cache=cache, **kwargs)
        if refs:
            cached = model(x, t, compact, text_lengths=sizes, ref_kv_cache=cache, **kwargs)
    torch.testing.assert_close(got, baseline)
    if refs:
        torch.testing.assert_close(cached, got)
    with pytest.raises(ValueError, match="valid text token"):
        model(x, t, compact, text_lengths=(0, 4))


@pytest.mark.parametrize("param_on_host,moments_on_host", [(False, False), (False, True), (True, False)])
def test_exm_stream_policy_and_numerical_updates(monkeypatch, param_on_host, moments_on_host):
    # The chunk barriers below belong to legacy writeback. V2's dedicated
    # copy-stream and end-of-step event have a separate pipeline fixture.
    monkeypatch.setenv("AITK_EXM_OPT_V2", "0")
    # Exercise the real optimizer step with CPU storage standing in for CUDA
    # storage. Only placement, transfers and stream/event calls are simulated.
    opts = dict(lr=.01, torch_compile=False, state_storage_dtype=torch.float32, use_triton=False,
                sync_chunk_size=2, use_newton_schulz=False, use_orthograd=False,
                use_stable_spam_clipping=False)
    params = [nn.Parameter(torch.full((3, 4), float(i))) for i in range(3)]
    refs = [nn.Parameter(p.detach().clone()) for p in params]
    reference = SimplifiedAdEMAMixExM(refs, **opts)
    def step(opt, ps, i):
        for p in ps:
            p.grad = torch.full_like(p, .1 + .2 * i)
        opt.step()
    for step_idx in range(3):
        step(reference, refs, step_idx)
    cuda = torch.device("cuda:0")
    cpu = torch.device("cpu")
    optimizer = SimplifiedAdEMAMixExM(params, state_storage_device="cpu" if moments_on_host else cuda, **opts)
    cuda_ids = set() if param_on_host else {id(p) for p in params}
    device_descriptor, tensor_to = torch.Tensor.device, torch.Tensor.to

    def simulated_factory(factory):
        def create(*args, **kwargs):
            target = kwargs.get("device")
            if target == cuda:
                kwargs["device"] = cpu
            value = factory(*args, **kwargs)
            if target == cuda:
                cuda_ids.add(id(value))
            return value
        return create

    def simulated_to(tensor, *args, **kwargs):
        if args and args[0] == cuda:
            args = (cpu, *args[1:])
        return tensor_to(tensor, *args, **kwargs)

    event, stream = Mock(), Mock()
    stream.record_event.return_value = event
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "device", property(
            lambda t: cuda if id(t) in cuda_ids else device_descriptor.__get__(t)))
        mp.setattr(torch.Tensor, "is_cuda", property(lambda t: t.device.type == "cuda"))
        mp.setattr(torch.Tensor, "pin_memory", lambda t: t)
        mp.setattr(torch.Tensor, "to", simulated_to)
        for name in ("zeros_like", "tensor"):
            mp.setattr(torch, name, simulated_factory(getattr(torch, name)))
        mp.setattr(torch.cuda, "is_available", lambda: True)
        mp.setattr(torch.cuda, "current_device", lambda: 0)
        mp.setattr(torch.cuda, "current_stream", lambda device: stream)
        mp.setattr(torch.cuda, "synchronize", Mock(side_effect=AssertionError("device-wide barrier")))
        for step_idx in range(3):
            step(optimizer, params, step_idx)
        # A full chunk + a partial chunk each step only when the host is written.
        assert stream.synchronize.call_count == (6 if param_on_host or moments_on_host else 0)
        assert stream.wait_event.call_count == 2 and stream.record_event.call_count == 3
        event.synchronize.assert_not_called()
        saved = optimizer.state_dict()
        event.synchronize.assert_called_once()
    for i, (param, ref) in enumerate(zip(params, refs)):
        torch.testing.assert_close(param, ref)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(saved["state"][i][key], reference.state[ref][key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires physical Ada-or-newer CUDA")
def test_cuda_scaled_mm_and_exm_offload(monkeypatch):
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires SM89 or newer")
    torch.manual_seed(89)
    layer = nn.Linear(64, 64, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    quantize(layer, weights="dynamic_fp8")
    scaled_mm = torch._scaled_mm
    successes = []
    def record(*args, **kwargs):
        result = scaled_mm(*args, **kwargs)
        successes.append(True)
        return result
    monkeypatch.setattr(torch, "_scaled_mm", record)
    monkeypatch.delenv("AITK_DYNAMIC_FP8_BWD_MODE", raising=False)
    x = torch.randn(32, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = layer(x)
    assert successes and (y.float() - F.linear(x, layer.weight, layer.bias)).norm() / y.float().norm() < .08
    grad = torch.randn_like(y)
    forward_calls = len(successes)
    expected = grad @ layer.weight
    grad_x = torch.autograd.grad(y, x, grad)[0].float()
    assert len(successes) > forward_calls
    reference = expected.float()
    assert F.cosine_similarity(grad_x.flatten(), reference.flatten(), dim=0) > .999
    assert (grad_x - reference).norm() / reference.norm() < .05

    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "bf16")
    torch.testing.assert_close(torch.autograd.grad(layer(x), x, grad)[0], expected)

    opts = dict(torch_compile=False, state_storage_dtype=torch.float32, use_stable_spam_clipping=False)
    p = nn.Parameter(torch.randn(8, 8, device="cuda"))
    q = nn.Parameter(p.detach().clone())
    resident = SimplifiedAdEMAMixExM([p], state_storage_device="cuda", **opts)
    offload = SimplifiedAdEMAMixExM([q], state_storage_device="cpu", **opts)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        q.grad = p.grad.clone()
        resident.step()
        offload.step()
    torch.testing.assert_close(p, q)
    for key in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(resident.state_dict()["state"][0][key].cpu(), offload.state[q][key])
