"""MiniMax-H3 paired video Reference-Anchored DPO: CPU contracts (RL-001).

CUDA is hidden (CUDA_VISIBLE_DEVICES=-1 in the test environment); nothing here
loads real weights. The forward used for the mathematical equivalence proof is a
small deterministic 5D video DiT (B, C, T, H, W) with real toolkit LoRA hooks,
the real flow-matching scheduler, the real SDTrainer batch preprocessing and the
real toolkit.diffusion_dpo objective. The H3-specific pieces that are exercised
for real are MinimaxH3Model._aux_noise / _build_condition (keyframe noise
sharing), the dataset pairing/caching/manifest code, the held paired validation
and the RAWR dataset identity.
"""
import json
import math
import os
from contextlib import nullcontext
from copy import copy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

import training_extras.toolkit_validation as tv
from extensions_built_in.diffusion_models.minimax_h3.minimax_h3 import MinimaxH3Model
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import DatasetConfig, NetworkConfig, TrainConfig, dataset_is_preference
from toolkit.data_loader import AiToolkitDataset, read_dpo_pairs_manifest, validate_dpo_config_options
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.diffusion_dpo import (
    arm_views,
    paired_batch,
    publish_dpo_metrics,
    sequential_passes_enabled,
    validate_dpo_config,
)
from toolkit.lora_special import LoRASpecialNetwork
from toolkit.samplers.custom_flowmatch_sampler import CustomFlowMatchEulerDiscreteScheduler

# local RL-011 bridge export (8 a4-vs-a1 rewind pairs); set AITK_RL001_REAL_MANIFEST to its path to run that test
REAL_MANIFEST = os.environ.get("AITK_RL001_REAL_MANIFEST", "")

B = 2
C, T, H, W = 4, 3, 4, 4
TEXT_LEN, TEXT_DIM, HIDDEN = 5, 8, 16
SILENCE_SHAPE = (2, 4)


# ---------------------------------------------------------------------------
# mock 5D video DiT with real toolkit LoRA hooks
# ---------------------------------------------------------------------------
class _MockVideoDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_in = torch.nn.Linear(C, HIDDEN)
        self.text_proj = torch.nn.Linear(TEXT_DIM, HIDDEN)
        self.time_proj = torch.nn.Linear(1, HIDDEN)
        self.key_proj = torch.nn.Linear(C, HIDDEN)
        self.silence_proj = torch.nn.Linear(SILENCE_SHAPE[0] * SILENCE_SHAPE[1], HIDDEN)
        self.blocks = torch.nn.ModuleList([torch.nn.Linear(HIDDEN, HIDDEN) for _ in range(2)])
        self.patch_out = torch.nn.Linear(HIDDEN, C)

    def forward(self, video, timestep, text, keyframe, silence):
        batch = video.shape[0]
        tokens = video.permute(0, 2, 3, 4, 1).reshape(batch, T * H * W, C)
        hidden = self.patch_in(tokens)
        hidden = hidden + self.text_proj(text).mean(dim=1, keepdim=True)
        hidden = hidden + self.time_proj(timestep.reshape(batch, 1, 1).to(hidden.dtype) / 1000.0)
        # the joint audio stream: silent rows still steer the video prediction
        hidden = hidden + self.silence_proj(silence.reshape(batch, 1, -1))
        if keyframe is not None:
            key = keyframe.permute(0, 2, 3, 4, 1).reshape(batch, 1, H * W, C)
            key = self.key_proj(key).expand(batch, T, H * W, HIDDEN).reshape(batch, T * H * W, HIDDEN)
            hidden = hidden + key
        for block in self.blocks:
            frames = hidden.view(batch, T, H * W, HIDDEN)
            frames = frames + 0.5 * torch.roll(frames, shifts=1, dims=1)  # temporal mixing
            hidden = F.gelu(block(frames.reshape(batch, T * H * W, HIDDEN)))
        out = self.patch_out(hidden)
        return out.reshape(batch, T, H, W, C).permute(0, 4, 1, 2, 3)


class _MockVideoSD:
    """The sd surface the trainer and the DPO objective touch for a video model."""

    arch = "minimax_h3"
    is_flow_matching = True
    is_flux = False
    is_multistage = False
    is_edit = False
    is_audio_model = False
    is_llm = False
    is_transformer = True
    kv_cache = False
    x0_pred = False
    use_old_lokr_format = False
    lora_keys_use_comfy_prefix = True
    encode_control_in_text_embeddings = True
    target_lora_modules = ["_MockVideoDiT"]

    def __init__(self):
        torch.manual_seed(1)
        self.model = _MockVideoDiT()
        self.unet = self.model
        self.device_torch = torch.device("cpu")
        self.torch_dtype = torch.float32
        self.vae_torch_dtype = torch.float32
        self.te_torch_dtype = torch.float32
        self.vae = None
        self.text_encoder = None
        self.model_config = SimpleNamespace(arch="minimax_h3", model_kwargs={}, refiner_name_or_path=None,
                                            assistant_lora_path=None)
        self.noise_scheduler = CustomFlowMatchEulerDiscreteScheduler(
            shift=12.0, num_train_timesteps=1000, use_dynamic_shifting=False)
        self.prediction_calls = []
        self.aux_log = []

    def get_transformer_block_names(self):
        return ["blocks"]

    def get_latent_noise_from_latents(self, latents, noise_offset=0.0):
        return torch.randn_like(latents)

    def add_noise(self, original_samples, noise, timesteps, **kwargs):
        chunks = []
        for sample, eps, t in zip(original_samples.chunk(original_samples.shape[0]), noise.chunk(noise.shape[0]),
                                  timesteps.chunk(timesteps.shape[0])):
            chunks.append(self.noise_scheduler.add_noise(sample, eps, t))
        return torch.cat(chunks)

    def get_loss_target(self, *args, **kwargs):
        return (kwargs["noise"] - kwargs["batch"].latents).detach()

    def encode_prompt(self, prompts, *args, **kwargs):
        if not isinstance(prompts, list):
            prompts = [prompts]
        embeds = []
        for prompt in prompts:
            digest = sum(ord(ch) for ch in prompt)
            embeds.append(torch.randn(TEXT_LEN, TEXT_DIM, generator=torch.Generator().manual_seed(10_000 + digest)))
        return AdvancedPromptEmbeds(text_embeds=embeds)

    def predict_noise(self, latents, conditional_embeddings=None, timestep=None, batch=None, **kwargs):
        return self.get_noise_prediction(latents, timestep, conditional_embeddings, batch=batch)

    def get_noise_prediction(self, latent_model_input, timestep, text_embeddings, batch=None, **kwargs):
        batch_size = latent_model_input.shape[0]
        dtype = latent_model_input.dtype
        text = torch.stack([e.to(dtype) for e in text_embeddings.text_embeds])
        if text.shape[0] != batch_size:
            raise ValueError(f"{text.shape[0]} text rows for {batch_size} latents")
        keyframe = None
        dataset_config = getattr(batch, "dataset_config", None) if batch is not None else None
        if dataset_config is not None and getattr(dataset_config, "do_i2v", False) and getattr(batch, "num_frames", 1) > 1:
            first = batch.first_frame_latents
            if first.shape[0] != batch_size:
                raise ValueError(f"{first.shape[0]} keyframes for {batch_size} latents")
            noise = MinimaxH3Model._aux_noise(batch, "keyframe_noise", first.shape, first.device, dtype)
            self.aux_log.append(("keyframe_noise", getattr(batch, "dpo_arm", None), noise.detach().clone()))
            keyframe = 0.9 * first.to(dtype) + 0.1 * noise
        silence = MinimaxH3Model._aux_noise(batch, "audio_silence", (batch_size, *SILENCE_SHAPE),
                                            latent_model_input.device, dtype)
        self.aux_log.append(("audio_silence", getattr(batch, "dpo_arm", None), silence.detach().clone()))
        self.prediction_calls.append({
            "rows": batch_size, "timestep": timestep.detach().clone(), "arm": getattr(batch, "dpo_arm", None),
            "latents": latent_model_input.detach().clone(),
        })
        return self.model(latent_model_input, timestep, text, keyframe, silence)


class _Timer:
    def __call__(self, *args, **kwargs):
        return nullcontext()


class _Backward:
    def backward(self, loss):
        loss.backward()


def _make_network(sd):
    network_config = NetworkConfig(type="lora", linear=4, linear_alpha=4, transformer_only=True)
    sd.model.requires_grad_(False)
    network = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=4, alpha=4, multiplier=1.0, train_unet=True,
        train_text_encoder=False, network_config=network_config, network_type="lora", transformer_only=True,
        is_transformer=True, base_model=sd, target_lin_modules=["_MockVideoDiT"],
    )
    network.model_ref = sd
    network.apply_to(None, sd.model, False, True)
    network.to("cpu", dtype=torch.float32)
    assert any(parameter.requires_grad for parameter in network.parameters())
    return network, network_config


def _make_trainer(sd, network, network_config, **train_overrides):
    options = dict(
        loss_type="dpo", dpo_beta=100, noise_scheduler="flowmatch", loss_target="noise",
        timestep_type="logit_normal", logit_normal_mean=1.4, logit_normal_std=0.95,
        content_or_style="balanced", gradient_checkpointing=False, num_train_timesteps=1000,
        min_denoising_steps=0, max_denoising_steps=999, do_cfg=False, do_random_cfg=False,
        train_unet=True, train_text_encoder=False,
    )
    options.update(train_overrides)
    trainer = SDTrainer.__new__(SDTrainer)
    trainer.sd = sd
    trainer.train_config = TrainConfig(**options)
    trainer.network = network
    trainer.network_config = network_config
    trainer.adapter = None
    trainer.adapter_config = None
    trainer.embedding = None
    trainer.embed_config = None
    trainer.decorator = None
    trainer.decorator_config = None
    trainer.guidance_config = None
    trainer.trigger_word = None
    trainer.do_long_prompts = False
    trainer.model_config = sd.model_config
    trainer.device_torch = torch.device("cpu")
    trainer.is_caching_text_embeddings = False
    trainer.dataset_configs = [DatasetConfig(folder_path="chosen", rejected_path="rejected", buckets=True,
                                             num_frames=5, cache_latents_to_disk=True)]
    trainer.additional_logs = {}
    trainer.accelerator = _Backward()
    trainer.timer = _Timer()
    return trainer


def _make_batch(do_i2v, seed=200, weights=(1.0, 0.5)):
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randn(B, C, T, H, W, generator=generator)
    rejected = torch.randn(B, C, T, H, W, generator=generator)
    first_frames = torch.randn(B, C, 1, H, W, generator=generator)
    dataset_config = SimpleNamespace(do_i2v=do_i2v, do_audio=False, num_frames=T)
    sd = _MockVideoSD()
    prompt_embeds = sd.encode_prompt([f"chosen clip {i}" for i in range(B)])
    batch = DataLoaderBatchDTO.__new__(DataLoaderBatchDTO)
    batch.file_items = [
        SimpleNamespace(is_reg=False, caption=f"chosen clip {i}", network_weight=1.0, loss_multiplier=weights[i],
                        dataset_config=dataset_config, num_frames=T)
        for i in range(B)
    ]
    batch.latents = chosen
    batch.rejected_latents = rejected
    batch.tensor = None
    batch.rejected_tensor = None
    batch.prompt_embeds = prompt_embeds
    batch.loss_multiplier_list = list(weights)
    batch.mask_tensor = None
    batch.unconditional_tensor = None
    batch.unconditional_latents = None
    batch.unaugmented_tensor = None
    batch.sigmas = None
    batch.first_frame_latents = first_frames if do_i2v else None
    batch.num_frames = T
    return batch


def _perturb_lora(network, scale=0.25, seed=7):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            if "lora_up" in name:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * scale)


def _clear_grads(network):
    for parameter in network.parameters():
        parameter.grad = None


def _use_dtype(trainer, batch, dtype):
    """Run the mock stack at another precision (float64 for the exactness proof)."""
    trainer.sd.model.to(dtype)
    trainer.network.to("cpu", dtype=dtype)
    trainer.sd.torch_dtype = dtype
    trainer.train_config.dtype = dtype
    for name in ("latents", "rejected_latents", "first_frame_latents"):
        value = getattr(batch, name, None)
        if value is not None:
            setattr(batch, name, value.to(dtype))
    batch.prompt_embeds = AdvancedPromptEmbeds(text_embeds=[e.to(dtype) for e in batch.prompt_embeds.text_embeds])


def _run_dpo_step(trainer, batch, sequential, seed, accum_scale=0.5):
    trainer.train_config.dpo_sequential_video_passes = sequential
    _clear_grads(trainer.network)
    trainer.sd.prediction_calls.clear()
    trainer.sd.aux_log.clear()
    trainer.additional_logs = {}
    torch.manual_seed(seed)
    loss = SDTrainer.train_single_accumulation(trainer, batch, accum_scale=accum_scale)
    grads = {
        name: (parameter.grad.detach().clone() if parameter.grad is not None else None)
        for name, parameter in trainer.network.named_parameters() if parameter.requires_grad
    }
    publish_dpo_metrics(trainer)
    return loss.detach().clone(), grads, dict(trainer.additional_logs)


# ---------------------------------------------------------------------------
# mathematical equivalence: sequential micro-passes == concatenated forward
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
@pytest.mark.parametrize("do_i2v", [False, True], ids=["t2v", "i2v"])
def test_sequential_micro_passes_match_concatenated_forward(do_i2v, precision):
    # float64 is the mathematical identity proof. float32 shows the practical
    # agreement: the only difference is BLAS rounding between B-row and 2B-row
    # matmuls, which dpo_beta=100 amplifies 50x into the margin.
    sd = _MockVideoSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config, dpo_anchor_weight=8.0, dpo_sft_weight=0.5)
    _perturb_lora(network)
    batch = _make_batch(do_i2v)
    exact = precision == "fp64"
    if exact:
        _use_dtype(trainer, batch, torch.float64)
    scalar_tol = 1e-9 if exact else 2e-5
    grad_atol, grad_rtol = (1e-9, 0.0) if exact else (1e-5, 1e-3)

    loss_cat, grads_cat, logs_cat = _run_dpo_step(trainer, batch, sequential=False, seed=4242)
    calls_cat = list(sd.prediction_calls)
    aux_cat = list(sd.aux_log)
    loss_seq, grads_seq, logs_seq = _run_dpo_step(trainer, batch, sequential=True, seed=4242)
    calls_seq = list(sd.prediction_calls)
    aux_seq = list(sd.aux_log)

    # layout: 2 forwards of 2B rows vs 5 forwards of B rows (ref_w, ref_l, pol_l probe, pol_w, pol_l)
    assert [call["rows"] for call in calls_cat] == [2 * B, 2 * B]
    assert [call["rows"] for call in calls_seq] == [B] * 5
    assert [call["arm"] for call in calls_seq] == ["chosen", "rejected", "rejected", "chosen", "rejected"]
    # identical timestep t and identical noisy input eps per arm in both layouts
    for call in calls_seq:
        source = calls_cat[0]
        half = slice(0, B) if call["arm"] == "chosen" else slice(B, 2 * B)
        assert torch.equal(call["timestep"], source["timestep"][half])
        assert torch.equal(call["latents"], source["latents"][half])
    assert torch.equal(calls_cat[0]["timestep"][:B], calls_cat[0]["timestep"][B:])

    # exact same loss, metrics and parameter gradients
    assert torch.isfinite(loss_cat) and loss_cat.item() != pytest.approx(math.log(2.0), abs=1e-3)
    assert loss_seq.item() == pytest.approx(loss_cat.item(), abs=scalar_tol)
    for name in ("dpo/margin", "dpo/accuracy", "dpo/chosen_delta", "dpo/rejected_delta", "dpo/chosen_pos_drift"):
        assert logs_seq[name] == pytest.approx(logs_cat[name], abs=scalar_tol), name
    assert grads_cat.keys() == grads_seq.keys()
    nonzero = 0
    worst = 0.0
    for name, grad in grads_cat.items():
        other = grads_seq[name]
        if grad is None:
            assert other is None or torch.count_nonzero(other) == 0, name
            continue
        assert other is not None, name
        assert torch.allclose(grad, other, atol=grad_atol, rtol=grad_rtol), name
        worst = max(worst, (grad - other).abs().max().item())
        nonzero += int(torch.count_nonzero(grad))
    assert nonzero > 0
    print(f"[{precision} {'i2v' if do_i2v else 't2v'}] loss cat={loss_cat.item():.12g} seq={loss_seq.item():.12g} "
          f"max|grad diff|={worst:.3e}")

    # auxiliary noise parity: every sequential pass saw the same keyframe noise
    # and silence rows; the concatenated passes saw the same draw tiled over
    # both halves; the two layouts drew identical values
    expected_keys = {"audio_silence"} | ({"keyframe_noise"} if do_i2v else set())
    for key in expected_keys:
        seq_values = [value for name, _, value in aux_seq if name == key]
        cat_values = [value for name, _, value in aux_cat if name == key]
        assert len(seq_values) == 5 and len(cat_values) == 2
        assert all(torch.equal(seq_values[0], value) for value in seq_values[1:])
        assert all(torch.equal(cat_values[0], value) for value in cat_values[1:])
        assert torch.equal(cat_values[0][:B], cat_values[0][B:])
        assert torch.equal(cat_values[0][:B], seq_values[0])
    assert {name for name, _, _ in aux_seq} == expected_keys
    assert network.is_active is False and network.multiplier == 1.0 and torch.is_grad_enabled()


def test_sequential_zero_init_starts_at_log2_and_anchor_hinge_adds_exactly_weighted_drift():
    sd = _MockVideoSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config, dpo_anchor_weight=25.0)
    batch = _make_batch(do_i2v=True, weights=(1.0, 1.0))

    loss0, grads0, logs0 = _run_dpo_step(trainer, batch, sequential=True, seed=111, accum_scale=1.0)
    assert loss0.item() == pytest.approx(math.log(2.0), abs=1e-6)
    assert logs0["dpo/chosen_delta"] == pytest.approx(0.0, abs=1e-7)
    assert logs0["dpo/chosen_pos_drift"] == pytest.approx(0.0, abs=1e-7)
    assert any(grad is not None and torch.count_nonzero(grad) > 0 for grad in grads0.values())

    # find a LoRA perturbation that makes the chosen error worse than the
    # reference on at least one pair (the hinge is zero otherwise)
    for seed in range(7, 40):
        _perturb_lora(network, seed=seed)
        trainer.train_config.dpo_anchor_weight = 0.0
        plain, _, logs_plain = _run_dpo_step(trainer, batch, sequential=True, seed=222, accum_scale=1.0)
        drift = logs_plain["dpo/chosen_pos_drift"]
        if drift > 0:
            break
    assert drift > 0
    trainer.train_config.dpo_anchor_weight = 25.0
    anchored, _, logs_anchored = _run_dpo_step(trainer, batch, sequential=True, seed=222, accum_scale=1.0)
    assert anchored.item() == pytest.approx(plain.item() + 25.0 * drift, rel=1e-5, abs=1e-6)
    assert logs_anchored["dpo/chosen_pos_drift"] == pytest.approx(drift, abs=1e-6)
    # the anchor only adds the hinge; the preference margin is unchanged
    assert logs_anchored["dpo/margin"] == pytest.approx(logs_plain["dpo/margin"], abs=1e-6)


def test_rejected_backward_is_skipped_when_its_coefficient_is_zero():
    # zero pair weights -> no gradient reaches either arm; the rejected grad
    # pass is skipped entirely (4 forwards instead of 5) and grads stay zero
    sd = _MockVideoSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config)
    _perturb_lora(network)
    batch = _make_batch(do_i2v=False, weights=(0.0, 0.0))
    loss, grads, _ = _run_dpo_step(trainer, batch, sequential=True, seed=5)
    assert loss.item() == 0.0
    assert [call["rows"] for call in sd.prediction_calls] == [B] * 4
    assert all(grad is None or torch.count_nonzero(grad) == 0 for grad in grads.values())


def test_sequential_flag_resolution_and_accumulation_scale():
    config = SimpleNamespace(dpo_sequential_video_passes=None)
    assert sequential_passes_enabled(config, torch.zeros(2, 4, 3, 4, 4)) is True
    assert sequential_passes_enabled(config, torch.zeros(2, 4, 4, 4)) is False
    assert sequential_passes_enabled(config, None) is False
    assert sequential_passes_enabled(SimpleNamespace(dpo_sequential_video_passes=False), torch.zeros(1, 1, 1, 1, 1)) is False
    assert sequential_passes_enabled(SimpleNamespace(dpo_sequential_video_passes=True), torch.zeros(1, 1, 1, 1)) is True
    with pytest.raises(ValueError, match="dpo_sequential_video_passes"):
        TrainConfig(dpo_sequential_video_passes="yes")

    # accum_scale scales the accumulated gradient of both micro-pass backwards
    sd = _MockVideoSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config, dpo_anchor_weight=8.0)
    _perturb_lora(network)
    batch = _make_batch(do_i2v=True)
    _, grads_full, _ = _run_dpo_step(trainer, batch, sequential=True, seed=9, accum_scale=1.0)
    _, grads_half, _ = _run_dpo_step(trainer, batch, sequential=True, seed=9, accum_scale=0.25)
    for name, grad in grads_full.items():
        if grad is None:
            continue
        assert torch.allclose(grad * 0.25, grads_half[name], atol=1e-6), name


def test_paired_batch_tiles_keyframes_and_arm_views_share_conditioning():
    batch = _make_batch(do_i2v=True)
    paired = paired_batch(batch)
    assert paired.latents.shape[0] == 2 * B
    assert torch.equal(paired.first_frame_latents, torch.cat((batch.first_frame_latents, batch.first_frame_latents)))
    assert paired.aux_noise == {} and paired.aux_noise_rows == B
    chosen, rejected = arm_views(paired, B)
    assert chosen.dpo_arm == "chosen" and rejected.dpo_arm == "rejected"
    assert torch.equal(chosen.latents, batch.latents) and torch.equal(rejected.latents, batch.rejected_latents)
    assert torch.equal(chosen.first_frame_latents, batch.first_frame_latents)
    assert torch.equal(rejected.first_frame_latents, batch.first_frame_latents)
    assert chosen.aux_noise is paired.aux_noise is rejected.aux_noise
    assert chosen.prompt_embeds is batch.prompt_embeds and chosen.num_frames == T


# ---------------------------------------------------------------------------
# real MinimaxH3Model aux-noise plumbing
# ---------------------------------------------------------------------------
def test_h3_aux_noise_is_shared_tiled_and_fresh_without_a_store():
    store_batch = SimpleNamespace(aux_noise={}, aux_noise_rows=2)
    torch.manual_seed(0)
    first = MinimaxH3Model._aux_noise(store_batch, "k", (2, 3), torch.device("cpu"), torch.float32)
    again = MinimaxH3Model._aux_noise(store_batch, "k", (2, 3), torch.device("cpu"), torch.float32)
    tiled = MinimaxH3Model._aux_noise(store_batch, "k", (4, 3), torch.device("cpu"), torch.float32)
    assert torch.equal(first, again)
    assert torch.equal(tiled, torch.cat((first, first)))
    assert store_batch.aux_noise["k"] is first
    with pytest.raises(ValueError, match="shared aux noise"):
        MinimaxH3Model._aux_noise(store_batch, "k", (3, 3), torch.device("cpu"), torch.float32)
    with pytest.raises(ValueError, match="shared aux noise"):
        MinimaxH3Model._aux_noise(store_batch, "k", (2, 5), torch.device("cpu"), torch.float32)
    # a 2B first draw with aux_noise_rows=B is one B-row draw tiled
    wide = SimpleNamespace(aux_noise={}, aux_noise_rows=2)
    torch.manual_seed(0)
    drawn = MinimaxH3Model._aux_noise(wide, "k", (4, 3), torch.device("cpu"), torch.float32)
    assert torch.equal(drawn[:2], drawn[2:]) and torch.equal(drawn[:2], first)
    # no store (ordinary training, validation without a batch): fresh noise every call
    torch.manual_seed(0)
    plain_a = MinimaxH3Model._aux_noise(None, "k", (2, 3), torch.device("cpu"), torch.float32)
    plain_b = MinimaxH3Model._aux_noise(SimpleNamespace(), "k", (2, 3), torch.device("cpu"), torch.float32)
    assert torch.equal(plain_a, first) and not torch.equal(plain_a, plain_b)


def test_h3_build_condition_shares_keyframe_noise_across_passes_and_arms():
    model = MinimaxH3Model.__new__(MinimaxH3Model)
    first = torch.randn(2, 24, 1, 2, 2, generator=torch.Generator().manual_seed(3))
    dataset_config = SimpleNamespace(do_i2v=True, do_audio=False)
    shared = {}
    batch_b = SimpleNamespace(dataset_config=dataset_config, num_frames=5, first_frame_latents=first,
                              aux_noise=shared, aux_noise_rows=2)
    batch_2b = SimpleNamespace(dataset_config=dataset_config, num_frames=5,
                               first_frame_latents=torch.cat((first, first)), aux_noise=shared, aux_noise_rows=2)
    rows_a, audio_a, anchors_a, refs_a = model._build_condition(batch_b, (1, 2, 2), torch.device("cpu"), torch.float32)
    rows_b, *_ = model._build_condition(batch_b, (1, 2, 2), torch.device("cpu"), torch.float32)
    rows_wide, *_ = model._build_condition(batch_2b, (1, 2, 2), torch.device("cpu"), torch.float32)
    assert audio_a is None and anchors_a == ("first",) and refs_a == ()
    assert rows_a.shape[0] == 2 and rows_wide.shape[0] == 4
    assert torch.equal(rows_a, rows_b)
    assert torch.equal(rows_wide, torch.cat((rows_a, rows_a)))
    assert set(shared) == {"keyframe_noise"}
    # ordinary batches (no store) still get fresh augmentation noise per call
    plain = SimpleNamespace(dataset_config=dataset_config, num_frames=5, first_frame_latents=first)
    rows_p1, *_ = model._build_condition(plain, (1, 2, 2), torch.device("cpu"), torch.float32)
    rows_p2, *_ = model._build_condition(plain, (1, 2, 2), torch.device("cpu"), torch.float32)
    assert not torch.equal(rows_p1, rows_p2)
    # no i2v -> no condition rows
    assert model._build_condition(SimpleNamespace(dataset_config=SimpleNamespace(do_i2v=False), num_frames=5),
                                  (1, 2, 2), torch.device("cpu"), torch.float32) == (None, None, (), ())


# ---------------------------------------------------------------------------
# configuration validation
# ---------------------------------------------------------------------------
def _h3_trainer(datasets, arch="minimax_h3", selected=None, assistant="adapter_v3.safetensors", **train):
    options = dict(loss_type="dpo", noise_scheduler="flowmatch", loss_target="noise", train_unet=True,
                   train_text_encoder=False, cache_text_embeddings=True)
    options.update(train)
    return SimpleNamespace(
        config={"model": {"arch": selected or arch}},
        model_config=SimpleNamespace(arch=arch, model_kwargs={}, refiner_name_or_path=None,
                                     assistant_lora_path=assistant),
        train_config=TrainConfig(**options),
        dataset_configs=datasets,
        network_config=NetworkConfig(type="lora", linear=64, linear_alpha=64),
        adapter_config=None, embed_config=None, decorator_config=None, guidance_config=None,
        is_caching_text_embeddings=True,
    )


def _video_dataset(**overrides):
    options = dict(folder_path="E:/pairs/chosen", rejected_path="E:/pairs/rejected", buckets=True, num_frames=124,
                   cache_latents_to_disk=True, cache_text_embeddings=True, do_i2v=True)
    options.update(overrides)
    return DatasetConfig(**options)


def test_validate_dpo_config_accepts_h3_video_pairs_and_rejects_unsafe_options():
    validate_dpo_config(_h3_trainer([_video_dataset()]))
    validate_dpo_config(_h3_trainer([_video_dataset()], selected="minimax_h3:e3"))
    validate_dpo_config(_h3_trainer([_video_dataset(control_path="E:/pairs/ctrl")]))
    validate_dpo_config(_h3_trainer([_video_dataset(folder_path=None, rejected_path=None,
                                                    dpo_pairs_path="E:/pairs/pairs.jsonl")]))
    with pytest.raises(ValueError, match="do_audio"):
        validate_dpo_config(_h3_trainer([_video_dataset(do_audio=True)]))
    with pytest.raises(ValueError, match="cache latents"):
        validate_dpo_config(_h3_trainer([_video_dataset(cache_latents_to_disk=False)]))
    with pytest.raises(ValueError, match="deterministic frame selection"):
        validate_dpo_config(_h3_trainer([_video_dataset(shrink_video_to_frames=False)]))
    with pytest.raises(ValueError, match="text-to-image"):
        validate_dpo_config(_h3_trainer([_video_dataset()], arch="minimax_h3_ref2va", selected="minimax_h3_ref2va"))
    with pytest.raises(ValueError, match="MiniMax-H3 only"):
        validate_dpo_config(_h3_trainer([_video_dataset(control_path=None)], arch="moss_image", selected="moss_image",
                                        assistant=None))
    with pytest.raises(ValueError, match="rejected_path or dpo_pairs_path"):
        validate_dpo_config(_h3_trainer([DatasetConfig(folder_path="x", buckets=True, cache_latents_to_disk=True)]))
    with pytest.raises(ValueError, match="alternatives"):
        DatasetConfig(folder_path="x", rejected_path="y", dpo_pairs_path="z.jsonl")
    assert dataset_is_preference({"dpo_pairs_path": "z.jsonl"}) and not dataset_is_preference({"folder_path": "x"})
    # the image-arm guard still forbids control images for non-H3 models
    with pytest.raises(ValueError, match="control_path"):
        validate_dpo_config_options(DatasetConfig(folder_path="x", rejected_path="y", buckets=True,
                                                  control_path="c"))


# ---------------------------------------------------------------------------
# dataset: paired video folders, JSONL manifests, caches, RAWR identity
# ---------------------------------------------------------------------------
class _FakeVideoSd:
    is_audio_model = False
    is_multimodal_llm = False
    is_xl = False
    is_vega = False
    is_ssd = False
    load_rgba = False
    cache_latents_as_uint8 = False
    torch_dtype = torch.float32
    device_torch = torch.device("cpu")
    device = "cpu"
    te_padding_side = "right"
    encode_control_in_text_embeddings = True
    encode_first_frame_in_text_embeddings = False
    text_embedding_uses_target_size = False
    dopsd_self_ref = False
    use_raw_control_images = False
    supports_video_control_images = False
    has_multiple_control_images = False
    vae = None
    unet = None

    def __init__(self):
        self.encode_calls = []

    def get_bucket_divisibility(self):
        return 8

    def get_latent_space_version(self):
        return "fake-video-vae"

    def get_text_embedding_space_version(self):
        return "fake-te"

    def save_device_state(self):
        pass

    def set_device_state_preset(self, *args, **kwargs):
        pass

    def restore_device_state(self):
        pass

    def encode_images(self, imgs):
        # (B, T, C, H, W) clips -> (B, 4, T, h, w); (B, C, H, W) frames -> (B, 4, 1, h, w)
        self.encode_calls.append(tuple(imgs.shape))
        if imgs.ndim == 5:
            video = imgs.permute(0, 2, 1, 3, 4).float()
            return F.avg_pool3d(video[:, :1].repeat(1, 4, 1, 1, 1), (1, 8, 8))
        frames = imgs.float()
        return F.avg_pool2d(frames[:, :1].repeat(1, 4, 1, 1), 8).unsqueeze(2)


def _write_clip(path, color, frames=12, size=(96, 64)):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 24.0, size)
    assert writer.isOpened(), f"cv2 cannot write {path}"
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), color, np.uint8)
        start = (index * 8) % size[0]
        frame[:, start:start + 8] = 0
        writer.write(frame)
    writer.release()
    assert path.stat().st_size > 0


def _make_clip_tree(root, names, chosen_color=(10, 20, 255), rejected_color=(255, 20, 10)):
    chosen, rejected = root / "chosen", root / "rejected"
    for name in names:
        _write_clip(chosen / name, chosen_color)
        _write_clip(rejected / name, rejected_color)
        (chosen / name).with_suffix(".txt").write_text("chosen clip caption")
        (rejected / name).with_suffix(".txt").write_text("rejected caption must be ignored")
    return chosen, rejected


def _video_config(chosen, rejected, **kwargs):
    options = dict(folder_path=str(chosen), rejected_path=str(rejected), resolution=64, buckets=True,
                   caption_ext="txt", num_frames=5, fps=24, do_i2v=True, cache_latents_to_disk=True, num_workers=0)
    options.update(kwargs)
    return DatasetConfig(**options)


def test_video_folder_pairs_cache_both_arms_with_chosen_keyframe_only(tmp_path):
    chosen, rejected = _make_clip_tree(tmp_path, ["a.mp4", "sub/b.mp4"])
    sd = _FakeVideoSd()
    ds = AiToolkitDataset(_video_config(chosen, rejected), batch_size=1, sd=sd)
    assert ds.is_dpo and ds.is_video and len(ds.file_list) == 2
    item = ds._get_single_item(0)
    mate = item.rejected_item
    assert mate is not None and mate.path != item.path and mate.is_video
    assert mate.num_frames == item.num_frames == 5
    for attr in ("scale_to_width", "scale_to_height", "crop_x", "crop_y", "crop_width", "crop_height", "flip_x"):
        assert getattr(mate, attr) == getattr(item, attr), attr
    assert item.caption == "chosen clip caption" and mate.raw_caption is None
    assert item.is_latent_cached and mate.is_latent_cached
    assert item.get_latent_path() != mate.get_latent_path()
    assert item.get_latent_info_dict()["dpo_pair_signature"] == mate.get_latent_info_dict()["dpo_pair_signature"]
    assert mate.get_latent_info_dict()["dpo_arm"] == "rejected"
    assert "first_frame_latent" in load_file(item.get_latent_path())
    assert "first_frame_latent" not in load_file(mate.get_latent_path())

    batch = DataLoaderBatchDTO(file_items=[item])
    assert batch.latents.ndim == 5 and batch.latents.shape == batch.rejected_latents.shape
    assert batch.latents.shape[2] == 5
    assert not torch.equal(batch.latents, batch.rejected_latents)
    assert batch.first_frame_latents is not None and batch.first_frame_latents.shape[0] == 1
    assert batch.num_frames == 5 and batch.dataset_config.do_i2v
    # one VAE pass per arm plus one chosen keyframe
    assert sorted(len(shape) for shape in sd.encode_calls) == [4, 4, 5, 5, 5, 5]


def test_video_pairs_reject_random_frame_windows_and_audio(tmp_path):
    chosen, rejected = _make_clip_tree(tmp_path, ["a.mp4"])
    with pytest.raises(ValueError, match="deterministic frame selection"):
        AiToolkitDataset(_video_config(chosen, rejected, shrink_video_to_frames=False), batch_size=1, sd=_FakeVideoSd())
    with pytest.raises(ValueError, match="do_audio"):
        AiToolkitDataset(_video_config(chosen, rejected, do_audio=True), batch_size=1, sd=_FakeVideoSd())
    # a mate with a different frame size is refused at scan time
    _write_clip(rejected / "a.mp4", (255, 20, 10), size=(64, 64))
    with pytest.raises(ValueError, match="Video dimensions differ"):
        AiToolkitDataset(_video_config(chosen, rejected), batch_size=1, sd=_FakeVideoSd())


def _write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return path


def test_manifest_pairs_carry_prompt_control_and_weight(tmp_path):
    arm_a, arm_b = tmp_path / "arms" / "a4", tmp_path / "arms" / "a1"
    _write_clip(arm_a / "held_1.mp4", (10, 20, 255))
    _write_clip(arm_b / "held_1.mp4", (255, 20, 10))
    _write_clip(arm_a / "held_2.mp4", (10, 200, 25))
    _write_clip(arm_b / "other_name.mp4", (200, 20, 10))
    control = tmp_path / "ctrl" / "held_1.png"
    control.parent.mkdir(parents=True)
    cv2.imwrite(str(control), np.full((64, 96, 3), 128, np.uint8))
    manifest = _write_manifest(tmp_path / "reports" / "pairs.jsonl", [
        {"pair_id": "p1", "prompt": "a glass refills itself", "prompt_source": "prompts_file",
         "chosen_video": str(arm_a / "held_1.mp4"), "rejected_video": str(arm_b / "held_1.mp4"),
         "control_path": str(control), "weight": 0.5, "margin": 1.0, "cpu_metrics": {"x": 1}},
        {"pair_id": "p2", "prompt": "dominoes stand back up",
         "chosen": os.path.relpath(arm_a / "held_2.mp4", manifest_dir := tmp_path / "reports"),
         "rejected": os.path.relpath(arm_b / "other_name.mp4", manifest_dir)},
    ])
    cfg = DatasetConfig(dpo_pairs_path=str(manifest), resolution=64, buckets=True, num_frames=5,
                        cache_latents_to_disk=True, num_workers=0)
    assert dataset_is_preference(cfg)
    ds = AiToolkitDataset(cfg, batch_size=2, sd=_FakeVideoSd())
    assert ds.is_dpo and len(ds.file_list) == 2 and ds.dataset_path == str(manifest)
    items = {os.path.basename(item.path): item for item in (ds._get_single_item(i) for i in range(2))}
    first, second = items["held_1.mp4"], items["held_2.mp4"]
    assert first.caption == "a glass refills itself" and second.caption == "dominoes stand back up"
    assert first.rejected_item.path == str(arm_b / "held_1.mp4")
    assert os.path.normcase(second.rejected_item.path) == os.path.normcase(str(arm_b / "other_name.mp4"))
    assert os.path.normcase(first.control_path) == os.path.normcase(str(control)) and first.has_control_image
    assert second.control_path is None
    assert first.loss_multiplier == 0.5 and second.loss_multiplier == 1.0
    assert first.is_latent_cached and first.rejected_item.is_latent_cached
    batch = DataLoaderBatchDTO(file_items=[first, second])
    assert batch.latents.shape == batch.rejected_latents.shape and batch.latents.shape[0] == 2
    assert batch.loss_multiplier_list == [0.5, 1.0]
    assert batch.get_caption_list() == ["a glass refills itself", "dominoes stand back up"]
    # the manifest's control image conditions the chosen caption's text embedding identity
    info = first.get_text_embedding_info_dict()
    assert "control_paths" in info

    # RAWR identity: manifest prompts and rejected files are part of it, and
    # rebuilt lazy pairs restore mirrored geometry
    from training_extras.rawr_stochastic import _dataset_state, _restore_dataset, dataset_identity
    identity = dataset_identity(ds)
    saved = _dataset_state(ds)
    saved["items"][0]["crop_x"] = 3
    _restore_dataset(ds, saved)
    restored = ds.file_list.get_for_load(0)
    assert restored.crop_x == restored.rejected_item.crop_x == 3
    _write_clip(arm_b / "held_1.mp4", (0, 0, 0))
    changed = AiToolkitDataset(cfg, batch_size=2, sd=_FakeVideoSd())
    assert dataset_identity(changed) != identity
    for item in changed.file_list:
        if os.path.basename(item.path) == "held_1.mp4":
            assert item.get_latent_path() != first.get_latent_path()
            assert item.rejected_item.get_latent_path() != first.rejected_item.get_latent_path()


def test_manifest_rejects_placeholders_and_bad_rows(tmp_path):
    arm_a, arm_b = tmp_path / "a4", tmp_path / "a1"
    _write_clip(arm_a / "x.mp4", (10, 20, 255))
    _write_clip(arm_b / "x.mp4", (255, 20, 10))
    placeholder = _write_manifest(tmp_path / "placeholder.jsonl", [
        {"prompt": "<prompt for x>", "prompt_source": "placeholder",
         "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "x.mp4")}])
    with pytest.raises(ValueError, match="placeholder"):
        read_dpo_pairs_manifest(str(placeholder))
    rows = read_dpo_pairs_manifest(str(placeholder), default_caption="a time-reversed clip")
    assert rows[0]["prompt"] == "a time-reversed clip" and rows[0]["loss_multiplier"] == 1.0
    ds = AiToolkitDataset(DatasetConfig(dpo_pairs_path=str(placeholder), resolution=64, buckets=True, num_frames=5,
                                        default_caption="a time-reversed clip", num_workers=0),
                          batch_size=1, sd=_FakeVideoSd())
    assert ds._get_single_item(0).caption == "a time-reversed clip"
    with pytest.raises(ValueError, match="placeholder"):
        AiToolkitDataset(DatasetConfig(dpo_pairs_path=str(placeholder), resolution=64, buckets=True, num_frames=5,
                                       num_workers=0), batch_size=1, sd=_FakeVideoSd())

    bad = [
        ({"prompt": "p", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_a / "x.mp4")}, "same file"),
        ({"prompt": "p", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "missing.mp4")}, "does not exist"),
        ({"prompt": "p", "chosen_video": str(arm_a / "x.mp4")}, "needs one of"),
        ({"prompt": "p", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "x.mp4"), "weight": -1}, "weight"),
        ({"prompt": "p", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "x.mp4"),
          "control_path": str(arm_b / "x.mp4")}, "control_path"),
    ]
    for row, message in bad:
        path = _write_manifest(tmp_path / "bad.jsonl", [row])
        with pytest.raises(ValueError, match=message):
            read_dpo_pairs_manifest(str(path))
    duplicate = _write_manifest(tmp_path / "dup.jsonl", [
        {"prompt": "p", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "x.mp4")},
        {"prompt": "q", "chosen_video": str(arm_a / "x.mp4"), "rejected_video": str(arm_b / "x.mp4")}])
    with pytest.raises(ValueError, match="listed twice"):
        read_dpo_pairs_manifest(str(duplicate))
    (tmp_path / "broken.jsonl").write_text("{not json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        read_dpo_pairs_manifest(str(tmp_path / "broken.jsonl"))
    with pytest.raises(ValueError, match="does not exist"):
        read_dpo_pairs_manifest(str(tmp_path / "nope.jsonl"))


def test_real_rl011_candidate_manifest_imports():
    if not REAL_MANIFEST or not os.path.isfile(REAL_MANIFEST):
        pytest.skip("AITK_RL001_REAL_MANIFEST not set to a local RL-011 candidate manifest")
    # the bridge export carries placeholder prompts: refused without a caption
    with pytest.raises(ValueError, match="placeholder"):
        read_dpo_pairs_manifest(REAL_MANIFEST)
    rows = read_dpo_pairs_manifest(REAL_MANIFEST, default_caption="a4 rewind clip")
    assert len(rows) == 8
    for row in rows:
        assert os.path.isfile(row["chosen"]) and os.path.isfile(row["rejected"])
        assert os.path.basename(os.path.dirname(row["chosen"])) == "a4"
        assert os.path.basename(os.path.dirname(row["rejected"])) == "a1"
        assert os.path.basename(row["chosen"]) == os.path.basename(row["rejected"])
        assert row["prompt"] == "a4 rewind clip" and row["loss_multiplier"] == 1.0
        assert row["margin"] == 1.0 and row["control_path"] is None and row["pair_id"]
    # both arms of the first pair share the frame size the loader will require
    from toolkit.data_transfer_object.data_loader import read_media_size
    chosen_size = read_media_size(rows[0]["chosen"], False, True, False)
    rejected_size = read_media_size(rows[0]["rejected"], False, True, False)
    assert chosen_size[:2] == rejected_size[:2] and chosen_size[2] > 5
    cfg = DatasetConfig(dpo_pairs_path=REAL_MANIFEST, buckets=True, num_frames=124, resolution=384,
                        cache_latents_to_disk=True, cache_text_embeddings=True, do_i2v=True,
                        default_caption="a4 rewind clip")
    validate_dpo_config(_h3_trainer([cfg]))


# ---------------------------------------------------------------------------
# held paired validation on video pairs: sequential arms + reference cache
# ---------------------------------------------------------------------------
class _SchedulerConfig:
    num_train_timesteps = 1000


class _Scheduler:
    config = _SchedulerConfig()


class _Unet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))


class _FakeNetwork:
    def __init__(self):
        self.is_active = False
        self.multiplier = 7.0

    def __enter__(self):
        self.is_active = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.is_active = False


class _VideoValidationTrainer:
    def __init__(self, tmp_path):
        self.sd = SimpleNamespace(
            unet=_Unet(), torch_dtype=torch.float32, device_torch=torch.device("cpu"), noise_scheduler=_Scheduler(),
            is_flow_matching=True, prediction_type="flow", is_edit=False, device="cpu",
            add_noise=lambda original, noise, timesteps: torch.zeros_like(original),
            get_loss_target=lambda *, noise, batch, timesteps: torch.ones_like(noise),
        )
        self.sd.unet.train()
        self.network = _FakeNetwork()
        self.device_torch = torch.device("cpu")
        self.step_num = 17
        self.save_root = str(tmp_path)
        self.additional_logs = {}
        self.train_config = SimpleNamespace(
            loss_type="dpo", dpo_beta=2.0, dpo_anchor_weight=0.0, dpo_sft_weight=0.0,
            validation_config=SimpleNamespace(validation_sigmas=[0.25, 0.75]),
        )
        self._validation_cache = None
        self.calls = []
        self.aux_seen = []

    def predict_noise(self, noisy_latents, timesteps, conditional_embeds, batch=None):
        pair_count = noisy_latents.shape[0]
        assert batch is not None and batch.dpo_arm in ("chosen", "rejected")
        assert batch.dataset_config.do_i2v and batch.num_frames == 3
        assert batch.first_frame_latents.shape[0] == pair_count and batch.aux_noise_rows == pair_count
        assert len(conditional_embeds.text_embeds) == pair_count
        noise = MinimaxH3Model._aux_noise(batch, "keyframe_noise", (pair_count, 1), noisy_latents.device,
                                          torch.float32)
        self.aux_seen.append(noise.clone())
        self.calls.append((self.network.is_active, batch.dpo_arm))
        if not self.network.is_active:
            return torch.zeros_like(noisy_latents)
        return torch.ones_like(noisy_latents) if batch.dpo_arm == "chosen" else torch.zeros_like(noisy_latents)


def _video_validation_cache(pair_count=2):
    embeds = AdvancedPromptEmbeds(text_embeds=[torch.ones(3, 4) * i for i in range(pair_count)])
    return {
        "latents": torch.zeros(pair_count * 2, 1, 3, 2, 2),
        "noise": torch.zeros(pair_count, 1, 3, 2, 2),
        "embeds": embeds,
        "loss_multipliers": [1.0] * pair_count,
        "chosen_image_ids": ["a.mp4", "sub/b.mp4"][:pair_count],
        "num_frames": 3,
        "do_i2v": True,
        "first_frame_latents": torch.zeros(pair_count, 1, 1, 2, 2),
    }


def test_video_paired_validation_runs_arms_separately_with_shared_aux_noise_and_ref_cache(tmp_path, capsys):
    trainer = _VideoValidationTrainer(tmp_path)
    entry = _video_validation_cache()
    trainer._validation_cache = {"paired": True, "native_batches": [entry]}
    tv.validate(trainer)
    logs = dict(trainer.additional_logs)
    assert logs["val/dpo/margin"] == pytest.approx(1.0)
    assert logs["val/dpo/accuracy"] == pytest.approx(1.0)
    assert logs["val/dpo/loss"] == pytest.approx(-F.logsigmoid(torch.tensor(1.0)).item())
    assert logs["val/dpo/chosen_delta"] == pytest.approx(-1.0) and logs["val/dpo/rejected_delta"] == pytest.approx(0.0)
    assert logs["val/dpo/accuracy/sigma_0.25"] == pytest.approx(1.0)
    # 2 sigmas x (2 reference arms + 2 policy arms), every call a B-row arm pass
    assert trainer.calls == [(False, "chosen"), (False, "rejected"), (True, "chosen"), (True, "rejected")] * 2
    # the four passes of a sigma share one aux draw; sigmas get their own
    assert torch.equal(trainer.aux_seen[0], trainer.aux_seen[1]) and torch.equal(trainer.aux_seen[0], trainer.aux_seen[3])
    assert torch.equal(trainer.aux_seen[4], trainer.aux_seen[7])
    assert "dpo_ref_cache_hits=0/2" in capsys.readouterr().out
    first_logs = logs

    # second pass: reference errors come from the cache, policy still runs both arms
    trainer.calls.clear()
    aux_first = [value.clone() for value in trainer.aux_seen]
    trainer.aux_seen.clear()
    tv.validate(trainer)
    assert trainer.calls == [(True, "chosen"), (True, "rejected")] * 2
    assert "dpo_ref_cache_hits=2/2" in capsys.readouterr().out
    assert dict(trainer.additional_logs) == first_logs
    # a cache hit sees the same policy aux draw as the miss did (fixed rng per sigma)
    assert torch.equal(trainer.aux_seen[0], aux_first[2]) and torch.equal(trainer.aux_seen[2], aux_first[6])

    def reference_calls():
        return sum(1 for active, _ in trainer.calls if not active)

    def policy_calls():
        return sum(1 for active, _ in trainer.calls if active)

    # the reference changes -> cache invalidated -> reference arms recomputed
    trainer.calls.clear()
    with torch.no_grad():
        trainer.sd.unet.dummy.add_(1)
    tv.validate(trainer)
    assert reference_calls() == 4 and policy_calls() == 4
    assert "dpo_ref_cache_hits=0/2" in capsys.readouterr().out
    # changing a fixed input (the keyframe) also invalidates
    trainer.calls.clear()
    entry["first_frame_latents"].add_(1)
    tv.validate(trainer)
    assert reference_calls() == 4
    trainer.calls.clear()
    tv.validate(trainer)
    assert reference_calls() == 0 and policy_calls() == 4
    assert (tmp_path / "validation.jsonl").exists()


def test_video_paired_validation_config_accepts_i2v_and_manifests(tmp_path):
    arm_a, arm_b = tmp_path / "held" / "a4", tmp_path / "held" / "a1"
    _write_clip(arm_a / "h.mp4", (10, 20, 255))
    _write_clip(arm_b / "h.mp4", (255, 20, 10))
    manifest = _write_manifest(tmp_path / "held" / "pairs.jsonl", [
        {"prompt": "held prompt", "chosen_video": str(arm_a / "h.mp4"), "rejected_video": str(arm_b / "h.mp4")}])
    trainer = SimpleNamespace(
        train_config=SimpleNamespace(loss_type="dpo", dpo_feedback=None),
        network=object(),
        sd=SimpleNamespace(encode_control_in_text_embeddings=True),
        datasets=[SimpleNamespace(folder_path=str(tmp_path / "train" / "chosen"),
                                  rejected_path=str(tmp_path / "train" / "rejected"), dpo_pairs_path=None)],
        datasets_reg=None, dataset_configs=None,
    )
    cfg = SimpleNamespace(datasets=[{"dpo_pairs_path": str(manifest), "num_frames": 5, "do_i2v": True,
                                     "buckets": True, "resolution": 64}])
    assert tv._is_paired_validation(cfg)
    assert tv._validate_paired_validation_config(trainer, cfg) is True
    assert set(tv._manifest_media_paths(str(manifest))) == {
        os.path.normpath(str(arm_a / "h.mp4")), os.path.normpath(str(arm_b / "h.mp4"))}
    revision = tv._setup_revision(SimpleNamespace(datasets=cfg.datasets, seed=1, max_batches=2))
    assert any(str(manifest) == path for path, *_ in revision[-1])
    assert any(os.path.normpath(str(arm_a / "h.mp4")) == path for path, *_ in revision[-1])
    # a training clip reused as a held pair is refused
    trainer.datasets[0].dpo_pairs_path = str(manifest)
    with pytest.raises(ValueError, match="overlaps a training root"):
        tv._validate_paired_validation_config(trainer, cfg)
    # a mixed paired/unpaired validation set is still refused
    with pytest.raises(ValueError, match="Cannot mix"):
        tv._validate_paired_validation_config(trainer, SimpleNamespace(datasets=[
            {"dpo_pairs_path": str(manifest)}, {"folder_path": str(tmp_path / "plain")}]))
