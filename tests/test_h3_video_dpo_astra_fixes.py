"""Regression contracts for the Codex Astra 6.2 audit of MiniMax-H3 paired video DPO (RL-001, window 4A).

One test per finding, each failing on 7eb2d164 and passing with the fix. CPU only (CUDA hidden); the mock video
DiT, LoRA network and batch builders come from tests/test_h3_video_dpo.py.

  P0-1  sequential passes refuse stochastic LoRA modes (config + live network)
  P0-2  sequential passes refuse optimizers that step inside backward (startup + inside the pass)
  P0-3  unequal accumulation microbatches combine into the single-batch gradient and logged loss
  P0-4  a manifest row weight multiplies the dataset loss_multiplier
  P1-1  i2v keyframes use the model's keyframe recipe (latent cache and held setup) under a new cache key
  P1-2  a control image replaced in place changes the TE cache key; an undecodable control fails the pair
  P1-3  manifest control_path conditions uncached training and held validation embeddings
  P1-4  temporal mismatches fail at admission; one frame plan per pair; no single-arm frame substitution
  P1-5  no video bytes are read during a scan; cross-volume manifests; pooled manifest-only naming
  P1-6  RAWR dataset_identity sees row weight and control changes
  24 GB held setup: one arm per VAE call, text encoder staged after the VAE is parked
"""
import itertools
import json
import os
from contextlib import contextmanager
from copy import copy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

import training_extras.toolkit_validation as tv
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.advanced_prompt_embeds import AdvancedPromptEmbeds
from toolkit.config_modules import DatasetConfig, NetworkConfig
from toolkit.data_loader import AiToolkitDataset, get_dataloader_from_datasets
from toolkit.data_transfer_object.data_loader import DataLoaderBatchDTO
from toolkit.diffusion_dpo import validate_dpo_config
from toolkit.lora_special import LoRASpecialNetwork
from training_extras.rawr_stochastic import dataset_identity

from test_h3_video_dpo import (
    B, C, T, H, W, SILENCE_SHAPE,
    _FakeVideoSd, _MockVideoSD, _clear_grads, _h3_trainer, _make_batch, _make_network, _make_trainer,
    _perturb_lora, _run_dpo_step, _use_dtype, _video_config, _video_dataset, _write_clip, _write_manifest,
)

SMOKE_MANIFEST = r"C:\Users\someb\AI\AntigravityCentral\runs\20261205-fable-sprint\h3_rewind_dpo_pairs.jsonl"


def _write_png(path, size=(96, 64), value=128):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full((size[1], size[0], 3), value, np.uint8))
    return path


def _write_clip_fps(path, color, frames=12, size=(96, 64), fps=24.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), f"cv2 cannot write {path}"
    for index in range(frames):
        frame = np.full((size[1], size[0], 3), color, np.uint8)
        start = (index * 8) % size[0]
        frame[:, start:start + 8] = 0
        writer.write(frame)
    writer.release()


def _pair_tree(root, name="a.mp4", rejected_frames=12, rejected_fps=24.0):
    chosen, rejected = root / "chosen", root / "rejected"
    _write_clip(chosen / name, (10, 20, 255))
    _write_clip_fps(rejected / name, (255, 20, 10), frames=rejected_frames, fps=rejected_fps)
    (chosen / name).with_suffix(".txt").write_text("chosen clip caption")
    return chosen, rejected


def _manifest_dataset(tmp_path, rows_extra=(), **config):
    """Two manifest pairs (held_1 with a control image, held_2 without); returns (manifest, control, config)."""
    arm_a, arm_b = tmp_path / "arms" / "a4", tmp_path / "arms" / "a1"
    _write_clip(arm_a / "held_1.mp4", (10, 20, 255))
    _write_clip(arm_b / "held_1.mp4", (255, 20, 10))
    _write_clip(arm_a / "held_2.mp4", (10, 200, 25))
    _write_clip(arm_b / "held_2.mp4", (200, 20, 10))
    control = _write_png(tmp_path / "ctrl" / "held_1.png")
    rows = [
        {"prompt": "a glass refills itself", "chosen_video": str(arm_a / "held_1.mp4"),
         "rejected_video": str(arm_b / "held_1.mp4"), "control_path": str(control)},
        {"prompt": "dominoes stand back up", "chosen_video": str(arm_a / "held_2.mp4"),
         "rejected_video": str(arm_b / "held_2.mp4")},
    ]
    for index, extra in enumerate(rows_extra):
        rows[index].update(extra)
    manifest = _write_manifest(tmp_path / "reports" / "pairs.jsonl", rows)
    options = dict(dpo_pairs_path=str(manifest), resolution=64, buckets=True, num_frames=5, num_workers=0,
                   cache_latents_to_disk=False)
    options.update(config)
    return manifest, control, DatasetConfig(**options)


# ---------------------------------------------------------------------------
# P0-1: stochastic LoRA modes
# ---------------------------------------------------------------------------
def _make_dropout_network(sd, **lora_kwargs):
    network_config = NetworkConfig(type="lora", linear=4, linear_alpha=4, transformer_only=True)
    sd.model.requires_grad_(False)
    network = LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=4, alpha=4, multiplier=1.0, train_unet=True,
        train_text_encoder=False, network_config=network_config, network_type="lora", transformer_only=True,
        is_transformer=True, base_model=sd, target_lin_modules=["_MockVideoDiT"], **lora_kwargs,
    )
    network.model_ref = sd
    network.apply_to(None, sd.model, False, True)
    network.to("cpu", dtype=torch.float32)
    return network, network_config


def test_sequential_passes_refuse_stochastic_lora_modes_at_config_time():
    from toolkit.diffusion_dpo import sequential_passes_configured, stochastic_lora_modes
    trainer = _h3_trainer([_video_dataset()])
    assert sequential_passes_configured(trainer.train_config, trainer.dataset_configs) is True
    validate_dpo_config(trainer)  # dropout unset: fine

    trainer.network_config = NetworkConfig(type="lora", linear=64, linear_alpha=64, dropout=0.5)
    assert stochastic_lora_modes(trainer.network_config) == {"dropout": 0.5}
    with pytest.raises(ValueError, match="dropout=0.5"):
        validate_dpo_config(trainer)
    trainer.network_config = NetworkConfig(type="lora", linear=64, linear_alpha=64,
                                           network_kwargs={"module_dropout": 0.1, "rank_dropout": 0.2})
    with pytest.raises(ValueError, match="rank_dropout=0.2, module_dropout=0.1|module_dropout=0.1"):
        validate_dpo_config(trainer)
    # dropout: 0.0 is deterministic
    trainer.network_config = NetworkConfig(type="lora", linear=64, linear_alpha=64, dropout=0.0)
    validate_dpo_config(trainer)
    # the concatenated layout (one forward and one backward per arm set) keeps dropout available
    concatenated = _h3_trainer([_video_dataset()], dpo_sequential_video_passes=False)
    concatenated.network_config = NetworkConfig(type="lora", linear=64, linear_alpha=64, dropout=0.5)
    assert sequential_passes_configured(concatenated.train_config, concatenated.dataset_configs) is False
    validate_dpo_config(concatenated)
    # an explicit sequential layout on image pairs is refused too
    image_pairs = [DatasetConfig(folder_path="x", rejected_path="y", buckets=True)]
    assert sequential_passes_configured(SimpleNamespace(dpo_sequential_video_passes=None), image_pairs) is False
    assert sequential_passes_configured(SimpleNamespace(dpo_sequential_video_passes=True), image_pairs) is True


def test_sequential_passes_refuse_a_live_lora_with_dropout_before_any_forward():
    sd = _MockVideoSD()
    network, network_config = _make_dropout_network(sd, dropout=0.5)
    assert all(module.dropout == 0.5 for module in network.unet_loras) and network.unet_loras
    trainer = _make_trainer(sd, network, network_config)
    _perturb_lora(network)
    batch = _make_batch(do_i2v=False)
    with pytest.raises(ValueError, match="different masks in the probe and the replay"):
        _run_dpo_step(trainer, batch, sequential=True, seed=11)
    assert sd.prediction_calls == []  # refused before the reference passes
    assert all(parameter.grad is None for parameter in network.parameters())
    # the same network trains in the concatenated layout (single forward and backward per arm set)
    loss, grads, _ = _run_dpo_step(trainer, batch, sequential=False, seed=11)
    assert torch.isfinite(loss) and any(g is not None and torch.count_nonzero(g) > 0 for g in grads.values())
    # module / rank dropout are refused the same way
    for key in ("rank_dropout", "module_dropout"):
        sd2 = _MockVideoSD()
        network2, config2 = _make_dropout_network(sd2, **{key: 0.25})
        trainer2 = _make_trainer(sd2, network2, config2)
        with pytest.raises(ValueError, match=f"{key}=0.25"):
            _run_dpo_step(trainer2, _make_batch(do_i2v=False), sequential=True, seed=12)
    # a deterministic network passes the live check
    from toolkit.diffusion_dpo import assert_sequential_passes_supported
    sd3 = _MockVideoSD()
    network3, config3 = _make_network(sd3)
    assert_sequential_passes_supported(_make_trainer(sd3, network3, config3))


# ---------------------------------------------------------------------------
# P0-2: optimizers that step inside backward
# ---------------------------------------------------------------------------
class _StepInBackwardOptimizer:
    """A fused-style optimizer: every parameter steps in its post-accumulate-grad hook."""

    steps_in_backward = True

    def __init__(self, params, lr=0.1):
        self.lr = lr
        self.hook_calls = 0
        self.param_groups = [{"params": list(params)}]
        self._handles = [p.register_post_accumulate_grad_hook(self._step) for p in self.param_groups[0]["params"]]

    @torch.no_grad()
    def _step(self, parameter):
        self.hook_calls += 1
        parameter.sub_(self.lr * parameter.grad)
        parameter.grad = None

    def close(self):
        for handle in self._handles:
            handle.remove()


def test_sequential_passes_refuse_backward_stepping_optimizers(monkeypatch):
    sd = _MockVideoSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config)
    _perturb_lora(network)
    batch = _make_batch(do_i2v=False)
    trainable = [p for p in network.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in trainable]

    trainer.optimizer = _StepInBackwardOptimizer(trainable)
    with pytest.raises(ValueError, match="updates parameters inside backward"):
        _run_dpo_step(trainer, batch, sequential=True, seed=21, accum_scale=1.0)
    assert sd.prediction_calls == [] and trainer.optimizer.hook_calls == 0
    assert all(torch.equal(p.detach(), b) for p, b in zip(trainable, before))
    trainer.optimizer.close()
    # accelerate's wrapper exposes the real optimizer on .optimizer
    trainer.optimizer = SimpleNamespace(optimizer=SimpleNamespace(steps_in_backward=True))
    with pytest.raises(ValueError, match="inside backward"):
        _run_dpo_step(trainer, batch, sequential=True, seed=21, accum_scale=1.0)
    # an optimizer that steps in step() is fine
    trainer.optimizer = SimpleNamespace(steps_in_backward=False)
    loss, _, _ = _run_dpo_step(trainer, batch, sequential=True, seed=21, accum_scale=1.0)
    assert torch.isfinite(loss)

    # the hazard the guard closes: without it the hook fires once per backward, so the sequential layout
    # steps every parameter twice per pair (chosen arm, then rejected arm) while the 2B layout steps once
    monkeypatch.setattr("toolkit.diffusion_dpo.assert_sequential_passes_supported", lambda trainer: None)
    for p, b in zip(trainable, before):
        p.data.copy_(b)
    trainer.optimizer = _StepInBackwardOptimizer(trainable)
    _run_dpo_step(trainer, batch, sequential=False, seed=21, accum_scale=1.0)
    assert trainer.optimizer.hook_calls == len(trainable)
    trainer.optimizer.close()
    for p, b in zip(trainable, before):
        p.data.copy_(b)
    trainer.optimizer = _StepInBackwardOptimizer(trainable)
    _run_dpo_step(trainer, batch, sequential=True, seed=21, accum_scale=1.0)
    assert trainer.optimizer.hook_calls == 2 * len(trainable)
    trainer.optimizer.close()


def test_startup_accumulation_check_refuses_backward_stepping_optimizers_with_sequential_dpo():
    def fake(sequential, datasets, loss_type="dpo"):
        return SimpleNamespace(
            train_config=SimpleNamespace(gradient_accumulation_steps=1, gradient_accumulation=1, optimizer="automagic3",
                                         loss_type=loss_type, dpo_feedback=None, dpo_anchor_weight=0.0,
                                         dpo_sft_weight=0.0, dpo_sequential_video_passes=sequential,
                                         do_paramiter_swapping=False),
            dataset_configs=datasets, accelerator=None)

    fused = SimpleNamespace(steps_in_backward=True)
    stepping = SimpleNamespace(steps_in_backward=False)
    video = [_video_dataset()]
    image = [DatasetConfig(folder_path="x", rejected_path="y", buckets=True)]
    # automatic layout on video pairs = sequential -> refused
    with pytest.raises(ValueError, match="inside backward"):
        BaseSDTrainProcess._check_accumulation_support(fake(None, video), fused)
    with pytest.raises(ValueError, match="inside backward"):
        BaseSDTrainProcess._check_accumulation_support(fake(True, image), fused)
    # explicit concatenated layout, image pairs, ordinary loss, or a step()-stepping optimizer: admitted
    BaseSDTrainProcess._check_accumulation_support(fake(False, video), fused)
    BaseSDTrainProcess._check_accumulation_support(fake(None, image), fused)
    BaseSDTrainProcess._check_accumulation_support(fake(None, video, loss_type="mse"), fused)
    BaseSDTrainProcess._check_accumulation_support(fake(None, video), stepping)


# ---------------------------------------------------------------------------
# P0-3: unequal accumulation microbatches
# ---------------------------------------------------------------------------
def _make_pairs(pair_count, weights, seed=300):
    generator = torch.Generator().manual_seed(seed)
    chosen = torch.randn(pair_count, C, T, H, W, generator=generator)
    rejected = torch.randn(pair_count, C, T, H, W, generator=generator)
    dataset_config = SimpleNamespace(do_i2v=False, do_audio=False, num_frames=T)
    prompt_embeds = _MockVideoSD().encode_prompt([f"pair {i}" for i in range(pair_count)])
    batch = DataLoaderBatchDTO.__new__(DataLoaderBatchDTO)
    batch.file_items = [
        SimpleNamespace(is_reg=False, caption=f"pair {i}", network_weight=1.0, loss_multiplier=weights[i],
                        dataset_config=dataset_config, num_frames=T, pair_index=i)
        for i in range(pair_count)
    ]
    batch.latents, batch.rejected_latents = chosen, rejected
    batch.tensor = batch.rejected_tensor = None
    batch.prompt_embeds = prompt_embeds
    batch.loss_multiplier_list = list(weights)
    batch.mask_tensor = batch.unconditional_tensor = batch.unconditional_latents = batch.unaugmented_tensor = None
    batch.sigmas = None
    batch.first_frame_latents = None
    batch.num_frames = T
    return batch


def _slice_pairs(batch, start, stop):
    part = copy(batch)
    part.file_items = batch.file_items[start:stop]
    part.latents = batch.latents[start:stop]
    part.rejected_latents = batch.rejected_latents[start:stop]
    part.prompt_embeds = AdvancedPromptEmbeds(text_embeds=batch.prompt_embeds.text_embeds[start:stop])
    part.loss_multiplier_list = batch.loss_multiplier_list[start:stop]
    return part


class _PairSeededSD(_MockVideoSD):
    """The mock DiT's silent-audio rows come from a per-pair seed instead of one draw per batch."""

    def get_noise_prediction(self, latent_model_input, timestep, text_embeddings, batch=None, **kwargs):
        store = getattr(batch, "aux_noise", None) if batch is not None else None
        if isinstance(store, dict) and "audio_silence" not in store:
            rows = int(getattr(batch, "aux_noise_rows", 0) or len(batch.file_items))
            store["audio_silence"] = torch.stack([
                torch.randn(SILENCE_SHAPE, generator=torch.Generator().manual_seed(500 + item.pair_index))
                for item in batch.file_items[:rows]]).to(latent_model_input.dtype)
        return super().get_noise_prediction(latent_model_input, timestep, text_embeddings, batch=batch, **kwargs)


def _deterministic_preprocess(trainer):
    """Per-pair noise and one timestep, so the draws do not depend on how pairs are batched."""
    def preprocess(paired, *, shared_pair_noise=False):
        pair_count = len(paired.file_items)
        noise = torch.stack([
            torch.randn(C, T, H, W, generator=torch.Generator().manual_seed(1000 + item.pair_index))
            for item in paired.file_items]).to(paired.latents.dtype)
        noise = torch.cat((noise, noise)) if shared_pair_noise else noise
        timesteps = torch.full((noise.shape[0],), 500.0)
        noisy = trainer.sd.add_noise(paired.latents, noise, timesteps)
        return noisy, noise, timesteps, [item.caption for item in paired.file_items], None
    return preprocess


def _accumulate_window(trainer, batches, sequential):
    trainer.train_config.dpo_sequential_video_passes = sequential
    trainer.is_grad_accumulation_step = True  # the host steps later; gradients stay on the parameters
    trainer.steps_this_boundary = 0
    trainer.lr_scheduler = SimpleNamespace(step=lambda: None)
    trainer._dpo_metric_totals = None
    trainer.additional_logs = {}
    _clear_grads(trainer.network)
    loss_dict = SDTrainer.hook_train_loop(trainer, batches)
    grads = {name: p.grad.detach().clone() for name, p in trainer.network.named_parameters()
             if p.requires_grad and p.grad is not None}
    return loss_dict["loss"].item(), grads


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "concatenated"])
def test_unequal_accumulation_microbatches_match_the_single_batch_objective(sequential):
    sd = _PairSeededSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config, dpo_anchor_weight=8.0, dpo_sft_weight=0.5)
    trainer.process_general_training_batch = _deterministic_preprocess(trainer)
    _perturb_lora(network)
    weights = (1.0, 0.5, 2.0, 0.25)
    four = _make_pairs(4, weights)
    _use_dtype(trainer, four, torch.float64)
    three, one = _slice_pairs(four, 0, 3), _slice_pairs(four, 3, 4)

    loss_four, grads_four = _accumulate_window(trainer, [four], sequential)
    loss_split, grads_split = _accumulate_window(trainer, [three, one], sequential)
    assert grads_four and grads_four.keys() == grads_split.keys()
    for name, grad in grads_four.items():
        assert torch.allclose(grad, grads_split[name], atol=1e-10, rtol=0.0), name
    assert loss_split == pytest.approx(loss_four, abs=1e-10)

    # the 3 + 1 window is a real test: averaging the two microbatch means (the old scaling) is another number
    loss_three, _ = _accumulate_window(trainer, [three], sequential)
    loss_one, _ = _accumulate_window(trainer, [one], sequential)
    assert (loss_three + loss_one) / 2 != pytest.approx(loss_four, abs=1e-6)
    # equal microbatches keep the historical 1 / n_accum scaling exactly
    loss_pairs, grads_pairs = _accumulate_window(trainer, [_slice_pairs(four, 0, 2), _slice_pairs(four, 2, 4)], sequential)
    assert loss_pairs == pytest.approx(loss_four, abs=1e-10)
    for name, grad in grads_four.items():
        assert torch.allclose(grad, grads_pairs[name], atol=1e-10, rtol=0.0), name


# ---------------------------------------------------------------------------
# P0-4: manifest row weight x dataset loss_multiplier
# ---------------------------------------------------------------------------
def test_manifest_row_weight_multiplies_the_dataset_loss_multiplier(tmp_path):
    _, _, zero = _manifest_dataset(tmp_path / "zero", rows_extra=({}, {"weight": 2.0}), loss_multiplier=0.0)
    items = [AiToolkitDataset(zero, batch_size=1, sd=None)._get_single_item(i) for i in range(2)]
    assert [item.loss_multiplier for item in items] == [0.0, 0.0]
    assert DataLoaderBatchDTO(file_items=items).loss_multiplier_list == [0.0, 0.0]

    _, _, half = _manifest_dataset(tmp_path / "half", rows_extra=({"weight": 2.0}, {}), loss_multiplier=0.5)
    ds = AiToolkitDataset(half, batch_size=1, sd=None)
    by_name = {os.path.basename(item.path): item for item in (ds._get_single_item(i) for i in range(2))}
    assert by_name["held_1.mp4"].loss_multiplier == pytest.approx(1.0)  # 0.5 x 2.0
    assert by_name["held_2.mp4"].loss_multiplier == pytest.approx(0.5)  # row factor defaults to 1

    _, _, plain = _manifest_dataset(tmp_path / "plain", rows_extra=({"weight": 0.5}, {}))
    ds = AiToolkitDataset(plain, batch_size=1, sd=None)
    by_name = {os.path.basename(item.path): item for item in (ds._get_single_item(i) for i in range(2))}
    assert by_name["held_1.mp4"].loss_multiplier == 0.5 and by_name["held_2.mp4"].loss_multiplier == 1.0


# ---------------------------------------------------------------------------
# P1-1: i2v keyframes through the model's keyframe recipe
# ---------------------------------------------------------------------------
class _KeyframeSd(_FakeVideoSd):
    """A model with its own keyframe recipe, like MinimaxH3Model.encode_keyframe_latents."""

    def __init__(self):
        super().__init__()
        self.keyframe_calls = []

    def encode_keyframe_latents(self, frames):
        assert frames.ndim == 5 and frames.shape[2] == 1, frames.shape
        self.keyframe_calls.append(tuple(frames.shape))
        pooled = F.avg_pool2d(frames[:, :1, 0].float().repeat(1, 4, 1, 1), 8).unsqueeze(2)
        return torch.full_like(pooled, 7.0)


def test_latent_cache_uses_the_keyframe_recipe_under_a_new_cache_key(tmp_path):
    chosen, rejected = _pair_tree(tmp_path / "recipe")
    sd = _KeyframeSd()
    ds = AiToolkitDataset(_video_config(chosen, rejected), batch_size=1, sd=sd)
    item = ds._get_single_item(0)
    # one keyframe call for the chosen clip, (B, C, 1, H, W); no 4-D encode_images keyframe pass
    assert sd.keyframe_calls == [(1, 3, 1, 56, 72)]  # (B, C, 1, H, W) at the 72x56 bucket
    assert all(len(shape) == 5 and shape[1] == 5 for shape in sd.encode_calls), sd.encode_calls
    batch = DataLoaderBatchDTO(file_items=[item])
    assert torch.all(batch.first_frame_latents == 7.0)
    assert item.get_latent_info_dict()["keyframe_encoder"] == "encode_keyframe_latents"
    # a model without the recipe keeps the generic path and the old key, so only affected caches rebuild
    chosen2, rejected2 = _pair_tree(tmp_path / "generic")
    generic = _FakeVideoSd()
    plain = AiToolkitDataset(_video_config(chosen2, rejected2), batch_size=1, sd=generic)._get_single_item(0)
    assert "keyframe_encoder" not in plain.get_latent_info_dict()
    assert sorted(len(shape) for shape in generic.encode_calls) == [4, 5, 5]
    assert os.path.basename(plain.get_latent_path()) != os.path.basename(item.get_latent_path())


# ---------------------------------------------------------------------------
# P1-2: control identity and undecodable controls
# ---------------------------------------------------------------------------
def test_control_image_replaced_in_place_changes_the_text_embedding_cache_key(tmp_path):
    manifest, control, cfg = _manifest_dataset(tmp_path)
    ds = AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd())
    item = next(ds._get_single_item(i) for i in range(2) if os.path.basename(ds._get_single_item(i).path) == "held_1.mp4")
    assert os.path.normcase(item.control_path) == os.path.normcase(str(control))
    before = item.get_text_embedding_path(recalculate=True)
    info = item.get_text_embedding_info_dict(force_source_identity=True)
    assert info["control_paths"][0]["size"] == control.stat().st_size
    # same name, other content: a bigger image and a later mtime
    stat = control.stat()
    _write_png(control, size=(128, 96), value=200)
    os.utime(control, ns=(stat.st_atime_ns + 2_000_000_000, stat.st_mtime_ns + 2_000_000_000))
    after = item.get_text_embedding_path(recalculate=True)
    assert after != before
    # unchanged file: stable key
    assert item.get_text_embedding_path(recalculate=True) == after


class _PromptSd(_FakeVideoSd):
    def __init__(self):
        super().__init__()
        self.prompt_calls = []

    def encode_prompt(self, prompts, control_images=None, **kwargs):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompt_calls.append((tuple(prompts), control_images is not None))
        return AdvancedPromptEmbeds(text_embeds=[torch.ones(3, 4) for _ in prompts])


def test_undecodable_control_fails_the_pair_instead_of_publishing_plain_text_under_its_key(tmp_path):
    manifest, control, cfg = _manifest_dataset(tmp_path, cache_text_embeddings=True)
    control.write_bytes(b"not an image")  # exists, has an image extension, cannot be decoded
    sd = _PromptSd()
    with pytest.raises(ValueError, match=r"Cannot decode control image .*held_1\.png.*chosen=.*held_1\.mp4.*rejected=.*held_1\.mp4"):
        AiToolkitDataset(cfg, batch_size=1, sd=sd)
    te_cache = tmp_path / "arms" / "a4" / "_t_e_cache"
    published = [p.name for p in te_cache.glob("*.safetensors")] if te_cache.exists() else []
    assert not any(name.startswith("held_1_") for name in published), published
    assert not any("a glass refills itself" in prompts for prompts, _ in sd.prompt_calls)


# ---------------------------------------------------------------------------
# P1-3: manifest controls in uncached training
# ---------------------------------------------------------------------------
class _ControlAwareMockSD(_MockVideoSD):
    def __init__(self):
        super().__init__()
        self.prompt_calls = []

    def encode_prompt(self, prompts, *args, control_images=None, **kwargs):
        listed = [prompts] if isinstance(prompts, str) else list(prompts)
        self.prompt_calls.append((tuple(listed), None if control_images is None else tuple(control_images.shape)))
        return super().encode_prompt(listed)


def test_uncached_training_encodes_manifest_controls_per_pair(tmp_path):
    control = _write_png(tmp_path / "ctrl.png")
    sd = _ControlAwareMockSD()
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config)
    trainer.train_config.unload_text_encoder = False
    _perturb_lora(network)
    batch = _make_batch(do_i2v=False)
    batch.prompt_embeds = None
    for index, item in enumerate(batch.file_items):
        item.path, item.rejected_path = f"chosen_{index}.mp4", f"rejected_{index}.mp4"
        item.crop_width, item.crop_height = W * 8, H * 8
    batch.file_items[0].control_path = str(control)
    batch.file_items[1].control_path = None
    loss, grads, _ = _run_dpo_step(trainer, batch, sequential=True, seed=31)
    assert torch.isfinite(loss) and any(g is not None and torch.count_nonzero(g) > 0 for g in grads.values())
    assert sd.prompt_calls == [(("chosen clip 0",), (1, 3, 64, 96)), (("chosen clip 1",), None)]
    # a model that cannot fold controls into its embedding refuses them instead of dropping them
    sd.encode_control_in_text_embeddings = False
    with pytest.raises(ValueError, match="control"):
        _run_dpo_step(trainer, batch, sequential=True, seed=31)
    # without controls the captions are still encoded as one plain batch
    batch.file_items[0].control_path = None
    sd.prompt_calls.clear()
    _run_dpo_step(trainer, batch, sequential=True, seed=31)
    assert sd.prompt_calls == [(("chosen clip 0", "chosen clip 1"), None)]


# ---------------------------------------------------------------------------
# P1-4: temporal admission, one frame plan per pair, no single-arm substitution
# ---------------------------------------------------------------------------
def test_pair_admission_requires_matching_frame_count_and_rate(tmp_path):
    chosen, rejected = _pair_tree(tmp_path / "frames", rejected_frames=10)
    with pytest.raises(ValueError, match=r"Invalid DPO pair: chosen=.*a\.mp4, rejected=.*a\.mp4: Video frame counts differ: chosen=12, rejected=10"):
        AiToolkitDataset(_video_config(chosen, rejected, cache_latents_to_disk=False), batch_size=1, sd=None)
    chosen, rejected = _pair_tree(tmp_path / "rate", rejected_fps=30.0)
    with pytest.raises(ValueError, match=r"Video frame rates differ: chosen=24 fps, rejected=30 fps"):
        AiToolkitDataset(_video_config(chosen, rejected, cache_latents_to_disk=False), batch_size=1, sd=None)
    # a matching mate is admitted and both arms carry the chosen clip's plan source
    chosen, rejected = _pair_tree(tmp_path / "ok")
    ds = AiToolkitDataset(_video_config(chosen, rejected, cache_latents_to_disk=False), batch_size=1, sd=None)
    item = ds._get_single_item(0)
    assert item.dpo_frame_source == item.rejected_item.dpo_frame_source == (12, 24.0)
    assert item.dpo_pair_paths == item.rejected_item.dpo_pair_paths == (item.path, item.rejected_item.path)
    assert item.frame_plan == item.rejected_item.frame_plan == [0, 3, 6, 8, 11]
    assert item.tensor.shape == item.rejected_item.tensor.shape == (5, 3, 56, 72)


def test_real_smoke_pairs_still_pass_admission():
    if not os.path.isfile(SMOKE_MANIFEST):
        pytest.skip("RL-001 smoke manifest not on this machine")
    rows = [json.loads(line) for line in open(SMOKE_MANIFEST, encoding="utf-8") if line.strip()]
    if not all(os.path.isfile(r["chosen_video"]) and os.path.isfile(r["rejected_video"]) for r in rows):
        pytest.skip("smoke clips not on this machine")
    cfg = DatasetConfig(dpo_pairs_path=SMOKE_MANIFEST, buckets=True, num_frames=124, resolution=384, fps=24,
                        do_i2v=True, num_workers=0, cache_latents_to_disk=False)
    ds = AiToolkitDataset(cfg, batch_size=1, sd=None)
    assert len(ds.file_list) == 8
    sources = {ds.file_list[i].dpo_frame_source for i in range(8)}
    assert sources == {(124, 24.0)}
    assert {(ds.file_list[i].width, ds.file_list[i].height) for i in range(8)} == {(768, 448)}


def test_a_mate_whose_metadata_moved_after_admission_is_refused_at_load(tmp_path):
    chosen, rejected = _pair_tree(tmp_path / "moved")
    ds = AiToolkitDataset(_video_config(chosen, rejected, cache_latents_to_disk=False), batch_size=1, sd=None)
    _write_clip_fps(rejected / "a.mp4", (255, 20, 10), frames=10)
    with pytest.raises(RuntimeError, match=r"DPO pair failed to load: chosen=.*a\.mp4, rejected=.*a\.mp4.*differs from the admitted pair plan \(12 frames at 24 fps\)"):
        ds._get_single_item(0)


class _FlakyCapture:
    """cv2.VideoCapture whose read() fails from a frame index on, for one clip only."""

    def __init__(self, real, path, target, fail_from):
        self._cap = real(path)
        self._active = os.path.normcase(os.path.abspath(path)) == target
        self._fail_from = fail_from
        self._pos = 0

    def isOpened(self):
        return self._cap.isOpened()

    def get(self, prop):
        return self._cap.get(prop)

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_POS_FRAMES:
            self._pos = int(value)
        return self._cap.set(prop, value)

    def grab(self):
        ok = self._cap.grab()
        if ok:
            self._pos += 1
        return ok

    def read(self):
        if self._active and self._pos >= self._fail_from:
            return False, None
        ok, frame = self._cap.read()
        if ok:
            self._pos += 1
        return ok, frame

    def release(self):
        self._cap.release()


class _TruncatedContainer:
    def __init__(self, container, keep):
        self._container, self._keep = container, keep

    def decode(self, **kwargs):
        return itertools.islice(self._container.decode(**kwargs), self._keep)

    def __getattr__(self, name):
        return getattr(self._container, name)


def test_a_frame_that_fails_to_decode_on_one_arm_fails_the_pair_instead_of_substituting(tmp_path, monkeypatch):
    import av
    chosen, rejected = _pair_tree(tmp_path / "flaky")
    target = os.path.normcase(os.path.abspath(str(rejected / "a.mp4")))
    real_capture, real_open = cv2.VideoCapture, av.open
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: _FlakyCapture(real_capture, path, target, fail_from=9))

    @contextmanager
    def truncated_open(path, *args, **kwargs):
        with real_open(path, *args, **kwargs) as container:
            yield _TruncatedContainer(container, 9) if os.path.normcase(os.path.abspath(path)) == target else container

    monkeypatch.setattr(av, "open", truncated_open)
    # plan [0, 3, 6, 8, 11]: frame 11 cannot be read on the rejected arm; the chosen arm is fine
    with pytest.raises(RuntimeError, match=r"DPO latent-cache prep failed.*Failed to read frames \[11\].*chosen=.*a\.mp4, rejected=.*a\.mp4"):
        AiToolkitDataset(_video_config(chosen, rejected), batch_size=1, sd=_FakeVideoSd())
    # an ordinary (unpaired) video item keeps its nearby-frame recovery
    plain_root = tmp_path / "plain"
    _write_clip(plain_root / "a.mp4", (10, 20, 255))
    (plain_root / "a.txt").write_text("plain caption")
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: _FlakyCapture(
        real_capture, path, os.path.normcase(os.path.abspath(str(plain_root / "a.mp4"))), fail_from=9))
    plain = DatasetConfig(folder_path=str(plain_root), resolution=64, buckets=True, caption_ext="txt", num_frames=5,
                          fps=24, num_workers=0)
    item = AiToolkitDataset(plain, batch_size=1, sd=None)._get_single_item(0)
    assert item.tensor.shape == (5, 3, 56, 72)


# ---------------------------------------------------------------------------
# P1-5: zero video byte reads, cross-volume manifests, pooled manifest naming
# ---------------------------------------------------------------------------
def test_dataset_scan_reads_no_video_bytes_and_binds_pairs_by_generation(tmp_path, monkeypatch):
    manifest, _, cfg = _manifest_dataset(tmp_path)
    import builtins
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and str(file).lower().endswith(".mp4") and "b" in mode and "r" in mode:
            raise AssertionError(f"video bytes read during the dataset scan: {file}")
        return real_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guarded_open)
        ds = AiToolkitDataset(cfg, batch_size=1, sd=None)
    item = ds._get_single_item(0)
    signature = item.get_latent_info_dict()["dpo_pair_signature"]
    assert signature.count("gen:") == 2 and str(item.rejected_item.path) in signature or "gen:" in signature
    assert item.dpo_source_digest.startswith("gen:") and str(item.rejected_item.dpo_source_digest).startswith("gen:")
    # touching the rejected clip (new mtime) gives both arms new cache paths; nothing is hashed for that
    mate = item.rejected_item.path
    stat = os.stat(mate)
    os.utime(mate, ns=(stat.st_atime_ns, stat.st_mtime_ns + 3_000_000_000))
    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guarded_open)
        changed = AiToolkitDataset(cfg, batch_size=1, sd=None)
    other = next(changed._get_single_item(i) for i in range(2)
                 if os.path.normcase(changed._get_single_item(i).path) == os.path.normcase(item.path))
    assert other.get_latent_path() != item.get_latent_path()
    assert other.rejected_item.get_latent_path() != item.rejected_item.get_latent_path()


def test_manifest_on_another_volume_than_its_clips_is_admitted(tmp_path, monkeypatch):
    manifest, _, cfg = _manifest_dataset(tmp_path)
    manifest_dir = os.path.normcase(os.path.dirname(os.path.abspath(str(manifest))))
    real_relpath = os.path.relpath

    def other_volume_relpath(path, start=os.curdir):
        if os.path.normcase(os.path.abspath(start)) == manifest_dir:
            raise ValueError("path is on mount 'E:', start on mount 'C:'")
        return real_relpath(path, start)

    with monkeypatch.context() as patch:
        patch.setattr(os.path, "relpath", other_volume_relpath)
        ds = AiToolkitDataset(cfg, batch_size=1, sd=None)
        items = [ds._get_single_item(i) for i in range(2)]
    assert len(ds.file_list) == 2
    for item in items:
        signature = item.get_latent_info_dict()["dpo_pair_signature"]
        assert signature.split("|")[0] == os.path.normcase(os.path.realpath(item.path))


def test_pooled_manifest_only_datasets_are_named_by_their_manifest(tmp_path, capsys):
    _, _, first = _manifest_dataset(tmp_path / "first")
    _, _, second = _manifest_dataset(tmp_path / "second")
    assert first.folder_path is None and second.folder_path is None
    loader = get_dataloader_from_datasets([first, second], batch_size=1, sd=None, pool_datasets=True)
    dataset = loader.dataset.datasets[0]
    assert dataset.is_pooled and len(dataset.file_list) == 4
    printed = capsys.readouterr().out
    assert "pairs.jsonl=2" in printed


# ---------------------------------------------------------------------------
# P1-6: RAWR dataset identity
# ---------------------------------------------------------------------------
def test_rawr_dataset_identity_sees_row_weight_and_control_changes(tmp_path):
    manifest, control, cfg = _manifest_dataset(tmp_path)
    identity = dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None))
    assert dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None)) == identity  # stable
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]

    rows[1]["weight"] = 0.0
    _write_manifest(manifest, rows)
    zero_weight = dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None))
    assert zero_weight != identity
    rows[1].pop("weight")

    other_control = _write_png(tmp_path / "ctrl" / "other.png", value=30)
    rows[0]["control_path"] = str(other_control)
    _write_manifest(manifest, rows)
    other = dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None))
    assert other != identity and other != zero_weight
    rows[0]["control_path"] = str(control)
    _write_manifest(manifest, rows)
    assert dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None)) == identity

    # the control replaced in place (same name) is a change as well
    stat = control.stat()
    _write_png(control, size=(128, 96), value=200)
    os.utime(control, ns=(stat.st_atime_ns + 2_000_000_000, stat.st_mtime_ns + 2_000_000_000))
    assert dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=None)) != identity


# ---------------------------------------------------------------------------
# 24 GB held setup: one arm per VAE call, text encoder after the VAE is parked
# ---------------------------------------------------------------------------
class _StagedSd:
    torch_dtype = torch.float32
    device_torch = torch.device("cpu")
    device = "cpu"
    is_edit = False
    encode_control_in_text_embeddings = True
    has_multiple_control_images = False

    def __init__(self):
        self.events = []
        self.active = None

    def set_device_state_preset(self, preset):
        self.events.append(("preset", preset))
        self.active = preset

    def restore_device_state(self):
        self.events.append(("restore", self.active))
        self.active = None

    def text_encoder_to(self, device):
        self.events.append(("text_encoder_to", str(device), self.active))

    def encode_images(self, pixels):
        self.events.append(("vae", pixels.shape[0], self.active))
        return F.avg_pool3d(pixels.permute(0, 2, 1, 3, 4)[:, :1].repeat(1, 4, 1, 1, 1), (1, 8, 8))

    def encode_keyframe_latents(self, frames):
        assert frames.ndim == 5 and frames.shape[2] == 1
        self.events.append(("keyframe", tuple(frames.shape), self.active))
        return torch.full((frames.shape[0], 4, 1, frames.shape[3] // 8, frames.shape[4] // 8), 7.0)

    def encode_prompt(self, prompts, control_images=None, **kwargs):
        prompts = [prompts] if isinstance(prompts, str) else list(prompts)
        self.events.append(("te", tuple(prompts), control_images is not None, self.active))
        return AdvancedPromptEmbeds(text_embeds=[torch.ones(3, 4) for _ in prompts])


class _StagedTrainer:
    def __init__(self, tmp_path, cfg):
        self.sd = _StagedSd()
        self.network = SimpleNamespace(is_active=False, multiplier=1.0)
        self.device_torch = torch.device("cpu")
        self.train_config = SimpleNamespace(validation_config=cfg, train_text_encoder=False, loss_type="dpo",
                                            unload_text_encoder=False, dpo_feedback=None)
        self.datasets = [SimpleNamespace(folder_path=str(tmp_path / "train" / "chosen"),
                                         rejected_path=str(tmp_path / "train" / "rejected"), dpo_pairs_path=None)]
        self.datasets_reg = None
        self.dataset_configs = None
        self.process_calls = []
        self._validation_cache = None

    def process_general_training_batch(self, batch, *, shared_pair_noise=False):
        self.process_calls.append((shared_pair_noise, batch.latents is None))
        if batch.latents is None:
            batch.latents = self.sd.encode_images(batch.tensor)
        rows = batch.latents.shape[0]
        pair_count = rows // 2 if shared_pair_noise else rows
        noise = torch.arange(pair_count, dtype=torch.float32).reshape(pair_count, 1, 1, 1, 1).expand(
            pair_count, *batch.latents.shape[1:]).clone()
        if shared_pair_noise:
            noise = torch.cat((noise, noise))
        timesteps = torch.full((rows,), 250.0)
        return torch.zeros_like(batch.latents), noise, timesteps, [item.caption for item in batch.file_items], None


def test_held_setup_encodes_arms_one_at_a_time_and_stages_the_text_encoder_after_the_vae(tmp_path, monkeypatch):
    held_a, held_b = tmp_path / "held" / "a4", tmp_path / "held" / "a1"
    for name in ("h1.mp4", "h2.mp4"):
        _write_clip(held_a / name, (10, 20, 255))
        _write_clip(held_b / name, (255, 20, 10))
    control = _write_png(tmp_path / "held" / "ctrl.png")
    manifest = _write_manifest(tmp_path / "held" / "pairs.jsonl", [
        {"prompt": "held one", "chosen_video": str(held_a / "h1.mp4"), "rejected_video": str(held_b / "h1.mp4"),
         "control_path": str(control)},
        {"prompt": "held two", "chosen_video": str(held_a / "h2.mp4"), "rejected_video": str(held_b / "h2.mp4")},
    ])
    cfg = SimpleNamespace(datasets=[{"dpo_pairs_path": str(manifest), "num_frames": 5, "do_i2v": True,
                                     "buckets": True, "resolution": 64}], seed=42, max_batches=5)
    trainer = _StagedTrainer(tmp_path, cfg)
    pair_count, frames = 2, 5
    pixels = torch.randn(pair_count, frames, 3, 64, 96, generator=torch.Generator().manual_seed(1))
    rejected_pixels = torch.randn(pair_count, frames, 3, 64, 96, generator=torch.Generator().manual_seed(2))
    dataset_config = SimpleNamespace(do_i2v=True, do_audio=False)
    batch = SimpleNamespace(
        file_items=[
            SimpleNamespace(path=str(held_a / "h1.mp4"), dataset_root=str(held_a), caption="held one",
                            rejected_item=SimpleNamespace(), rejected_path=str(held_b / "h1.mp4"),
                            control_path=str(control), crop_width=96, crop_height=64, dataset_config=dataset_config),
            SimpleNamespace(path=str(held_a / "h2.mp4"), dataset_root=str(held_a), caption="held two",
                            rejected_item=SimpleNamespace(), rejected_path=str(held_b / "h2.mp4"),
                            control_path=None, crop_width=96, crop_height=64, dataset_config=dataset_config),
        ],
        latents=None, rejected_latents=None, tensor=pixels, rejected_tensor=rejected_pixels,
        first_frame_latents=None, num_frames=frames, dataset_config=dataset_config,
        loss_multiplier_list=[1.0, 0.5],
    )
    import toolkit.data_loader as data_loader
    monkeypatch.setattr(data_loader, "get_dataloader_from_datasets", lambda configs, batch_size, sd: [batch])

    tv.setup(trainer)

    events = trainer.sd.events
    kinds = [event[0] for event in events]
    # two arm encodes and the keyframe under the VAE preset, then the text encoder in its own stage
    vae_calls = [event for event in events if event[0] == "vae"]
    assert [rows for _, rows, _ in vae_calls] == [pair_count, pair_count]  # one arm per VAE call, never 2B
    assert all(active == "cache_latents" for *_, active in vae_calls)
    keyframes = [event for event in events if event[0] == "keyframe"]
    assert keyframes == [("keyframe", (pair_count, 3, 1, 64, 96), "cache_latents")]
    te_calls = [event for event in events if event[0] == "te"]
    assert te_calls == [("te", ("held one",), True, "cache_text_encoder"), ("te", ("held two",), False, "cache_text_encoder")]
    assert kinds.index("te") > max(index for index, kind in enumerate(kinds) if kind in ("vae", "keyframe"))
    presets = [event for event in events if event[0] in ("preset", "restore")]
    assert presets == [("preset", "cache_latents"), ("restore", "cache_latents"),
                       ("preset", "cache_text_encoder"), ("restore", "cache_text_encoder")]
    assert "text_encoder_to" not in kinds
    # arm pixels are released as soon as each arm is encoded
    assert batch.tensor is None and batch.rejected_tensor is None
    assert trainer.process_calls == [(False, True), (False, True), (True, False)]
    entry = trainer._validation_cache["native_batches"][0]
    assert entry["latents"].shape == (2 * pair_count, 4, frames, 8, 12)
    assert entry["do_i2v"] is True and entry["num_frames"] == frames
    assert torch.all(entry["first_frame_latents"] == 7.0)
    assert len(entry["embeds"].text_embeds) == pair_count and entry["loss_multipliers"] == [1.0, 0.5]
    assert entry["chosen_image_ids"] == ["h1.mp4", "h2.mp4"]
