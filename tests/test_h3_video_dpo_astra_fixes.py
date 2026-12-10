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

Re-audit of 6ee131a9 (window 5A), the seven remaining edge cases, at the end of the file:
  P0-3  a fixed accumulation window refuses iterations with another pair count (fail closed; RAWR carries the count)
  P1-1  held i2v keyframes are encoded per item, bit-identical to the latent cache (real H3 posterior sampler)
  P1-4  a failed grab() retries the exact index through PyAV; NTSC rates are not their integer neighbours
  P1-5  the video pair key is the full file_generation record (inode / ctime), zero video byte reads
  P1-6  folder-resolved controls enter RAWR dataset_identity and the held cache revision
  P1    a manifest control_path on a model without text-embedding controls is refused (cached and uncached)
  P1    image-only online feedback is refused on MiniMax-H3 (config time and capture)
"""
import itertools
import json
import os
import re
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

# local 8-pair H3 rewind smoke manifest; set AITK_RL001_SMOKE_MANIFEST to its path to run that test
SMOKE_MANIFEST = os.environ.get("AITK_RL001_SMOKE_MANIFEST", "")


def test_astra_signoff_partial_dpo_resume_requires_saved_pair_count():
    from toolkit.optimizers import pending_grads
    from training_extras.rawr_checkpoint import restore_training_state

    param = torch.nn.Parameter(torch.ones(1))
    optimizer = torch.optim.SGD([param], lr=0.1)
    config = SimpleNamespace(loss_type="dpo", gradient_accumulation_steps=2, gradient_accumulation=1)
    grad = torch.tensor([0.5])
    state = dict(gradient_accumulation_steps=2, gradient_accumulation=1, next_accumulation_step=2,
                 gradients=[[grad]], gradient_locations=[[pending_grads.HIDDEN]])
    captured = {"payload": {"training_state": state}}
    for old_count in ({}, {"dpo_window_pair_count": None}):
        state.update(old_count)
        with pytest.raises(ValueError, match="pending gradients but no saved DPO pair count"):
            restore_training_state(optimizer, captured, config, trainer_step=1)
        assert param.grad is None
    state["dpo_window_pair_count"] = 3
    assert restore_training_state(optimizer, captured, config, trainer_step=1) == 2
    assert torch.equal(param.grad, grad)

    del state["dpo_window_pair_count"]
    config.loss_type = "mse"
    assert restore_training_state(optimizer, captured, config, trainer_step=1) == 2
    assert torch.equal(param.grad, grad)
    config.loss_type = "dpo"
    state.update(next_accumulation_step=1, gradients=[[None]], gradient_locations=[[None]])
    assert restore_training_state(optimizer, captured, config, trainer_step=2) == 1
    assert param.grad is None


def test_astra_signoff_pyav_pts_gap_refuses_pair(tmp_path, monkeypatch):
    import av

    chosen, rejected = _pair_tree(tmp_path / "pts")
    target = os.path.normcase(os.path.abspath(rejected / "a.mp4"))
    real_open = av.open
    # Do NOT sabotage cv2.VideoCapture: strict preference pairs must route through timestamp-validated
    # PyAV decoding even when OpenCV read() would have succeeded silently past a missing frame.

    class DroppedFrameContainer(_TruncatedContainer):
        def decode(self, **kwargs):
            return (frame for index, frame in enumerate(super().decode(**kwargs)) if index != 4)

    @contextmanager
    def dropped_frame_open(path, *args, **kwargs):
        with real_open(path, *args, **kwargs) as container:
            yield DroppedFrameContainer(container, 12) if os.path.normcase(os.path.abspath(path)) == target else container

    monkeypatch.setattr(av, "open", dropped_frame_open)
    cfg = _video_config(chosen, rejected, cache_latents_to_disk=False,
                        auto_frame_count=True, trim_auto_frame_count_tail=True)
    with pytest.raises(Exception, match=r"PyAV frame index 4 has presentation timestamp for frame 5") as error:
        AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd())._get_single_item(0)
    assert re.search(r"chosen=.*chosen[/\\]a\.mp4, rejected=.*rejected[/\\]a\.mp4", str(error.value))


def test_astra_signoff_held_bf16_scoring_matches_cached_h3_keyframe_noise_mix(tmp_path):
    from test_h3_video_dpo import MinimaxH3Model, _VideoValidationTrainer, _video_validation_cache

    trainer = _VideoValidationTrainer(tmp_path)
    trainer.sd.torch_dtype = torch.bfloat16
    entry = _video_validation_cache()
    keyframes = torch.randn(2, 24, 1, 2, 2, generator=torch.Generator().manual_seed(3))
    entry["first_frame_latents"] = keyframes
    trainer._validation_cache = {"paired": True, "native_batches": [entry]}
    h3 = MinimaxH3Model.__new__(MinimaxH3Model)
    checked = []

    def compare_condition(noisy_latents, timesteps, conditional_embeds, batch):
        shape = (1, 2, 2)
        actual, *_ = h3._build_condition(batch, shape, noisy_latents.device, noisy_latents.dtype)
        disk_batch = copy(batch)
        disk_batch.first_frame_latents = keyframes
        expected, *_ = h3._build_condition(disk_batch, shape, noisy_latents.device, noisy_latents.dtype)
        assert torch.equal(actual, expected)
        assert batch.first_frame_latents.dtype == keyframes.dtype
        checked.append(batch.dpo_arm)
        return torch.zeros_like(noisy_latents)

    trainer.predict_noise = compare_condition
    tv.validate(trainer)
    assert set(checked) == {"chosen", "rejected"}


def test_astra_signoff_held_revision_tracks_normalized_effective_controls(tmp_path):
    control_dir = tmp_path / "folder-controls"
    rejected_clip = tmp_path / "different_rejected_stem.mp4"
    _write_clip(rejected_clip, (255, 20, 10))
    manifest, override, dataset = _manifest_dataset(
        tmp_path, [{"rejected_video": str(rejected_clip)}], control_path_1=str(control_dir))
    effective = _write_png(control_dir / "held_2.png")
    ignored = [_write_png(control_dir / f"{stem}.png") for stem in ("held_1", rejected_clip.stem)]
    cfg = SimpleNamespace(datasets=[{"dpo_pairs_path": str(manifest), "control_path_1": str(control_dir)}],
                          seed=1, max_batches=2, resolution=64)
    initial = tv._setup_revision(cfg)
    cfg.datasets[0] = {"dpo_pairs_path": dataset.dpo_pairs_path, "control_path": dataset.control_path}
    assert tv._setup_revision(cfg) == initial
    for unused in ignored:
        _write_png(unused, size=(128, 96), value=200)
    assert tv._setup_revision(cfg) == initial
    cfg.datasets[0] = {"dpo_pairs_path": str(manifest), "control_path_1": str(control_dir)}
    _write_png(effective, size=(128, 96), value=200)
    changed = tv._setup_revision(cfg)
    assert changed != initial
    _write_png(override, size=(128, 96), value=200)
    assert tv._setup_revision(cfg) != changed


def test_astra_signoff_invalidation_reloads_and_reunloads_h3_text_encoder(tmp_path, monkeypatch):
    from test_h3_video_dpo import MinimaxH3Model
    from toolkit.unloader import FakeTextEncoder, unload_text_encoder

    manifest, control, dataset = _manifest_dataset(tmp_path / "held")
    cfg = SimpleNamespace(datasets=[dataset], seed=1, max_batches=1, resolution=64)
    trainer = _StagedTrainer(tmp_path, cfg)
    trainer.step_num = 1

    class RefreshSd(_StagedSd):
        validation_text_encoder = MinimaxH3Model.validation_text_encoder

        def _load_and_prepare_text_encoder(self):
            assert self.active == "cache_text_encoder"
            self.events.append(("load", self.active))
            encoder = torch.nn.Linear(1, 1)
            encoder.config = SimpleNamespace()
            return None, None, encoder

        def encode_prompt(self, prompts, **kwargs):
            assert self.text_encoder.config is not None
            return super().encode_prompt(prompts, **kwargs)

    trainer.sd = RefreshSd()
    trainer.sd.text_encoder = torch.nn.Linear(1, 1)
    trainer.sd.text_encoder.config = SimpleNamespace()
    row = tv._manifest_rows(manifest)[0]
    item = SimpleNamespace(path=row["chosen"], rejected_path=row["rejected"], caption=row["prompt"],
                           rejected_item=SimpleNamespace(), control_path=str(control), dataset_config=dataset,
                           crop_width=96, crop_height=64)
    batch = SimpleNamespace(file_items=[item], latents=torch.zeros(1, 4, 3, 2, 2),
                            rejected_latents=torch.ones(1, 4, 3, 2, 2), dataset_config=dataset,
                            loss_multiplier_list=[1.0], num_frames=5)
    monkeypatch.setattr("toolkit.data_loader.get_dataloader_from_datasets", lambda *args: [copy(batch)])
    monkeypatch.setattr(tv, "_validate_paired", lambda *args: (0, 0))

    tv.setup(trainer)
    original = trainer._validation_cache
    unload_text_encoder(trainer.sd)
    _write_png(control, size=(128, 96), value=200)
    tv.validate(trainer)
    assert trainer._validation_cache["setup_revision"] != original["setup_revision"]
    assert isinstance(trainer.sd.text_encoder, FakeTextEncoder)
    assert trainer.sd.events.count(("load", "cache_text_encoder")) == 1
    assert trainer.sd.active is None

    def fail_encode(*args, **kwargs):
        assert not isinstance(trainer.sd.text_encoder, FakeTextEncoder)
        raise ValueError("test prompt failure")

    refreshed = trainer._validation_cache
    monkeypatch.setattr(trainer.sd, "encode_prompt", fail_encode)
    _write_png(control, size=(96, 64))
    with pytest.raises(ValueError, match="test prompt failure"):
        tv.validate(trainer)
    assert isinstance(trainer.sd.text_encoder, FakeTextEncoder)
    assert trainer.sd.active is None
    assert trainer._validation_cache is refreshed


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
    if not SMOKE_MANIFEST or not os.path.isfile(SMOKE_MANIFEST):
        pytest.skip("AITK_RL001_SMOKE_MANIFEST not set to a local smoke manifest")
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
    # one keyframe per call (as the latent cacher encodes), never a B>1 call whose rows draw later seed blocks
    assert keyframes == [("keyframe", (1, 3, 1, 64, 96), "cache_latents")] * pair_count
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


# ===========================================================================
# Astra 6.2 re-audit of 6ee131a9 (window 5A): the seven remaining edge cases
# ===========================================================================
# P0-3 (re-audit): a fixed accumulation window refuses iterations with another pair count
# ---------------------------------------------------------------------------
def _window_trainer(sd, gas, sequential):
    network, network_config = _make_network(sd)
    trainer = _make_trainer(sd, network, network_config, dpo_anchor_weight=8.0, dpo_sft_weight=0.5,
                            gradient_accumulation_steps=gas, dpo_sequential_video_passes=sequential)
    trainer.process_general_training_batch = _deterministic_preprocess(trainer)
    _perturb_lora(network)
    trainer.lr_scheduler = SimpleNamespace(step=lambda: None)
    return trainer, network


def _open_window(trainer, network):
    _clear_grads(network)
    trainer._dpo_metric_totals = None
    trainer._dpo_window_pair_count = None


def _iteration(trainer, batches):
    """One trainer call (host iteration) of an open window; the host steps later so gradients stay put."""
    trainer.is_grad_accumulation_step = True
    trainer.steps_this_boundary = 0
    trainer.additional_logs = {}
    return SDTrainer.hook_train_loop(trainer, batches)


def _grads(network):
    return {name: p.grad.detach().clone() for name, p in network.named_parameters()
            if p.requires_grad and p.grad is not None}


@pytest.mark.parametrize("sequential", [True, False], ids=["sequential", "concatenated"])
def test_unequal_pair_counts_across_accumulation_steps_fail_closed_before_any_backward(sequential):
    """Astra's probe: gradient_accumulation_steps=2, an iteration of 3 pairs then one of 1 pair."""
    trainer, network = _window_trainer(_PairSeededSD(), gas=2, sequential=sequential)
    four = _make_pairs(4, (1.0, 0.5, 2.0, 0.25))
    _use_dtype(trainer, four, torch.float64)
    three, one = _slice_pairs(four, 0, 3), _slice_pairs(four, 3, 4)

    _open_window(trainer, network)
    _iteration(trainer, [three])
    assert trainer._dpo_window_pair_count == 3
    after_first = _grads(network)
    with pytest.raises(ValueError, match=r"expected 3 pairs per iteration, got 1 \(gradient_accumulation_steps=2\)"):
        _iteration(trainer, [one])
    # refused before any backward: the pending window is exactly what the first iteration left
    assert _grads(network).keys() == after_first.keys()
    assert all(torch.equal(after_first[name], grad) for name, grad in _grads(network).items())
    assert trainer._dpo_window_pair_count == 3

    # equal counts: two iterations of 2 pairs accumulate exactly the single 4-pair batch gradient
    _open_window(trainer, network)
    _iteration(trainer, [_slice_pairs(four, 0, 2)])
    _iteration(trainer, [_slice_pairs(four, 2, 4)])
    window_grads = _grads(network)
    trainer.train_config.gradient_accumulation_steps = 1
    _open_window(trainer, network)
    _iteration(trainer, [four])
    single_grads = _grads(network)
    trainer.train_config.gradient_accumulation_steps = 2
    assert window_grads.keys() == single_grads.keys()
    for name, grad in single_grads.items():
        assert torch.allclose(grad, window_grads[name], atol=1e-10, rtol=0.0), name
    # a microbatch list inside one iteration still weights pairs exactly; the iteration total is what must match
    _open_window(trainer, network)
    _iteration(trainer, [_slice_pairs(four, 0, 1), _slice_pairs(four, 1, 2)])
    assert trainer._dpo_window_pair_count == 2
    _iteration(trainer, [_slice_pairs(four, 2, 4)])
    # the optimizer step clears the count, so the next window may use another (consistent) count
    trainer._dpo_window_pair_count = None
    _iteration(trainer, [three])
    assert trainer._dpo_window_pair_count == 3


def test_window_pair_count_resets_at_the_optimizer_step_and_on_window_discard_and_rides_with_rawr(tmp_path):
    from test_accumulation_window import trainer as window_fixture, target
    from training_extras import rawr_checkpoint
    f, p, raw = window_fixture(tmp_path, gas=2, rawr=False)
    f.train_config.loss_type = "dpo"
    train_one = f.train_single_accumulation
    f.train_single_accumulation = lambda batch, accum_scale: train_one(target(f.step_num), accum_scale)

    def run(step, pairs):
        f.step_num = step
        f.is_grad_accumulation_step = True
        f._setup_accumulation_iteration()
        torch.manual_seed(5000 + step)
        batch = SimpleNamespace(file_items=[object()] * pairs, _feedback_pair_id=None)
        _, did_oom = f._run_train_step(step, [batch], raw)
        assert not did_oom
        f._end_loop_iteration(step)

    run(0, 2)
    assert f._dpo_window_pair_count == 2
    run(1, 2)  # the window's update
    assert len(f.seen_updates) == 1 and f._dpo_window_pair_count is None
    run(2, 3)  # a new window may carry another count
    assert f._dpo_window_pair_count == 3
    with pytest.raises(ValueError, match=r"expected 3 pairs per iteration, got 1"):
        run(3, 1)
    assert len(f.seen_updates) == 1
    # the OOM window discard forgets the count with the pending gradients
    f._discard_accumulation_window(raw)
    assert f._dpo_window_pair_count is None and p.grad is None
    # RAWR: the count travels with the unfinished window and comes back on resume
    f._dpo_window_pair_count, f.grad_accumulation_step, f.step_num = 3, 1, 4
    f._rawr_stochastic = SimpleNamespace(state_dict=lambda: {"supported": True})
    state = rawr_checkpoint.training_state(f, checkpoint_step=4)
    assert state["dpo_window_pair_count"] == 3
    resumed = SimpleNamespace()
    rawr_checkpoint.restore_auxiliary_state(resumed, {"payload": {"training_state": state}})
    assert resumed._dpo_window_pair_count == 3
    rawr_checkpoint.restore_auxiliary_state(
        resumed, {"payload": {"training_state": dict(state, dpo_window_pair_count=None)}})
    assert resumed._dpo_window_pair_count is None


def test_mixed_preference_batch_sizes_are_refused_with_accumulation_steps():
    mixed = [_video_dataset(batch_size=3), _video_dataset(batch_size=1)]
    with pytest.raises(ValueError, match=r"different batch sizes \(1, 3\).*gradient_accumulation_steps: 1"):
        validate_dpo_config(_h3_trainer(mixed, gradient_accumulation_steps=2))
    validate_dpo_config(_h3_trainer(mixed))  # one iteration per update: every pair already weighs the same
    validate_dpo_config(_h3_trainer([_video_dataset(batch_size=2), _video_dataset(batch_size=2)],
                                    gradient_accumulation_steps=2))
    validate_dpo_config(_h3_trainer([_video_dataset(), _video_dataset()], gradient_accumulation_steps=2,
                                    batch_size=2))


# ---------------------------------------------------------------------------
# P1-1 (re-audit): held i2v keyframes are encoded one item at a time
# ---------------------------------------------------------------------------
def _tiny_h3_vae():
    """A real MiniMaxH3VideoVAE (its encoder, posterior sampler and fp16 rounding) at toy width, CPU."""
    from extensions_built_in.diffusion_models.minimax_h3.src.vae import MiniMaxH3VideoVAE
    torch.manual_seed(0)
    return MiniMaxH3VideoVAE(latent_channels=4, block_out_channels=(8, 8, 8, 8, 8, 8), layers_per_block=1,
                             norm_num_groups=4, decoder_num_layers=1, decoder_heads=1, decoder_head_dim=8,
                             tiling=False).eval().requires_grad_(False)


def test_held_keyframes_match_per_item_caching_with_the_real_h3_posterior_sampler():
    from extensions_built_in.diffusion_models.minimax_h3.minimax_h3 import MinimaxH3Model
    from toolkit.dataloader_mixins import encode_first_frame_latents, encode_first_frame_latents_per_item
    vae = _tiny_h3_vae()
    recipe = SimpleNamespace(vae=vae, video_vae=vae, vae_device_torch=torch.device("cpu"), keyframe_fp16_round=True)

    class _RealKeyframeSd:
        torch_dtype = torch.float32

        def encode_keyframe_latents(self, clips):
            return MinimaxH3Model.encode_keyframe_latents(recipe, clips)  # the production recipe, unbound

        def encode_images(self, pixels):
            raise AssertionError("i2v keyframes must go through the keyframe recipe")

    sd = _RealKeyframeSd()
    frames = torch.rand(2, 3, 32, 32, generator=torch.Generator().manual_seed(3)) * 2 - 1
    # what the latent cacher holds for each clip: one item per call (B=1)
    cached = torch.cat([encode_first_frame_latents(sd, frames[i:i + 1]) for i in range(2)])
    # Astra's probe: one B=2 call seeds once, so row 2 draws the seed-42 stream's second block
    batched = encode_first_frame_latents(sd, frames)
    assert torch.equal(batched[0], cached[0])
    assert (batched[1] != cached[1]).all(), "every value of row 2 differs from its cached keyframe"
    # the per-item encoder is bit-identical to the cache, row for row
    assert torch.equal(encode_first_frame_latents_per_item(sd, frames), cached)

    # held setup uses it: a 2-pair i2v batch gets the cached keyframes exactly
    clips = torch.zeros(2, 5, 3, 32, 32)
    clips[:, 0] = frames
    dataset_config = SimpleNamespace(do_i2v=True, do_audio=False)
    batch = SimpleNamespace(latents=None, rejected_latents=None, tensor=clips, rejected_tensor=clips.clone(),
                            first_frame_latents=None, num_frames=5, dataset_config=dataset_config)

    def preprocess(view, **kwargs):
        view.latents = torch.zeros(view.tensor.shape[0], 4, 1, 2, 2)

    trainer = SimpleNamespace(sd=sd, process_general_training_batch=preprocess)
    tv._encode_paired_arms(trainer, batch, torch.device("cpu"), torch.float32)
    assert torch.equal(batch.first_frame_latents, cached)
    assert batch.tensor is None and batch.rejected_tensor is None


# ---------------------------------------------------------------------------
# P1-4 (re-audit): a failed grab() never stores another frame; NTSC rates are not their neighbours
# ---------------------------------------------------------------------------
class _GrabFailCapture(_FlakyCapture):
    """cv2.VideoCapture whose grab() fails once at one sequential position, for one clip only."""

    def __init__(self, real, path, target, fail_grab_at):
        super().__init__(real, path, target, fail_from=10 ** 9)
        self._fail_grab_at = fail_grab_at
        self._failed = False

    def grab(self):
        if self._active and not self._failed and self._pos == self._fail_grab_at:
            self._failed = True
            return False
        return super().grab()


def test_a_failed_grab_decodes_the_exact_frame_with_pyav_instead_of_storing_the_wrong_one(tmp_path, monkeypatch):
    import av
    chosen, rejected = _pair_tree(tmp_path / "grab")
    cfg = _video_config(chosen, rejected, cache_latents_to_disk=False)  # plan [0, 3, 6, 8, 11], decoded at access
    target = os.path.normcase(os.path.abspath(str(rejected / "a.mp4")))
    clean = AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd())._get_single_item(0)
    clean_rejected = clean.rejected_item.tensor.clone()
    assert not torch.equal(clean_rejected[0], clean_rejected[1]), "the probe clip's frames differ"

    real_capture, real_open = cv2.VideoCapture, av.open
    opened = []

    @contextmanager
    def spying_open(path, *args, **kwargs):
        opened.append(os.path.normcase(os.path.abspath(path)))
        with real_open(path, *args, **kwargs) as container:
            yield container

    # grab() fails while advancing 2 -> 3: before the fix read() returned frame 2 and it was stored as frame 3
    monkeypatch.setattr(cv2, "VideoCapture",
                        lambda path: _GrabFailCapture(real_capture, path, target, fail_grab_at=2))
    monkeypatch.setattr(av, "open", spying_open)
    flaky = AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd())._get_single_item(0)
    assert torch.equal(flaky.rejected_item.tensor, clean_rejected)
    assert torch.equal(flaky.tensor, clean.tensor)
    assert target in opened, "strict preference-pair decoding must route through timestamp-validated PyAV"

    # PyAV short of the target index as well: the pair fails naming both clips, nothing is substituted
    @contextmanager
    def truncated_open(path, *args, **kwargs):
        with real_open(path, *args, **kwargs) as container:
            yield _TruncatedContainer(container, 3) if os.path.normcase(os.path.abspath(path)) == target else container

    monkeypatch.setattr(av, "open", truncated_open)
    with pytest.raises(Exception, match=r"Failed to read frames \[3, 6, 8, 11\].*chosen=.*a\.mp4, rejected=.*a\.mp4"):
        AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd())._get_single_item(0)


def test_ntsc_frame_rates_are_rejected_next_to_their_integer_neighbours(tmp_path):
    from toolkit.dataloader_mixins import same_frame_rate
    assert not same_frame_rate(24000 / 1001, 24.0) and not same_frame_rate(30000 / 1001, 30.0)
    assert not same_frame_rate(23.976, 24.0) and not same_frame_rate(29.97, 30.0)  # as cv2 stores the NTSC rates
    assert same_frame_rate(24.0, 24.0000) and same_frame_rate(24000 / 1001, 23.976023976)
    assert same_frame_rate(np.float32(24000 / 1001), 24000 / 1001)  # size-database float32 against a live float64

    def pair(name, chosen_fps, rejected_fps):
        chosen, rejected = tmp_path / name / "chosen", tmp_path / name / "rejected"
        _write_clip_fps(chosen / "a.mp4", (10, 20, 255), fps=chosen_fps)
        _write_clip_fps(rejected / "a.mp4", (255, 20, 10), fps=rejected_fps)
        (chosen / "a.txt").write_text("caption")
        return _video_config(chosen, rejected, cache_latents_to_disk=False)

    for name, chosen_fps, mate_fps in (("ntsc24", 24.0, 24000 / 1001), ("ntsc30", 30.0, 30000 / 1001)):
        with pytest.raises(ValueError,
                           match=r"Video frame rates differ: chosen=(24|30) fps, rejected=(23\.976|29\.97) fps"):
            AiToolkitDataset(pair(name, chosen_fps, mate_fps), batch_size=1, sd=None)
    # both arms at the same NTSC rate are admitted and share one plan source
    ds = AiToolkitDataset(pair("same", 24000 / 1001, 24000 / 1001), batch_size=1, sd=_FakeVideoSd())
    item = ds._get_single_item(0)
    assert item.dpo_frame_source[0] == 12 and item.dpo_frame_source[1] == pytest.approx(23.976, abs=1e-3)


# ---------------------------------------------------------------------------
# P1-5 (re-audit): the pair key is the full file_generation record
# ---------------------------------------------------------------------------
def test_atomic_replacement_preserving_size_and_mtime_changes_the_pair_key_without_reading_video_bytes(
        tmp_path, monkeypatch):
    from toolkit import cache_identity
    from toolkit.data_loader import _pair_generation
    manifest, _, cfg = _manifest_dataset(tmp_path)
    before = AiToolkitDataset(cfg, batch_size=1, sd=None)
    item = before._get_single_item(0)
    mate = item.rejected_item.path
    old = os.stat(mate)
    with open(mate, "rb") as stream:
        payload = stream.read()
    # an atomic replacement with the same bytes and the original mtime: a new inode / creation time only
    staged = mate + ".staged"
    with open(staged, "wb") as stream:
        stream.write(payload)
    os.utime(staged, ns=(old.st_atime_ns, old.st_mtime_ns))
    os.replace(staged, mate)
    new = os.stat(mate)
    assert (new.st_size, new.st_mtime_ns) == (old.st_size, old.st_mtime_ns)
    assert new.st_ino != old.st_ino or new.st_ctime_ns != old.st_ctime_ns

    import builtins
    real_open = builtins.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and str(file).lower().endswith(".mp4") and "b" in mode and "r" in mode:
            raise AssertionError(f"video bytes read during the dataset scan: {file}")
        return real_open(file, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", guarded_open)
        after = AiToolkitDataset(cfg, batch_size=1, sd=None)
    other = next(after._get_single_item(i) for i in range(2)
                 if os.path.normcase(after._get_single_item(i).path) == os.path.normcase(item.path))
    assert other.get_latent_info_dict()["dpo_pair_signature"] != item.get_latent_info_dict()["dpo_pair_signature"]
    assert other.get_latent_path() != item.get_latent_path()
    assert other.rejected_item.get_latent_path() != item.rejected_item.get_latent_path()

    # the stat-level contract, independent of what this filesystem does on replace
    base = _pair_generation(mate)
    assert base == _pair_generation(mate)
    real_metadata = cache_identity._file_metadata
    for field in ("ino", "ctime_ns", "dev", "size", "mtime_ns"):
        def bumped(path, _field=field):
            meta = real_metadata(path)
            meta[_field] = meta[_field] + 1
            return meta
        with monkeypatch.context() as patch:
            patch.setattr(cache_identity, "_file_metadata", bumped)
            assert _pair_generation(mate) != base, field
    assert _pair_generation(mate) == base


# ---------------------------------------------------------------------------
# P1-6 (re-audit): folder-resolved controls enter RAWR identity and the held cache revision
# ---------------------------------------------------------------------------
def test_folder_resolved_controls_enter_rawr_identity_and_the_held_cache_revision(tmp_path):
    from test_h3_video_dpo import _make_clip_tree
    from training_extras.rawr_stochastic import effective_pair_controls
    chosen, rejected = _make_clip_tree(tmp_path / "train", ["a.mp4", "b.mp4"])
    control_dir = tmp_path / "controls"
    matched = _write_png(control_dir / "a.png")  # a.mp4's control, by stem
    unrelated = _write_png(control_dir / "zzz.png", value=50)  # no item has this stem
    cfg = _video_config(chosen, rejected, control_path=str(control_dir), cache_latents_to_disk=False)
    sd = _FakeVideoSd()  # encodes controls in its text embeddings, so control_path is admitted

    def identity():
        return dataset_identity(AiToolkitDataset(cfg, batch_size=1, sd=sd))

    ds = AiToolkitDataset(cfg, batch_size=1, sd=sd)
    items = [ds._get_single_item(i) for i in range(2)]
    carried = {os.path.basename(item.path): item.control_path for item in items}
    assert carried == {"a.mp4": str(matched), "b.mp4": None}
    held = SimpleNamespace(datasets=[{"folder_path": str(chosen), "rejected_path": str(rejected),
                                      "control_path": str(control_dir), "num_frames": 5}],
                           seed=1, max_batches=2, resolution=64)
    base_identity, base_revision = identity(), tv._setup_revision(held)
    assert identity() == base_identity and tv._setup_revision(held) == base_revision  # stable

    def rewrite(path):
        stat = path.stat()
        _write_png(path, size=(128, 96), value=200)
        os.utime(path, ns=(stat.st_atime_ns + 2_000_000_000, stat.st_mtime_ns + 2_000_000_000))

    rewrite(matched)  # the control a.mp4 actually conditions on
    changed_identity, changed_revision = identity(), tv._setup_revision(held)
    assert changed_identity != base_identity
    assert changed_revision != base_revision
    rewrite(unrelated)  # a file in the folder no item matches: neither identity moves
    assert identity() == changed_identity
    assert tv._setup_revision(held) == changed_revision
    # the manifest override wins over the folder match; an item without a match has no control
    assert effective_pair_controls(cfg, str(chosen / "a.mp4"), None, sd) == [str(matched)]
    assert effective_pair_controls(cfg, str(chosen / "a.mp4"), str(unrelated), sd) == [str(unrelated)]
    assert effective_pair_controls(cfg, str(chosen / "b.mp4"), None, sd) == []


# ---------------------------------------------------------------------------
# P1 (re-audit): a manifest control_path on a model without text-embedding controls is refused
# ---------------------------------------------------------------------------
def test_manifest_control_is_refused_on_models_without_text_embedding_controls_in_both_cache_modes(tmp_path):
    from test_dpo_dataset import FakeSd  # MOSS/Krea-like: encode_control_in_text_embeddings = False
    for cached in (True, False):
        manifest, control, cfg = _manifest_dataset(tmp_path / f"cached_{cached}", cache_text_embeddings=cached)
        with pytest.raises(ValueError, match=r"Invalid DPO pair: DPO manifest control_path needs a model that encodes "
                                             r"control images in its text embeddings.*held_1\.mp4"):
            AiToolkitDataset(cfg, batch_size=1, sd=FakeSd())
        if not cached:
            # the same manifest is admitted with no model and by a model that folds controls into its text
            # embedding (the uncached config: these stubs have no text encoder to run a cache pass with)
            assert len(AiToolkitDataset(cfg, batch_size=1, sd=None).file_list) == 2
            assert len(AiToolkitDataset(cfg, batch_size=1, sd=_FakeVideoSd()).file_list) == 2
    # and at config time, before any dataset is built
    manifest, _, _ = _manifest_dataset(tmp_path / "config")
    moss = _h3_trainer([DatasetConfig(dpo_pairs_path=str(manifest), buckets=True, cache_text_embeddings=True)],
                       arch="moss_image")
    with pytest.raises(ValueError, match=r"DPO manifest control_path needs a model.*moss_image.*pairs\.jsonl"):
        validate_dpo_config(moss)
    validate_dpo_config(_h3_trainer([DatasetConfig(dpo_pairs_path=str(manifest), buckets=True,
                                                   cache_text_embeddings=True, num_frames=5,
                                                   cache_latents_to_disk=True)]))
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        row.pop("control_path", None)
    plain_manifest = _write_manifest(tmp_path / "plain" / "pairs.jsonl", rows)
    validate_dpo_config(_h3_trainer([DatasetConfig(dpo_pairs_path=str(plain_manifest), buckets=True,
                                                   cache_text_embeddings=True)], arch="moss_image"))


# ---------------------------------------------------------------------------
# P1 (re-audit): image-only online feedback is refused on MiniMax-H3
# ---------------------------------------------------------------------------
def test_image_feedback_is_refused_on_h3_at_config_time_and_at_capture():
    from toolkit.diffusion_dpo import image_feedback_supported
    from toolkit.feedback_samples import assert_image_feedback_supported, capture_feedback_samples
    feedback = {"every": 10, "start_after": 0}
    # feedback rides on an ordinary loss over an ordinary (non-preference) dataset
    clips = [DatasetConfig(folder_path="E:/clips", buckets=True, num_frames=124, cache_latents_to_disk=True)]
    for selected in ("minimax_h3", "minimax_h3:e3"):
        h3 = _h3_trainer(clips, selected=selected, loss_type="mse", dpo_feedback=feedback)
        assert not image_feedback_supported(h3)
        with pytest.raises(ValueError,
                           match=r"dpo_feedback.*minimax_h3 renders video latents.*offline chosen/rejected pairs"):
            validate_dpo_config(h3)
        with pytest.raises(ValueError, match=r"renders video latents"):
            assert_image_feedback_supported(h3)
        h3.accelerator = SimpleNamespace(is_main_process=True)
        h3.sd = None  # never reached
        with pytest.raises(ValueError, match=r"renders video latents"):
            capture_feedback_samples(h3, SimpleNamespace(prompts=["a"]), [SimpleNamespace(seed=1)])
    # offline H3 pairs stay valid, and the image text-to-image models keep feedback
    validate_dpo_config(_h3_trainer([_video_dataset()]))
    plain = [DatasetConfig(folder_path="E:/plain", buckets=True)]
    moss = _h3_trainer(plain, arch="moss_image", loss_type="mse", dpo_feedback=feedback)
    krea = _h3_trainer(plain, arch="krea2", assistant=None, loss_type="mse", dpo_feedback=feedback)
    for trainer in (moss, krea):
        assert image_feedback_supported(trainer)
        validate_dpo_config(trainer)
        assert_image_feedback_supported(trainer)
