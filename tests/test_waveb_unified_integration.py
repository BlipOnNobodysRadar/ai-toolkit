"""Cross-feature integration tests for the unified Wave B tip.

Merged on top of bda5bb64 (text_encoder_lr, RL-003 ortho, RL-010 soft AND-mask, RL-016 curriculum replay):
RL-001 H3 paired video DPO (sequential micro-passes), RL-005 Boundary activation offload + Wan block loop,
RL-008 weighted Haar wavelet loss, RL-017 FullModule Dynamo guard. CPU only. The RL-001 and RL-017 suites lend their
mock models (tests/ is on sys.path under pytest).
"""
from __future__ import annotations

import glob
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch.utils.checkpoint import checkpoint

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit import config_modules as cm
from toolkit import grad_consensus as gc
from toolkit.config_key_check import check_train_process
from toolkit.memory_management.activation_offload import ActivationOffloader
from toolkit.util.wavelet_loss import weighted_wavelet_loss_from_config
from training_extras import rawr_checkpoint as rc
from training_extras.rawr_stochastic import dataset_identity

import test_h3_video_dpo as h3  # noqa: E402  RL-001 mock video DiT / SD / trainer / batch
import test_rl017_fullmodule_dynamo_guard as rl017  # noqa: E402  tiny MOSS block with all_layers FullModules

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------------------------------------- default OFF
def test_default_off_invariants_across_all_merged_features():
    train = cm.TrainConfig(lr=1e-4, steps=10)
    assert train.loss_type == "mse"
    assert train.grad_consensus_mode is None and train.ortho_self_weight == 0.0 and train.ortho_bank_weight == 0.0
    assert train.curriculum is None
    assert train.dpo_sequential_video_passes is None  # automatic: video pairs on, image pairs off
    assert train.train_text_encoder is False
    assert train.unet_lr == pytest.approx(1e-4) and train.text_encoder_lr == pytest.approx(1e-4)
    # RL-008 keys are read for every job (so the strict key check knows them) but act only under weighted_wavelet
    assert (train.wavelet_levels, train.wavelet_ll_weight, train.wavelet_hh_weight) == (2, 1.0, 2.0)
    model = cm.ModelConfig(name_or_path="model.safetensors", arch="sdxl")
    assert model.activation_offloading is False
    assert cm.DatasetConfig(folder_path="data").dpo_pairs_path is None
    assert cm.NetworkConfig(type="lora", linear=4, linear_alpha=4).all_layers is False


# ------------------------------------------------------------------------------------------------ strict YAML
def _train_processes():
    found = []
    for path in sorted(glob.glob(os.path.join(REPO, "config", "examples", "**", "*.y*ml"), recursive=True)):
        try:
            with open(path, encoding="utf-8") as handle:
                doc = yaml.safe_load(handle)
        except yaml.YAMLError:
            continue  # upstream example that does not parse (train_lora_omnigen2_24gb.yaml, unchanged since bda5bb64)
        for index, raw in enumerate(((doc or {}).get("config") or {}).get("process") or []):
            if str(raw.get("type")) in ("sd_trainer", "diffusion_trainer"):
                label = os.path.relpath(path, REPO).replace(os.sep, "/")
                found.append(pytest.param(path, index, id=f"{label}[{index}]"))
    return found


def _strict_build(raw, monkeypatch):
    monkeypatch.setenv("AITK_STRICT_CONFIG", "1")
    warnings = check_train_process(SimpleNamespace(get_conf=lambda key, default=None: raw.get(key, default)),
                                   log=lambda *_: None)
    assert warnings == [], warnings
    train = cm.TrainConfig(**raw["train"])
    model = cm.ModelConfig(**raw["model"])
    save = cm.SaveConfig(**(raw.get("save") or {}))
    datasets = [cm.DatasetConfig(**d) for d in (raw.get("datasets") or [])]
    if raw.get("network"):
        cm.NetworkConfig(**raw["network"])
    cm.validate_configs(train, model, save, datasets)
    return train, model, datasets


@pytest.mark.parametrize("path,index", _train_processes())
def test_every_example_train_yaml_passes_the_strict_key_check(path, index, monkeypatch):
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)["config"]["process"][index]
    _strict_build(raw, monkeypatch)


def test_composed_image_config_passes_the_strict_key_check(monkeypatch):
    """RL-008 loss + RL-010 mask + RL-003 penalty + RL-016 curriculum + RL-005 offload + RL-017 all_layers in one job."""
    raw = {
        "type": "sd_trainer", "training_folder": "./runs/unified", "device": "cpu", "training_seed": 101,
        "network": {"type": "lora", "linear": 16, "linear_alpha": 32, "all_layers": True, "transformer_only": True,
                    "network_kwargs": {"use_scalar": True, "scalar_init_value": 0.0}},
        "model": {"name_or_path": "./models/moss.safetensors", "arch": "moss_image", "activation_offloading": True,
                  "block_compile": True, "compile": True},
        "datasets": [{"name": name, "folder_path": f"./data/{name}", "mask_path": f"./data/{name}_masks",
                      "resolution": [1024]} for name in ("a", "b")],
        "train": {"batch_size": 2, "gradient_accumulation": 2, "steps": 100, "lr": 1e-4, "train_unet": True,
                  "train_text_encoder": False, "gradient_checkpointing": True,
                  "loss_type": "weighted_wavelet", "wavelet_levels": 2, "wavelet_hh_weight": 2.0,
                  "wavelet_hf_sigma_gate_power": 1.0,
                  "grad_consensus_mode": "soft_and", "grad_consensus_floor": 0.25, "ortho_self_weight": 0.01,
                  "curriculum": {"enabled": True, "mode": "staged_replay", "transition": "step", "seed": 1,
                                 "stages": [{"label": "s1", "until_fraction": 0.5, "active_datasets": ["a"]},
                                            {"label": "s2", "until_fraction": 1.0, "active_datasets": ["b"],
                                             "replay_ratio": 0.25}]}},
        "save": {"dtype": "bf16", "save_every": 50},
        "sample": {"sampler": "flowmatch", "sample_every": 100},
    }
    train, model, datasets = _strict_build(raw, monkeypatch)
    assert train.loss_type == "weighted_wavelet" and gc.validate_config(train) == "soft_and"
    assert train.curriculum is not None and len(train.curriculum.resolve(datasets).dataset_names) == 2
    assert model.activation_offloading is True and model.block_compile is True


def test_h3_video_dpo_example_with_activation_offload_passes_the_strict_key_check(monkeypatch):
    with open(os.path.join(REPO, "config", "examples", "train_dpo_minimax_h3_video.yaml"), encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)["config"]["process"][0]
    raw["model"].update({"activation_offloading": True, "block_compile": True, "compile": True})
    raw["train"]["dpo_sequential_video_passes"] = True
    train, model, datasets = _strict_build(raw, monkeypatch)
    assert train.loss_type == "dpo" and train.dpo_sequential_video_passes is True
    assert model.activation_offloading is True and any(cm.dataset_is_preference(d) for d in datasets)


# --------------------------------------------------------------------------- RL-008 wavelet x RL-010 consensus
def _consensus_run(loss_fn, seed=11, microbatches=3):
    torch.manual_seed(seed)
    net = torch.nn.Conv2d(4, 4, 1)
    consensus = gc.GradConsensus(list(net.parameters()), power=1.0, floor=0.0)
    g = torch.Generator().manual_seed(seed + 1)
    try:
        for _ in range(microbatches):
            x = torch.randn(2, 4, 8, 8, generator=g)
            target = torch.randn(2, 4, 8, 8, generator=g)
            mask = (torch.rand(2, 1, 8, 8, generator=g) > 0.3).float().expand(2, 4, 8, 8).contiguous()
            loss = loss_fn(net(x), target, mask).mean()
            with gc.capture_scope(consensus):
                loss.backward()
        votes = dict(consensus.votes)
        mean = consensus.apply()
    finally:
        consensus.remove()
    return votes, mean, {name: p.grad.detach().clone() for name, p in net.named_parameters()}


def test_weighted_wavelet_and_soft_and_consensus_compose_and_match_mse_at_neutral_weights():
    neutral = cm.TrainConfig(loss_type="weighted_wavelet", wavelet_ll_weight=1.0, wavelet_lh_weight=1.0,
                             wavelet_hl_weight=1.0, wavelet_hh_weight=1.0, grad_consensus_mode="soft_and",
                             gradient_accumulation=3)
    boosted = cm.TrainConfig(loss_type="weighted_wavelet", grad_consensus_mode="soft_and", gradient_accumulation=3)
    assert gc.validate_config(neutral) == "soft_and" and gc.validate_config(boosted) == "soft_and"

    def mse(pred, target, mask):
        return F.mse_loss(pred.float(), target.float(), reduction="none") * mask

    votes_mse, mean_mse, grads_mse = _consensus_run(mse)
    votes_neutral, mean_neutral, grads_neutral = _consensus_run(
        lambda pred, target, mask: weighted_wavelet_loss_from_config(pred, target, neutral, mask=mask))
    votes_boost, mean_boost, grads_boost = _consensus_run(
        lambda pred, target, mask: weighted_wavelet_loss_from_config(pred, target, boosted, mask=mask))
    # every parameter voted once per microbatch under every loss
    assert set(votes_mse.values()) == set(votes_neutral.values()) == set(votes_boost.values()) == {3}
    # neutral band weights reproduce mse bit for bit, mask and all, through the consensus mask
    assert torch.equal(mean_mse, mean_neutral)
    assert all(torch.equal(grads_mse[k], grads_neutral[k]) for k in grads_mse)
    # the HF boost changes the gradient and the agreement stays a valid mask
    assert 0.0 <= mean_boost.item() <= 1.0
    assert all(torch.isfinite(grads_boost[k]).all() for k in grads_boost)
    assert any(not torch.equal(grads_mse[k], grads_boost[k]) for k in grads_mse)


# ----------------------------------------------------------------------- RL-001 sequential DPO x RL-010 consensus
def _startup_host(video, **train):
    options = dict(loss_type="dpo", gradient_accumulation=2, gradient_accumulation_steps=1, optimizer="adamw",
                   grad_consensus_mode="soft_and", lr=1e-4)
    options.update(train)
    datasets = [h3._video_dataset()] if video else [cm.DatasetConfig(folder_path="x", rejected_path="y", buckets=True)]
    return SimpleNamespace(train_config=cm.TrainConfig(**options), dataset_configs=datasets, accelerator=None)


def test_soft_and_with_sequential_dpo_is_refused_at_optimizer_setup():
    stepping = SimpleNamespace(steps_in_backward=False)
    # automatic layout on video pairs, or the explicit flag on image pairs: refused before any model loads
    with pytest.raises(ValueError, match="one vote per microbatch backward"):
        BaseSDTrainProcess._check_accumulation_support(_startup_host(video=True), stepping)
    with pytest.raises(ValueError, match="one vote per microbatch backward"):
        BaseSDTrainProcess._check_accumulation_support(
            _startup_host(video=False, dpo_sequential_video_passes=True), stepping)
    # admitted: the concatenated layout (one backward per pair), image pairs, consensus off, an ordinary loss
    BaseSDTrainProcess._check_accumulation_support(_startup_host(video=True, dpo_sequential_video_passes=False), stepping)
    BaseSDTrainProcess._check_accumulation_support(_startup_host(video=False), stepping)
    BaseSDTrainProcess._check_accumulation_support(_startup_host(video=True, grad_consensus_mode=None), stepping)
    BaseSDTrainProcess._check_accumulation_support(_startup_host(video=True, loss_type="mse"), stepping)


def test_soft_and_with_sequential_dpo_fails_closed_before_any_forward_and_a_concatenated_pair_casts_one_vote():
    sd = h3._MockVideoSD()
    network, network_config = h3._make_network(sd)
    trainer = h3._make_trainer(sd, network, network_config)
    h3._perturb_lora(network)
    trainer.optimizer = SimpleNamespace(steps_in_backward=False)
    consensus = gc.GradConsensus([p for p in network.parameters() if p.requires_grad])
    trainer.grad_consensus = consensus
    try:
        batch = h3._make_batch(do_i2v=False)
        with pytest.raises(ValueError, match="one vote per microbatch backward"):
            h3._run_dpo_step(trainer, batch, sequential=True, seed=21, accum_scale=1.0)
        assert sd.prediction_calls == [] and consensus.pending_votes() == 0
        loss, grads, _ = h3._run_dpo_step(trainer, batch, sequential=False, seed=21, accum_scale=1.0)
        assert torch.isfinite(loss) and any(g is not None and torch.count_nonzero(g) for g in grads.values())
        assert {consensus.votes[id(p)] for p in consensus.params if p.grad is not None} == {1}
        assert 0.0 <= consensus.apply().item() <= 1.0
    finally:
        consensus.remove()


# ------------------------------------------------------------------ RL-005 Boundary offload x RL-001 sequential DPO
class _OffloadableVideoDiT(h3._MockVideoDiT):
    """The RL-001 mock DiT with its block loop run the RL-005 way: checkpointed blocks whose inputs go through
    Boundary / ActivationOffloader when activation_offloading is on (ToyStack / Wan loop shape)."""

    def __init__(self):
        super().__init__()
        self.gradient_checkpointing = False
        self.activation_offloading = False
        self.offloaders = []

    @staticmethod
    def _block_body(block, hidden, batch):
        frames = hidden.view(batch, h3.T, h3.H * h3.W, h3.HIDDEN)
        frames = frames + 0.5 * torch.roll(frames, shifts=1, dims=1)  # temporal mixing
        return F.gelu(block(frames.reshape(batch, h3.T * h3.H * h3.W, h3.HIDDEN)))

    def forward(self, video, timestep, text, keyframe, silence):
        batch = video.shape[0]
        tokens = video.permute(0, 2, 3, 4, 1).reshape(batch, h3.T * h3.H * h3.W, h3.C)
        hidden = self.patch_in(tokens)
        hidden = hidden + self.text_proj(text).mean(dim=1, keepdim=True)
        hidden = hidden + self.time_proj(timestep.reshape(batch, 1, 1).to(hidden.dtype) / 1000.0)
        hidden = hidden + self.silence_proj(silence.reshape(batch, 1, -1))
        if keyframe is not None:
            key = keyframe.permute(0, 2, 3, 4, 1).reshape(batch, 1, h3.H * h3.W, h3.C)
            key = self.key_proj(key).expand(batch, h3.T, h3.H * h3.W, h3.HIDDEN)
            hidden = hidden + key.reshape(batch, h3.T * h3.H * h3.W, h3.HIDDEN)
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        offloader = ActivationOffloader(prefetch=True) if checkpointing and self.activation_offloading else None
        if offloader is not None:
            self.offloaders.append(offloader)
        for block in self.blocks:
            if not checkpointing:
                hidden = self._block_body(block, hidden, batch)
            elif offloader is None:
                hidden = checkpoint(self._block_body, block, hidden, batch, use_reentrant=False)
            else:
                boundary = offloader.boundary(hidden)
                with boundary:
                    out = checkpoint(self._block_body, block, hidden, batch, use_reentrant=False)
                offloader.stash(boundary, out)
                hidden = out
        out = self.patch_out(hidden)
        return out.reshape(batch, h3.T, h3.H, h3.W, h3.C).permute(0, 4, 1, 2, 3)


def _make_offload_network(sd):
    """h3._make_network, targeting the offloadable subclass by its own class name."""
    network_config = cm.NetworkConfig(type="lora", linear=4, linear_alpha=4, transformer_only=True)
    sd.model.requires_grad_(False)
    network = h3.LoRASpecialNetwork(
        text_encoder=None, unet=sd.model, lora_dim=4, alpha=4, multiplier=1.0, train_unet=True,
        train_text_encoder=False, network_config=network_config, network_type="lora", transformer_only=True,
        is_transformer=True, base_model=sd, target_lin_modules=["_OffloadableVideoDiT"],
    )
    network.model_ref = sd
    network.apply_to(None, sd.model, False, True)
    network.to("cpu", dtype=torch.float32)
    assert any(parameter.requires_grad for parameter in network.parameters())
    return network, network_config


def _sequential_dpo_step(checkpointing, offload, seed=4242):
    sd = h3._MockVideoSD()
    torch.manual_seed(1)  # the same draw _MockVideoSD used, so every variant starts from identical weights
    sd.model = _OffloadableVideoDiT()
    sd.unet = sd.model
    sd.model.gradient_checkpointing = checkpointing
    sd.model.activation_offloading = offload
    sd.target_lora_modules = ["_OffloadableVideoDiT"]
    network, network_config = _make_offload_network(sd)
    trainer = h3._make_trainer(sd, network, network_config, dpo_anchor_weight=8.0, dpo_sft_weight=0.5)
    h3._perturb_lora(network)
    batch = h3._make_batch(do_i2v=True)
    loss, grads, logs = h3._run_dpo_step(trainer, batch, sequential=True, seed=seed)
    return loss, grads, logs, sd


def test_boundary_activation_offload_composes_with_sequential_h3_video_dpo():
    resident = _sequential_dpo_step(checkpointing=False, offload=False)
    checkpointed = _sequential_dpo_step(checkpointing=True, offload=False)
    offloaded = _sequential_dpo_step(checkpointing=True, offload=True)
    sd = offloaded[3]
    # 5 forwards of B rows (ref_w, ref_l, pol_l probe, pol_w, pol_l); only the two policy passes with grad offload
    assert [call["arm"] for call in sd.prediction_calls] == ["chosen", "rejected", "rejected", "chosen", "rejected"]
    assert len(sd.model.offloaders) == 2
    assert all(o.num_offloaded == len(sd.model.blocks) and o.pending == 0 for o in sd.model.offloaders)
    assert all(s.done and s.storage is None and s.host is None for o in sd.model.offloaders for s in o._stashes)
    assert any(g is not None and torch.count_nonzero(g) for g in resident[1].values())
    for variant in (checkpointed, offloaded):
        assert variant[0].item() == resident[0].item()
        assert variant[1].keys() == resident[1].keys()
        for name, grad in resident[1].items():
            if grad is None:
                assert variant[1][name] is None or torch.count_nonzero(variant[1][name]) == 0, name
                continue
            assert torch.equal(grad, variant[1][name]), name
        assert variant[2] == resident[2]


# ------------------------------------------------------------------- RL-017 all_layers FullModule x RL-010 votes
def test_fullmodule_all_layers_casts_consensus_votes_on_scalar_diff_and_lora_parameters():
    dit, (x, rope, mod) = rl017._tiny_moss()
    net = rl017._all_layers_network(dit)
    params = [p for p in net.parameters() if p.requires_grad]
    assert {0, 1, 2} <= {p.ndim for p in params}  # use_scalar 0-D, FullModule.diff 1-D, LoRA 2-D
    consensus = gc.GradConsensus(params)
    try:
        g = torch.Generator().manual_seed(3)
        for _ in range(2):
            jitter = (0.1 * torch.randn(x.shape, generator=g)).to(x.dtype)
            out = dit.layers[0].forward(x + jitter, rope, mod, None, sdpa_priority=dit.sdpa_priority)
            with gc.capture_scope(consensus):
                out.float().square().mean().backward()
        voted = [p for p in params if p.grad is not None]
        assert voted and all(consensus.votes[id(p)] == 2 for p in voted)
        assert {1, 2} <= {p.ndim for p in voted}
        mean = consensus.apply()
        assert mean is not None and 0.0 <= mean.item() <= 1.0
    finally:
        consensus.remove()


# ------------------------------------------------------------------------------- RAWR: RL-010 x RL-001 x RL-016
def test_rawr_training_state_carries_the_rl010_scale_and_the_rl001_pair_count_together():
    p = torch.nn.Parameter(torch.ones(3))
    p.grad = torch.full((3,), 0.5)
    optimizer = SimpleNamespace(param_groups=[{"params": [p]}], scaler=None)
    trainer = SimpleNamespace(
        train_config=SimpleNamespace(gradient_accumulation_steps=4, gradient_accumulation=1),
        grad_accumulation_step=2, step_num=10, optimizer=optimizer, _dpo_window_pair_count=3, grad_consensus=None,
        _rawr_stochastic=None)
    state = rc.training_state(trainer, checkpoint_step=10)
    assert state["grad_scale"] == 1.0 and "grad_scaler" not in state and "grad_consensus" not in state
    assert state["dpo_window_pair_count"] == 3 and state["next_accumulation_step"] == 2
    assert torch.equal(state["gradients"][0][0], torch.full((3,), 0.5))


def test_rawr_restore_checks_the_dpo_pair_count_before_touching_the_amp_scaler():
    p = torch.nn.Parameter(torch.ones(3))

    class _Scaler:
        def __init__(self):
            self.loaded = []

        def is_enabled(self):
            return True

        def get_scale(self):
            return 64.0

        def load_state_dict(self, state):
            self.loaded.append(dict(state))

    scaler = _Scaler()
    optimizer = SimpleNamespace(param_groups=[{"params": [p]}], scaler=scaler)
    state = {"gradient_accumulation_steps": 4, "gradient_accumulation": 1, "next_accumulation_step": 2,
             "gradients": [[torch.ones(3)]], "gradient_locations": [[None]],
             "grad_scale": 64.0, "grad_scaler": {"scale": 64.0}}  # RL-010 fields present, RL-001 count missing
    config = SimpleNamespace(gradient_accumulation_steps=4, gradient_accumulation=1, loss_type="dpo")
    with pytest.raises(ValueError, match="no saved DPO pair count"):
        rc.restore_training_state(optimizer, {"payload": {"training_state": state}}, config, trainer_step=10)
    assert scaler.loaded == [] and p.grad is None
    state["dpo_window_pair_count"] = 2
    assert rc.restore_training_state(optimizer, {"payload": {"training_state": state}}, config, trainer_step=10) == 2
    assert scaler.loaded == [{"scale": 64.0}] and torch.equal(p.grad, torch.ones(3))


def test_dataset_identity_ignores_the_curriculum_label_and_an_unset_pair_manifest(tmp_path):
    for name in ("a", "b"):
        (tmp_path / f"{name}.png").write_bytes(b"\x89PNG" + name.encode())
        (tmp_path / f"{name}.txt").write_text(name, encoding="utf-8")

    def identity(**overrides):
        cfg = cm.DatasetConfig(folder_path=str(tmp_path), caption_ext="txt", **overrides)
        items = [SimpleNamespace(path=str(tmp_path / f"{n}.png"), dataset_config=cfg, flip_x=False, flip_y=False)
                 for n in ("a", "b")]
        return dataset_identity(SimpleNamespace(file_list=items, caption_dict=None, source_configs=[cfg]))

    base = identity()
    assert identity(name="wave1") == base == identity(name="wave2", dpo_pairs_path=None)
    assert identity(num_repeats=2) != base
