"""Cross-feature integration tests for the merged RL-010 / RL-016 / text_encoder_lr main tip."""
from __future__ import annotations

from types import SimpleNamespace
import pytest

from toolkit import config_modules as cm
from toolkit.config_key_check import check_train_process
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess


def _curriculum_block() -> dict:
    return {
        "enabled": True,
        "renormalize_weights": True,
        "log_every": 25,
        "seed": 101,
        "mode": "staged_replay",
        "transition": "step",
        "stages": [
            {
                "label": "wave1",
                "until_fraction": 0.5,
                "active_datasets": ["style_a", "style_b"],
            },
            {
                "label": "wave2_replay25",
                "until_fraction": 1.0,
                "active_datasets": ["style_c", "style_d"],
                "replay_ratio": 0.25,
            },
        ],
    }


def _sample_datasets() -> list[dict]:
    return [
        {"name": n, "folder_path": f"./data/{n}", "num_repeats": 1, "resolution": [1024]}
        for n in ("style_a", "style_b", "style_c", "style_d")
    ]


def test_default_off_invariants_across_all_three_features():
    cfg = cm.TrainConfig(lr=1e-4, steps=200)
    assert cfg.train_text_encoder is False
    assert cfg.unet_lr == pytest.approx(1e-4)
    assert cfg.text_encoder_lr == pytest.approx(1e-4)
    assert cfg.grad_consensus_mode is None
    assert cfg.ortho_self_weight == 0.0
    assert cfg.ortho_bank_weight == 0.0
    assert cfg.curriculum is None


def test_soft_and_curriculum_and_split_te_lr_compose_with_zero_config_warnings():
    process_cfg = {
        "type": "sd_trainer",
        "training_folder": "./runs/merged_integration",
        "device": "cpu",
        "training_seed": 101,
        "network": {
            "type": "locon",
            "linear": 32,
            "linear_alpha": 64,
            "conv": 16,
            "conv_alpha": 32,
            "respect_alpha": True,
            "all_layers": True,
            "network_kwargs": {
                "full_locon": True,
                "use_scalar": True,
                "scalar_init_value": 0.0,
            },
        },
        "model": {
            "name_or_path": "./models/sdxl.safetensors",
            "arch": "sdxl",
            "is_xl": True,
        },
        "datasets": _sample_datasets(),
        "train": {
            "batch_size": 4,
            "gradient_accumulation": 6,
            "steps": 200,
            "lr": 4e-4,
            "unet_lr": 4e-4,
            "text_encoder_lr": [2e-5, 1e-5],
            "train_unet": True,
            "train_text_encoder": True,
            "cache_text_embeddings": False,
            "unload_text_encoder": False,
            "grad_consensus_mode": "soft_and",
            "grad_consensus_power": 1.0,
            "grad_consensus_floor": 0.25,
            "curriculum": _curriculum_block(),
        },
        "save": {"dtype": "bf16", "save_every": 50},
        "sample": {"sampler": "ddim", "sample_every": 200},
    }
    proc_adapter = SimpleNamespace(get_conf=lambda k, d=None: process_cfg.get(k, d))
    warnings_list = check_train_process(proc_adapter, log=lambda *_: None)
    assert warnings_list == [], f"Unexpected config warnings: {warnings_list}"

    train_cfg = cm.TrainConfig(**process_cfg["train"])
    ds_cfgs = [cm.DatasetConfig(**d) for d in process_cfg["datasets"]]
    model_cfg = cm.ModelConfig(**process_cfg["model"])
    save_cfg = cm.SaveConfig(**process_cfg["save"])
    cm.validate_configs(train_cfg, model_cfg, save_cfg, ds_cfgs)

    assert train_cfg.unet_lr == pytest.approx(4e-4)
    assert train_cfg.text_encoder_lr == [pytest.approx(2e-5), pytest.approx(1e-5)]
    assert train_cfg.grad_consensus_mode == "soft_and"
    assert train_cfg.grad_consensus_floor == pytest.approx(0.25)
    assert train_cfg.curriculum is not None
    schedule = train_cfg.curriculum.resolve(ds_cfgs)
    assert schedule.mode == "staged_replay"
    assert len(schedule.dataset_names) == 4


def test_oom_discard_resets_grad_consensus_before_raising_curriculum_window_guard():
    reset_calls = []

    class _FakeOpt:
        param_groups = []

        def zero_grad(self, set_to_none=True):
            pass

    opt = _FakeOpt()
    host = SimpleNamespace(
        optimizer=opt,
        grad_consensus=SimpleNamespace(reset=lambda: reset_calls.append("reset")),
        _curriculum_sampler=object(),
        train_config=SimpleNamespace(gradient_accumulation_steps=4),
        _dpo_metric_totals={"x": 1.0},
        additional_logs={"y": 2.0},
        training_extras=None,
        grad_accumulation_step=2,
    )
    with pytest.raises(RuntimeError, match="OOM discarded a partial gradient-accumulation window"):
        BaseSDTrainProcess._discard_accumulation_window(host, opt)
    assert reset_calls == ["reset"]
