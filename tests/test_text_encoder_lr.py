"""CPU-only regression tests for train.text_encoder_lr, train.unet_lr, and TE training validation."""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
import torch.nn as nn

from toolkit.config_modules import DatasetConfig, ModelConfig, NetworkConfig, SaveConfig, TrainConfig, validate_configs
from toolkit.lora_special import LoRASpecialNetwork


class _TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(8, 8, bias=False)


class CLIPAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias=False)


class _TinySDXLTE(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = CLIPAttention()


class _CrossAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = nn.Linear(8, 8, bias=False)


class _TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = _CrossAttention()


def _build_tiny_network(lora_plus_ratio=1.0, lora_plus_te_ratio=1.0):
    te1 = _TinySDXLTE()
    te2 = _TinySDXLTE()
    unet = _TinyUNet()
    nc = NetworkConfig(
        type="lora",
        linear=4,
        linear_alpha=4,
        lora_plus_ratio=lora_plus_ratio,
        lora_plus_text_encoder_ratio=lora_plus_te_ratio,
    )
    net = LoRASpecialNetwork(
        text_encoder=[te1, te2],
        unet=unet,
        lora_dim=4,
        alpha=4,
        train_unet=True,
        train_text_encoder=True,
        is_sdxl=True,
        network_config=nc,
        target_lin_modules=["_CrossAttention"],
    )
    net.apply_to([te1, te2], unet, True, True)
    return net


def test_train_config_defaults_and_lr_fallbacks():
    tc = TrainConfig(lr=4e-4)
    assert tc.train_text_encoder is False
    assert tc.unet_lr == pytest.approx(4e-4)
    assert tc.text_encoder_lr == pytest.approx(4e-4)

    tc_null = TrainConfig(lr=4e-4, unet_lr=None, text_encoder_lr=None)
    assert tc_null.unet_lr == pytest.approx(4e-4)
    assert tc_null.text_encoder_lr == pytest.approx(4e-4)

    tc_split = TrainConfig(lr=4e-4, unet_lr=3e-4, text_encoder_lr=[2e-5, 1e-5])
    assert tc_split.unet_lr == pytest.approx(3e-4)
    assert tc_split.text_encoder_lr == [pytest.approx(2e-5), pytest.approx(1e-5)]

    with pytest.raises(ValueError, match="cannot be empty"):
        TrainConfig(lr=4e-4, text_encoder_lr=[])
    with pytest.raises(ValueError, match="nonnegative"):
        TrainConfig(lr=4e-4, text_encoder_lr=[-1e-5])


def test_validate_configs_blocks_te_training_with_cached_or_unloaded_te():
    mc = ModelConfig(name_or_path="dummy/model")
    sc = SaveConfig()
    ds_plain = [DatasetConfig(folder_path="dummy/dir", cache_text_embeddings=False)]
    ds_cached = [DatasetConfig(folder_path="dummy/dir", cache_text_embeddings=True)]

    # Default train_text_encoder=False allows caching and unloading
    validate_configs(TrainConfig(cache_text_embeddings=True), mc, sc, ds_cached)
    validate_configs(TrainConfig(unload_text_encoder=True), mc, sc, ds_plain)

    # train_text_encoder=True refuses train-level cache, dataset-level cache, and unload
    with pytest.raises(ValueError, match="cache_text_embeddings"):
        validate_configs(TrainConfig(train_text_encoder=True, cache_text_embeddings=True), mc, sc, ds_plain)
    with pytest.raises(ValueError, match="cache_text_embeddings"):
        validate_configs(TrainConfig(train_text_encoder=True, cache_text_embeddings=False), mc, sc, ds_cached)
    with pytest.raises(ValueError, match="unload_text_encoder"):
        validate_configs(TrainConfig(train_text_encoder=True, unload_text_encoder=True), mc, sc, ds_plain)

    # train_text_encoder=True with caching/unloading off passes cleanly
    validate_configs(TrainConfig(train_text_encoder=True, text_encoder_lr=1.5e-5), mc, sc, ds_plain)


def test_prepare_optimizer_params_scalar_and_per_te_list_and_loraplus():
    net = _build_tiny_network(lora_plus_ratio=1.0, lora_plus_te_ratio=1.0)
    assert any(l.lora_name.startswith("lora_te1_") for l in net.text_encoder_loras)
    assert any(l.lora_name.startswith("lora_te2_") for l in net.text_encoder_loras)
    assert len(net.unet_loras) > 0

    # Scalar TE LR vs UNet LR
    groups_scalar = net.prepare_optimizer_params(text_encoder_lr=1.5e-5, unet_lr=4e-4, default_lr=4e-4)
    lrs = sorted(round(g["lr"], 10) for g in groups_scalar)
    assert lrs == [1.5e-5, 4e-4]

    # Per-TE list [2e-5, 1e-5] + UNet 4e-4
    groups_list = net.prepare_optimizer_params(text_encoder_lr=[2e-5, 1e-5], unet_lr=4e-4, default_lr=4e-4)
    lrs_list = sorted(round(g["lr"], 10) for g in groups_list)
    assert lrs_list == [1e-5, 2e-5, 4e-4]

    # With LoRA+ (UNet 4x, TE 6x) on per-TE list
    net_lp = _build_tiny_network(lora_plus_ratio=4.0, lora_plus_te_ratio=6.0)
    groups_lp = net_lp.prepare_optimizer_params(text_encoder_lr=[2e-5, 1e-5], unet_lr=4e-4, default_lr=4e-4)
    lrs_lp = sorted(round(g["lr"], 10) for g in groups_lp)
    # TE2 down=1e-5, TE1 down=2e-5, TE2 up=6e-5, TE1 up=1.2e-4, UNet down=4e-4, UNet up=1.6e-3
    assert lrs_lp == [1e-5, 2e-5, 6e-5, 1.2e-4, 4e-4, 1.6e-3]


def test_base_sd_train_process_does_not_hardcode_lr_for_te_or_unet():
    repo_root = Path(__file__).resolve().parents[1]
    src = (repo_root / "jobs" / "process" / "BaseSDTrainProcess.py").read_text(encoding="utf-8")
    assert "'text_encoder_lr': self.train_config.lr" not in src
    assert "'unet_lr': self.train_config.lr" not in src
    assert "text_encoder_lr=self.train_config.lr" not in src
    assert "unet_lr=self.train_config.lr" not in src
    assert "self.train_config.text_encoder_lr" in src
    assert "self.train_config.unet_lr" in src
