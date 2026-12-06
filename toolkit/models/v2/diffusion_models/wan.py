"""Wan 2.1 / 2.2 video DiT for training.

The class below is diffusers' ``WanTransformer3DModel`` with the fork's loading, saving and placement policy, plus a
training block loop that diffusers' stock forward does not offer (RL-005, Dec 2026):

  - ``train.checkpoint_every_n`` selective checkpointing (toolkit/checkpoint_schedule.py) instead of every block;
  - ``model.activation_offloading`` (toolkit/memory_management/activation_offload.py) on the checkpointed block
    inputs: 0.39 MiB per token on the 14B DiT;
  - ``model.model_kwargs.fused_pointwise`` (default: on with CUDA and Triton, like Krea/H3/MOSS): the block's
    norm+modulate, gate+residual, affine norm and qk-norm+RoPE chains run as compiled pointwise kernels instead of
    four separate full-width fp32 round trips per block, with the Linears (and their LoRA) left eager so the path
    composes with layer offloading and with regional ``block_compile``;
  - ``AITK_WAN_ATTN_BACKEND`` (auto|flash|cudnn|sdpa) for the self-attention kernel, the same policy helper Krea and
    H3 use (flash_attn 2 when installed, otherwise cuDNN-first SDPA).

Eager, the block body is the same sequence of ops as diffusers' ``WanTransformerBlock.forward`` and the model forward
is diffusers' with the loop replaced, so outputs and gradients are bit-identical to the stock path (the tests assert
``torch.equal`` against ``DiffusersWanTransformer3DModel.forward``). ``AITK_WAN_STOCK_FORWARD=1`` routes the call to
the stock diffusers forward for A/B runs.
"""
import inspect
import os
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers import WanTransformer3DModel as DiffusersWanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanAttention, WanTransformerBlock

from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from toolkit.memory_management.activation_offload import ActivationOffloader, fresh_block_input
from .._mixin import OstrisModelMixin


# The pointwise/attention helpers live in the Krea extension (shared with H3 and MOSS). Importing that package at
# module import time would run extensions_built_in/diffusion_models/__init__.py, which imports wan22, which imports
# this module: a cycle. Bind lazily at the first model construction instead.
_pointwise = None
_fused_pointwise_enabled = None
_attention_backend = None
_attention_policy = None
_dense_attention = None
_load_flash = None


def _bind_helpers():
    global _pointwise, _fused_pointwise_enabled, _attention_backend, _attention_policy, _dense_attention, _load_flash
    if _pointwise is None:
        from extensions_built_in.diffusion_models.krea2.src import mmdit as m

        _pointwise = m._pointwise
        _fused_pointwise_enabled = m.fused_pointwise_enabled
        _attention_backend = m.attention_backend
        _attention_policy = m.attention_policy
        _dense_attention = m.dense_attention
        _load_flash = m._load_flash


def patch_wan_patch_embedding(transformer) -> bool:
    """Wan's patch_embedding is a Conv3d whose kernel == stride (non-overlapping
    patchify), i.e. a plain linear projection of each flattened patch. bf16
    Conv3d has no fast cuDNN kernel and falls back to a slow, GPU-underutilizing
    path — swap the forward for the exactly-equivalent F.linear (a GEMM),
    returning the conv's own [b, out, t', h', w'] layout so it stays a drop-in.
    The weight is read lazily so this survives later .to(device)/dtype moves."""
    conv = getattr(transformer, "patch_embedding", None)
    if not isinstance(conv, torch.nn.Conv3d):
        return False
    if (
        tuple(conv.kernel_size) != tuple(conv.stride)
        or any(p != 0 for p in conv.padding)
        or any(d != 1 for d in conv.dilation)
        or conv.groups != 1
    ):
        return False

    def fast_forward(x, _conv=conv):
        weight = _conv.weight
        out_c = weight.shape[0]
        kt, kh, kw = _conv.kernel_size
        b, c, t, h, w = x.shape
        tp, hp, wp = t // kt, h // kh, w // kw
        # patchify with (c, kt, kh, kw) fastest — matches weight.reshape below
        x = x.reshape(b, c, tp, kt, hp, kh, wp, kw)
        x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, tp * hp * wp, -1)
        w2d = weight.reshape(out_c, -1)
        x = F.linear(x.to(w2d.dtype), w2d, _conv.bias)
        return x.transpose(1, 2).reshape(b, out_c, tp, hp, wp)

    conv.forward = fast_forward
    return True


# ----------------------------------------------------------------------------------------------------------------
# block body: diffusers' WanTransformerBlock.forward op for op, split into pointwise chains that
# model_kwargs.fused_pointwise can run as compiled kernels on CUDA (eager otherwise, bit-identical).
# ----------------------------------------------------------------------------------------------------------------
def _wan_modulation(block: WanTransformerBlock, temb: torch.Tensor):
    if temb.ndim == 4:
        # temb: batch_size, seq_len, 6, inner_dim (wan2.2 ti2v per-token timesteps)
        parts = (block.scale_shift_table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
        return tuple(p.squeeze(2) for p in parts)
    # temb: batch_size, 6, inner_dim (wan2.1 / wan2.2 14B)
    return (block.scale_shift_table + temb.float()).chunk(6, dim=1)


def _wan_norm_modulate(x, norm, scale, shift):
    # FP32LayerNorm(elementwise_affine=False) on the fp32 upcast, modulate in fp32, back to the compute dtype
    return (norm(x.float()) * (1 + scale) + shift).type_as(x)


def _wan_norm_affine(x, norm):
    # cross-attention pre-norm (FP32LayerNorm with weight/bias)
    return norm(x.float()).type_as(x)


def _wan_gate_residual(x, update, gate):
    return (x.float() + update * gate).type_as(x)


def _wan_ffn_residual(x, update, gate):
    return (x.float() + update.float() * gate).type_as(x)


def _wan_rope(x, freqs_cos, freqs_sin):
    """diffusers' WanAttnProcessor.apply_rotary_emb without the strided slice writes: same products, same
    interleaving, same single rounding into the compute dtype."""
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2]
    sin = freqs_sin[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.type_as(x)


def _wan_qk_norm_rope(q, k, norm_q, norm_k, heads, freqs_cos, freqs_sin):
    q = norm_q(q).unflatten(2, (heads, -1))
    k = norm_k(k).unflatten(2, (heads, -1))
    return _wan_rope(q, freqs_cos, freqs_sin), _wan_rope(k, freqs_cos, freqs_sin)


def _wan_self_attention(attn: WanAttention, x, rotary_emb, policy, fused, flash_func):
    if attn.add_k_proj is not None or getattr(attn, "fused_projections", False) or attn.is_cross_attention:
        # not the plain self-attention layout this fast path is written for: diffusers' own processor
        return attn(x, None, None, rotary_emb)
    query = attn.to_q(x)
    key = attn.to_k(x)
    value = attn.to_v(x)
    if rotary_emb is not None:
        query, key = _pointwise(fused, _wan_qk_norm_rope, query, key, attn.norm_q, attn.norm_k, attn.heads, *rotary_emb)
    else:
        query = attn.norm_q(query).unflatten(2, (attn.heads, -1))
        key = attn.norm_k(key).unflatten(2, (attn.heads, -1))
    value = value.unflatten(2, (attn.heads, -1))
    hidden_states = _dense_attention(query, key, value, None, policy, flash_func)
    hidden_states = hidden_states.flatten(2, 3).type_as(query)
    hidden_states = attn.to_out[0](hidden_states)
    hidden_states = attn.to_out[1](hidden_states)
    return hidden_states


def wan_block_forward(
    block: WanTransformerBlock,
    hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    temb: torch.Tensor,
    rotary_emb,
    policy=None,
) -> torch.Tensor:
    """diffusers' WanTransformerBlock.forward, op for op, with the pointwise chains routed through _pointwise and the
    self-attention kernel chosen by ``policy`` (resolved once per model forward, outside compiled regions)."""
    fused = getattr(block, "fused_pointwise", False)
    flash_func = getattr(block, "_aitk_flash_func", None)
    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = _wan_modulation(block, temb)

    # 1. Self-attention
    norm_hidden_states = _pointwise(fused, _wan_norm_modulate, hidden_states, block.norm1, scale_msa, shift_msa)
    attn_output = _wan_self_attention(block.attn1, norm_hidden_states, rotary_emb, policy, fused, flash_func)
    hidden_states = _pointwise(fused, _wan_gate_residual, hidden_states, attn_output, gate_msa)

    # 2. Cross-attention (512 text keys: diffusers' processor as is)
    if isinstance(block.norm2, nn.Identity):
        # stock: norm2(hidden_states.float()).type_as(hidden_states), an exact round trip
        norm_hidden_states = hidden_states
    else:
        norm_hidden_states = _pointwise(fused, _wan_norm_affine, hidden_states, block.norm2)
    attn_output = block.attn2(norm_hidden_states, encoder_hidden_states, None, None)
    hidden_states = hidden_states + attn_output

    # 3. Feed-forward
    norm_hidden_states = _pointwise(fused, _wan_norm_modulate, hidden_states, block.norm3, c_scale_msa, c_shift_msa)
    ff_output = block.ffn(norm_hidden_states)
    return _pointwise(fused, _wan_ffn_residual, hidden_states, ff_output, c_gate_msa)


def install_wan_block_forward(block: WanTransformerBlock) -> None:
    """Bind the training block body onto a diffusers block instance (parameters, state dict keys and the module
    tree are untouched; regional block_compile wraps ``block.forward`` afterwards as for any other model)."""
    if getattr(block, "_aitk_block_forward", False):
        return
    block._aitk_block_forward = True
    block.fused_pointwise = False
    block._aitk_flash_func = None

    def forward(hidden_states, encoder_hidden_states, temb, rotary_emb, policy=None, _block=block):
        return wan_block_forward(_block, hidden_states, encoder_hidden_states, temb, rotary_emb, policy)

    block.forward = forward


class WanTransformer3DModel(DiffusersWanTransformer3DModel, OstrisModelMixin):
    """Wan 2.1/2.2 video DiT (wan22 loads two of these into its dual wrapper)."""

    aitk_subfolder = "transformer"

    aitk_comfy_repo = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged"
    # comfy wan files use the original key layout; convert_state_dict_on_load
    # renames them (pure substring renames, so the legacy scaled_fp8 weight /
    # scale keys ride along with their modules). wan2.2 A14B checkpoints hold
    # two DiTs, keyed by (repo, subfolder): transformer = high noise,
    # transformer_2 = low noise. wan2.1 entries override the comfy repo.
    aitk_comfy_weight_names = {
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers": [
            "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors",
        ],
        ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "transformer"): [
            "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
        ],
        ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", "transformer_2"): [
            "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
        ],
        ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", "transformer"): [
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        ],
        ("Wan-AI/Wan2.2-I2V-A14B-Diffusers", "transformer_2"): [
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        ],
        # the UI defaults point at the ai-toolkit bf16 repacks; same comfy files
        ("ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16", "transformer"): [
            "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors",
        ],
        ("ai-toolkit/Wan2.2-T2V-A14B-Diffusers-bf16", "transformer_2"): [
            "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors",
        ],
        ("ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16", "transformer"): [
            "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
        ],
        ("ai-toolkit/Wan2.2-I2V-A14B-Diffusers-bf16", "transformer_2"): [
            "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        ],
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers": {
            "repo": "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "files": [
                "split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors",
                "split_files/diffusion_models/wan2.1_t2v_1.3B_fp16.safetensors",
            ],
        },
        "Wan-AI/Wan2.1-T2V-14B-Diffusers": {
            "repo": "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "files": [
                "split_files/diffusion_models/wan2.1_t2v_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.1_t2v_14B_bf16.safetensors",
                "split_files/diffusion_models/wan2.1_t2v_14B_fp16.safetensors",
            ],
        },
        "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers": {
            "repo": "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "files": [
                "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.1_i2v_480p_14B_bf16.safetensors",
                "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp16.safetensors",
            ],
        },
        "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers": {
            "repo": "Comfy-Org/Wan_2.1_ComfyUI_repackaged",
            "files": [
                "split_files/diffusion_models/wan2.1_i2v_720p_14B_fp8_scaled.safetensors",
                "split_files/diffusion_models/wan2.1_i2v_720p_14B_bf16.safetensors",
                "split_files/diffusion_models/wan2.1_i2v_720p_14B_fp16.safetensors",
            ],
        },
    }

    # the comfy fp8/scaled_fp8 wan files mix fp16 conv biases with fp32
    # tables; wan's forward assumes one uniform dtype, so cast the
    # non-quantized tensors to the load dtype (the old holder did this with a
    # blanket .to(device, dtype) after load)
    aitk_cast_quantized_load = True

    @classmethod
    def get_transformer_block_names(cls):
        return ["blocks"]

    def aitk_post_load(self, **kwargs):
        # slow bf16 Conv3d patchify -> equivalent GEMM, before quantize/offload
        patch_wan_patch_embedding(self)
        return super().aitk_post_load(**kwargs)

    def get_offload_ignore_modules(self):
        # fp32 modulation tables must stay resident on the compute device
        return [self.scale_shift_table] + [
            block.scale_shift_table for block in self.blocks
        ]

    # ------------------------------------------------------------------
    # training block loop
    # ------------------------------------------------------------------
    def __init__(self, *args, **kwargs):
        # diffusers' @register_to_config init does the construction and the config registration; the signature is
        # mirrored below so ConfigMixin.extract_init_dict (inspect.signature(cls.__init__)) still sees the real
        # parameters and from_config / from_pretrained keep working.
        DiffusersWanTransformer3DModel.__init__(self, *args, **kwargs)
        _bind_helpers()
        # train.checkpoint_every_n: 1 = every block (diffusers' behaviour), N or "K/N" selects fewer
        self.checkpoint_every_n = 1
        # model.activation_offloading: keep each checkpointed block's saved input in CPU RAM between forward and
        # backward (toolkit/memory_management/activation_offload.py)
        self.activation_offloading = False
        mode = _attention_backend("AITK_WAN_ATTN_BACKEND")
        self.attn_backend = "flash" if mode == "auto" else mode
        self.fused_pointwise = False
        for block in self.blocks:
            install_wan_block_forward(block)
            block._aitk_flash_func = _load_flash() if self.attn_backend == "flash" else None

    __init__.__signature__ = inspect.signature(DiffusersWanTransformer3DModel.__init__)

    def set_fused_pointwise(self, enabled):
        """model_kwargs.fused_pointwise: None = on when CUDA and Triton are available (Krea/H3/MOSS convention)."""
        _bind_helpers()
        enabled = _fused_pointwise_enabled(enabled)
        self.fused_pointwise = enabled
        for block in self.blocks:
            block.fused_pointwise = enabled
        return enabled

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs=None,
    ):
        if os.environ.get("AITK_WAN_STOCK_FORWARD", "0") == "1":
            return DiffusersWanTransformer3DModel.forward(
                self, hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, return_dict,
                attention_kwargs,
            )
        _bind_helpers()
        batch_size, num_channels, num_frames, height, width = hidden_states.shape
        p_t, p_h, p_w = self.config.patch_size
        post_patch_num_frames = num_frames // p_t
        post_patch_height = height // p_h
        post_patch_width = width // p_w

        rotary_emb = self.rope(hidden_states)

        hidden_states = self.patch_embedding(hidden_states)
        hidden_states = hidden_states.flatten(2).transpose(1, 2)

        # timestep shape: batch_size, or batch_size, seq_len (wan 2.2 ti2v)
        if timestep.ndim == 2:
            ts_seq_len = timestep.shape[1]
            timestep = timestep.flatten()  # batch_size * seq_len
        else:
            ts_seq_len = None

        temb, timestep_proj, encoder_hidden_states, encoder_hidden_states_image = self.condition_embedder(
            timestep, encoder_hidden_states, encoder_hidden_states_image, timestep_seq_len=ts_seq_len
        )
        if ts_seq_len is not None:
            # batch_size, seq_len, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(2, (6, -1))
        else:
            # batch_size, 6, inner_dim
            timestep_proj = timestep_proj.unflatten(1, (6, -1))

        if encoder_hidden_states_image is not None:
            encoder_hidden_states = torch.concat([encoder_hidden_states_image, encoder_hidden_states], dim=1)

        # 4. Transformer blocks
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        ratio = checkpoint_ratio(self.checkpoint_every_n) if checkpointing else None
        offloader = ActivationOffloader() if checkpointing and self.activation_offloading else None
        if offloader is not None:
            # the patchify output is a transposed view; a fresh tensor lets block 0's input be offloaded too
            hidden_states = fresh_block_input(hidden_states)
        # resolved once, outside any compiled region, and passed through checkpoint so the recompute sees it
        policy = _attention_policy(self.attn_backend, hidden_states.device)
        for index, block in enumerate(self.blocks):
            if checkpointing and checkpoint_block(index, ratio):
                block_out = checkpoint(
                    block, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, policy,
                    use_reentrant=False,
                )
                if offloader is not None:
                    # hidden_states (this block's saved input) is not read again until this block's recompute
                    offloader.stash(hidden_states, block_out)
                hidden_states = block_out
            else:
                hidden_states = block(hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, policy)
        if offloader is not None:
            offloader.log_once()

        # 5. Output norm, projection & unpatchify
        if temb.ndim == 3:
            # batch_size, seq_len, inner_dim (wan 2.2 ti2v)
            shift, scale = (self.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)).chunk(2, dim=2)
            shift = shift.squeeze(2)
            scale = scale.squeeze(2)
        else:
            # batch_size, inner_dim
            shift, scale = (self.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(2, dim=1)

        shift = shift.to(hidden_states.device)
        scale = scale.to(hidden_states.device)

        hidden_states = (self.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(hidden_states)
        hidden_states = self.proj_out(hidden_states)

        hidden_states = hidden_states.reshape(
            batch_size, post_patch_num_frames, post_patch_height, post_patch_width, p_t, p_h, p_w, -1
        )
        hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
        output = hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)

        if not return_dict:
            return (output,)

        from diffusers.models.modeling_outputs import Transformer2DModelOutput

        return Transformer2DModelOutput(sample=output)

    @classmethod
    def convert_state_dict_on_load(cls, state_dict):
        # original/comfy wan keys -> diffusers layout via diffusers' own
        # converter (rename-only for the base/i2v/vace variants)
        is_original = any(
            ".self_attn." in k
            or ".cross_attn." in k
            or k.startswith("model.diffusion_model.")
            for k in state_dict
        )
        if not is_original:
            return state_dict
        from diffusers.loaders.single_file_utils import (
            convert_wan_transformer_to_diffusers,
        )

        return convert_wan_transformer_to_diffusers(dict(state_dict))

    # inverse of diffusers' rename table, for the base/t2v/i2v variants (no
    # vace/animate: their extra mappings collide in reverse). Order matters:
    # longest/most-specific first, and the norm2/norm3 swap uses a placeholder.
    _SAVE_RENAMES = [
        ("condition_embedder.time_embedder.linear_1", "time_embedding.0"),
        ("condition_embedder.time_embedder.linear_2", "time_embedding.2"),
        ("condition_embedder.text_embedder.linear_1", "text_embedding.0"),
        ("condition_embedder.text_embedder.linear_2", "text_embedding.2"),
        ("condition_embedder.time_proj", "time_projection.1"),
        ("condition_embedder.image_embedder.norm1", "img_emb.proj.0"),
        ("condition_embedder.image_embedder.ff.net.0.proj", "img_emb.proj.1"),
        ("condition_embedder.image_embedder.ff.net.2", "img_emb.proj.3"),
        ("condition_embedder.image_embedder.norm2", "img_emb.proj.4"),
        ("ffn.net.0.proj", "ffn.0"),
        ("ffn.net.2", "ffn.2"),
        (".norm_added_k.", ".norm_k_img."),
        (".add_k_proj.", ".k_img."),
        (".add_v_proj.", ".v_img."),
        (".to_out.0.", ".o."),
        (".to_q.", ".q."),
        (".to_k.", ".k."),
        (".to_v.", ".v."),
        ("attn2", "cross_attn"),
        ("attn1", "self_attn"),
        # norm2 <-> norm3 swap back
        ("norm3", "norm__placeholder"),
        ("norm2", "norm3"),
        ("norm__placeholder", "norm2"),
        ("proj_out", "head.head"),
    ]

    @classmethod
    def convert_state_dict_on_save(cls, state_dict):
        """Diffusers layout back to the original/comfy wan key layout
        (rename-only, so quantized weight/scale/marker keys ride along)."""
        if any(".self_attn." in k or ".cross_attn." in k for k in state_dict):
            return state_dict  # already original layout
        new_sd = {}
        for key, value in state_dict.items():
            k = key
            # scale_shift_table: blocks keep the name as `modulation`, the
            # top-level one belongs to the output head
            if k == "scale_shift_table":
                k = "head.modulation"
            elif k.endswith(".scale_shift_table"):
                k = k[: -len("scale_shift_table")] + "modulation"
            for src, dst in cls._SAVE_RENAMES:
                k = k.replace(src, dst)
            new_sd[k] = value
        return new_sd
