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

How it is wired (Astra 6.2 review, Dec 2026):
  - Every block becomes a ``WanTrainingTransformerBlock`` (a subclass of diffusers' block; same parameters, state
    dict keys and module tree). The training body is the class's ``forward``, so ``copy.deepcopy(model)`` trains the
    copy's own blocks and ``block.forward`` is an ordinary bound method that regional ``block_compile`` wraps.
  - Self-attention goes through ``block.attn1(...)`` like the stock block, so forward hooks fire and an explicitly
    installed processor, attention backend or context-parallel plan is honoured. The fast kernel path (fused qk-norm +
    RoPE, FA2/cuDNN policy) lives in ``WanTrainingAttnProcessor``, which delegates to diffusers' own math for
    anything it was not written for.
  - ``attention_kwargs={"scale": s}`` keeps diffusers' PEFT ``@apply_lora_scale`` semantics (applied once per forward)
    and, unlike the stock forward, re-applies the scale to a block's adapters while gradient checkpointing replays
    it, so the recompute matches the forward.
  - Checkpointed blocks run through the function configured with ``enable_gradient_checkpointing(fn)`` with diffusers'
    exact call shape ``fn(module, hidden_states, encoder_hidden_states, temb, rotary_emb)``. Everything the fork adds
    per invocation (attention policy, adapter scale, the stock/training route) travels inside ``module``, a small
    ``_BlockCall`` wrapper created for that one call, so a later forward can never change what an earlier graph
    replays (Astra 6.2 re-audit, P1). The wrapper behaves as the block to the callback (``module.forward``,
    ``isinstance``, attribute access). With activation offloading a custom function is probed once, with the same
    five arguments, to make sure it replays blocks in backward at all.
  - Activation offloading never touches the real block input and never shows anyone an uninitialised one: the
    callback, the block and every hook receive the real ``hidden_states``; a saved-tensor hook scoped to the
    checkpoint call hands autograd a private tensor the offloader owns in place of its saved copy of that input
    (toolkit/memory_management/activation_offload.py), so module hooks and callbacks may keep whatever they see.
  - The stock A/B route runs diffusers' forward on a ``_StockRouteView`` of the model (nothing on the model is
    mutated), whose checkpoint callback wraps each block once, so nested forwards of the same model from a hook work.
  - The patch-embedding GEMM forward is bound to its own Conv3d instance, so ``copy.deepcopy(model)`` routes every
    gradient, including the patch embedding's, to the copy.

Eager, the block body is the same sequence of ops as diffusers' ``WanTransformerBlock.forward`` and the model forward
is diffusers' with the loop replaced, so outputs and gradients are bit-identical to the stock path (the tests assert
``torch.equal`` against an independent stock ``WanTransformer3DModel`` loaded with the same weights).
``AITK_WAN_STOCK_FORWARD=1`` (or ``AITK_WAN_CUSTOM_LOOP=0``) routes the call to diffusers' stock forward *and* the
stock block body for A/B runs; the route is captured with each checkpoint invocation, so the recompute of such a
forward uses the stock body even when a training-route forward ran in between (and vice versa).
"""
import inspect
import os
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from diffusers import WanTransformer3DModel as DiffusersWanTransformer3DModel
from diffusers.models.transformers.transformer_wan import WanAttention, WanAttnProcessor, WanTransformerBlock
from diffusers.utils import USE_PEFT_BACKEND, apply_lora_scale, scale_lora_layers, unscale_lora_layers

from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from toolkit.memory_management.activation_offload import ActivationOffloader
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


def _stock_route_requested() -> bool:
    """AITK_WAN_STOCK_FORWARD=1 or AITK_WAN_CUSTOM_LOOP=0: diffusers' stock forward and stock block body."""
    return (
        os.environ.get("AITK_WAN_STOCK_FORWARD", "0") == "1"
        or os.environ.get("AITK_WAN_CUSTOM_LOOP", "1") == "0"
    )


# > 0 while a stock-route model forward is running in this process. Only the blocks diffusers' stock loop calls
# *without* checkpointing read it (they are never replayed); every checkpointed invocation carries its route
# explicitly in its _BlockCall, so a backward replay never consults this. A plain module global (not a ContextVar):
# regional block_compile traces block.forward, and Dynamo guards on a global int where it cannot trace a ContextVar.
_stock_route_depth = 0


class _stock_route:
    """``with _stock_route():`` marks the dynamic extent of one stock-route forward."""

    def __enter__(self):
        global _stock_route_depth
        _stock_route_depth += 1

    def __exit__(self, *exc):
        global _stock_route_depth
        _stock_route_depth -= 1
        return False


def _patch_embedding_gemm_forward(self: torch.nn.Conv3d, x: torch.Tensor) -> torch.Tensor:
    """The exactly-equivalent GEMM form of a non-overlapping Conv3d patchify (see patch_wan_patch_embedding). Bound to
    the Conv3d instance as a method, so ``copy.deepcopy`` rebinds it to the copy's conv and the original never sees the
    copy's gradients (Astra 6.2 re-audit, P1)."""
    weight = self.weight
    out_c = weight.shape[0]
    kt, kh, kw = self.kernel_size
    b, c, t, h, w = x.shape
    tp, hp, wp = t // kt, h // kh, w // kw
    # patchify with (c, kt, kh, kw) fastest — matches weight.reshape below
    x = x.reshape(b, c, tp, kt, hp, kh, wp, kw)
    x = x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(b, tp * hp * wp, -1)
    w2d = weight.reshape(out_c, -1)
    x = F.linear(x.to(w2d.dtype), w2d, self.bias)
    return x.transpose(1, 2).reshape(b, out_c, tp, hp, wp)


def patch_wan_patch_embedding(transformer) -> bool:
    """Wan's patch_embedding is a Conv3d whose kernel == stride (non-overlapping
    patchify), i.e. a plain linear projection of each flattened patch. bf16
    Conv3d has no fast cuDNN kernel and falls back to a slow, GPU-underutilizing
    path — swap the forward for the exactly-equivalent F.linear (a GEMM),
    returning the conv's own [b, out, t', h', w'] layout so it stays a drop-in.
    The weight is read through ``self`` at call time, so this survives later
    .to(device)/dtype moves and deep copies alike."""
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
    conv.forward = types.MethodType(_patch_embedding_gemm_forward, conv)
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


class WanTrainingAttnProcessor(WanAttnProcessor):
    """diffusers' ``WanAttnProcessor`` plus the training fast path for plain self-attention: the qk-norm + RoPE chain
    through ``_pointwise`` (``model_kwargs.fused_pointwise``) and the ``AITK_WAN_ATTN_BACKEND`` kernel policy. The
    block passes ``policy``/``fused``/``flash_func`` per call (the policy is resolved once per model forward and
    travels through the checkpoint so the recompute sees it). Everything the fast path was not written for, and every
    call without a policy (the stock block body), is diffusers' own math via the parent class: cross-attention, image
    keys (``add_k_proj``), fused projections, an attention backend selected with ``set_attention_backend`` or a
    context-parallel plan."""

    def __call__(
        self,
        attn: WanAttention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb=None,
        policy=None,
        fused: bool = False,
        flash_func=None,
    ) -> torch.Tensor:
        if (
            policy is None
            or encoder_hidden_states is not None
            or attention_mask is not None
            or attn.is_cross_attention
            or attn.add_k_proj is not None
            or getattr(attn, "fused_projections", False)
            or self._attention_backend is not None
            or self._parallel_config is not None
        ):
            return super().__call__(attn, hidden_states, encoder_hidden_states, attention_mask, rotary_emb)
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)
        if rotary_emb is not None:
            query, key = _pointwise(
                fused, _wan_qk_norm_rope, query, key, attn.norm_q, attn.norm_k, attn.heads, *rotary_emb
            )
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

    # 1. Self-attention, through the module like the stock block (hooks fire, an installed processor is honoured)
    norm_hidden_states = _pointwise(fused, _wan_norm_modulate, hidden_states, block.norm1, scale_msa, shift_msa)
    attn1 = block.attn1
    if isinstance(attn1.processor, WanTrainingAttnProcessor):
        attn_output = attn1(norm_hidden_states, None, None, rotary_emb, policy=policy, fused=fused, flash_func=flash_func)
    else:
        # a processor somebody else installed: diffusers' route, untouched
        attn_output = attn1(norm_hidden_states, None, None, rotary_emb)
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


class _LoraScaleState:
    """The PEFT adapter scale of one forward. diffusers' ``@apply_lora_scale`` scales the adapters around the
    original forward only; a checkpointed block replayed in backward would otherwise run at scale 1. The model marks
    the end of its forward here, and a replaying block re-applies the scale to its own adapters for the recompute."""

    __slots__ = ("scale", "forward_active")

    def __init__(self, scale: float):
        self.scale = float(scale)
        self.forward_active = True

    @property
    def replaying(self) -> bool:
        return not self.forward_active

    def end_forward(self) -> None:
        self.forward_active = False


class WanTrainingTransformerBlock(WanTransformerBlock):
    """diffusers' block with the training body as its ``forward``. Instances are diffusers blocks whose class was
    swapped by ``install_wan_block_forward`` (same parameters, buffers and state dict keys); ``stock_forward`` is the
    unpatched diffusers body, used when the stock route is requested. The block carries no per-forward state: the
    attention policy, the adapter scale and the route arrive as keyword arguments of each call (through ``_BlockCall``
    for checkpointed invocations), so nothing a later forward does can alter an earlier graph's replay."""

    _aitk_block_forward = True
    fused_pointwise = False
    _aitk_flash_func = None

    stock_forward = WanTransformerBlock.forward

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
        rotary_emb,
        policy=None,
        scale_state: Optional[_LoraScaleState] = None,
        stock: Optional[bool] = None,
    ) -> torch.Tensor:
        if stock is None:
            # diffusers' stock loop calls the block with its four positional arguments; only its non-checkpointed
            # calls (never replayed) take this path
            stock = _stock_route_depth > 0
        if stock:
            return WanTransformerBlock.forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb)
        if scale_state is not None and scale_state.replaying and USE_PEFT_BACKEND:
            scale_lora_layers(self, scale_state.scale)
            try:
                return wan_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, policy)
            finally:
                unscale_lora_layers(self, scale_state.scale)
        return wan_block_forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb, policy)


def install_wan_block_forward(block: WanTransformerBlock) -> None:
    """Turn a diffusers block into a ``WanTrainingTransformerBlock`` in place (parameters, state dict keys and the
    module tree are untouched; no closures, so copies and deep copies carry their own blocks) and give its
    self-attention the training processor. Regional block_compile wraps ``block.forward`` afterwards as for any other
    model."""
    if isinstance(block, WanTrainingTransformerBlock):
        return
    if type(block) is not WanTransformerBlock:
        raise TypeError(f"expected a diffusers WanTransformerBlock, got {type(block).__name__}")
    _bind_helpers()
    block.__class__ = WanTrainingTransformerBlock
    block.fused_pointwise = False
    block._aitk_flash_func = None
    block.attn1.set_processor(WanTrainingAttnProcessor())


class _BlockCall:
    """One checkpointed block invocation, handed to the gradient-checkpointing callback as its ``module`` so the
    callback keeps diffusers' exact five-argument shape ``fn(module, hidden_states, encoder_hidden_states, temb,
    rotary_emb)``. Everything the fork adds for this call lives here: the attention policy, the adapter scale state
    and the stock/training route. The callback replays by calling this object again (``module(...)``,
    ``module.forward(...)`` or ``module.__call__``), so the replay sees exactly the state of its own forward; module
    hooks fire on the real block as always. To a callback that looks at ``module`` it is the block: ``isinstance``
    and attribute access (``module.attn1``, ``module.training``, ``module.parameters()``) all resolve to the real
    block. The activation-offload boundary does not travel here: the callback receives the real ``hidden_states`` and
    the offloader swaps only autograd's saved copy of it (toolkit/memory_management/activation_offload.py)."""

    __slots__ = ("block", "policy", "scale_state", "stock")

    def __init__(self, block: WanTransformerBlock, policy=None, scale_state=None, stock: bool = False):
        self.block = block
        self.policy = policy
        self.scale_state = scale_state
        self.stock = stock

    def __call__(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        return self.block(
            hidden_states, encoder_hidden_states, temb, rotary_emb,
            policy=self.policy, scale_state=self.scale_state, stock=self.stock,
        )

    # diffusers-style callbacks commonly checkpoint ``module.forward`` rather than ``module``
    def forward(self, hidden_states, encoder_hidden_states, temb, rotary_emb):
        return self(hidden_states, encoder_hidden_states, temb, rotary_emb)

    def __getattr__(self, name):
        # only reached for names that are not slots / methods of this wrapper; before __init__ set ``block`` there is
        # nothing to delegate to
        if name == "block":
            raise AttributeError(name)
        return getattr(self.block, name)

    @property
    def __class__(self):
        # isinstance(module, WanTransformerBlock) holds for a callback that checks what it was given; type(module)
        # still reports _BlockCall
        return type(self.block)

    def __repr__(self):
        route = "stock" if self.stock else "training"
        return f"_BlockCall({self.block.__class__.__name__}, {route} route)"


class _StockRouteView:
    """``self`` as diffusers' stock forward sees it on the A/B route: every attribute is the real model's, except that
    the gradient-checkpointing callback diffusers' loop reads receives each block as a ``_BlockCall(block,
    stock=True)``, so the route is captured with that one checkpoint invocation and its backward replay runs the stock
    block body whatever route later forwards take. Nothing on the model is mutated, so a hook that runs another
    forward of the same model (stock or training) in the middle of this one sees the configured callback and gets its
    own, single wrapper per block: wrappers never stack."""

    __slots__ = ("_model",)

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    @property
    def _gradient_checkpointing_func(self):
        configured = getattr(self._model, "_gradient_checkpointing_func", None) or _default_checkpoint

        def routed(module, *block_args):
            if type(module) is not _BlockCall:
                module = _BlockCall(module, stock=True)
            return configured(module, *block_args)

        return routed


def _default_checkpoint(module, *args):
    """What diffusers' enable_gradient_checkpointing() installs; used when gradient_checkpointing was set directly."""
    return checkpoint(module, *args, use_reentrant=False)


def checkpoint_fn_offload_incompatibility(fn) -> Optional[str]:
    """Probe a gradient-checkpointing callback for activation offloading; None when it is compatible, else why not.
    The offloader frees the checkpoint's saved copy of a block input after the forward and refills it right before
    the block's backward, so the callback must replay the block in backward (what torch.utils.checkpoint does,
    reentrant or not); a callback that never replays would leave nothing for the offloading to save. The probe uses
    diffusers' five-argument call shape, so a callback written against that exact signature passes."""
    seen = []

    class Probe(torch.nn.Module):
        def forward(self, x, encoder_hidden_states, temb, rotary_emb):
            seen.append(1)
            return x.sin()  # saves its input, so a checkpoint has something to replay for

    try:
        x = torch.ones(2, requires_grad=True) * 1.0  # a non-leaf, like a block input
        y = fn(Probe(), x, torch.zeros(1, 1, 2), torch.zeros(1, 6, 2), (torch.zeros(1, 1, 2), torch.zeros(1, 1, 2)))
        y.sum().backward()
    except Exception as e:  # pragma: no cover - depends on the callback
        return f"raised {e!r} on a probe block"
    if len(seen) < 2:
        return "did not replay the block in backward"
    return None


class WanTransformer3DModel(DiffusersWanTransformer3DModel, OstrisModelMixin):
    """Wan 2.1/2.2 video DiT (wan22 loads two of these into its dual wrapper)."""

    aitk_subfolder = "transformer"

    # the blocks are WanTrainingTransformerBlock after __init__; diffusers' compile_repeated_blocks() and the
    # accelerate device-map split match on the concrete class name, so both names are listed (Astra 6.2 re-audit)
    _repeated_blocks = ["WanTransformerBlock", "WanTrainingTransformerBlock"]
    _no_split_modules = ["WanTransformerBlock", "WanTrainingTransformerBlock"]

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
        # the gradient-checkpointing callback last verified to replay blocks with their saved inputs
        self._aitk_offload_checked_fn = None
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

    def _checkpoint_fn_for_offload(self, fn):
        """The configured checkpoint callback, verified once for activation offloading."""
        if fn is _default_checkpoint or self._aitk_offload_checked_fn is fn:
            return fn
        why = checkpoint_fn_offload_incompatibility(fn)
        if why is not None:
            raise ValueError(
                "activation_offloading needs the gradient checkpointing function to replay each block in backward "
                "(torch.utils.checkpoint semantics); the callback passed to "
                f"enable_gradient_checkpointing ({fn!r}) {why}. Use the default callback or turn off "
                "model.activation_offloading."
            )
        self._aitk_offload_checked_fn = fn
        return fn

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs=None,
    ):
        if _stock_route_requested():
            return self._stock_forward(
                hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, return_dict,
                attention_kwargs=attention_kwargs,
            )
        # the decorator on _training_forward pops "scale" before the body runs; the checkpoint replay needs it
        lora_scale = 1.0 if attention_kwargs is None else attention_kwargs.get("scale", 1.0)
        return self._training_forward(
            hidden_states, timestep, encoder_hidden_states, encoder_hidden_states_image, return_dict,
            attention_kwargs=attention_kwargs, lora_scale=lora_scale,
        )

    def _stock_forward(self, *args, attention_kwargs=None):
        """diffusers' stock forward and stock block body (A/B route). The route is captured per checkpoint invocation:
        diffusers' loop runs on a ``_StockRouteView`` of this model, whose checkpoint callback hands the configured
        function a ``_BlockCall(block, stock=True)`` for each block, so a backward replay of this forward runs the
        stock body no matter which route later forwards take; the model itself is not mutated. Blocks the loop calls
        without checkpointing (never replayed) read the route from ``_stock_route_depth`` while this call runs.
        diffusers' own @apply_lora_scale handles attention_kwargs, which must travel by keyword for it."""
        with _stock_route():
            return DiffusersWanTransformer3DModel.forward(_StockRouteView(self), *args, attention_kwargs=attention_kwargs)

    @apply_lora_scale("attention_kwargs")
    def _training_forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.LongTensor,
        encoder_hidden_states: torch.Tensor,
        encoder_hidden_states_image: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        attention_kwargs=None,
        lora_scale: float = 1.0,
    ):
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
        ckpt = None
        if checkpointing:
            # the function enable_gradient_checkpointing(fn) configured (diffusers' default is non-reentrant
            # torch.utils.checkpoint); gradient_checkpointing set by hand gets the same default
            ckpt = getattr(self, "_gradient_checkpointing_func", None) or _default_checkpoint
        offloader = ActivationOffloader() if checkpointing and self.activation_offloading else None
        if offloader is not None:
            ckpt = self._checkpoint_fn_for_offload(ckpt)
        # a PEFT scale other than 1 must survive the checkpoint replay (see _LoraScaleState)
        scale_state = _LoraScaleState(lora_scale) if checkpointing and lora_scale != 1.0 and USE_PEFT_BACKEND else None
        # resolved once, outside any compiled region, and carried by each _BlockCall so the recompute sees it
        policy = _attention_policy(self.attn_backend, hidden_states.device)
        for index, block in enumerate(self.blocks):
            if checkpointing and checkpoint_block(index, ratio):
                # one wrapper per invocation: the callback keeps diffusers' five-argument shape and the replay reads
                # this call's own policy / scale / route
                call = _BlockCall(block, policy, scale_state)
                if offloader is None:
                    block_out = ckpt(call, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
                else:
                    # the callback, the block and every hook see the real hidden_states; only autograd's saved copy
                    # of it (the checkpoint's input) is the offloader's private tensor, refilled before the replay
                    boundary = offloader.boundary(hidden_states)
                    with boundary:
                        block_out = ckpt(call, hidden_states, encoder_hidden_states, timestep_proj, rotary_emb)
                    offloader.stash(boundary, block_out)
                hidden_states = block_out
            else:
                hidden_states = block(
                    hidden_states, encoder_hidden_states, timestep_proj, rotary_emb, policy=policy, stock=False
                )
        if scale_state is not None:
            scale_state.end_forward()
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
