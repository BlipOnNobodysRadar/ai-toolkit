"""Krea 2 (K2) single-stream MMDiT backbone.

Vendored from the reference ``mmdit.py`` for ai-toolkit. This is a single-stream
MMDiT: Qwen3-VL text features are fused by a small ``TextFusionTransformer`` and
then concatenated with the patchified image latent tokens into one sequence that
flows through ``SingleStreamBlock`` layers. The model predicts the flow-matching
velocity on the image tokens.

Differences from the reference (all training-driven, numerically equivalent):
  - The trainer can compile resident block forwards after LoRA and layer
    offloading are installed. Shape policy comes from the model config.
  - Dense Raw batches prefer FlashAttention-2 when eligible. Other inputs
    use cuDNN-first SDPA with native fallbacks.
  - ``enable_gradient_checkpointing`` / ``disable_gradient_checkpointing`` and a
    per-block ``torch.utils.checkpoint`` wrapper are added (gated on
    ``torch.is_grad_enabled()`` so eval/sampling never pays for it).
"""

import math
import os
from dataclasses import dataclass
from functools import cache

import torch

from toolkit.models.v2._mixin import OstrisModelMixin
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from toolkit.checkpoint_schedule import checkpoint_block, checkpoint_ratio
from . import pointwise as pw

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


@cache
def _load_flash():
    try:
        from flash_attn import flash_attn_func
    except (ImportError, OSError):
        return None
    # FA2's public autograd.Function already wraps forward and backward in
    # registered custom ops with fake implementations on compile-capable builds.
    if hasattr(torch.ops.flash_attn, "_flash_attn_forward"):
        return flash_attn_func
    return None


def attention_backend(variable):
    mode = os.getenv(variable, "auto").lower()
    if mode not in ("auto", "flash", "cudnn", "sdpa"):
        raise ValueError(f"{variable} must be auto, flash, cudnn or sdpa, got {mode!r}")
    return mode


_CUDNN_FIRST = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
# ATen Context.h default. Preserve any ambient nonstandard order, including
# an enclosing scope which specifies a priority but enables all five backends.
_TORCH_DEFAULT = (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH,
                  SDPBackend.CUDNN_ATTENTION, SDPBackend.OVERRIDEABLE)


def attention_policy(mode, device=None):
    # Resolve outside regional compilation. Dynamo does not guard changes to
    # ambient SDPA flags. Passing the policy through checkpoint also makes it
    # available during recomputation after the original scope exits.
    if torch.compiler.is_compiling():
        # Standalone compiled callers can pass a resolved policy explicitly.
        # An unguarded snapshot here could reopen kernels on a later call.
        return "sdpa"
    from torch.nn.attention import _cur_sdpa_kernel_backends
    active = tuple(_cur_sdpa_kernel_backends(with_priority=True))
    if active != _TORCH_DEFAULT:
        return active
    if mode == "auto":
        mode = "flash"
    if mode == "flash" and device is not None and device.type == "cuda":
        if torch.version.cuda is None or torch.cuda.get_device_capability(device)[0] < 8:
            return "cudnn"
    return mode


def _flash_eligible(q, k, v):
    return (q.is_cuda and torch.version.cuda is not None and
            q.device == k.device == v.device and q.dtype in (torch.float16, torch.bfloat16)
            and q.dtype == k.dtype == v.dtype and q.shape[-1] == k.shape[-1] == v.shape[-1] <= 256)


def dense_attention(q, k, v, mask, policy, flash_func=None, *, scale=None, gqa=False):
    """BSHD in and out, including H3's strided views of the packed projection."""
    if policy == "flash" and flash_func is not None and mask is None and _flash_eligible(q, k, v):
        return flash_func(q, k, v, softmax_scale=scale,
                          deterministic=torch.are_deterministic_algorithms_enabled())
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if isinstance(policy, tuple):
        # In the original scope torch already has the correct order. Reordering
        # there would leak into the caller. On eager checkpoint replay outside
        # that scope the full default order can be saved and restored safely.
        replay_priority = not torch.compiler.is_compiling() and attention_policy("sdpa") == "sdpa"
        with sdpa_kernel(list(policy), set_priority=replay_priority):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa)
    elif policy == "sdpa":
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa)
    else:
        with sdpa_kernel(_CUDNN_FIRST, set_priority=True):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa)
    return out.transpose(1, 2)


def rope(pos: Tensor, dim: int, theta: float = 1e4, ntk: float = 1.0) -> Tensor:
    # MPS has no float64
    dt = torch.float32 if pos.device.type == "mps" else torch.float64
    if dt is torch.float32:
        pos = pos.to(dt)
    scale = torch.arange(0, dim, 2, dtype=dt, device=pos.device) / dim
    omega = 1.0 / ((theta * ntk) ** scale)
    out = torch.einsum("...n,d->...nd", pos, omega)
    return torch.stack((out.cos(), out.sin()), dim=-1).float()


def ropeapply(xq: Tensor, xk: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
    cos, sin = freqs[:, None].unbind(-1)

    def rotate(x):
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        return torch.stack((cos * even - sin * odd, sin * even + cos * odd), -1).flatten(-2).to(x.dtype)

    return rotate(xq), rotate(xk)


def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Tensor | None = None,
    scale: float | None = None,
    gqa: bool = False,
    policy=None,
    flash_func=None,
) -> Tensor:
    if policy is None:
        policy = attention_policy("cudnn", q.device)
    x = dense_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                        mask, policy, flash_func, scale=scale, gqa=gqa)
    if mask is not None and mask.shape[-2] == 1:
        # Broadcast key mask on self attention: padded queries used to have an empty row.
        x = x.masked_fill(~mask[..., :q.shape[-2]].permute(0, 3, 1, 2), 0)
    return x.flatten(2)


def _mask(mask: Tensor) -> Tensor:
    """Expand a (B, L) key-padding mask into a (B, 1, L, L) attention mask."""
    return mask.unsqueeze(1).unsqueeze(2) * mask.unsqueeze(1).unsqueeze(3)


def temb(
    t: Tensor,
    dim: int,
    period: float = 1e4,
    tfactor: float = 1e3,
    device: torch.device = None,
    dtype: torch.dtype = None,
) -> Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(period)
        * torch.arange(half, dtype=torch.float32, device=device)
        / half
    )
    # t: (B,) -> args: (B, 1, half), so the embedding broadcasts as a per-sample vec.
    args = (t.float() * tfactor)[:, None, None] * freqs
    sin, cos = torch.sin(args), torch.cos(args)
    return torch.cat((cos, sin), dim=-1).to(dtype=dtype)


@dataclass
class SingleMMDiTConfig:
    features: int
    tdim: int
    txtdim: int
    heads: int
    multiplier: int
    layers: int
    patch: int
    channels: int
    bias: bool = False
    theta: float = 1e3
    kvheads: int | None = None
    txtlayers: int = 1
    txtheads: int = 20
    txtkvheads: int = 20
    fused_pointwise: bool | None = None

    @property
    def patch_size(self) -> int:
        # trainer probes config.patch_size for the dynamic-shift token count
        return self.patch


class SimpleModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(2, dim))
        self.multiplier = 2

    # vec (b d)
    def forward(self, vec: Tensor):
        out = vec + rearrange(self.lin, "two d -> 1 two d")
        scale, shift = out.chunk(self.multiplier, dim=1)
        return scale, shift


class DoubleSharedModulation(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = torch.nn.Parameter(torch.zeros(6 * dim))

    # vec (b (6 d))
    def forward(self, vec: Tensor):
        out = vec + self.lin
        prescale, preshift, pregate, postscale, postshift, postgate = out.chunk(
            6, dim=-1
        )
        return prescale, preshift, pregate, postscale, postshift, postgate


class PositionalEncoding(torch.nn.Module):
    def __init__(self, dim, axdims: list[int], theta: float = 1e2, ntk: float = 1.0):
        super().__init__()
        self.axdims = axdims  # how to split the head dimension across the position axes
        self.theta = theta
        self.ntk = ntk

    def forward(self, pos: Tensor) -> Tensor:
        return torch.cat(
            [
                rope(pos[..., i], d, self.theta, self.ntk)
                for i, d in enumerate(self.axdims)
            ],
            dim=-2,
        )


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.qnorm = RMSNorm(dim)
        self.knorm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.qnorm(q), self.knorm(k), v


class RMSNorm(torch.nn.Module):
    def __init__(self, features: int, eps: float = 1e-05, device: torch.device = None):
        super().__init__()
        self.features = features
        self.eps = eps
        self.scale = torch.nn.Parameter(
            torch.zeros(features, device=device, dtype=torch.float32)
        )

    def normalized_fp32(self, x: Tensor) -> Tensor:
        return F.rms_norm(
            x.float(), (self.features,), eps=self.eps, weight=(self.scale.float() + 1.0)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.normalized_fp32(x).to(x.dtype)


@cache
def _compiled_pointwise(fn):
    return torch.compile(fn, dynamic=True, fullgraph=True, options={"emulate_precision_casts": True})


def fused_pointwise_enabled(setting):
    if setting is None:
        setting = torch.cuda.is_available()
    return bool(setting) and triton is not None


def _pointwise(enabled, fn, x, *args):
    if enabled and x.is_cuda and torch.is_grad_enabled() and not torch.compiler.is_compiling():
        return _compiled_pointwise(fn)(x, *args)
    return fn(x, *args)


def _norm_modulate(x, norm, scale, shift):
    return (1 + scale) * norm(x) + shift


def _gate_residual(x, gate, update):
    return x + gate * update


def _swiglu(gate, up):
    return F.silu(gate) * up


def _sigmoid_gate(x, gate):
    return x * gate.sigmoid()


if triton is not None:
    from .pointwise import activation_cast as _activation_cast

    @triton.jit(do_not_specialize=["rows"])
    def _norm_rope_kernel(X, W, FREQ, DY, OUT, PARTIAL, rows, heads: tl.constexpr,
                          dim: tl.constexpr, eps: tl.constexpr, BACKWARD: tl.constexpr,
                          DW: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
        # Contiguous BSHD projections. Each row is one head; adjacent heads
        # read the same compact FP32 cos/sin pairs. No expanded rotation matrix.
        row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
        col = tl.arange(0, D)
        offset = row[:, None] * dim + col[None, :]
        valid = (row[:, None] < rows) & (col[None, :] < dim)
        x = tl.load(X + offset, valid, other=0).to(tl.float32)
        weight = 1.0 + tl.load(W + col, col < dim, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / dim + eps)
        norm = x * inv[:, None]
        freq = tl.load(FREQ + (row // heads)[:, None] * dim + col[None, :], valid, other=0)
        cos, sin = tl.split(tl.reshape(freq, (R, D // 2, 2)))
        if BACKWARD:
            grad = tl.load(DY + offset, valid, other=0).to(tl.float32)
            a, b = tl.split(tl.reshape(grad, (R, D // 2, 2)))
            rotated = tl.join(a * cos + b * sin, b * cos - a * sin)
            # Eager RoPE differentiates through a cast to the projection dtype.
            g = _activation_cast(tl.reshape(rotated, (R, D)), X.dtype.element_ty).to(tl.float32)
            gn = g * weight[None, :]
            y = (gn - norm * (tl.sum(gn * norm, 1) / dim)[:, None]) * inv[:, None]
            if DW:
                # Deterministic two-stage reduction, omitted for frozen norms.
                tl.store(PARTIAL + tl.program_id(0).to(tl.int64) * dim + col,
                         tl.sum(g * norm, 0), col < dim)
        else:
            weighted = _activation_cast(norm * weight[None, :], X.dtype.element_ty).to(tl.float32)
            a, b = tl.split(tl.reshape(weighted, (R, D // 2, 2)))
            y = tl.reshape(tl.join(a * cos - b * sin, a * sin + b * cos), (R, D))
        tl.store(OUT + offset, _activation_cast(y, OUT.dtype.element_ty), valid)


@torch.library.custom_op("aitk_krea2::norm_rope", mutates_args=())
def _norm_rope_forward(x: Tensor, weight: Tensor, freqs: Tensor, eps: float) -> Tensor:
    out = torch.empty_like(x)
    heads, dim = x.shape[-2:]
    rows = x.numel() // dim
    _norm_rope_kernel[(triton.cdiv(rows, 8),)](
        x, weight, freqs, x, out, x, rows, heads, dim, eps,
        False, False, 8, triton.next_power_of_2(dim), enable_fp_fusion=False)
    return out


@_norm_rope_forward.register_fake
def _(x, weight, freqs, eps):
    return torch.empty_like(x)


@torch.library.custom_op("aitk_krea2::norm_rope_backward", mutates_args=())
def _norm_rope_backward(x: Tensor, weight: Tensor, freqs: Tensor, grad: Tensor,
                        eps: float, dw: bool) -> tuple[Tensor, Tensor]:
    heads, dim = x.shape[-2:]
    rows = x.numel() // dim
    tiles = triton.cdiv(rows, 8)
    dx = torch.empty_like(x)
    partial = x.new_empty((tiles, dim), dtype=torch.float32) if dw else x
    _norm_rope_kernel[(tiles,)](x, weight, freqs, grad.contiguous(), dx, partial,
                                rows, heads, dim, eps, True, dw, 8,
                                triton.next_power_of_2(dim), enable_fp_fusion=False)
    return dx, partial.sum(0).to(weight.dtype) if dw else weight.new_empty(0)


@_norm_rope_backward.register_fake
def _(x, weight, freqs, grad, eps, dw):
    return torch.empty_like(x), torch.empty_like(weight) if dw else weight.new_empty(0)


def _save_norm_rope(ctx, inputs, output):
    x, weight, freqs, ctx.eps = inputs
    ctx.save_for_backward(x, weight, freqs)


def _backprop_norm_rope(ctx, grad):
    dw = ctx.needs_input_grad[1]
    dx, dweight = _norm_rope_backward(*ctx.saved_tensors, grad, ctx.eps, dw)
    return dx, dweight if dw else None, None, None


_norm_rope_forward.register_autograd(_backprop_norm_rope, setup_context=_save_norm_rope)


def _can_fuse_qk(q, k, freqs):
    return (triton is not None and q.is_cuda and q.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and k.dtype == q.dtype and q.transpose(1, 2).is_contiguous() and k.transpose(1, 2).is_contiguous()
            and freqs.device == q.device and freqs.dtype == torch.float32
            and freqs.is_contiguous() and not freqs.requires_grad
            and freqs.shape[:2] == (q.shape[0], q.shape[2]) and freqs.shape[2] * 2 == q.shape[3])


def _plain_norm(module, cls):
    # The fused operation reads the scale directly. Replaced forwards or
    # module hooks must still see the original pre-rotation norm call.
    hooks = torch.nn.modules.module
    return (type(module) is cls and "forward" not in module.__dict__
            and not hooks._global_forward_hooks and not hooks._global_forward_pre_hooks
            and not hooks._global_backward_hooks and not hooks._global_backward_pre_hooks
            and not module._forward_hooks and not module._forward_pre_hooks
            and not module._backward_hooks and not module._backward_pre_hooks)


def _norm_rope(x, norm, freqs):
    return _norm_rope_forward(x.transpose(1, 2), norm.scale.contiguous(), freqs, norm.eps).transpose(1, 2)


def _modulate(fused, x, norm, scale, shift):
    if fused and _plain_norm(norm, RMSNorm) and pw.can_norm(x, norm.scale, scale, shift):
        if x.dtype != torch.float32:
            # A different RMS reduction tree can cross a BF16 rounding
            # boundary on wide Raw layers. Preserve ATen's forward and
            # backward reduction, then fuse conversion, gain, and shift.
            return pw.affine(norm.normalized_fp32(x), scale, shift)
        return pw.norm_modulate(x, norm.scale, scale, shift, None, norm.eps)[0]
    return _pointwise(fused, _norm_modulate, x, norm, scale, shift)


def _residual(fused, x, gate, update):
    if fused and pw.can_residual(x, update, gate):
        return pw.residual(x, update, gate, None)
    return _pointwise(fused, _gate_residual, x, gate, update)


class SwiGLU(torch.nn.Module):
    fused_pointwise = False

    def __init__(
        self, features: int, multiplier: int, bias: bool = False, multiple: int = 128
    ):
        super().__init__()

        mlpdim = int(2 * features / 3) * multiplier
        mlpdim = multiple * ((mlpdim + multiple - 1) // multiple)

        self.gate = torch.nn.Linear(features, mlpdim, bias=bias)
        self.up = torch.nn.Linear(features, mlpdim, bias=bias)
        self.down = torch.nn.Linear(mlpdim, features, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        g, up = self.gate(x), self.up(x)
        if self.fused_pointwise and pw.can_gate(g, up):
            return self.down(pw.gate(g, up, True))
        return self.down(_pointwise(self.fused_pointwise, _swiglu, g, up))


class Attention(torch.nn.Module):
    fused_pointwise = False

    def __init__(self, dim: int, heads: int, kvheads: int = None, bias: bool = False):
        super().__init__()
        self.heads = heads
        self.kvheads = kvheads if kvheads is not None else heads
        self.headdim = dim // self.heads

        self.wq = torch.nn.Linear(dim, self.headdim * self.heads, bias=bias)
        self.wk = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.wv = torch.nn.Linear(dim, self.headdim * self.kvheads, bias=bias)
        self.gate = torch.nn.Linear(dim, dim, bias=bias)
        self.qknorm = QKNorm(self.headdim)
        self.gqa = self.heads != self.kvheads
        self.attn_backend = attention_backend("AITK_KREA_ATTN_BACKEND")
        self.flash_func = _load_flash() if self.attn_backend in ("flash", "auto") else None
        self.wo = torch.nn.Linear(dim, dim, bias=bias)

    def forward(
        self,
        qkv: Tensor,
        freqs: Tensor | None = None,
        mask: Tensor | None = None,
        ref_span: tuple[int, int] | None = None,
        kv_capture: list | None = None,
        kv_cache: tuple[Tensor, Tensor] | None = None,
        policy=None,
    ) -> Tensor:
        q, k, v, gate = self.wq(qkv), self.wk(qkv), self.wv(qkv), self.gate(qkv)

        q, k, v = (
            rearrange(q, "B L (H D) -> B H L D", H=self.heads),
            rearrange(k, "B L (H D) -> B H L D", H=self.kvheads),
            rearrange(v, "B L (H D) -> B H L D", H=self.kvheads),
        )

        if (self.fused_pointwise and freqs is not None and _can_fuse_qk(q, k, freqs)
                and _plain_norm(self.qknorm, QKNorm) and _plain_norm(self.qknorm.qnorm, RMSNorm)
                and _plain_norm(self.qknorm.knorm, RMSNorm)):
            q = _norm_rope(q, self.qknorm.qnorm, freqs)
            k = _norm_rope(k, self.qknorm.knorm, freqs)
        else:
            q, k, v = self.qknorm(q, k, v)
            if freqs is not None:
                q, k = ropeapply(q, k, freqs)
        if kv_capture is not None and ref_span is not None:
            # Stash this block's post-RoPE ref K/V so later denoising steps can
            # run without the ref tokens in the sequence (clone: drop the view
            # into the full-sequence K/V so only the ref span stays alive).
            kv_capture.append(
                (
                    k[:, :, ref_span[0] : ref_span[1]].clone(),
                    v[:, :, ref_span[0] : ref_span[1]].clone(),
                )
            )
        if kv_cache is not None:
            # Cached ref K/V are already RoPE'd at their original positions.
            k = torch.cat((k, kv_cache[0]), dim=2)
            v = torch.cat((v, kv_cache[1]), dim=2)
        if policy is None:
            policy = attention_policy(self.attn_backend, q.device)
        flash_func = self.flash_func if ref_span is None and kv_cache is None and kv_capture is None else None
        out = attention(q, k, v, mask=mask, gqa=self.gqa, policy=policy, flash_func=flash_func)
        if self.fused_pointwise and pw.can_gate(gate, out):
            return self.wo(pw.gate(gate, out, False))
        out = self.wo(_pointwise(self.fused_pointwise, _sigmoid_gate, out, gate))

        return out


class LastLayer(torch.nn.Module):
    def __init__(self, features: int, patch: int, channels: int):
        super().__init__()
        self.norm = RMSNorm(features)
        self.linear = torch.nn.Linear(features, patch * patch * channels, bias=True)
        self.modulation = SimpleModulation(features)

    def forward(self, x: Tensor, tvec: Tensor) -> Tensor:
        scale, shift = self.modulation(tvec)
        x = (1 + scale) * self.norm(x) + shift
        x = self.linear(x)
        return x


class TextFusionBlock(torch.nn.Module):
    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(self, x: Tensor, mask: Tensor | None = None, policy=None) -> Tensor:
        x = x + self.attn(self.prenorm(x), mask=mask, policy=policy)
        x = x + self.mlp(self.postnorm(x))

        return x


class TextFusionTransformer(torch.nn.Module):
    # num_txt_layers is the number of selected encoder hidden-state layers fed in
    # (projected down to 1), NOT the transformer depth — that's fixed at 2 + 2 blocks.
    def __init__(
        self,
        num_txt_layers: int,
        txt_dim: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.layerwise_blocks = torch.nn.ModuleList(
            [
                TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads)
                for _ in range(2)
            ]
        )
        self.projector = torch.nn.Linear(num_txt_layers, 1, bias=False)
        self.refiner_blocks = torch.nn.ModuleList(
            [
                TextFusionBlock(txt_dim, heads, multiplier, bias, kvheads)
                for _ in range(2)
            ]
        )

    def forward(self, x: Tensor, mask: Tensor | None = None, policy=None) -> Tensor:
        b, l, n, d = x.shape
        x = x.reshape(b * l, n, d)
        for block in self.layerwise_blocks:
            x = block(x.contiguous(), mask=None, policy=policy)
        x = rearrange(x, "(b l) n d -> b l d n", b=b, l=l)
        # Collapse to 3D for the projector: a quantized (quanto) Linear's matmul
        # kernel only accepts 2D/3D activations, and this layer-axis projection
        # (n -> 1) otherwise feeds it a 4D (b, l, d, n) tensor.
        x = self.projector(x.reshape(b * l, d, n))
        x = x.reshape(b, l, d)

        for block in self.refiner_blocks:
            x = block(x, mask=mask, policy=policy)

        return x


class SingleStreamBlock(nn.Module):
    fused_pointwise = False

    def __init__(
        self,
        features: int,
        heads: int,
        multiplier: int,
        bias: bool = False,
        kvheads: int = None,
    ):
        super().__init__()
        self.mod = DoubleSharedModulation(features)
        self.prenorm = RMSNorm(features)
        self.postnorm = RMSNorm(features)
        self.attn = Attention(dim=features, heads=heads, bias=bias, kvheads=kvheads)
        self.mlp = SwiGLU(features, multiplier, bias)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        freqs: Tensor,
        mask: Tensor | None = None,
        ref_span: tuple[int, int] | None = None,
        kv_capture: list | None = None,
        kv_cache: tuple[Tensor, Tensor] | None = None,
        policy=None,
    ) -> Tensor:
        attn_kwargs = dict(ref_span=ref_span, kv_capture=kv_capture, kv_cache=kv_cache, policy=policy)
        # ``vec`` is the (B, 1, 6*features) modulation input, or a tuple
        # ``(vec, refvec, split)`` for reference-image conditioning: tokens
        # ``[:split]`` (text + noisy image) are modulated with ``vec`` while
        # tokens ``[split:]`` (clean reference tokens) use ``refvec`` built from
        # t=0 (ComfyUI Kontext "index_timestep_zero"). Applied per span rather
        # than materializing a per-token (B, L, 6*features) tensor.
        if isinstance(vec, tuple):
            vec, refvec, split = vec
            m = self.mod(vec)
            r = self.mod(refvec)

            def mod(h, scale, shift):
                return torch.cat(
                    (
                        (1 + m[scale]) * h[:, :split] + m[shift],
                        (1 + r[scale]) * h[:, split:] + r[shift],
                    ),
                    dim=1,
                )

            def gate(h, g):
                return torch.cat((m[g] * h[:, :split], r[g] * h[:, split:]), dim=1)

            x = x + gate(
                self.attn(mod(self.prenorm(x), 0, 1), freqs, mask, **attn_kwargs), 2
            )
            x = x + gate(self.mlp(mod(self.postnorm(x), 3, 4)), 5)
            return x

        prescale, preshift, pregate, postscale, postshift, postgate = self.mod(vec)
        fused = self.fused_pointwise
        h = _modulate(fused, x, self.prenorm, prescale, preshift)
        x = _residual(fused, x, pregate, self.attn(h, freqs, mask, **attn_kwargs))
        h = _modulate(fused, x, self.postnorm, postscale, postshift)
        return _residual(fused, x, postgate, self.mlp(h))


class SingleStreamDiT(nn.Module, OstrisModelMixin):
    def set_fused_pointwise(self, enabled=None):
        enabled = fused_pointwise_enabled(enabled)
        for module in self.modules():
            if isinstance(module, (SingleStreamBlock, Attention, SwiGLU)):
                module.fused_pointwise = enabled

    def get_offload_ignore_modules(self):
        # modulation modules hold tiny live state the offloader must not page
        return [
            module
            for module in self.modules()
            if isinstance(module, (SimpleModulation, DoubleSharedModulation))
        ]

    @classmethod
    def get_quantization_exclude_modules(cls):
        # sensitive modules kept in full precision (fnmatch patterns on module
        # names within SingleStreamDiT):
        #   first             - patchified latent input projection
        #   tmlp* / tproj*    - timestep embedder + modulation projection; feed
        #                       every block's DoubleSharedModulation and LastLayer
        #   txtmlp*           - text feature -> model width projection
        #   txtfusion.projector - tiny (num_txt_layers -> 1) encoder-layer mixer
        #   last*             - final norm/modulated output projection
        return [
            "first",
            "tmlp*",
            "tproj*",
            "txtmlp*",
            "txtfusion.projector",
            "last*",
        ]


    @classmethod
    def get_transformer_block_names(cls):
        return ["blocks"]

    def __init__(self, config: SingleMMDiTConfig):
        super().__init__()
        self.config = config
        self.attn_backend = attention_backend("AITK_KREA_ATTN_BACKEND")
        self.checkpoint_every_n = 1
        self.gradient_checkpointing = False

        headdim = config.features // config.heads
        axes = [
            headdim - 12 * (headdim // 16),
            6 * (headdim // 16),
            6 * (headdim // 16),
        ]
        assert sum(axes) == headdim, f"sum(axes) = {sum(axes)}, headdim = {headdim}"
        assert all(a % 2 == 0 for a in axes), f"axes = {axes}"

        self.posemb = PositionalEncoding(
            config.features, axes, theta=config.theta, ntk=1.0
        )
        self.first = nn.Linear(
            config.channels * config.patch**2, config.features, bias=True
        )

        self.blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    config.features,
                    config.heads,
                    config.multiplier,
                    config.bias,
                    config.kvheads,
                )
                for _ in range(config.layers)
            ]
        )
        self.tmlp = nn.Sequential(
            nn.Linear(config.tdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.txtfusion = TextFusionTransformer(
            config.txtlayers,
            config.txtdim,
            config.txtheads,
            config.multiplier,
            config.bias,
            config.txtkvheads,
        )
        self.txtmlp = nn.Sequential(
            RMSNorm(config.txtdim),
            nn.Linear(config.txtdim, config.features),
            nn.GELU(approximate="tanh"),
            nn.Linear(config.features, config.features),
        )
        self.last = LastLayer(config.features, config.patch, config.channels)

        self.tproj = nn.Sequential(
            nn.GELU(approximate="tanh"), nn.Linear(config.features, config.features * 6)
        )
        self.set_fused_pointwise(config.fused_pointwise)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def enable_gradient_checkpointing(self):
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def forward(
        self,
        img: Tensor,
        context: Tensor,
        t: Tensor,
        pos: Tensor,
        mask: Tensor | None = None,
        reflen: int = 0,
        isolate_refs: bool = False,
        ref_kv_capture: list | None = None,
        ref_kv_cache: tuple[list, Tensor] | None = None,
    ) -> Tensor:
        img = self.first(img)
        t = self.tmlp(temb(t, self.config.tdim, device=img.device, dtype=img.dtype))
        tvec = self.tproj(t)

        # A single Raw sample has natural-length text and a dense image grid.
        # Direct callers can still supply a holey single-sample mask. Resolve
        # it once, before text fusion and outside every compiled region.
        if reflen == 0 and ref_kv_cache is None:
            if mask is not None and mask.shape[0] == 1 and bool(mask.all()):
                mask = None
        elif mask is None:
            mask = torch.ones(pos.shape[:2], dtype=torch.bool, device=pos.device)
        txtmask = None if mask is None else mask[:, None, None, :context.shape[1]]

        mode = self.attn_backend
        if mode == "auto" and (mask is not None or reflen or ref_kv_cache is not None or ref_kv_capture is not None):
            mode = "cudnn"
        policy = attention_policy(mode, img.device)
        context = self.txtfusion(context, mask=txtmask, policy=policy)
        context = self.txtmlp(context)

        txtlen, imglen = context.shape[1], img.shape[1]
        combined = torch.cat((context, img), dim=1)

        # Pad combined sequence to a multiple of 256 to stabilize compiled kernel shapes.
        fulllen = combined.shape[1]
        _padlen = (-fulllen) % 256
        if mask is not None and _padlen > 0:
            combined = F.pad(combined, (0, 0, 0, _padlen))
            mask = F.pad(mask, (0, _padlen), value=False)
            pos = F.pad(pos, (0, 0, 0, _padlen))

        blockvec = tvec
        if reflen > 0:
            # The last ``reflen`` image tokens are clean reference tokens: they
            # get t=0 modulation (ComfyUI Kontext "index_timestep_zero") while
            # text + noisy image tokens keep the real t. Padding tokens fall in
            # the t=0 span, but they are masked from attention and sliced off
            # the output, so their values never matter.
            t0 = self.tmlp(
                temb(
                    torch.zeros_like(t[:, 0, 0]),
                    self.config.tdim,
                    device=img.device,
                    dtype=img.dtype,
                )
            )
            blockvec = (tvec, self.tproj(t0), txtlen + imglen - reflen)

        padmask = mask  # (B, L) key-padding mask, incl. the 256-alignment pad
        mask = None if padmask is None else padmask[:, None, None, :]

        if reflen > 0 and isolate_refs:
            # Asymmetric attention (OminiControl2-style "feature reuse"): ref
            # queries attend only to ref keys, while text + noisy queries still
            # see everything. Combined with the t=0 modulation above, ref hidden
            # states become independent of t and of the noisy tokens, so their
            # per-layer K/V can be computed once and cached across denoising
            # steps at inference. Changes attention flow vs the base model, so
            # it needs to be trained in.
            split = txtlen + imglen - reflen
            is_ref = torch.zeros(
                combined.shape[1], dtype=torch.bool, device=combined.device
            )
            is_ref[split : split + reflen] = True
            mask = _mask(padmask) & (~is_ref[:, None] | is_ref[None, :])

        # Ref K/V caching (inference-only; requires isolate_refs so the cached
        # features are step-invariant). Capture mode: this pass has the refs in
        # the sequence and records each block's post-RoPE ref K/V. Reuse mode:
        # the refs are dropped from the sequence (reflen == 0) and the cached
        # K/V are appended as extra attention keys instead.
        ref_span = None
        if ref_kv_capture is not None and reflen > 0:
            assert isolate_refs, "ref K/V capture requires isolate_refs"
            split = txtlen + imglen - reflen
            ref_span = (split, split + reflen)

        blockcaches = [None] * len(self.blocks)
        if ref_kv_cache is not None:
            blockcaches, refmask = ref_kv_cache
            # live queries may attend a cached ref key wherever that ref token
            # is real (refmask right-pads samples with fewer ref tokens)
            extra = refmask[:, None, None, :]
            if mask.shape[-2] != 1:
                extra = padmask[:, None, :, None] & extra
            mask = torch.cat((mask, extra), dim=3)

        freqs = self.posemb(pos)

        # Reference capture mutates a caller-owned list and cannot be replayed.
        checkpointing = self.gradient_checkpointing and torch.is_grad_enabled() and ref_kv_capture is None
        ratio = checkpoint_ratio(self.checkpoint_every_n) if checkpointing else None
        for index, (block, blockkv) in enumerate(zip(self.blocks, blockcaches)):
            if checkpointing and checkpoint_block(index, ratio):
                combined = checkpoint(
                    block,
                    combined,
                    blockvec,
                    freqs,
                    mask,
                    kv_cache=blockkv,
                    policy=policy,
                    use_reentrant=False,
                )
            else:
                combined = block(
                    combined,
                    blockvec,
                    freqs,
                    mask,
                    ref_span=ref_span,
                    kv_capture=ref_kv_capture,
                    kv_cache=blockkv,
                    policy=policy,
                )

        final = self.last(combined, t)
        output = final[:, txtlen : txtlen + imglen - reflen, :]

        if padmask is not None:
            output = output.masked_fill(~padmask[:, txtlen:txtlen + imglen - reflen, None], 0)
        return output
