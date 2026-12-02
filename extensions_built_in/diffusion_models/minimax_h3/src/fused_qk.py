"""H3's two weighted RMSNorms and rotate-half partial RoPE, directly from packed QKV."""
import torch
from torch import Tensor

from extensions_built_in.diffusion_models.krea2.src import pointwise as pw

if pw.triton is not None:
    import triton
    import triton.language as tl
    from extensions_built_in.diffusion_models.krea2.src.pointwise import activation_cast, rounded

    @triton.jit(do_not_specialize=["rows"])
    def h3_fused_qk_norm_rope_kernel(
        Q, K, WQ, WK, COS, SIN, GQ, GK, OQ, OK, PARTIAL, rows,
        H: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr, STRIDE: tl.constexpr,
        EPS: tl.constexpr, BWD: tl.constexpr, DW: tl.constexpr, R: tl.constexpr, BLOCK: tl.constexpr,
    ):
        # Both projections occupy a single launch. STRIDE spans the three
        # projections between tokens; the two outputs are packed BSHD.
        which = tl.program_id(1)
        xptr = tl.where(which == 0, Q, K)
        wptr = tl.where(which == 0, WQ, WK)
        out = tl.where(which == 0, OQ, OK)
        tile = tl.program_id(0).to(tl.int64)
        row = tile * R + tl.arange(0, R)
        c = tl.arange(0, BLOCK)
        token = row // H
        valid = (row[:, None] < rows) & (c[None, :] < D)
        src = (token * STRIDE + row % H * D)[:, None] + c[None, :]
        dst = row[:, None] * D + c[None, :]
        x = tl.load(xptr + src, valid, other=0).to(tl.float32)
        w = tl.load(wptr + c, c < D, other=0).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 1) / D + EPS)
        n = x * inv[:, None]
        f = token[:, None] * ROT + c[None, :]
        rf = (row[:, None] < rows) & (c[None, :] < ROT)
        T: tl.constexpr = Q.dtype.element_ty
        cos = rounded(tl.load(COS + f, rf, other=1).to(tl.float32), T)
        sin = rounded(tl.load(SIN + f, rf, other=0).to(tl.float32), T)
        partner = tl.where(c < ROT // 2, c + ROT // 2, tl.where(c < ROT, c - ROT // 2, c))
        partner = tl.broadcast_to(partner[None, :], (R, BLOCK))
        if BWD:
            gptr = tl.where(which == 0, GQ, GK)
            grad = tl.load(gptr + dst, valid, other=0).to(tl.float32)
            # Each rotated channel can have distinct sin/cos values. Apply
            # the transpose of the actual rotation and preserve BF16 casts.
            cross = tl.gather(rounded(grad * sin, T), partner, 1)
            g = rounded(rounded(grad * cos, T) + tl.where(c[None, :] < ROT // 2, cross, -cross), T)
            g = tl.where(c[None, :] < ROT, g, grad)
            gn = g * w[None, :]
            y = (gn - n * (tl.sum(gn * n, 1) / D)[:, None]) * inv[:, None]
            if DW:
                base = (which * tl.cdiv(rows, R).to(tl.int64) + tile) * D
                tl.store(PARTIAL + base + c, tl.sum(g * n, 0), c < D)
        else:
            z = rounded(n * w[None, :], T)
            other = tl.gather(z, partner, 1)
            signed = tl.where(c[None, :] < ROT // 2, -other, other)
            y = tl.where(c[None, :] < ROT, rounded(z * cos, T) + rounded(signed * sin, T), z)
        tl.store(out + dst, activation_cast(y, T), valid)


def can_fuse(q, k, wq, wk, cos, sin):
    b, s, h, d = q.shape
    return (pw.supported(q) and k.dtype == q.dtype and k.shape == q.shape and k.stride() == q.stride()
            and (q.dtype == torch.float32 or not torch.is_autocast_enabled("cuda"))
            and q.stride(3) == 1 and q.stride(2) == d and (b == 1 or q.stride(0) == s * q.stride(1))
            and wq is not None and wk is not None and wq.is_contiguous() and wk.is_contiguous()
            and wq.shape == wk.shape == (d,) and wq.dtype == wk.dtype and wq.dtype in (q.dtype, torch.float32)
            and cos.ndim == 3 and cos.shape[:2] == (b, s) and sin.shape == cos.shape
            and 0 < cos.shape[2] <= d and cos.shape[2] % 2 == 0
            and cos.is_contiguous() and sin.is_contiguous() and not (cos.requires_grad or sin.requires_grad)
            and cos.dtype == sin.dtype and cos.dtype in (q.dtype, torch.float32)
            and q.device == k.device == cos.device == sin.device == wq.device == wk.device
            and 4 * d <= tl.TRITON_MAX_TENSOR_NUMEL)


def _outputs(q, k):
    return (torch.empty_like(q, memory_format=torch.contiguous_format),
            torch.empty_like(k, memory_format=torch.contiguous_format))


@torch.library.custom_op("aitk_h3::h3_fused_qk_norm_rope", mutates_args=())
def h3_fused_qk_norm_rope(q: Tensor, k: Tensor, wq: Tensor, wk: Tensor, cos: Tensor, sin: Tensor,
                          eps: float) -> tuple[Tensor, Tensor]:
    oq, ok = _outputs(q, k)
    h, d = q.shape[-2:]
    rows = q.numel() // d
    h3_fused_qk_norm_rope_kernel[(triton.cdiv(rows, 4), 2)](
        q, k, wq, wk, cos, sin, q, k, oq, ok, q, rows, h, d, cos.shape[-1], q.stride(1),
        eps, False, False, 4, triton.next_power_of_2(d), enable_fp_fusion=False)
    return oq, ok


@h3_fused_qk_norm_rope.register_fake
def _(q, k, wq, wk, cos, sin, eps):
    return _outputs(q, k)


@torch.library.custom_op("aitk_h3::qk_norm_rope_backward", mutates_args=())
def _backward(q: Tensor, k: Tensor, wq: Tensor, wk: Tensor, cos: Tensor, sin: Tensor,
              gq: Tensor, gk: Tensor, eps: float, dw: bool) -> tuple[Tensor, Tensor, Tensor]:
    dq, dk = _outputs(q, k)
    h, d = q.shape[-2:]
    rows = q.numel() // d
    tiles = triton.cdiv(rows, 4)
    partial = q.new_empty((2, tiles, d), dtype=torch.float32) if dw else q
    h3_fused_qk_norm_rope_kernel[(tiles, 2)](
        q, k, wq, wk, cos, sin, gq.contiguous(), gk.contiguous(), dq, dk, partial, rows,
        h, d, cos.shape[-1], q.stride(1), eps, True, dw, 4, triton.next_power_of_2(d),
        enable_fp_fusion=False)
    return dq, dk, partial.sum(1).to(wq.dtype) if dw else wq.new_empty(0)


@_backward.register_fake
def _(q, k, wq, wk, cos, sin, gq, gk, eps, dw):
    return (*_outputs(q, k), wq.new_empty((2, wq.numel()) if dw else (0,)))


def _setup(ctx, inputs, output):
    *tensors, ctx.eps = inputs
    ctx.save_for_backward(*tensors)


def _autograd(ctx, gq, gk):
    wq, wk = ctx.needs_input_grad[2:4]
    dq, dk, dw = _backward(*ctx.saved_tensors, gq, gk, ctx.eps, wq or wk)
    return dq, dk, dw[0] if wq else None, dw[1] if wk else None, None, None, None


h3_fused_qk_norm_rope.register_autograd(_autograd, setup_context=_setup)
