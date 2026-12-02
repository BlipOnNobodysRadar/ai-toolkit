"""Triton training epilogues shared by Krea Raw and the H3 packed stream."""
import os

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def supported(x):
    return (triton is not None and x.device.type == "cuda" and
            x.dtype in (torch.bfloat16, torch.float16, torch.float32))


def affine_rows(x):
    """BS(D) or BS(HD) rows, including a column slice of a packed linear."""
    return (x.ndim == 3 and x.stride(-1) == 1 and
            (x.shape[0] == 1 or x.stride(0) == x.shape[1] * x.stride(1)))


if triton is not None:
    _INTERPRETING = tl.constexpr(os.getenv("TRITON_INTERPRET") == "1")

    @triton.jit
    def activation_cast(value, dtype: tl.constexpr):
        if dtype == tl.bfloat16 and _INTERPRETING:
            # Emulate the native cvt.rn.bf16.f32 in the truncating interpreter.
            bits = value.to(tl.uint32, bitcast=True)
            rounded = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            return tl.where(value != value, 0x7fc0, rounded).to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            return value.to(dtype)

    @triton.jit
    def rounded(x, dtype: tl.constexpr):
        return activation_cast(x, dtype).to(tl.float32)

    @triton.jit(do_not_specialize=["n"])
    def gate_kernel(G, X, DY, OUT, DG, n, width: tl.constexpr, gs: tl.constexpr,
                    xs: tl.constexpr, SILU: tl.constexpr, BWD: tl.constexpr, N: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * N + tl.arange(0, N)
        row, col = i // width, i % width
        gate = tl.load(G + row * gs + col, i < n, other=0).to(tl.float32)
        x = tl.load(X + row * xs + col, i < n, other=0).to(tl.float32)
        T: tl.constexpr = X.dtype.element_ty
        sig = tl.sigmoid(gate)
        if SILU:
            a = rounded(gate * sig, T)
        else:
            a = rounded(sig, T)
        if BWD:
            dy = tl.load(DY + i, i < n, other=0).to(tl.float32)
            da = rounded(dy * x, T)
            if SILU:
                dg = da * (sig * (1.0 + gate * (1.0 - sig)))
            else:
                dg = da * ((1.0 - a) * a)
            tl.store(DG + i, activation_cast(dg, T), i < n)
            y = dy * a
        else:
            y = x * a
        tl.store(OUT + i, activation_cast(y, T), i < n)

    @triton.jit(do_not_specialize=["seq"])
    def affine_kernel(X, SCALE, SHIFT, DY, OUT, DS, DH, seq, width: tl.constexpr,
                      ss: tl.constexpr, hs: tl.constexpr, BWD: tl.constexpr,
                      WANT_X: tl.constexpr, WANT_S: tl.constexpr, WANT_H: tl.constexpr,
                      R: tl.constexpr, C: tl.constexpr):
        tile = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(seq, R)
        batch = tile // tiles
        s = tile % tiles * R + tl.arange(0, R)
        c = tl.program_id(1) * C + tl.arange(0, C)
        addr = (batch * seq + s)[:, None] * width + c[None, :]
        valid = (s[:, None] < seq) & (c[None, :] < width)
        T: tl.constexpr = SCALE.dtype.element_ty
        if not BWD or WANT_X:
            scale = tl.load(SCALE + batch * ss + c, c < width, other=0).to(tl.float32)
            gain = rounded(1.0 + scale, T)
        if not BWD or WANT_S:
            n = rounded(tl.load(X + addr, valid, other=0), T)
        if BWD:
            dy = tl.load(DY + addr, valid, other=0).to(tl.float32)
            if WANT_X:
                tl.store(OUT + addr, rounded(dy * gain[None, :], T), valid)
            if WANT_S:
                tl.store(DS + tile * width + c, tl.sum(rounded(dy * n, T), 0), c < width)
            if WANT_H:
                tl.store(DH + tile * width + c, tl.sum(dy, 0), c < width)
        else:
            shift = tl.load(SHIFT + batch * hs + c, c < width, other=0).to(tl.float32)
            y = rounded(n * gain[None, :], T) + shift[None, :]
            tl.store(OUT + addr, activation_cast(y, T), valid)

    @triton.jit(do_not_specialize=["seq"])
    def residual_kernel(X, U, G, IX, DY, OUT, DG, seq, width: tl.constexpr, gs: tl.constexpr,
                        INDEXED: tl.constexpr, BWD: tl.constexpr, WANT_GATE: tl.constexpr,
                        R: tl.constexpr, C: tl.constexpr):
        # Linear grid for B*S to avoid CUDA's 65535 limit on grid.y/z.
        tile = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(seq, R)
        batch = tile // tiles
        s = (tile % tiles) * R + tl.arange(0, R)
        c = tl.program_id(1) * C + tl.arange(0, C)
        row = batch * seq + s
        addr = row[:, None] * width + c[None, :]
        valid = (s[:, None] < seq) & (c[None, :] < width)
        if INDEXED:
            g_row = tl.load(IX + row, s < seq, other=0).to(tl.int64)
            gate = tl.load(G + g_row[:, None] * gs + c[None, :], valid, other=0)
        else:
            gate = tl.load(G + batch * gs + c, c < width, other=0)[None, :]
        T: tl.constexpr = X.dtype.element_ty
        gate_f = rounded(gate.to(tl.float32), T)
        if BWD:
            dy = tl.load(DY + addr, valid, other=0).to(tl.float32)
            y = dy * gate_f
            if WANT_GATE:
                u = tl.load(U + addr, valid, other=0).to(tl.float32)
                partial = tl.sum(rounded(dy * u, T), 0)
                tl.store(DG + tile * width + c, partial, c < width)
        else:
            x = tl.load(X + addr, valid, other=0).to(tl.float32)
            u = tl.load(U + addr, valid, other=0).to(tl.float32)
            y = x + rounded(u * gate_f, T)
        tl.store(OUT + addr, activation_cast(y, T), valid)

    @triton.jit(do_not_specialize=["seq"])
    def norm_kernel(X, W, SCALE, SHIFT, IX, DY, INV, OUT, seq, width: tl.constexpr,
                    ss: tl.constexpr, hs: tl.constexpr, eps: tl.constexpr,
                    INDEXED: tl.constexpr, BWD: tl.constexpr, D: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        c = tl.arange(0, D)
        addr = row * width + c
        x = tl.load(X + addr, c < width, other=0).to(tl.float32)
        w = tl.load(W + c, c < width, other=0).to(tl.float32)
        T: tl.constexpr = X.dtype.element_ty
        if INDEXED:
            table_row = tl.load(IX + row).to(tl.int64)
        else:
            table_row = row // seq
            w += 1.0  # Krea stores the deviation from unit weight.
        s = tl.load(SCALE + table_row * ss + c, c < width, other=0).to(tl.float32)
        gain = rounded(1.0 + rounded(s, T), T)
        if BWD:
            inv = tl.load(INV + row)
            n = x * inv
            dy = tl.load(DY + addr, c < width, other=0).to(tl.float32)
            gn = rounded(dy * gain, T) * w
            y = (gn - n * (tl.sum(gn * n, 0) / width)) * inv
        else:
            inv = tl.rsqrt(tl.sum(x * x, 0) / width + eps)
            tl.store(INV + row, inv)
            n = rounded((x * inv) * w, T)
            shift = tl.load(SHIFT + table_row * hs + c, c < width, other=0).to(tl.float32)
            y = rounded(n * gain, T) + rounded(shift, T)
        tl.store(OUT + addr, activation_cast(y, T), c < width)

    @triton.jit(do_not_specialize=["seq"])
    def norm_param_kernel(X, W, SCALE, IX, DY, INV, PW, PS, PH, seq, width: tl.constexpr,
                          ss: tl.constexpr, INDEXED: tl.constexpr, DW: tl.constexpr,
                          DS: tl.constexpr, DH: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
        tile = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(seq, R)
        batch = tile // tiles
        s = tile % tiles * R + tl.arange(0, R)
        row = batch * seq + s
        c = tl.program_id(1) * C + tl.arange(0, C)
        addr = row[:, None] * width + c[None, :]
        valid = (s[:, None] < seq) & (c[None, :] < width)
        dy = tl.load(DY + addr, valid, other=0).to(tl.float32)
        dst = tile * width + c
        T: tl.constexpr = X.dtype.element_ty
        if DW or DS:
            x = tl.load(X + addr, valid, other=0).to(tl.float32)
            inv = tl.load(INV + row, s < seq, other=0)
            n = x * inv[:, None]
        if DW:
            if INDEXED:
                idx = tl.load(IX + row, s < seq, other=0).to(tl.int64)
                scale = tl.load(SCALE + idx[:, None] * ss + c[None, :], valid, other=0)
            else:
                scale = tl.load(SCALE + batch * ss + c, c < width, other=0)[None, :]
            gain = rounded(1.0 + rounded(scale.to(tl.float32), T), T)
            tl.store(PW + dst, tl.sum(rounded(dy * gain, T) * n, 0), c < width)
        if DS:
            w = 1.0 + tl.load(W + c, c < width, other=0).to(tl.float32)
            ds = rounded(dy * rounded(n * w[None, :], T), T)
            tl.store(PS + dst, tl.sum(ds, 0), c < width)
        if DH:
            tl.store(PH + dst, tl.sum(dy, 0), c < width)


def _dense(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op("aitk_pointwise::gate", mutates_args=())
def gate(g: Tensor, x: Tensor, silu: bool) -> Tensor:
    out = _dense(x)
    gate_kernel[(triton.cdiv(x.numel(), 512),)](
        g, x, x, out, x, x.numel(), x.shape[-1], g.stride(1), x.stride(1), silu, False, 512,
        enable_fp_fusion=False)
    return out


@gate.register_fake
def _(g, x, silu):
    return _dense(x)


@torch.library.custom_op("aitk_pointwise::gate_backward", mutates_args=())
def _gate_backward(g: Tensor, x: Tensor, dy: Tensor, silu: bool) -> tuple[Tensor, Tensor]:
    dg, dx = _dense(g), _dense(x)
    gate_kernel[(triton.cdiv(x.numel(), 512),)](
        g, x, dy.contiguous(), dx, dg, x.numel(), x.shape[-1], g.stride(1), x.stride(1), silu, True, 512,
        enable_fp_fusion=False)
    return dg, dx


@_gate_backward.register_fake
def _(g, x, dy, silu):
    return _dense(g), _dense(x)


def _save_gate(ctx, inputs, output):
    g, x, ctx.silu = inputs
    ctx.save_for_backward(g, x)


def _backprop_gate(ctx, dy):
    return (*_gate_backward(*ctx.saved_tensors, dy, ctx.silu), None)


gate.register_autograd(_backprop_gate, setup_context=_save_gate)


@torch.library.custom_op("aitk_pointwise::affine", mutates_args=())
def affine(x: Tensor, scale: Tensor, shift: Tensor) -> Tensor:
    b, s, d = x.shape
    out = scale.new_empty(x.shape)
    affine_kernel[(b * triton.cdiv(s, 16), triton.cdiv(d, 64))](
        x, scale, shift, out, out, out, out, s, d, scale.stride(0), shift.stride(0),
        False, False, False, False, 16, 64, enable_fp_fusion=False)
    return out


@affine.register_fake
def _(x, scale, shift):
    return scale.new_empty(x.shape)


@torch.library.custom_op("aitk_pointwise::affine_backward", mutates_args=())
def _affine_backward(x: Tensor | None, scale: Tensor, dy: Tensor, dx: bool, ds: bool,
                     dh: bool) -> tuple[Tensor, Tensor, Tensor]:
    b, s, d = dy.shape
    tiles = triton.cdiv(s, 16)
    gx = dy.new_empty(dy.shape, dtype=torch.float32) if dx else scale.new_empty(0)
    ps = dy.new_empty((b, tiles, d), dtype=torch.float32) if ds else scale.new_empty(0)
    ph = dy.new_empty((b, tiles, d), dtype=torch.float32) if dh else scale.new_empty(0)
    affine_kernel[(b * tiles, triton.cdiv(d, 64))](
        x, scale, scale, dy.contiguous(), gx, ps, ph, s, d, scale.stride(0), 0,
        True, dx, ds, dh, 16, 64, enable_fp_fusion=False)
    return (gx, ps.sum(1, keepdim=True).to(scale.dtype) if ds else ps,
            ph.sum(1, keepdim=True).to(scale.dtype) if dh else ph)


@_affine_backward.register_fake
def _(x, scale, dy, dx, ds, dh):
    return (dy.new_empty(dy.shape, dtype=torch.float32) if dx else scale.new_empty(0),
            _dense(scale) if ds else scale.new_empty(0), _dense(scale) if dh else scale.new_empty(0))


def _save_affine(ctx, inputs, output):
    x, scale, _ = inputs
    ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, scale)


def _backprop_affine(ctx, dy):
    grads = _affine_backward(*ctx.saved_tensors, dy, *ctx.needs_input_grad)
    return tuple(grad if want else None for grad, want in zip(grads, ctx.needs_input_grad))


affine.register_autograd(_backprop_affine, setup_context=_save_affine)


def can_gate(g, x):
    return (supported(x) and g.dtype == x.dtype and g.device == x.device and
            g.shape == x.shape and affine_rows(x) and affine_rows(g))


def table_layout(x, table, ix):
    if (table.device != x.device or table.stride(-1) != 1 or table.shape[-1] != x.shape[-1]):
        return False
    if ix is None:
        return table.shape == (x.shape[0], 1, x.shape[-1]) and table.dtype == x.dtype
    # H3's trainable gather tables need a scatter-reduction for repeated row
    # indices. Leave that case to autograd, including its determinism policy.
    return (table.ndim == 2 and not table.requires_grad and ix.is_contiguous()
            and ix.shape == x.shape[:2] and ix.device == x.device and ix.dtype == torch.long)


def can_residual(x, u, g, ix=None):
    return (supported(x) and x.ndim == 3 and x.is_contiguous() and u.is_contiguous()
            and u.dtype == x.dtype and u.device == x.device and u.shape == x.shape and table_layout(x, g, ix))


@torch.library.custom_op("aitk_pointwise::residual", mutates_args=())
def residual(x: Tensor, u: Tensor, g: Tensor, ix: Tensor | None) -> Tensor:
    b, s, d = x.shape
    out = _dense(x)
    residual_kernel[(b * triton.cdiv(s, 16), triton.cdiv(d, 64))](
        x, u, g, ix, x, out, x, s, d, g.stride(0), ix is not None, False, False, 16, 64,
        enable_fp_fusion=False)
    return out


@residual.register_fake
def _(x, u, g, ix):
    return _dense(x)


@torch.library.custom_op("aitk_pointwise::residual_backward", mutates_args=())
def _residual_backward(dy: Tensor, u: Tensor, g: Tensor, ix: Tensor | None,
                       want_gate: bool) -> tuple[Tensor, Tensor]:
    b, s, d = dy.shape
    tiles = triton.cdiv(s, 16)
    du = _dense(dy)
    partial = dy.new_empty((b, tiles, d), dtype=torch.float32) if want_gate else dy
    residual_kernel[(b * tiles, triton.cdiv(d, 64))](
        dy, u, g, ix, dy.contiguous(), du, partial, s, d, g.stride(0), ix is not None, True, want_gate,
        16, 64, enable_fp_fusion=False)
    return du, partial.sum(1, keepdim=True).to(g.dtype) if want_gate else g.new_empty(0)


@_residual_backward.register_fake
def _(dy, u, g, ix, want_gate):
    return _dense(dy), _dense(g) if want_gate else g.new_empty(0)


def _save_residual(ctx, inputs, output):
    _, u, g, ix = inputs
    ctx.save_for_backward(u if ctx.needs_input_grad[2] else None, g, ix)


def _backprop_residual(ctx, dy):
    u, g, ix = ctx.saved_tensors
    du, dg = _residual_backward(dy, dy if u is None else u, g, ix, ctx.needs_input_grad[2])
    return dy, du, dg if ctx.needs_input_grad[2] else None, None


residual.register_autograd(_backprop_residual, setup_context=_save_residual)


def can_norm(x, w, scale, shift, ix=None):
    return (supported(x) and x.ndim == 3 and x.is_contiguous() and w is not None
            # CUDA autocast promotes H3's nn.RMSNorm to FP32. Krea explicitly
            # casts its norm output back to x.dtype before modulation.
            and (ix is None or x.dtype == torch.float32 or not torch.is_autocast_enabled("cuda"))
            and w.device == x.device and w.shape == (x.shape[-1],) and w.is_contiguous()
            and w.dtype in (torch.float32, x.dtype) and table_layout(x, scale, ix)
            and table_layout(x, shift, ix) and x.shape[-1] <= tl.TRITON_MAX_TENSOR_NUMEL)


def norm_warps(width):
    # Split full production rows across eight warps to reduce registers per
    # thread. Small rows fit comfortably in the usual four-warp CTA.
    return 8 if width >= 4096 else 4


@torch.library.custom_op("aitk_pointwise::norm_modulate", mutates_args=())
def norm_modulate(x: Tensor, w: Tensor, scale: Tensor, shift: Tensor, ix: Tensor | None,
                  eps: float) -> tuple[Tensor, Tensor]:
    b, s, d = x.shape
    y, inv = _dense(x), x.new_empty(b * s, dtype=torch.float32)
    norm_kernel[(b * s,)](x, w, scale, shift, ix, x, inv, y, s, d, scale.stride(0), shift.stride(0),
                          eps, ix is not None, False, triton.next_power_of_2(d),
                          num_warps=norm_warps(d), enable_fp_fusion=False)
    return y, inv


@norm_modulate.register_fake
def _(x, w, scale, shift, ix, eps):
    return _dense(x), x.new_empty(x.shape[0] * x.shape[1], dtype=torch.float32)


@torch.library.custom_op("aitk_pointwise::norm_modulate_backward", mutates_args=())
def _norm_backward(x: Tensor, w: Tensor, scale: Tensor, ix: Tensor | None, inv: Tensor, dy: Tensor,
                   dx: bool, dw: bool, ds: bool, dh: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    b, s, d = x.shape
    dy = dy.contiguous()
    gx = _dense(x) if dx else x.new_empty(0)
    if dx:
        norm_kernel[(b * s,)](x, w, scale, scale, ix, dy, inv, gx, s, d, scale.stride(0), 0, 0.,
                              ix is not None, True, triton.next_power_of_2(d),
                              num_warps=norm_warps(d), enable_fp_fusion=False)
    tiles = triton.cdiv(s, 16)
    partial_shape = (b, tiles, d)
    pw = x.new_empty(partial_shape, dtype=torch.float32) if dw else w.new_empty(0)
    ps = x.new_empty(partial_shape, dtype=torch.float32) if ds else scale.new_empty(0)
    ph = x.new_empty(partial_shape, dtype=torch.float32) if dh else scale.new_empty(0)
    if dw or ds or dh:
        norm_param_kernel[(b * tiles, triton.cdiv(d, 64))](
            x, w, scale, ix, dy, inv, pw, ps, ph, s, d, scale.stride(0), ix is not None,
            dw, ds, dh, 16, 64, enable_fp_fusion=False)
    return (gx, pw.sum((0, 1)).to(w.dtype) if dw else pw,
            ps.sum(1, keepdim=True).to(scale.dtype) if ds else ps,
            ph.sum(1, keepdim=True).to(scale.dtype) if dh else ph)


@_norm_backward.register_fake
def _(x, w, scale, ix, inv, dy, dx, dw, ds, dh):
    return tuple(_dense(t) if want else t.new_empty(0)
                 for t, want in ((x, dx), (w, dw), (scale, ds), (scale, dh)))


def _save_norm(ctx, inputs, output):
    x, w, scale, _, ix, _ = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(x, w, scale, ix, output[1])


def _backprop_norm(ctx, dy, unused):
    needs = ctx.needs_input_grad[:4]
    grads = _norm_backward(*ctx.saved_tensors, dy, *needs)
    return (*(g if want else None for g, want in zip(grads, needs)), None, None)


norm_modulate.register_autograd(_backprop_norm, setup_context=_save_norm)
