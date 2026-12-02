"""Frozen E4M3FN linear with tensorwise scaling in both GEMM directions."""

import os
from typing import Optional

import torch
import torch.nn.functional as F

from toolkit.util.ostris_quant import OstrisLinear, OstrisQuantizer

try:
    import triton
    import triton.language as tl
except (ImportError, OSError):
    triton = None


FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max
_TINY = torch.finfo(torch.float32).tiny


if triton is not None:
    @triton.jit
    def _load_fp32(ptr, mask):
        v = tl.load(ptr, mask, other=0)
        if ptr.dtype.element_ty == tl.bfloat16:
            # Exact widening, including BF16 subnormals in the interpreter.
            return (v.to(tl.uint16, bitcast=True).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
        else:
            return v.to(tl.float32)

    @triton.jit
    def _round_to(v, DTYPE: tl.constexpr):
        if DTYPE == tl.bfloat16:
            # RNE including halfway values, exponent carry and BF16 subnormals.
            # The 3.7 interpreter's native downcast truncates these values.
            bits = v.to(tl.uint32, bitcast=True)
            hi = (bits + 0x7fff + ((bits >> 16) & 1)) >> 16
            hi = tl.where((bits & 0x7fffffff) > 0x7f800000, (bits >> 16) | 64, hi)
            return hi.to(tl.uint16).to(tl.bfloat16, bitcast=True)
        else:
            return v.to(DTYPE)

    @triton.jit
    def _partial_amax(x, partials, n, group, groups, BLOCK: tl.constexpr, FULL: tl.constexpr = False):
        lanes = tl.arange(0, BLOCK)
        # Positive IEEE bits are ordered as uint32, with NaN above infinity.
        # This also preserves BF16 subnormals on targets using float FTZ.
        acc = tl.full((BLOCK,), 0, tl.uint32)
        for tile in range(group, tl.cdiv(n, BLOCK), groups):
            offsets = tl.cast(tile, tl.int64) * BLOCK + lanes
            v = _load_fp32(x + offsets, True if FULL else offsets < n)
            acc = tl.maximum(acc, tl.abs(v).to(tl.uint32, bitcast=True))
        tl.store(partials + group, tl.max(acc, 0).to(tl.float32, bitcast=True))

    @triton.jit
    def _partial_amax_kernel(x, partials, n, BLOCK: tl.constexpr, FULL: tl.constexpr = False):
        _partial_amax(x, partials, n, tl.program_id(0), tl.num_programs(0), BLOCK, FULL)

    @triton.jit
    def _fp8_quant_kernel(x, partials, out, scale_out, n, padded_n, groups,
                          REDUCE: tl.constexpr, BLOCK: tl.constexpr, LOCAL: tl.constexpr,
                          FULL: tl.constexpr = False):
        tile = tl.program_id(0)
        offsets = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        v = _load_fp32(x + offsets, True if FULL else offsets < n)
        if LOCAL:
            bits = tl.abs(v).to(tl.uint32, bitcast=True)
        else:
            r = tl.arange(0, REDUCE)
            bits = tl.load(partials + r, r < groups, other=0).to(tl.uint32, bitcast=True)
        amax = tl.max(bits, 0).to(tl.float32, bitcast=True)
        scale = tl.maximum(tl.div_rn(amax, 448.), 1.1754943508222875e-38,
                           propagate_nan=tl.PropagateNan.ALL)
        if tile == 0:
            tl.store(scale_out, scale)
        q = tl.clamp(tl.div_rn(v, scale), -448., 448., propagate_nan=tl.PropagateNan.ALL)
        # Encode round-to-nearest-even directly. Triton's interpreter FP8
        # cast loses exponent carries (e.g. 31.9 -> 16) and subnormals.
        # The same bit operations run in the interpreter and in PTX.
        bits = q.to(tl.uint32, bitcast=True)
        mag = bits & 0x7fffffff
        nearest = (mag + 0x7ffff + ((mag >> 20) & 1)) >> 20
        normal = nearest - (120 << 3)  # binary32 -> E4M3 exponent bias
        small = mag < 0x3c800000  # E4M3 min normal = 2**-6
        # E4M3 subnormals have step 2**-9. Round in FP32 at unit spacing.
        sub = ((tl.abs(q) * 512. + 12582912.) - 12582912.).to(tl.uint32)
        code = tl.where(small, sub, normal)
        code = tl.where(mag > 0x7f800000, 0x7f, code)
        tl.store(out + offsets, ((bits >> 24) & 0x80) | code, True if FULL else offsets < padded_n)

    @triton.jit
    def _transpose_tile(x, out, rows, cols, stride_r, stride_c, rb, cb,
                        BM: tl.constexpr, BN: tl.constexpr):
        r = rb.to(tl.int64) * BM + tl.arange(0, BM)
        c = cb.to(tl.int64) * BN + tl.arange(0, BN)
        values = tl.load(x + r[:, None] * stride_r + c[None, :] * stride_c,
                         (r[:, None] < rows) & (c[None, :] < cols), other=0)
        tl.store(out + c[:, None] * rows + r[None, :], tl.trans(values),
                 (c[:, None] < cols) & (r[None, :] < rows))

    @triton.jit
    def _transpose_byte_kernel(x, out, rows, cols, stride_r, stride_c,
                               BM: tl.constexpr, BN: tl.constexpr):
        _transpose_tile(x, out, rows, cols, stride_r, stride_c,
                        tl.program_id(0), tl.program_id(1), BM, BN)

    @triton.jit
    def _backward_prepare_kernel(x, partials, w, wt, n, groups, rows, cols,
                                 stride_r, stride_c, BLOCK: tl.constexpr):
        # Independent CTAs: no spin barrier or cross-stream mutable state.
        pid = tl.program_id(0)
        if pid < groups:
            _partial_amax(x, partials, n, pid, groups, BLOCK)
        else:
            tile = pid - groups
            col_tiles = tl.cdiv(cols, 128)
            _transpose_tile(w, wt, rows, cols, stride_r, stride_c,
                            tile // col_tiles, tile % col_tiles, 32, 128)

    @triton.jit
    def _dequant_fp8_kernel(w, scale, out, n, BLOCK: tl.constexpr):
        i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        if (tl.program_id(0).to(tl.int64) + 1) * BLOCK <= n:
            code = tl.load(w + i).to(tl.uint32)
        else:
            code = tl.load(w + i, i < n, other=0).to(tl.uint32)
        mag = code & 127
        # E4M3FN encodes every exponent except the very last mantissa as
        # finite. Widen the byte exactly before multiplying the FP32 scale.
        normal = ((mag + 960) << 20).to(tl.float32, bitcast=True)
        v = tl.where(mag < 8, mag.to(tl.float32) * 0.001953125, normal)
        v = tl.where(mag == 127, float("nan"), v)
        signed = v.to(tl.uint32, bitcast=True) | ((code & 128) << 24)
        v = signed.to(tl.float32, bitcast=True) * tl.load(scale)
        tl.store(out + i, _round_to(v, out.dtype.element_ty), i < n)


def _triton_transpose_bytes(weight):
    rows, cols = weight.shape
    result = weight.new_empty((cols, rows))
    if rows and cols:
        _transpose_byte_kernel[(triton.cdiv(rows, 32), triton.cdiv(cols, 128))](
            weight.view(torch.uint8), result.view(torch.uint8), rows, cols,
            *weight.stride(), BM=32, BN=128)
    return result


def transpose_fp8_2d(weight):
    if weight.is_cuda and triton is not None:
        with torch.cuda.device(weight.device):
            return _triton_transpose_bytes(weight)
    # The custom transpose op promises fresh storage even if the source
    # was already column-major (or has a singleton dimension).
    return weight.t().clone(memory_format=torch.contiguous_format)


@torch.library.custom_op("ostris::resident_fp8_transpose", mutates_args=())
def _resident_fp8_transpose(weight: torch.Tensor) -> torch.Tensor:
    # Own the derived tensor on the module's weight buffer itself. Moving or
    # replacing that buffer releases the cache, and quantized exports omit it.
    # Keeping the lookup inside the op also gives cold and warm blocks one graph.
    if torch.is_inference(weight):
        return transpose_fp8_2d(weight)
    stream = torch.cuda.current_stream(weight.device) if weight.is_cuda else None
    stamp = (weight._version, weight.untyped_storage()._cdata, weight.data_ptr(),
             weight.device, weight.dtype, weight.shape, weight.stride(), stream)
    cached = getattr(weight, "_weight_fp8_t", None)
    if cached is None or cached[0] != stamp:
        cached = weight._weight_fp8_t = (stamp, transpose_fp8_2d(weight))
    return cached[1]


@_resident_fp8_transpose.register_fake
def _resident_fp8_transpose_fake(weight):
    return weight.new_empty((weight.shape[1], weight.shape[0]))


def _triton_prepare(x, output_shape, groups, weight=None):
    # One partial per resident CTA. Every output tile reads the same small
    # cache-resident array, avoiding an atomic reset or a third kernel launch.
    x = x.contiguous()
    data = torch.empty(output_shape, dtype=FP8, device=x.device)
    scale = torch.empty((), dtype=torch.float32, device=x.device)
    block = 4096
    if weight is None and 0 < data.numel() <= block:
        _fp8_quant_kernel[(1,)](x, scale, data.view(torch.uint8), scale, x.numel(), data.numel(),
                                1, REDUCE=1, BLOCK=triton.next_power_of_2(data.numel()), LOCAL=True)
        return data, scale, None
    groups = min(groups, triton.cdiv(x.numel(), block))
    partials = scale.new_empty(groups)
    wt = None
    if weight is None:
        _partial_amax_kernel[(groups,)](x, partials, x.numel(), BLOCK=block,
                                        FULL=x.numel() % block == 0, num_warps=8)
    else:
        rows, cols = weight.shape
        wt = weight.new_empty((cols, rows))
        tiles = triton.cdiv(rows, 32) * triton.cdiv(cols, 128)
        _backward_prepare_kernel[(groups + tiles,)](
            x, partials, weight.view(torch.uint8), wt.view(torch.uint8), x.numel(),
            groups, rows, cols, *weight.stride(), BLOCK=block, num_warps=8)
    _fp8_quant_kernel[(triton.cdiv(data.numel(), block),)](
        x, partials, data.view(torch.uint8), scale, x.numel(), data.numel(),
        groups, REDUCE=triton.next_power_of_2(groups), BLOCK=block, LOCAL=False,
        FULL=x.numel() == data.numel() and x.numel() % block == 0, num_warps=8)
    return data, scale, wt


def _triton_quantize(x, output_shape, groups):
    data, scale, _ = _triton_prepare(x, output_shape, groups)
    return data, scale


def dequant_fp8_to_bf16(weight, scale, dtype=torch.bfloat16):
    weight = weight.contiguous()
    out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
    if out.numel():
        _dequant_fp8_kernel[(triton.cdiv(out.numel(), 2048),)](
            weight.view(torch.uint8), scale, out, out.numel(), BLOCK=2048)
    return out


def _quantize_tensor(x, pad_rows=False):
    if x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        # E.g. a typed FP8 tensor supplied to requantize_: amax isn't
        # implemented for every storage dtype on the host.
        x = x.float()
    shape = x.shape
    if pad_rows:
        rows, cols = shape
        shape = ((rows + 15) // 16 * 16, cols)
    if not x.numel():
        return torch.empty(shape, dtype=FP8, device=x.device), x.new_full((), _TINY, dtype=torch.float32)
    if (x.is_cuda and triton is not None and x.dtype in (torch.bfloat16, torch.float16)
            and torch.version.cuda is not None and torch.cuda.get_device_capability(x.device) >= (8, 9)):
        with torch.cuda.device(x.device):
            groups = 4 * torch.cuda.get_device_properties(x.device).multi_processor_count
            return _triton_quantize(x, shape, groups)
    scale = (x.detach().abs().amax().float() / FP8_MAX).clamp_min(_TINY)
    data = (x.float() / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8).contiguous()
    if pad_rows and shape != x.shape:
        data = F.pad(data.view(torch.uint8), (0, 0, 0, shape[0] - rows)).view(FP8)
    return data, scale


def _dequantize(weight, scale, dtype):
    if (weight.is_cuda and triton is not None and weight.is_contiguous()
            and dtype in (torch.bfloat16, torch.float16) and torch.version.cuda is not None):
        with torch.cuda.device(weight.device):
            return dequant_fp8_to_bf16(weight, scale, dtype)
    out = weight.to(dtype)
    if weight.device.type == "cpu":
        # CPU mul uses the original CPU scalar in opmath precision. Giving
        # it a rank-one scale instead makes TensorIterator allocate FP32
        # input and output buffers the size of the weight.
        return out.mul_(scale.reshape(()))
    # CUDA TensorIterator casts in registers. Rank one selects FP32 opmath
    # even for tiny scales, and out= writes directly into the dense result.
    return torch.mul(out, scale.reshape(1), out=out)


def _can_use_scaled_mm(x, weight):
    return (
        x.is_cuda and torch.version.cuda is not None
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.numel() > 0 and x.shape[-1] == weight.shape[1]
        and weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
        and torch.cuda.get_device_capability(x.device) >= (8, 9)
    )


def _unsupported_mm(exc):
    return isinstance(exc, NotImplementedError) or any(
        s in str(exc).lower() for s in ("not supported", "not_supported", "not implemented", "only supported")
    )


def _scaled_linear(x, weight, scale, bias, *, backward, weight_fp8_t=None):
    rows = x.reshape(-1, x.shape[-1])
    if backward and x.is_cuda and triton is not None:
        with torch.cuda.device(x.device):
            groups = 4 * torch.cuda.get_device_properties(x.device).multi_processor_count
            padded = (triton.cdiv(rows.shape[0], 16) * 16, rows.shape[1])
            data, activation_scale, wt = _triton_prepare(
                rows, padded, groups, weight if weight_fp8_t is None else None)
            rhs = (wt if weight_fp8_t is None else weight_fp8_t).t()
    else:
        data, activation_scale = _quantize_tensor(rows, pad_rows=x.is_cuda)
        if backward:
            rhs = (transpose_fp8_2d(weight) if weight_fp8_t is None else weight_fp8_t).t()
        else:
            rhs = weight.t()
    try:
        out = torch._scaled_mm(data, rhs, scale_a=activation_scale, scale_b=scale,
                               bias=bias, out_dtype=x.dtype, use_fast_accum=True)
    except RuntimeError as exc:
        if not _unsupported_mm(exc):
            raise
        return None
    return out[:rows.shape[0]].reshape(*x.shape[:-1], rhs.shape[1])


@torch.library.custom_op("ostris::frozen_fp8_linear", mutates_args=())
def _frozen_fp8_linear(x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                       bias: Optional[torch.Tensor], host_weight: Optional[torch.Tensor],
                       host_scale: Optional[torch.Tensor], weight_fp8_t: Optional[torch.Tensor] = None) -> torch.Tensor:
    bias = None if bias is None else bias.to(x.dtype)
    if _can_use_scaled_mm(x, weight):
        out = _scaled_linear(x, weight, scale, bias, backward=False)
        if out is not None:
            return out
    return F.linear(x, _dequantize(weight, scale, x.dtype), bias)


@_frozen_fp8_linear.register_fake
def _frozen_fp8_linear_fake(x, weight, scale, bias, host_weight, host_scale, weight_fp8_t=None):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _prefer_fp8_dx(m, k, n):
    mode = os.getenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8").lower()
    if mode in ("bf16", "fp8"):
        return mode == "fp8"
    if mode != "auto":
        raise ValueError("AITK_DYNAMIC_FP8_BWD_MODE must be auto, bf16 or fp8")
    # Oracle hypothesis: amortize preparation at the proposed 16k-token
    # DPO shape and at least the intensity of a MOSS MLP projection.
    # Shapes shared by ExM and DPO deliberately make the same decision.
    ref_m, ref_k, ref_n = 16384, 3072, 8192
    reference_bytes = ref_m * ref_k + ref_k * ref_n + ref_m * ref_n
    return (m >= ref_m and m * k * n * reference_bytes
            >= ref_m * ref_k * ref_n * (m * k + k * n + m * n))


@torch.library.custom_op("ostris::frozen_fp8_dx", mutates_args=())
def _frozen_fp8_dx(grad: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor,
                   weight_fp8_t: Optional[torch.Tensor] = None) -> torch.Tensor:
    weight = weight.to(grad.device, non_blocking=True)
    scale = scale.to(grad.device, non_blocking=True)
    if (_can_use_scaled_mm(grad, weight.t()) and
            _prefer_fp8_dx(grad.numel() // grad.shape[-1], *weight.shape)):
        out = _scaled_linear(grad, weight, scale, None, backward=True, weight_fp8_t=weight_fp8_t)
        if out is not None:
            return out
    return grad @ _dequantize(weight, scale, grad.dtype)


@_frozen_fp8_dx.register_fake
def _frozen_fp8_dx_fake(grad, weight, scale, weight_fp8_t=None):
    return grad.new_empty((*grad.shape[:-1], weight.shape[1]))


def _fp8_dx_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[1:3])


def _fp8_dx_backward(ctx, upstream):
    weight, scale = (t.to(upstream.device, non_blocking=True) for t in ctx.saved_tensors)
    return F.linear(upstream, _dequantize(weight, scale, upstream.dtype)), None, None, None


_frozen_fp8_dx.register_autograd(_fp8_dx_backward, setup_context=_fp8_dx_setup)


def _frozen_fp8_setup(ctx, inputs, output):
    x, weight, scale, bias, host_weight, host_scale, wt = inputs
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(host_weight if host_weight is not None else weight,
                              host_scale if host_scale is not None else scale,
                              *((wt,) if wt is not None and host_weight is None else ()))


def _frozen_fp8_backward(ctx, grad):
    dx = _frozen_fp8_dx(grad, *ctx.saved_tensors) if ctx.needs_input_grad[0] else None
    db = grad.sum_to_size(grad.shape[-1]) if ctx.needs_input_grad[3] else None
    return dx, None, None, db, None, None, None


_frozen_fp8_linear.register_autograd(_frozen_fp8_backward, setup_context=_frozen_fp8_setup)


class DynamicFP8Quantizer(OstrisQuantizer):
    # These are actual typed buffers for export, paging and scaled_mm. Model
    # dtype conversions must move their bytes without rounding the scale.
    fixed_dtype_buffers = ("weight_fp8", "weight_scale")
    wants_fp32_weight = False

    def can_quantize(self, module):
        return (
            module.in_features > 0 and module.in_features % 16 == 0
            and module.out_features > 0 and module.out_features % 16 == 0
            and (isinstance(module, OstrisLinear) or not module.weight.requires_grad)
            and (module.bias is None or not module.bias.requires_grad)
        )

    def quantize_(self, module, weight_fp32):
        weight, scale = _quantize_tensor(weight_fp32)
        module.register_buffer("weight_fp8", weight, persistent=False)
        module.register_buffer("weight_scale", scale, persistent=False)

    def requantize_(self, module, fp_weight):
        weight, scale = _quantize_tensor(fp_weight)
        module.weight_fp8._weight_fp8_t = None
        module.weight_fp8.copy_(weight)
        module.weight_scale.copy_(scale)

    def dequantize(self, module):
        return _dequantize(module.weight_fp8, module.weight_scale, torch.float32)

    def forward(self, module, x):
        manager = getattr(module, "_layer_memory_manager", None)
        host = getattr(manager, "staged_cpu_buffers", {})
        # Apply linear's autocast policy at the custom-op boundary. Otherwise
        # its dense fallback can return BF16 while FakeTensor predicts FP32.
        if x.dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        host_weight = host.get("weight_fp8")
        wt = None
        if (host_weight is None and torch.is_grad_enabled() and x.requires_grad
                and os.getenv("AITK_FP8_CACHE_WT", "0") == "1"
                and _can_use_scaled_mm(x, module.weight_fp8)
                and _prefer_fp8_dx(x.numel() // x.shape[-1], *module.weight_fp8.shape)):
            wt = _resident_fp8_transpose(module.weight_fp8)
        return _frozen_fp8_linear(x, module.weight_fp8, module.weight_scale,
                                  module.bias, host_weight, host.get("weight_scale"), wt)
