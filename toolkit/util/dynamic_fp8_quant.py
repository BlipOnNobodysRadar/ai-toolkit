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
    def _partial_amax_kernel(x, partials, n, BLOCK: tl.constexpr):
        group = tl.program_id(0)
        lanes = tl.arange(0, BLOCK)
        # Positive IEEE bits are ordered as uint32, with NaN above infinity.
        # This also preserves BF16 subnormals on targets using float FTZ.
        acc = tl.full((BLOCK,), 0, tl.uint32)
        for tile in range(group, tl.cdiv(n, BLOCK), tl.num_programs(0)):
            offsets = tl.cast(tile, tl.int64) * BLOCK + lanes
            v = _load_fp32(x + offsets, offsets < n)
            acc = tl.maximum(acc, tl.abs(v).to(tl.uint32, bitcast=True))
        tl.store(partials + group, tl.max(acc, 0).to(tl.float32, bitcast=True))

    @triton.jit
    def _fp8_quant_kernel(x, partials, out, scale_out, n, padded_n, groups,
                          REDUCE: tl.constexpr, BLOCK: tl.constexpr):
        tile = tl.program_id(0)
        r = tl.arange(0, REDUCE)
        partial = tl.load(partials + r, r < groups, other=0)
        amax = tl.max(partial.to(tl.uint32, bitcast=True), 0).to(tl.float32, bitcast=True)
        scale = tl.maximum(tl.div_rn(amax, 448.), 1.1754943508222875e-38,
                           propagate_nan=tl.PropagateNan.ALL)
        if tile == 0:
            tl.store(scale_out, scale)
        offsets = tile.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        v = _load_fp32(x + offsets, offsets < n)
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
        tl.store(out + offsets, ((bits >> 24) & 0x80) | code, offsets < padded_n)

    @triton.jit
    def _transpose_byte_kernel(x, out, rows, cols, stride_r, stride_c,
                               TILE: tl.constexpr):
        r = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
        c = tl.program_id(1).to(tl.int64) * TILE + tl.arange(0, TILE)
        values = tl.load(x + r[:, None] * stride_r + c[None, :] * stride_c,
                         (r[:, None] < rows) & (c[None, :] < cols), other=0)
        tl.store(out + c[:, None] * rows + r[None, :], tl.trans(values),
                 (c[:, None] < cols) & (r[None, :] < rows))


def _triton_transpose_bytes(weight):
    rows, cols = weight.shape
    result = weight.new_empty((cols, rows))
    if rows and cols:
        tile = 32
        _transpose_byte_kernel[(triton.cdiv(rows, tile), triton.cdiv(cols, tile))](
            weight.view(torch.uint8), result.view(torch.uint8), rows, cols,
            *weight.stride(), TILE=tile)
    return result


def transpose_fp8_2d(weight):
    if weight.is_cuda and triton is not None:
        with torch.cuda.device(weight.device):
            return _triton_transpose_bytes(weight)
    return weight.t().contiguous()


def _triton_quantize(x, output_shape, groups):
    # One partial per resident CTA. Every output tile reads the same small
    # cache-resident array, avoiding an atomic reset or a third kernel launch.
    x = x.contiguous()
    data = torch.empty(output_shape, dtype=FP8, device=x.device)
    scale = torch.empty((), dtype=torch.float32, device=x.device)
    block = 1024
    groups = min(groups, triton.cdiv(x.numel(), block))
    partials = scale.new_empty(groups)
    _partial_amax_kernel[(groups,)](x, partials, x.numel(), BLOCK=block)
    _fp8_quant_kernel[(triton.cdiv(data.numel(), block),)](
        x, partials, data.view(torch.uint8), scale, x.numel(), data.numel(),
        groups, REDUCE=triton.next_power_of_2(groups), BLOCK=block)
    return data, scale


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


def _scaled_linear(x, weight, scale, bias, *, backward):
    rows = x.reshape(-1, x.shape[-1])
    data, activation_scale = _quantize_tensor(rows, pad_rows=x.is_cuda)
    rhs = transpose_fp8_2d(weight).t() if backward else weight.t()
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
                       host_scale: Optional[torch.Tensor]) -> torch.Tensor:
    bias = None if bias is None else bias.to(x.dtype)
    if _can_use_scaled_mm(x, weight):
        out = _scaled_linear(x, weight, scale, bias, backward=False)
        if out is not None:
            return out
    return F.linear(x, _dequantize(weight, scale, x.dtype), bias)


@_frozen_fp8_linear.register_fake
def _frozen_fp8_linear_fake(x, weight, scale, bias, host_weight, host_scale):
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


@torch.library.custom_op("ostris::frozen_fp8_dx", mutates_args=())
def _frozen_fp8_dx(grad: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    weight = weight.to(grad.device, non_blocking=True)
    scale = scale.to(grad.device, non_blocking=True)
    if (os.getenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8" if grad.is_cuda else "bf16") == "fp8"
            and _can_use_scaled_mm(grad, weight.t())):
        out = _scaled_linear(grad, weight, scale, None, backward=True)
        if out is not None:
            return out
    return grad @ _dequantize(weight, scale, grad.dtype)


@_frozen_fp8_dx.register_fake
def _frozen_fp8_dx_fake(grad, weight, scale):
    return grad.new_empty((*grad.shape[:-1], weight.shape[1]))


def _fp8_dx_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs[1:])


def _fp8_dx_backward(ctx, upstream):
    weight, scale = (t.to(upstream.device, non_blocking=True) for t in ctx.saved_tensors)
    return F.linear(upstream, _dequantize(weight, scale, upstream.dtype)), None, None


_frozen_fp8_dx.register_autograd(_fp8_dx_backward, setup_context=_fp8_dx_setup)


def _frozen_fp8_setup(ctx, inputs, output):
    x, weight, scale, bias, host_weight, host_scale = inputs
    if ctx.needs_input_grad[0]:
        ctx.save_for_backward(host_weight if host_weight is not None else weight,
                              host_scale if host_scale is not None else scale)


def _frozen_fp8_backward(ctx, grad):
    dx = _frozen_fp8_dx(grad, *ctx.saved_tensors) if ctx.needs_input_grad[0] else None
    db = grad.sum_to_size(grad.shape[-1]) if ctx.needs_input_grad[3] else None
    return dx, None, None, db, None, None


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
        return _frozen_fp8_linear(x, module.weight_fp8, module.weight_scale,
                                  module.bias, host.get("weight_fp8"), host.get("weight_scale"))
