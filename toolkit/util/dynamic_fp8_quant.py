"""Frozen E4M3FN weights, tensorwise activation scaling, and a dense input VJP."""

import torch
import torch.nn.functional as F

from toolkit.util.ostris_quant import OstrisLinear, OstrisQuantizer


FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max


def _quantize_tensor(x):
    # Keep the reduction in the input dtype and do the scaling in FP32.
    # Dividing by the dequantization scale also works for near-zero tensors.
    scale = (x.detach().abs().amax().float() / FP8_MAX).clamp_min(torch.finfo(torch.float32).tiny)
    data = (x.float() / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8)
    return data.contiguous(), scale


def _dequantize(weight, scale, dtype):
    return weight.float().mul_(scale).to(dtype)


def _can_use_scaled_mm(x, weight):
    return (
        x.is_cuda and torch.version.cuda is not None
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.numel() > 0 and x.shape[-1] == weight.shape[1]
        and weight.shape[0] % 16 == 0 and weight.shape[1] % 16 == 0
        and torch.cuda.get_device_capability(x.device) >= (8, 9)
    )


class _FrozenFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, scale, bias, host_weight, host_scale):
        # Offloaded layers retain only their existing CPU buffers until backward.
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(host_weight if host_weight is not None else weight,
                                  host_scale if host_scale is not None else scale)
        bias = None if bias is None else bias.to(x.dtype)
        if _can_use_scaled_mm(x, weight):
            rows, activation_scale = _quantize_tensor(x.reshape(-1, x.shape[-1]))
            try:
                result = torch._scaled_mm(
                    rows, weight.t(), scale_a=activation_scale, scale_b=scale,
                    bias=bias, out_dtype=x.dtype, use_fast_accum=True,
                )
            except NotImplementedError:
                pass
            except RuntimeError as exc:
                # Some CUDA builds lack a cuBLASLt algorithm for a given layout.
                # Surface OOMs and genuine execution failures.
                unsupported = ("not supported", "not_supported", "not implemented", "only supported")
                if not any(s in str(exc).lower() for s in unsupported):
                    raise
            else:
                return result.reshape(*x.shape[:-1], weight.shape[0])
        return F.linear(x, _dequantize(weight, scale, x.dtype), bias)

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = None
        if ctx.needs_input_grad[0]:
            weight, scale = ctx.saved_tensors
            weight = weight.to(grad_output.device, non_blocking=True)
            scale = scale.to(grad_output.device, non_blocking=True)
            grad_input = grad_output @ _dequantize(weight, scale, grad_output.dtype)
        grad_bias = grad_output.sum_to_size(grad_output.shape[-1]) if ctx.needs_input_grad[3] else None
        return grad_input, None, None, grad_bias, None, None


class DynamicFP8Quantizer(OstrisQuantizer):
    # These are actual typed buffers for export, paging and scaled_mm. Model
    # dtype conversions must move their bytes without rounding the scale.
    fixed_dtype_buffers = ("weight_fp8", "weight_scale")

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
        weight, scale = _quantize_tensor(fp_weight.float())
        module.weight_fp8.copy_(weight)
        module.weight_scale.copy_(scale)

    def dequantize(self, module):
        return _dequantize(module.weight_fp8, module.weight_scale, torch.float32)

    def forward(self, module, x):
        manager = getattr(module, "_layer_memory_manager", None)
        host = getattr(manager, "staged_cpu_buffers", {})
        return _FrozenFP8Linear.apply(x, module.weight_fp8, module.weight_scale,
                                      module.bias, host.get("weight_fp8"), host.get("weight_scale"))
