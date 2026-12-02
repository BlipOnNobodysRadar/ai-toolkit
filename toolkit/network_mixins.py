import copy
import json
import math
import os
from collections import OrderedDict
from functools import partial
from typing import Optional, Union, List, Type, TYPE_CHECKING, Dict, Any, Literal

import torch
from optimum.quanto import QTensor
from torch import nn
import weakref

from tqdm import tqdm

from toolkit.config_modules import NetworkConfig
from toolkit.lorm import extract_conv, extract_linear, count_parameters
from toolkit.metadata import add_model_hash_to_meta
from toolkit.lora_scalar_export import defer_sibling, previous_source, write_folded_sibling
from toolkit.paths import KEYMAPS_ROOT
from toolkit.saving import get_lora_keymap_from_model_keymap
from optimum.quanto import QBytesTensor

if TYPE_CHECKING:
    from toolkit.lycoris_special import LycorisSpecialNetwork, LoConSpecialModule
    from toolkit.lora_special import LoRASpecialNetwork, LoRAModule
    from toolkit.stable_diffusion_model import StableDiffusion
    from toolkit.models.DoRA import DoRAModule

Network = Union['LycorisSpecialNetwork', 'LoRASpecialNetwork']
Module = Union['LoConSpecialModule', 'LoRAModule', 'DoRAModule']

LINEAR_MODULES = [
    'Linear',
    'LoRACompatibleLinear',
    'QLinear',
    'OstrisLinear',
    # 'GroupNorm',
]
CONV_MODULES = [
    'Conv2d',
    'LoRACompatibleConv'
]

ExtractMode = Union[
    'existing'
    'fixed',
    'threshold',
    'ratio',
    'quantile',
    'percentage'
]

printed_messages = []


def print_once(msg):
    global printed_messages
    if msg not in printed_messages:
        print(msg)
        printed_messages.append(msg)


def _guard_multiplier_flags(ctx):
    # _version is data-dependent inside a full graph. Refresh at graph entry and
    # specialize only on the resulting branches, so new strengths can reuse a graph.
    from torch._dynamo.guards import GuardBuilder, install_guard
    from torch._dynamo.source import AttrSource
    owner = ctx.get_local('network')._i_will_not_complain_if_bc_breaks_VariableTracker()
    owner.value._refresh_multiplier_flags()
    install_guard(AttrSource(owner.source, '_current_multiplier_flags').make_guard(GuardBuilder.EQUALS_MATCH))


def _uniform_strength(value):
    if isinstance(value, list):
        if not value or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == value[0]
                                for v in value):
            return None
        value = value[0]
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def broadcast_and_multiply(tensor, multiplier):
    # Determine the number of dimensions required
    num_extra_dims = tensor.dim() - multiplier.dim()

    # Unsqueezing the tensor to match the dimensionality
    for _ in range(num_extra_dims):
        multiplier = multiplier.unsqueeze(-1)

    try:
        # Multiplying the broadcasted tensor with the output tensor
        result = tensor * multiplier
    except RuntimeError as e:
        print(e)
        print(tensor.size())
        print(multiplier.size())
        raise e

    return result


def _plain_up_projection(up):
    # A paged, hooked or otherwise wrapped up projection owns its call and VJP.
    hooks = nn.modules.module
    return (type(up) in (nn.Linear, nn.Conv2d) and "forward" not in up.__dict__
            and up._compiled_call_impl is None
            and not (up._forward_pre_hooks or up._forward_hooks or up._backward_pre_hooks or up._backward_hooks)
            and not (hooks._global_forward_pre_hooks or hooks._global_forward_hooks
                     or hooks._global_backward_pre_hooks or hooks._global_backward_hooks))


_LORA_COMPUTE_DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16}


def merge_model_lora_ignores(ignore_if_contains, base_model, use_model_ignores=True):
    """Config ignores plus the model's declared lora_ignore_if_contains (layers whose forward bypasses the lora hook).

    Returns (merged list, the model-only entries actually added). Copies, never mutates the config list. Set
    network_kwargs.use_model_lora_ignores: false to train them anyway, e.g. to resume a run saved before the model
    declared them (its LoRA and optimizer state still hold those modules).
    """
    ignore_if_contains = list(ignore_if_contains or [])
    model_ignores = getattr(base_model, 'lora_ignore_if_contains', None) if base_model is not None else None
    if not model_ignores or not use_model_ignores:
        if model_ignores:
            print(f"LoRA: use_model_lora_ignores is off; training {list(model_ignores)} on {getattr(base_model, 'arch', '?')}")
        return ignore_if_contains, []
    added = [w for w in model_ignores if w not in ignore_if_contains]
    print(f"LoRA: model {getattr(base_model, 'arch', '?')} also skips modules containing {list(model_ignores)} "
          f"(network_kwargs.use_model_lora_ignores: false keeps them)")
    return ignore_if_contains + added, added


def saved_keys_for_model_ignores(keys, model_ignores):
    """Saved LoRA keys that belong to modules skipped only because the model declares them (see above)."""
    if not keys or not model_ignores:
        return []
    pats = {w for w in model_ignores} | {w.replace('.', '_') for w in model_ignores}
    return [k for k in keys if any(w in k for w in pats)]


def resume_lora_kwargs(network_kwargs, model_ignores, path):
    """Rebuild the checkpoint's targets if a model added default excludes after the run began."""
    from safetensors import safe_open
    if not path or not path.endswith('.safetensors') or 'use_model_lora_ignores' in network_kwargs:
        return network_kwargs
    with safe_open(path, framework='pt') as checkpoint:
        keys = checkpoint.keys()
    saved = [pattern for pattern in model_ignores if saved_keys_for_model_ignores(keys, [pattern])]
    if not saved:
        return network_kwargs
    ignores = list(network_kwargs.get('ignore_if_contains') or [])
    ignores.extend(pattern for pattern in model_ignores if pattern not in saved and pattern not in ignores)
    print(f"Resuming LoRA targets from {path}, including {', '.join(saved)}")
    return {**network_kwargs, 'ignore_if_contains': ignores, 'use_model_lora_ignores': False}


def add_bias(tensor, bias):
    if bias is None:
        return tensor
    # add batch dim
    bias = bias.unsqueeze(0)
    bias = torch.cat([bias] * tensor.size(0), dim=0)
    # Determine the number of dimensions required
    num_extra_dims = tensor.dim() - bias.dim()

    # Unsqueezing the tensor to match the dimensionality
    for _ in range(num_extra_dims):
        bias = bias.unsqueeze(-1)

    # we may need to swap -1 for -2
    if bias.size(1) != tensor.size(1):
        if len(bias.size()) == 3:
            bias = bias.permute(0, 2, 1)
        elif len(bias.size()) == 4:
            bias = bias.permute(0, 3, 1, 2)

    # Multiplying the broadcasted tensor with the output tensor
    try:
        result = tensor + bias
    except RuntimeError as e:
        print(e)
        print(tensor.size())
        print(bias.size())
        raise e

    return result


class ExtractableModuleMixin:
    def extract_weight(
            self: Module,
            extract_mode: ExtractMode = "existing",
            extract_mode_param: Union[int, float] = None,
    ):
        device = self.lora_down.weight.device
        weight_to_extract = self.org_module[0].weight
        if extract_mode == "existing":
            extract_mode = 'fixed'
            extract_mode_param = self.lora_dim
            
        if isinstance(weight_to_extract, QBytesTensor):
            weight_to_extract = weight_to_extract.dequantize()
        
        weight_to_extract = weight_to_extract.clone().detach().float()

        if self.org_module[0].__class__.__name__ in CONV_MODULES:
            # do conv extraction
            down_weight, up_weight, new_dim, diff = extract_conv(
                weight=weight_to_extract,
                mode=extract_mode,
                mode_param=extract_mode_param,
                device=device
            )

        elif self.org_module[0].__class__.__name__ in LINEAR_MODULES:
            # do linear extraction
            down_weight, up_weight, new_dim, diff = extract_linear(
                weight=weight_to_extract,
                mode=extract_mode,
                mode_param=extract_mode_param,
                device=device,
            )
        else:
            raise ValueError(f"Unknown module type: {self.org_module[0].__class__.__name__}")

        self.lora_dim = new_dim

        # inject weights into the param
        self.lora_down.weight.data = down_weight.to(self.lora_down.weight.dtype).clone().detach()
        self.lora_up.weight.data = up_weight.to(self.lora_up.weight.dtype).clone().detach()

        # copy bias if we have one and are using them
        if self.org_module[0].bias is not None and self.lora_up.bias is not None:
            self.lora_up.bias.data = self.org_module[0].bias.data.clone().detach()

        # set up alphas
        self.alpha = (self.alpha * 0) + down_weight.shape[0]
        self._set_runtime_scale(float(self.alpha.detach().float().item()) / self.lora_dim)

        # assign them

        # handle trainable scaler method locon does
        if hasattr(self, 'scalar'):
            # scaler is a parameter update the value with 1.0
            self.scalar.data = torch.tensor(1.0).to(self.scalar.device, self.scalar.dtype)


class ToolkitModuleMixin:
    def __init__(
            self: Module,
            *args,
            network: Network,
            **kwargs
    ):
        self.network_ref: weakref.ref = weakref.ref(network)
        self._strength_attr = '_live_multiplier' if isinstance(network, ToolkitNetworkMixin) else 'torch_multiplier'
        self.is_checkpointing = False
        self._multiplier: Union[float, list, torch.Tensor] = None

    def _set_runtime_scale(self: Module, value) -> None:
        """Keep float metadata while using a device tensor in compiled math."""
        self.scale = float(value)
        self._update_rank_scale(getattr(self.network_ref(), '_uniform_multiplier', None))
        runtime_scale = getattr(self, "_runtime_scale", None)
        if runtime_scale is None:
            reference = next(self.parameters(), None)
            if reference is None:
                runtime_scale = torch.tensor(self.scale, dtype=torch.float32)
            else:
                runtime_scale = reference.new_tensor(self.scale, dtype=torch.float32)
            self.register_buffer("_runtime_scale", runtime_scale, persistent=False)
        else:
            with torch.no_grad():
                runtime_scale.fill_(self.scale)

    def _update_rank_scale(self, uniform):
        # Do the float decisions on configuration changes. Branching on a
        # SymFloat in a dynamic block can restart AOTAutograd on a cold cache.
        factor = self.scale * uniform if uniform is not None else 0.
        self._fold_rank_scale = self._strength_attr == '_live_multiplier' and math.isfinite(factor) and factor != 0.
        self._unit_rank_scale = factor == 1.
        self._unit_multiplier = uniform == 1.

    def _strength_is_zero(self, network):
        if self._strength_attr == '_live_multiplier' and network._live_multiplier is not None:
            if torch.compiler.is_compiling():
                from torch._dynamo.comptime import comptime
                comptime(_guard_multiplier_flags)
            else:
                network._refresh_multiplier_flags()
        zero = getattr(network, '_zero_multiplier', None)
        return network._multiplier == 0 if zero is None else zero

    def _lora_compute_dtype(self: Module, network: Network, x):
        # network.compute_dtype (opt-in): low precision compute for plain linear LoRA with fp32
        # masters. Offloaded networks stay fp32: the offload backward never casts float weights.
        cfg = getattr(network, 'network_config', None)
        name = getattr(cfg, 'compute_dtype', None)
        if name is None or self.__class__.__name__ != 'LoRAModule':
            return None
        if not (isinstance(self.lora_down, nn.Linear) and isinstance(self.lora_up, nn.Linear)):
            return None
        if getattr(self, 'lora_mid', None) is not None:
            return None
        if hasattr(network, '_memory_manager') or getattr(cfg, 'layer_offloading', False):
            return None
        if hasattr(self.lora_down, '_layer_memory_manager') or hasattr(self.lora_up, '_layer_memory_manager'):
            return None
        # The configured dtype wins over the activation dtype: fp16 on a bf16 model must not run as bf16.
        return _LORA_COMPUTE_DTYPES[name]

    def _lora_down_in(self: Module, x, compute_dtype):
        if compute_dtype is None:
            return self.lora_down(x)
        return torch.nn.functional.linear(x, self.lora_down.weight.to(compute_dtype))

    def _lora_up_in(self: Module, lx, compute_dtype):
        if compute_dtype is None:
            return self.lora_up(lx)
        bias = self.lora_up.bias
        return torch.nn.functional.linear(
            lx, self.lora_up.weight.to(compute_dtype), None if bias is None else bias.to(compute_dtype)
        )

    def _call_forward(self: Module, x, compute_dtype=None):
        # module dropout
        if self.module_dropout is not None and self.training:
            if torch.rand(1) < self.module_dropout:
                return 0.0  # added to original forward

        if compute_dtype is not None:
            lx = self._lora_down_in(x, compute_dtype)  # lora_mid is excluded by _lora_compute_dtype
        elif hasattr(self, 'lora_mid') and self.lora_mid is not None:
            lx = self.lora_mid(self.lora_down(x))
        else:
            try:
                lx = self.lora_down(x)
            except RuntimeError as e:
                print(f"Error in {self.__class__.__name__} lora_down")
                raise e

        if isinstance(self.dropout, nn.Dropout) or isinstance(self.dropout, nn.Identity):
            lx = self.dropout(lx)
        # normal dropout
        elif self.dropout is not None and self.training:
            lx = torch.nn.functional.dropout(lx, p=self.dropout)

        # rank dropout
        if self.rank_dropout is not None and self.rank_dropout > 0 and self.training:
            mask = torch.rand((lx.size(0), self.lora_dim), device=lx.device) > self.rank_dropout
            if len(lx.size()) == 3:
                mask = mask.unsqueeze(1)  # for Text Encoder
            elif len(lx.size()) == 4:
                mask = mask.unsqueeze(-1).unsqueeze(-1)  # for Conv2d
            lx = lx * mask

            # scaling for rank dropout: treat as if the rank is changed
            # maskから計算することも考えられるが、augmentation的な効果を期待してrank_dropoutを用いる
            scale = self._runtime_scale * (1.0 / (1.0 - self.rank_dropout))  # redundant for readability
        else:
            scale = self._runtime_scale

        lx = self._lora_up_in(lx, compute_dtype)

        # handle trainable scaler method locon does
        if hasattr(self, 'scalar'):
            # under network layer offloading the scalar is a pinned CPU master
            # (_cpu_master_parameter_names). The copy can be async: the CPU writes the
            # master only in optimizer.step, after backward's blocking grad copy to the
            # host has drained the stream. Any new in-place write must sync first.
            lx = lx * self.scalar.to(device=lx.device, dtype=lx.dtype, non_blocking=True)
        return lx * scale

    def _fast_forward(self: Module, network: Network, x, *args, compute_dtype=None, **kwargs):
        # Fold uniform scales into the bottleneck. The different rounding order
        # also applies to the GEMM epilogue. The opt-out restores the general path.
        if os.getenv("AITK_LORA_FUSED_ADDMM", "1") == "0":
            return None
        if self.__class__.__name__ != 'LoRAModule':
            return None  # DoRA, LoKr, LyCORIS and full-weight modules keep their own math
        if not self._fold_rank_scale or network._uniform_multiplier_src is None:
            return None
        if getattr(self.lora_up, 'bias', None) is not None:
            return None  # a lora_up bias must stay inside the scaled output
        if self.training and (self.module_dropout is not None
                              or (self.rank_dropout is not None and self.rank_dropout > 0)):
            return None
        up = self.lora_up
        if not _plain_up_projection(up):
            return None

        org_forwarded = self.org_forward(x, *args, **kwargs)
        if isinstance(x, QTensor):
            x = x.dequantize()
        # always cast to float32 (unless network.compute_dtype opts into low precision)
        lora_input = x.to(compute_dtype if compute_dtype is not None else self.lora_down.weight.dtype)
        if compute_dtype is not None:
            lx = self._lora_down_in(lora_input, compute_dtype)
        elif hasattr(self, 'lora_mid') and self.lora_mid is not None:
            lx = self.lora_mid(self.lora_down(lora_input))
        else:
            lx = self.lora_down(lora_input)
        if isinstance(self.dropout, nn.Dropout) or isinstance(self.dropout, nn.Identity):
            lx = self.dropout(lx)
        elif self.dropout is not None and self.training:
            lx = torch.nn.functional.dropout(lx, p=self.dropout)
        # Scaling the bottleneck changes the FP16 backward intermediate. A finite
        # post-up gradient can overflow before it reaches the scalar or down factor.
        if hasattr(self, 'scalar') or (lx.dtype == torch.float16 and not (self._unit_rank_scale and self._unit_multiplier)):
            lx = self._lora_up_in(lx, compute_dtype)
            if hasattr(self, 'scalar'):
                lx = lx * self.scalar.to(device=lx.device, dtype=lx.dtype, non_blocking=True)
            lx = lx * self._runtime_scale
            lx = lx * network._uniform_multiplier_src[0].to(lx.device)
            return org_forwarded + lx.to(org_forwarded.dtype)
        if not self._unit_rank_scale:
            scale = self._runtime_scale
            if not self._unit_multiplier:
                # Consume the existing device value. A Python float in this
                # multiplication makes dynamic Dynamo tensorify it and retrace.
                scale = scale * network._uniform_multiplier_src[0].to(lx.device)
            lx = lx * scale
        if isinstance(up, nn.Linear):
            weight = up.weight if compute_dtype is None else up.weight.to(compute_dtype)
            if (org_forwarded.dtype == lx.dtype == weight.dtype and lx.is_floating_point()
                    and org_forwarded.device == lx.device == weight.device
                    and org_forwarded.is_contiguous() and org_forwarded.shape[:-1] == lx.shape[:-1]
                    and org_forwarded.shape[-1] == up.out_features and up.out_features and up.in_features
                    and (not torch.is_autocast_enabled(lx.device.type)
                         or lx.dtype == torch.get_autocast_dtype(lx.device.type))):
                return torch.addmm(org_forwarded.view(-1, up.out_features),
                                   lx.reshape(-1, up.in_features), weight.t()).view_as(org_forwarded)
            # The effective weight may be an explicitly requested compute-dtype copy.
            return org_forwarded + nn.functional.linear(lx, weight).to(org_forwarded.dtype)
        lx = self._lora_up_in(lx, compute_dtype)
        return org_forwarded + lx.to(org_forwarded.dtype)

    def lorm_forward(self: Network, x, *args, **kwargs):
        network: Network = self.network_ref()
        if not network.is_active:
            return self.org_forward(x, *args, **kwargs)
        
        orig_dtype = x.dtype
        
        if x.dtype != self.lora_down.weight.dtype:
            x = x.to(self.lora_down.weight.dtype)

        if network.lorm_train_mode == 'local':
            # we are going to predict input with both and do a loss on them
            inputs = x.detach()
            with torch.no_grad():
                # get the local prediction
                target_pred = self.org_forward(inputs, *args, **kwargs).detach()
            with torch.set_grad_enabled(True):
                # make a prediction with the lorm
                lorm_pred = self.lora_up(self.lora_down(inputs.requires_grad_(True)))

                local_loss = torch.nn.functional.mse_loss(target_pred.float(), lorm_pred.float())
                # backpropr
                local_loss.backward()

            network.module_losses.append(local_loss.detach())
            # return the original as we dont want our trainer to affect ones down the line
            return target_pred

        else:
            x = self.lora_up(self.lora_down(x))
            if x.dtype != orig_dtype:
                x = x.to(orig_dtype)

    def forward(self: Module, x, *args, **kwargs):
        network: Network = self.network_ref()
        if network.is_lorm:
            # we are doing lorm
            return self.lorm_forward(x, *args, **kwargs)

        if not network.is_active or network.is_merged_in:
            return self.org_forward(x, *args, **kwargs)
        if self._strength_is_zero(network):
            return self.org_forward(x, *args, **kwargs)

        # if self.__class__.__name__ == "DoRAModule":
        #     # return dora forward
        #     return self.dora_forward(x, *args, **kwargs)
        
        if self.__class__.__name__ == "LokrModule":
            return self._call_forward(x)

        compute_dtype = self._lora_compute_dtype(network, x)
        fast = self._fast_forward(network, x, *args, compute_dtype=compute_dtype, **kwargs)
        if fast is not None:
            return fast

        org_forwarded = self.org_forward(x, *args, **kwargs)

        if isinstance(x, QTensor):
            x = x.dequantize()
        # always cast to float32 (unless network.compute_dtype opts into low precision)
        lora_input = x.to(compute_dtype if compute_dtype is not None else self.lora_down.weight.dtype)
        if compute_dtype is None:
            lora_output = self._call_forward(lora_input)
        else:
            lora_output = self._call_forward(lora_input, compute_dtype=compute_dtype)
        if not torch.is_tensor(lora_output):  # module dropout skipped the adapter
            return org_forwarded
        multiplier = getattr(network, self._strength_attr).to(device=lora_output.device)
        if compute_dtype is not None:
            # the fp32 multiplier would otherwise promote the output back to fp32
            multiplier = multiplier.to(dtype=lora_output.dtype)

        lora_output_batch_size = lora_output.size(0)
        multiplier_batch_size = multiplier.size(0)
        if lora_output_batch_size != multiplier_batch_size:
            num_interleaves = lora_output_batch_size // multiplier_batch_size
            # todo check if this is correct, do we just concat when doing cfg?
            multiplier = multiplier.repeat_interleave(num_interleaves)

        scaled_lora_output = broadcast_and_multiply(lora_output, multiplier)
        scaled_lora_output = scaled_lora_output.to(org_forwarded.dtype)

        if self.__class__.__name__ == "DoRAModule":
            # ref https://github.com/huggingface/peft/blob/1e6d1d73a0850223b0916052fd8d2382a90eae5a/src/peft/tuners/lora/layer.py#L417
            # x = dropout(x)
            # todo this wont match the dropout applied to the lora
            if isinstance(self.dropout, nn.Dropout) or isinstance(self.dropout, nn.Identity):
                lx = self.dropout(x)
            # normal dropout
            elif self.dropout is not None and self.training:
                lx = torch.nn.functional.dropout(x, p=self.dropout)
            else:
                lx = x
            lora_weight = self.lora_up.weight @ self.lora_down.weight
            # scale it here
            # todo handle our batch split scalers for slider training. For now take the mean of them
            scale = multiplier.mean()
            scaled_lora_weight = lora_weight * scale
            scaled_lora_output = scaled_lora_output + self.apply_dora(lx, scaled_lora_weight).to(org_forwarded.dtype)

        try:
            x = org_forwarded + scaled_lora_output
        except RuntimeError as e:
            print(e)
            print(org_forwarded.size())
            print(scaled_lora_output.size())
            raise e
        return x

    def enable_gradient_checkpointing(self: Module):
        self.is_checkpointing = True

    def disable_gradient_checkpointing(self: Module):
        self.is_checkpointing = False

    def _get_base_qtype(self: Module):
        # the qtype string the base model was quantized with (so we can re-quantize after merging), or None
        network = self.network_ref()
        base_ref = getattr(network, 'base_model_ref', None)
        base = base_ref() if base_ref is not None else None
        return getattr(getattr(base, 'model_config', None), 'qtype', None)

    @torch.no_grad()
    def merge_out(self: Module, merge_out_weight=1.0):
        # make sure it is positive
        merge_out_weight = abs(merge_out_weight)
        # merging out is just merging in the negative of the weight
        self.merge_in(merge_weight=-merge_out_weight)

    @torch.no_grad()
    def merge_in(self: Module, merge_weight=1.0):
        if not self.can_merge_in:
            return
        # get up/down weight
        if self.full_rank:
            up_weight = None
        else:
            up_weight = self.lora_up.weight.clone().float()
        down_weight = self.lora_down.weight.clone().float()

        # a zero delta merges to identity: skip entirely. On quantized bases a
        # "merge" is dequantize -> add -> requantize, which is not lossless (the
        # scales resample), so an untrained module merging zero would still
        # perturb the base weights the first time.
        if self.full_rank:
            if not down_weight.any():
                return
        elif not up_weight.any() or not down_weight.any():
            return

        weight_key = "weight"
        from toolkit.util.quantize import is_quantized_tensor
        om = self.org_module[0]
        org_sd = None
        if not getattr(om, "is_ostris_quantized", False):
            # extract weight from org_module (also dequantizes OstrisLinear, so
            # only fetched on the non-ostris paths that actually use it)
            org_sd = om.state_dict()
            # todo find a way to merge in weights when doing quantized model
            if 'weight._data' in org_sd:
                # quantized weight
                return
        if getattr(om, "is_ostris_quantized", False):
            # fp32 dequant straight from the backend. The bf16 weight property
            # would re-round the reconstruction, and requantizing that resamples
            # every row scale with bf16 error — repeated merge cycles walk the
            # weights (~0.1% output drift per cycle per layer)
            is_ao_quantized = True
            orig_dtype = om.ostris_orig_dtype
            weight = om.ostris_quantizer.dequantize(om)
        else:
            org_weight = om.weight
            is_ao_quantized = is_quantized_tensor(org_weight)
            orig_dtype = org_weight.dtype
            # dequantize torchao weights so the delta can be merged in full precision
            weight = (org_weight.dequantize() if is_ao_quantized else org_weight).float()

        multiplier = merge_weight
        scale = self.scale
        # handle trainable scaler method locon does
        if hasattr(self, 'scalar'):
            scale = scale * self.scalar

        weight_device = weight.device
        if weight.device != down_weight.device:
            weight = weight.to(down_weight.device)
        if isinstance(scale, torch.Tensor) and scale.device != down_weight.device:
            scale = scale.to(down_weight.device)
        # merge weight
        if self.full_rank:
            weight = weight + multiplier * down_weight * scale
        elif len(weight.size()) == 2:
            # linear
            weight = weight + multiplier * (up_weight @ down_weight) * scale
        elif down_weight.size()[2:4] == (1, 1):
            # conv2d 1x1
            weight = (
                    weight
                    + multiplier
                    * (up_weight.squeeze(3).squeeze(2) @ down_weight.squeeze(3).squeeze(2)).unsqueeze(2).unsqueeze(3)
                    * scale
            )
        else:
            # conv2d 3x3
            conved = torch.nn.functional.conv2d(down_weight.permute(1, 0, 2, 3), up_weight).permute(1, 0, 2, 3)
            # print(conved.size(), weight.size(), module.stride, module.padding)
            weight = weight + multiplier * conved * scale

        # write the merged weight back, re-quantizing if the original was torchao quantized so the
        # model stays quantized across continuous merge/reset cycles
        if is_ao_quantized:
            from toolkit.util.quantize import get_torchao_config, requantize_module_weight
            config = get_torchao_config(self._get_base_qtype())
            if config is None and not getattr(self.org_module[0], "is_ostris_quantized", False):
                # ostris-quantized layers re-quantize through their own backend
                # (requantize_module_weight) and need no torchao config
                print_once(f"Warning: merging into quantized layer {getattr(self, 'lora_name', '?')} "
                           f"without a known qtype; it will be left dequantized")
            requantize_module_weight(self.org_module[0], weight.to(weight_device), orig_dtype, config)
        else:
            org_sd[weight_key] = weight.to(weight_device, orig_dtype)
            self.org_module[0].load_state_dict(org_sd)

    def restart_params(self: Module):
        parts = [getattr(self, name, None) for name in ('lora_down', 'lora_up')]
        params = [p for part in parts if part is not None for p in part.parameters()]
        if isinstance(getattr(self, 'scalar', None), torch.nn.Parameter):
            params.append(self.scalar)
        return params

    @torch.no_grad()
    def reset_weights(self: Module):
        params = self.restart_params()
        if not params:
            return []
        if self.full_rank:
            self.lora_down.weight.zero_()
        else:
            torch.nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
            if getattr(self, 'use_scalar', False):
                torch.nn.init.kaiming_uniform_(self.lora_up.weight, a=math.sqrt(5))
                self.scalar.zero_()
            else:
                self.lora_up.weight.zero_()
        for part in (self.lora_down, getattr(self, 'lora_up', None)):
            if getattr(part, 'bias', None) is not None:
                part.bias.zero_()
        return params

    def setup_lorm(self: Module, state_dict: Optional[Dict[str, Any]] = None):
        # LoRM (Low Rank Middle) is a method reduce the number of parameters in a module while keeping the inputs and
        # outputs the same. It is basically a LoRA but with the original module removed

        # if a state dict is passed, use those weights instead of extracting
        # todo load from state dict
        network: Network = self.network_ref()
        lorm_config = network.network_config.lorm_config.get_config_for_module(self.lora_name)

        extract_mode = lorm_config.extract_mode
        extract_mode_param = lorm_config.extract_mode_param
        parameter_threshold = lorm_config.parameter_threshold
        self.extract_weight(
            extract_mode=extract_mode,
            extract_mode_param=extract_mode_param
        )


class ToolkitNetworkMixin:
    def __init__(
            self: Network,
            *args,
            train_text_encoder: Optional[bool] = True,
            train_unet: Optional[bool] = True,
            is_sdxl=False,
            is_v2=False,
            is_ssd=False,
            is_vega=False,
            network_config: Optional[NetworkConfig] = None,
            is_lorm=False,
            **kwargs
    ):
        self.train_text_encoder = train_text_encoder
        self.train_unet = train_unet
        self.is_checkpointing = False
        self._multiplier: float = 1.0
        self.is_active: bool = False
        self.is_sdxl = is_sdxl
        self.is_ssd = is_ssd
        self.is_vega = is_vega
        self.is_v2 = is_v2
        self.is_v1 = not is_v2 and not is_sdxl and not is_ssd and not is_vega
        self.is_merged_in = False
        self.is_lorm = is_lorm
        self.network_config: NetworkConfig = network_config
        self.module_losses: List[torch.Tensor] = []
        self.lorm_train_mode: Literal['local', None] = None
        self.can_merge_in = not is_lorm
        # will prevent optimizer from loading as it will have double states
        self.did_change_weights = False

    def get_keymap(self: Network, force_weight_mapping=False):
        use_weight_mapping = False

        if self.is_ssd:
            keymap_tail = 'ssd'
            use_weight_mapping = True
        elif self.is_vega:
            keymap_tail = 'vega'
            use_weight_mapping = True
        elif self.is_sdxl:
            keymap_tail = 'sdxl'
        elif self.is_v2:
            keymap_tail = 'sd2'
        else:
            keymap_tail = 'sd1'
            # todo double check this
            # use_weight_mapping = True

        if force_weight_mapping:
            use_weight_mapping = True

        # load keymap
        keymap_name = f"stable_diffusion_locon_{keymap_tail}.json"
        if use_weight_mapping:
            keymap_name = f"stable_diffusion_{keymap_tail}.json"

        keymap_path = os.path.join(KEYMAPS_ROOT, keymap_name)

        keymap = None
        # check if file exists
        if os.path.exists(keymap_path):
            with open(keymap_path, 'r') as f:
                keymap = json.load(f)['ldm_diffusers_keymap']

        if use_weight_mapping and keymap is not None:
            # get keymap from weights
            keymap = get_lora_keymap_from_model_keymap(keymap)

        # upgrade keymaps for DoRA
        if self.network_type.lower() == 'dora':
            if keymap is not None:
                new_keymap = {}
                for ldm_key, diffusers_key in keymap.items():
                    ldm_key = ldm_key.replace('.alpha', '.magnitude')
                    # ldm_key = ldm_key.replace('.lora_down.weight', '.lora_down')
                    # ldm_key = ldm_key.replace('.lora_up.weight', '.lora_up')

                    diffusers_key = diffusers_key.replace('.alpha', '.magnitude')
                    # diffusers_key = diffusers_key.replace('.lora_down.weight', '.lora_down')
                    # diffusers_key = diffusers_key.replace('.lora_up.weight', '.lora_up')

                    new_keymap[ldm_key] = diffusers_key

                keymap = new_keymap

        return keymap
    
    def get_state_dict(self: Network, extra_state_dict=None, dtype=torch.float16):
        return self._format_save_weights(self._cpu_save_weights(extra_state_dict, dtype))

    def get_pair_state_dicts(self: Network, dtype):
        """Stage the native tensors once. PEFT alpha scaling and model conversion follow each dtype cast."""
        native = self._cpu_save_weights(None, None)
        if all(value.dtype == dtype for value in native.values()):
            formatted = self._format_save_weights(native)
            return formatted, formatted
        export = OrderedDict((key, value.to(dtype=dtype, copy=True)) for key, value in native.items())
        return self._format_save_weights(native), self._format_save_weights(export)

    def _cpu_save_weights(self: Network, extra_state_dict, dtype):
        keymap = self.get_keymap()

        save_keymap = {}
        if keymap is not None:
            for ldm_key, diffusers_key in keymap.items():
                #  invert them
                save_keymap[diffusers_key] = ldm_key

        state_dict = self.state_dict()
        save_dict = OrderedDict()

        def cpu_weight(value):
            # Preserve the legacy CPU dtype conversion (including device-specific rounding).
            value = value.detach()
            if value.device.type == 'cpu':
                return value.to(dtype=dtype, copy=True, memory_format=torch.contiguous_format)
            return value.to('cpu', memory_format=torch.contiguous_format).to(dtype)

        for key in list(state_dict.keys()):
            v = cpu_weight(state_dict[key])
            save_key = save_keymap[key] if key in save_keymap else key
            save_dict[save_key] = v
            del state_dict[key]

        if extra_state_dict is not None:
            # add extra items to state dict
            for key in list(extra_state_dict.keys()):
                save_dict[key] = cpu_weight(extra_state_dict[key])

        return save_dict

    def _format_save_weights(self: Network, save_dict):
        if self.peft_format:
            # lora_down = lora_A
            # lora_up = lora_B
            # no alpha

            new_save_dict = {}
            for key, value in save_dict.items():
                if key.endswith('.lora_up.weight') and getattr(getattr(self, 'network_config', None), 'respect_alpha', False):
                    alpha_key = key[:-len('lora_up.weight')] + 'alpha'
                    value = value * (float(save_dict[alpha_key]) / value.shape[1])
                # lokr needs alpha
                if key.endswith('.alpha') and self.network_type.lower() != "lokr":
                    continue
                new_key = key
                new_key = new_key.replace('lora_down', 'lora_A')
                new_key = new_key.replace('lora_up', 'lora_B')
                # replace all $$ with .
                new_key = new_key.replace('$$', '.')
                new_save_dict[new_key] = value

            save_dict = new_save_dict
        
                
        if self.network_type.lower() == "lokr" and self.use_old_lokr_format:
            new_save_dict = {}
            for key, value in save_dict.items():
                # lora_transformer_transformer_blocks_7_attn_to_v.lokr_w1 to lycoris_transformer_blocks_7_attn_to_v.lokr_w1
                new_key = key
                new_key = new_key.replace('lora_transformer_', 'lycoris_')
                new_save_dict[new_key] = value

            save_dict = new_save_dict
        
        if self.base_model_ref is not None:
            save_dict = self.base_model_ref().convert_lora_weights_before_save(save_dict)
        for key, value in save_dict.items():
            save_dict[key] = value.contiguous()
        return save_dict

    def save_weights(
            self: Network,
            file, dtype=torch.float16,
            metadata=None,
            extra_state_dict: Optional[OrderedDict] = None,
            *, defer_fold=False,
    ):
        save_dict = self.get_state_dict(extra_state_dict=extra_state_dict, dtype=dtype)
        
        if metadata is not None and len(metadata) == 0:
            metadata = None

        if metadata is None:
            metadata = OrderedDict()
        metadata = add_model_hash_to_meta(save_dict, metadata)
        # let the model handle the saving
        
        previous = previous_source(file) if not defer_fold else None
        if self.base_model_ref is not None and hasattr(self.base_model_ref(), 'save_lora'):
            # call the base model save lora method
            if defer_fold:
                with defer_sibling():
                    return self.base_model_ref().save_lora(save_dict, file, metadata)
            save_dict = self.base_model_ref().save_lora(save_dict, file, metadata)
        elif os.path.splitext(file)[1] == ".safetensors":
            from safetensors.torch import save_file
            save_file(save_dict, file, metadata)
        else:
            torch.save(save_dict, file)
            return
        if defer_fold:
            # A RAWR writer targets a private slot or a temporary export name.
            return save_dict
        write_folded_sibling(file, save_dict, metadata, previous)

    def load_weights(self: Network, file, force_weight_mapping=False):
        # allows us to save and load to and from ldm weights
        keymap = self.get_keymap(force_weight_mapping)
        keymap = {} if keymap is None else keymap

        if isinstance(file, str):
            if self.base_model_ref is not None and hasattr(self.base_model_ref(), 'load_lora'):
                # call the base model load lora method
                weights_sd = self.base_model_ref().load_lora(file)
            else:
                if os.path.splitext(file)[1] == ".safetensors":
                    from safetensors.torch import load_file
                    weights_sd = load_file(file)
                else:
                    weights_sd = torch.load(file, map_location="cpu")
        else:
            # probably a state dict
            weights_sd = file
        
        if self.base_model_ref is not None:
            weights_sd = self.base_model_ref().convert_lora_weights_before_load(weights_sd)

        load_sd = OrderedDict()
        alpha_state = self.state_dict() if getattr(getattr(self, 'network_config', None), 'respect_alpha', False) else None
        for key, value in weights_sd.items():
            load_key = keymap[key] if key in keymap else key
            # replace old double __ with single _
            if self.is_pixart:
                load_key = load_key.replace('__', '_')

            if self.peft_format:
                # lora_down = lora_A
                # lora_up = lora_B
                # no alpha
                if load_key.endswith('.alpha') and self.network_type.lower() != "lokr":
                    continue
                load_key = load_key.replace('lora_A', 'lora_down')
                load_key = load_key.replace('lora_B', 'lora_up')
                # replace all . with $$
                load_key = load_key.replace('.', '$$')
                load_key = load_key.replace('$$lora_down$$', '.lora_down.')
                load_key = load_key.replace('$$lora_up$$', '.lora_up.')
                if alpha_state is not None and load_key.endswith('.lora_up.weight'):
                    alpha_key = load_key[:-len('lora_up.weight')] + 'alpha'
                    scale = float(alpha_state[alpha_key]) / alpha_state[load_key].shape[1]
                    if scale <= 0: raise ValueError('Training alpha must be positive')
                    value = value / scale
                # full weight modules store their delta as `.diff` / `.diff_b` (anchored at the
                # end so this is a no-op for any non-full-weight key)
                if load_key.endswith('$$diff'):
                    load_key = load_key[:-len('$$diff')] + '.diff'
                elif load_key.endswith('$$diff_b'):
                    load_key = load_key[:-len('$$diff_b')] + '.diff_b'
                elif load_key.endswith('$$scalar'):
                    load_key = load_key[:-len('$$scalar')] + '.scalar'

                # patch lokr, not sure why we need to but whatever
                if self.network_type.lower() == "lokr":
                    load_key = load_key.replace('$$lokr_w1', '.lokr_w1')
                    load_key = load_key.replace('$$lokr_w2', '.lokr_w2')
                    if load_key.endswith('$$alpha'):
                        load_key = load_key[:-7] + '.alpha'
            
            if self.network_type.lower() == "lokr":
                # lora_transformer_transformer_blocks_7_attn_to_v.lokr_w1 to lycoris_transformer_blocks_7_attn_to_v.lokr_w1
                load_key = load_key.replace('lycoris_', 'lora_transformer_')

            load_sd[load_key] = value

        # extract extra items from state dict
        current_state_dict = self.state_dict()
        extra_dict = OrderedDict()
        to_delete = []
        for key in list(load_sd.keys()):
            if key not in current_state_dict:
                extra_dict[key] = load_sd[key]
                to_delete.append(key)
            elif "lora_down" in key or "lora_up" in key:
                # handle expanding/shrinking LoRA (linear only)
                if len(load_sd[key].shape) == 2:
                    load_value = load_sd[key]                 # from checkpoint
                    blank_val = current_state_dict[key]       # shape we need in the target model
                    tgt_h, tgt_w = blank_val.shape
                    src_h, src_w = load_value.shape

                    if (src_h, src_w) == (tgt_h, tgt_w):
                        # shapes already match: keep original
                        pass

                    elif "lora_down" in key and src_h < tgt_h:
                        print_once(f"Expanding {key} from {load_value.shape} to {blank_val.shape}")
                        new_val = torch.zeros((tgt_h, tgt_w), device=load_value.device, dtype=load_value.dtype)
                        new_val[:src_h, :src_w] = load_value  # src_w should already match
                        load_sd[key] = new_val
                        self.did_change_weights = True

                    elif "lora_up" in key and src_w < tgt_w:
                        print_once(f"Expanding {key} from {load_value.shape} to {blank_val.shape}")
                        new_val = torch.zeros((tgt_h, tgt_w), device=load_value.device, dtype=load_value.dtype)
                        new_val[:src_h, :src_w] = load_value  # src_h should already match
                        load_sd[key] = new_val
                        self.did_change_weights = True

                    elif "lora_down" in key and src_h > tgt_h:
                        print_once(f"Shrinking {key} from {load_value.shape} to {blank_val.shape}")
                        load_sd[key] = load_value[:tgt_h, :tgt_w]
                        self.did_change_weights = True

                    elif "lora_up" in key and src_w > tgt_w:
                        print_once(f"Shrinking {key} from {load_value.shape} to {blank_val.shape}")
                        load_sd[key] = load_value[:tgt_h, :tgt_w]
                        self.did_change_weights = True

                    else:
                        # unexpected mismatch (e.g., both dims differ in a way that doesn't match lora_up/down semantics)
                        raise ValueError(f"Unhandled LoRA shape change for {key}: src={load_value.shape}, tgt={blank_val.shape}")

        for key in to_delete:
            del load_sd[key]

        print(f"Missing keys: {to_delete}")
        if len(to_delete) > 0 and self.is_v1 and not force_weight_mapping and not (
                len(to_delete) == 1 and 'emb_params' in to_delete):
            print(" Attempting to load with forced keymap")
            return self.load_weights(file, force_weight_mapping=True)

        # The load stays non-strict (pretrained LoRAs load partially by design); resume reads this report and refuses
        # a checkpoint that leaves trainable weights unloaded or carries weights for modules this network lacks
        # (docs/STATE_MACHINES.md, OPUS-PARAM-ID-01). "unexpected" are the saved keys not loaded ("Missing keys" above).
        self.last_load_report = {
            'not_loaded': [name for name, _ in self.named_parameters() if name in current_state_dict
                           and name not in load_sd],
            'unexpected': list(extra_dict.keys()),
        }
        info = self.load_state_dict(load_sd, False)
        if len(extra_dict.keys()) == 0:
            extra_dict = None
        return extra_dict

    @property
    def torch_multiplier(self):
        return self._live_multiplier

    @torch_multiplier.setter
    def torch_multiplier(self, tensor):
        self._live_multiplier = tensor
        self._multiplier_stamp = None
        self._uniform_multiplier_src = None
        self._zero_multiplier = False

    def _refresh_multiplier_flags(self):
        tensor = self._live_multiplier
        stamp = self._multiplier_stamp
        if stamp is not None and tensor is stamp[0] and (stamp[1] is None or tensor._version == stamp[1]):
            return
        version = None if tensor.is_inference() else tensor._version
        # A mutable borrow can change a uniform batch into per-sample strengths or back.
        # Read the device only on a cache miss. Differentiable and unversioned tensors stay live.
        uniform = (_uniform_strength(tensor.detach().tolist())
                   if version is not None and tensor.ndim <= 1 and not tensor.requires_grad else None)
        self._set_multiplier_flags(uniform, uniform == 0., (tensor, version))

    @property
    def _current_multiplier_flags(self):
        if self._live_multiplier is None:
            return b''
        self._refresh_multiplier_flags()
        return self._multiplier_graph_flags

    def _set_multiplier_flags(self, uniform, zero, stamp):
        self._uniform_multiplier = uniform if uniform and math.isfinite(uniform) else None
        self._uniform_multiplier_src = self._live_multiplier
        self._zero_multiplier = zero
        flags = bytearray([zero])
        for module in self.get_all_modules():
            if module.__class__.__name__ == 'LoRAModule' and isinstance(module, ToolkitModuleMixin):
                module._update_rank_scale(self._uniform_multiplier)
                flags.extend((module._fold_rank_scale, module._unit_rank_scale, module._unit_multiplier))
        self._multiplier_graph_flags = bytes(flags)
        self._multiplier_stamp = stamp

    @torch.no_grad()
    def _update_torch_multiplier(self: Network):
        # builds a tensor for fast usage in the forward pass of the network modules
        # without having to set it in every single module every time it changes
        multiplier = self._multiplier
        # get first module
        try:
            modules = self.get_all_modules()
            first_module = modules[0]
        except IndexError:
            raise ValueError("There are not any lora modules in this network. Check your config and try again")
        
        if hasattr(first_module, 'lora_down'):
            device = first_module.lora_down.weight.device
            dtype = first_module.lora_down.weight.dtype
            if hasattr(first_module.lora_down, '_memory_management_device'):
                device = first_module.lora_down._memory_management_device
        elif hasattr(first_module, 'lokr_w1'):
            device = first_module.lokr_w1.device
            dtype = first_module.lokr_w1.dtype
            if hasattr(first_module.lokr_w1, '_memory_management_device'):
                device = first_module.lokr_w1._memory_management_device
        elif hasattr(first_module, 'lokr_w1_a'):
            device = first_module.lokr_w1_a.device
            dtype = first_module.lokr_w1_a.dtype
            if hasattr(first_module.lokr_w1_a, '_memory_management_device'):
                device = first_module.lokr_w1_a._memory_management_device
        elif hasattr(first_module, 'diff'):
            # full weight module
            device = first_module.diff.device
            dtype = first_module.diff.dtype
        else:
            raise ValueError("Unknown module type")
        if hasattr(self, '_memory_manager'):
            # Full norm deltas may be first in module traversal. Their CPU
            # master device is not the network's execution device.
            device = self._memory_manager.process_device
        with torch.no_grad():
            tensor_multiplier = None
            if isinstance(multiplier, int) or isinstance(multiplier, float):
                tensor_multiplier = torch.tensor((multiplier,)).to(device, dtype=dtype, non_blocking=True)
            elif isinstance(multiplier, list):
                tensor_multiplier = torch.tensor(multiplier).to(device, dtype=dtype, non_blocking=True)
            elif isinstance(multiplier, torch.Tensor):
                tensor_multiplier = multiplier.clone().detach().to(device, dtype=dtype)

            # Keep our own tensor versioned even when configured inside inference_mode.
            with torch.inference_mode(False):
                live_multiplier = tensor_multiplier.detach().clone()
            self.torch_multiplier = live_multiplier
            # The trainer supplies [strength] * batch_size. Seed the cache from those
            # host values so its first forward also avoids a device synchronization.
            uniform = _uniform_strength(multiplier)
            zero = uniform == 0. or multiplier is False
            self._set_multiplier_flags(uniform, zero, (live_multiplier, live_multiplier._version))

    @property
    def multiplier(self) -> Union[float, List[float], List[List[float]]]:
        return self._multiplier

    def _capture_multiplier(self):
        # Keep the exact previous device object and cached flags. Rebuilding them
        # in a rollback could hit the same allocation/conversion failure again.
        missing = object()
        previous = {key: getattr(self, key, missing) for key in
                    ('_multiplier', '_live_multiplier', '_uniform_multiplier', '_uniform_multiplier_src',
                     '_zero_multiplier', '_multiplier_stamp', '_multiplier_graph_flags')}
        flags = [(module, {key: getattr(module, key, missing) for key in
                           ('_fold_rank_scale', '_unit_rank_scale', '_unit_multiplier')})
                 for module in self.get_all_modules() if isinstance(module, ToolkitModuleMixin)]
        def restore_attr(owner, key, old):
            if old is not missing:
                setattr(owner, key, old)
            elif hasattr(owner, key):
                delattr(owner, key)

        def restore():
            from toolkit.sampling_state import settle
            settle(partial(restore_attr, owner, key, old)
                   for owner, attrs in [(self, previous), *flags] for key, old in attrs.items())
        return restore

    @multiplier.setter
    def multiplier(self, value: Union[float, List[float], List[List[float]]]):
        if not isinstance(value, torch.Tensor) and not isinstance(self._multiplier, torch.Tensor) and self._multiplier == value:
            return
        restore = self._capture_multiplier()
        try:
            self._multiplier = copy.deepcopy(value) if isinstance(value, list) else value
            self._update_torch_multiplier()
        except BaseException as primary:
            try:
                restore()
            except BaseException as rollback:
                primary.add_note(f'Could not restore multiplier cache: {rollback!r}')
            raise

    # called when the context manager is entered
    # ie: with network:
    def __enter__(self: Network):
        self.is_active = True

    def __exit__(self: Network, exc_type, exc_value, tb):
        self.is_active = False

    def force_to(self: Network, device, dtype):
        self.to(device, dtype)
        loras = []
        if hasattr(self, 'unet_loras'):
            loras += self.unet_loras
        if hasattr(self, 'text_encoder_loras'):
            loras += self.text_encoder_loras
        for lora in loras:
            lora.to(device, dtype)

    def get_all_modules(self: Network) -> List[Module]:
        loras = []
        if hasattr(self, 'unet_loras'):
            loras += self.unet_loras
        if hasattr(self, 'text_encoder_loras'):
            loras += self.text_encoder_loras
        return loras

    def _update_checkpointing(self: Network):
        for module in self.get_all_modules():
            if self.is_checkpointing:
                module.enable_gradient_checkpointing()
            else:
                module.disable_gradient_checkpointing()

    def enable_gradient_checkpointing(self: Network):
        # not supported
        self.is_checkpointing = True
        self._update_checkpointing()

    def disable_gradient_checkpointing(self: Network):
        # not supported
        self.is_checkpointing = False
        self._update_checkpointing()
    
    def restart_params(self: Network):
        return [p for module in self.get_all_modules() for p in module.restart_params()]

    def reset_weights(self: Network):
        # returns the params that started over (see restart_params)
        restarted = []
        for module in self.get_all_modules():
            restarted.extend(module.reset_weights() or [])
        return restarted

    def merge_in(self, merge_weight=1.0):
        if self.network_type.lower() == 'dora':
            return
        self.is_merged_in = True
        for module in self.get_all_modules():
            module.merge_in(merge_weight)

    def merge_out(self: Network, merge_weight=1.0):
        if not self.is_merged_in:
            return
        self.is_merged_in = False
        for module in self.get_all_modules():
            module.merge_out(merge_weight)

    def extract_weight(
            self: Network,
            extract_mode: ExtractMode = "existing",
            extract_mode_param: Union[int, float] = None,
    ):
        if extract_mode_param is None:
            raise ValueError("extract_mode_param must be set")
        for module in tqdm(self.get_all_modules(), desc="Extracting weights"):
            module.extract_weight(
                extract_mode=extract_mode,
                extract_mode_param=extract_mode_param
            )

    def setup_lorm(self: Network, state_dict: Optional[Dict[str, Any]] = None):
        for module in tqdm(self.get_all_modules(), desc="Extracting LoRM"):
            module.setup_lorm(state_dict=state_dict)

    def calculate_lorem_parameter_reduction(self):
        params_reduced = 0
        for module in self.get_all_modules():
            num_orig_module_params = count_parameters(module.org_module[0])
            num_lorem_params = count_parameters(module.lora_down) + count_parameters(module.lora_up)
            params_reduced += (num_orig_module_params - num_lorem_params)

        return params_reduced
