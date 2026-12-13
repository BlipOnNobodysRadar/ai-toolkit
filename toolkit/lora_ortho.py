"""RL-003 training-time orthogonal LoRA regularisation. Default off: nothing here runs unless
``train.ortho_self_weight`` or ``train.ortho_bank_weight`` is positive (docs/LORA_GEOMETRY.md).

Self-orthogonality of the row-normalised ``lora_down`` (A) factors:

    L_self = 1/|M| * sum_l 1/r_l * || Â_l Â_l^T - I_{r_l} ||_F^2,     Â_l = A_l / max(||row||, eps)

Cross-LoRA bank orthogonality against a frozen bank of ``.safetensors`` LoRAs:

    L_bank = 1/|M_matched| * sum_l 1/r_l * || Â_l V_l^T ||_F^2

where ``V_l`` (k_l x d_in, orthonormal rows) spans the bank's input subspace of module ``l``: the right-singular space
of the stacked bank updates s_k B_k A_k (``ortho_bank_basis: delta``, the default; s_k = alpha_k / r_k times the saved
LyCORIS ``.scalar`` when present, LyCORIS CP ``lora_mid`` kernels folded into A_k) or the row space of the stacked
row-normalised A_k (``down``), truncated at ``ortho_bank_energy`` of the spectrum. Both are invariant to the factor
rescaling (c A_k, B_k / c) of any bank adapter; an all-zero bank module spans nothing and is not a match.

Both terms depend on the LoRA weights only. The trainer adds their gradient ONCE per optimizer step, after the data
backward of the whole accumulation window has finished and the offloaded gradient transfers are joined
(``OrthoRegularizer.apply_gradient``: ``torch.autograd.grad`` of the penalty, added to each ``lora_down``'s pending
gradient, scaled like the data gradient under AMP). The penalty therefore never shares an autograd leaf accumulation
with an in-flight device-to-host gradient copy, enters each step exactly once whatever the accumulation mode (fixed K,
whole-epoch, ``single_item_batching``), and casts no microbatch vote for RL-010.
Conv2d ``A`` is flattened to ``(r, in*kh*kw)``. A is Kaiming-initialised, so the normalisation is well conditioned from
step 0; a row below ``EPS`` (1e-6) in norm is divided by EPS instead, which bounds every row's gradient by O(1/EPS)
(an exactly zero row has gradient 0). Modules may live on any device (layer offloading keeps them on the CPU): each
term is computed where its weight lives and only the scalar moves to the loss device.

Module names are matched after canonicalisation: Kohya ``lora_unet_a_b``, Diffusers/PEFT ``unet.a.b``, live PEFT
``unet$$a$$b`` and ai-toolkit ``lora_name`` spellings agree, and SDXL UNet names are mapped to the checkpoint layout
(``down_blocks.1.attentions.0`` == ``input_blocks.4.1``) so ComfyUI/Kohya-LDM banks match a Diffusers-named network.
"""
import math
import os
import re
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-6
BASES = ("down", "delta")

_FACTOR_KEY = re.compile(
    r"(.+?)(\.(?:lora_A|lora_B|lora_down|lora_up|lora_mid)(?:\.[^.]+)?"
    r"|(?:\.lora|_lora|\.lora_linear_layer)\.(?:down|up))\.weight"
)
_PREFIXES = (
    ("lora_unet_", "unet"), ("lora_te1_", "te1"), ("lora_te2_", "te2"), ("lora_te3_", "te3"), ("lora_te_", "te1"),
    ("lora_transformer_", "transformer"), ("lora_dit_", "transformer"),
    ("model.diffusion_model.", "unet"), ("diffusion_model.", "transformer"), ("unet.", "unet"),
    ("text_encoder_2.", "te2"), ("text_encoder_3.", "te3"), ("text_encoder.", "te1"),
    ("te1.", "te1"), ("te2.", "te2"), ("transformer.", "transformer"), ("dit.", "transformer"),
)

# SDXL UNet: Diffusers module -> checkpoint (ComfyUI / Kohya-LDM) module. Ported from rl010-lora-soup
# (src/lora_soup_lab.py: RESNET, UNET_ROOTS, _ldm_unet) so both tools canonicalise a module the same way.
_RESNET = {
    "norm1": "in_layers.0", "conv1": "in_layers.2", "norm2": "out_layers.0",
    "conv2": "out_layers.3", "time_emb_proj": "emb_layers.1", "conv_shortcut": "skip_connection",
}
_UNET_ROOTS = {
    "conv_in": "input_blocks.0.0", "conv_out": "out.2", "conv_norm_out": "out.0",
    "time_embedding.linear_1": "time_embed.0", "time_embedding.linear_2": "time_embed.2",
    "add_embedding.linear_1": "label_emb.0.0", "add_embedding.linear_2": "label_emb.0.2",
}
_FLAT_UNET_ROOTS = {name.replace(".", "_"): target for name, target in _UNET_ROOTS.items()}


def sdxl_ldm_unet(module: str) -> str:
    """Translate a Diffusers SDXL UNet module (dotted ``down_blocks.1.attentions.0.x`` or flattened
    ``down_blocks_1_attentions_0_x``) to the SDXL checkpoint layout (``input_blocks.4.1.x``). Names already in the
    checkpoint layout, and anything else, pass through unchanged."""
    if module in _FLAT_UNET_ROOTS:
        return _FLAT_UNET_ROOTS[module]
    flat = re.fullmatch(r"((?:down|up)_blocks)_(\d+)_(\w+?)_(\d+)_(.+)", module)
    if flat:
        module = ".".join(flat.groups())
    flat = re.fullmatch(r"(mid_block)_(resnets|attentions)_(\d+)_(.+)", module)
    if flat:
        module = ".".join(flat.groups())
    if module in _UNET_ROOTS:
        return _UNET_ROOTS[module]
    match = re.fullmatch(r"(down|up)_blocks\.([0-2])\.(\w+)\.(\d+)\.(.+)", module)
    if match:
        direction, block, kind, index, tail = match.groups()
        block, index = int(block), int(index)
        if kind == "downsamplers" and direction == "down" and block < 2 and index == 0 and tail == "conv":
            return f"input_blocks.{3 * (block + 1)}.0.op"
        if kind == "upsamplers" and direction == "up" and block < 2 and index == 0 and tail == "conv":
            return f"output_blocks.{3 * block + 2}.2.conv"
        count = 2 if direction == "down" else 3
        if kind in ("resnets", "attentions") and index < count:
            root = f"input_blocks.{3 * block + index + 1}" if direction == "down" else f"output_blocks.{3 * block + index}"
            if kind == "attentions":
                return f"{root}.1.{tail}"
            head, dot, rest = tail.partition(".")
            return f"{root}.0.{_RESNET.get(head, head)}{dot}{rest}"
    match = re.fullmatch(r"mid_block\.(resnets|attentions)\.([01])\.(.+)", module)
    if match:
        kind, index, tail = match.groups()
        if kind == "attentions" and index == "0":
            return f"middle_block.1.{tail}"
        if kind == "resnets":
            head, dot, rest = tail.partition(".")
            return f"middle_block.{2 * int(index)}.{_RESNET.get(head, head)}{dot}{rest}"
    return module


_SDXL_UNET_HEADS = (
    "input_blocks.", "middle_block.", "output_blocks.", "time_embed.", "label_emb.", "out.",
    "down_blocks.", "mid_block.", "up_blocks.", "conv_in", "conv_out", "conv_norm_out",
    "time_embedding.", "add_embedding.",
)


def _is_unet_module(module: str) -> bool:
    return module.startswith(_SDXL_UNET_HEADS) or module in _FLAT_UNET_ROOTS or sdxl_ldm_unet(module) != module


def canonical_module_name(name: str) -> str:
    """One spelling for a module across Kohya (``lora_unet_a_b``), Diffusers/PEFT (``unet.a.b``), ComfyUI
    (``diffusion_model.input_blocks...`` / ``model.diffusion_model...``), live PEFT-format networks (``unet$$a$$b``)
    and ai-toolkit ``lora_name`` conventions: ``component:flat_module``. UNet modules are spelled in the SDXL
    checkpoint layout (``sdxl_ldm_unet``). Unknown prefixes keep the flattened name."""
    name = name.replace("$$", ".").removeprefix("base_model.model.").replace(".processor.", ".")
    for leader, component in _PREFIXES:
        if name.startswith(leader):
            module = name[len(leader):]
            if leader == "diffusion_model." and _is_unet_module(module):
                component = "unet"
            if component == "unet":
                module = sdxl_ldm_unet(module)
            return f"{component}:{module.replace('.', '_')}"
    return name.replace(".", "_")


def _effective_down(module: torch.nn.Module) -> torch.Tensor:
    """Effective 2D (r, d_in) down factor of a live LoRA module, folding LyCORIS CP ``lora_mid`` when present."""
    down = module.lora_down.weight.flatten(1)
    mid = getattr(module, "lora_mid", None)
    if mid is not None and getattr(mid, "weight", None) is not None:
        mw = mid.weight
        if mw.ndim == 4 and tuple(mw.shape[:2]) == (down.shape[0], down.shape[0]):
            return torch.einsum("abhw,bi->aihw", mw.float(), down.float()).flatten(1)
    return down


def _module_down_params(module: torch.nn.Module) -> List[torch.Tensor]:
    """Differentiable parameter(s) contributing to ``_effective_down(module)``."""
    params = [module.lora_down.weight]
    mid = getattr(module, "lora_mid", None)
    if mid is not None and getattr(mid, "weight", None) is not None:
        mw = mid.weight
        if mw.ndim == 4 and tuple(mw.shape[:2]) == (module.lora_down.weight.shape[0], module.lora_down.weight.shape[0]):
            params.append(mw)
    return params


def lora_down_modules(network) -> List[torch.nn.Module]:
    """The network's low-rank modules with Linear/Conv2d ``lora_down`` and ``lora_up`` factors (full-rank and
    non-LoRA modules are skipped)."""
    modules = []
    for module in network.get_all_modules():
        down, up = getattr(module, "lora_down", None), getattr(module, "lora_up", None)
        if getattr(module, "full_rank", False) or down is None or up is None:
            continue
        if not isinstance(down, (torch.nn.Linear, torch.nn.Conv2d)) or not isinstance(up, (torch.nn.Linear, torch.nn.Conv2d)):
            continue
        modules.append(module)
    return modules


def self_ortho_loss(downs: Sequence[torch.Tensor], device) -> torch.Tensor:
    """Mean over modules of 1/r || Â Â^T - I ||_F^2, batched per (shape, device)."""
    if not downs:
        raise ValueError("self-orthogonality needs at least one lora_down weight")
    groups: Dict[Tuple[torch.Size, torch.device], List[torch.Tensor]] = {}
    for weight in downs:
        flat = weight.flatten(1)
        groups.setdefault((flat.shape, flat.device), []).append(flat)
    total = torch.zeros((), device=device, dtype=torch.float32)
    for (shape, _), flats in groups.items():
        stacked = torch.stack(flats).float()                      # (n, r, d)
        unit = F.normalize(stacked, dim=-1, eps=EPS)
        gram = torch.bmm(unit, unit.transpose(1, 2))              # (n, r, r)
        eye = torch.eye(shape[0], device=gram.device, dtype=gram.dtype)
        total = total + ((gram - eye).square().sum(dim=(1, 2)) / shape[0]).sum().to(device)
    return total / len(downs)


def bank_ortho_loss(pairs: Sequence[Tuple[torch.Tensor, torch.Tensor]], device) -> torch.Tensor:
    """Mean over matched modules of 1/r || Â V^T ||_F^2 (V: orthonormal rows on the weight's device)."""
    if not pairs:
        raise ValueError("bank orthogonality needs at least one matched module")
    total = torch.zeros((), device=device, dtype=torch.float32)
    for weight, basis in pairs:
        flat = weight.flatten(1).float()
        unit = F.normalize(flat, dim=-1, eps=EPS)
        total = total + ((unit @ basis.T).square().sum() / flat.shape[0]).to(device)
    return total / len(pairs)


# ----------------------------------------------------------------------------- bank loading


def parse_bank_file(path: str) -> Dict[str, dict]:
    """``canonical name -> {'down': (r, d_in) fp32, 'up': (d_out, r) fp32 or None, 'alpha': float or None,
    'scalar': float or None, 'prefix': str}``. A LyCORIS CP ``lora_mid`` (r, r, kh, kw) kernel is folded into the
    1x1 down factor, giving the two-factor form ``up @ down_eff`` with ``down_eff`` (r, in*kh*kw). Non-factor tensors
    (norms, embeddings) are ignored; a module missing its down factor is skipped."""
    from safetensors import safe_open
    pairs: Dict[str, dict] = {}
    alphas: Dict[str, float] = {}
    scalars: Dict[str, float] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            match = _FACTOR_KEY.fullmatch(key)
            if match:
                prefix, suffix = match.groups()
                if suffix in ("_lora.down", "_lora.up") and prefix.endswith(".to_out"):
                    prefix += ".0"
                if suffix.startswith(".lora_mid"):
                    side = "mid"
                elif suffix.startswith((".lora_A", ".lora_down")) or suffix.endswith(".down"):
                    side = "down"
                else:
                    side = "up"
                tensor = handle.get_tensor(key)
                if not tensor.is_floating_point() or tensor.ndim not in (2, 4):
                    continue
                if side == "up" and tensor.ndim == 4 and tuple(tensor.shape[2:]) != (1, 1):
                    continue  # non-1x1 up kernels have no (d_out, r) factor form
                if side == "mid" and tensor.ndim != 4:
                    continue
                pairs.setdefault(prefix, {})[side] = tensor.float() if side == "mid" else tensor.float().flatten(1)
            elif key.endswith(".alpha"):
                value = handle.get_tensor(key)
                if value.numel() == 1:
                    alphas[key[:-len(".alpha")]] = float(value.float().item())
            elif key.endswith(".scalar"):
                value = handle.get_tensor(key)
                if value.numel() == 1:
                    scalars[key[:-len(".scalar")]] = float(value.float().item())
    bank = {}
    for prefix, sides in pairs.items():
        if "down" not in sides:
            continue
        down, up, mid = sides["down"], sides.get("up"), sides.get("mid")
        rank = down.shape[0]
        if mid is not None:
            if tuple(mid.shape[:2]) != (rank, rank):
                continue  # not a CP kernel of this module's rank
            # W = up o mid o down: down_eff[a, (i, h, w)] = sum_b mid[a, b, h, w] down[b, i]
            down = torch.einsum("abhw,bi->aihw", mid, down).flatten(1)
        if up is not None and up.shape[1] != rank:
            up = None
        bank[canonical_module_name(prefix)] = {"down": down, "up": up, "alpha": alphas.get(prefix),
                                               "scalar": scalars.get(prefix), "prefix": prefix}
    return bank


def load_bank(paths: Sequence[str]) -> Dict[str, List[dict]]:
    """Merge bank files: ``canonical name -> [entry per file that has the module]``."""
    bank: Dict[str, List[dict]] = {}
    for path in paths:
        entries = parse_bank_file(path)
        if not entries:
            raise ValueError(f"ortho bank file has no LoRA factors: {path}")
        for key, entry in entries.items():
            bank.setdefault(key, []).append(entry)
    return bank


def entry_scale(entry: dict) -> float:
    """s_k of a bank adapter's update s_k B_k A_k: alpha / rank (1 without alpha) times the saved LyCORIS scalar."""
    scale = 1.0 if entry.get("alpha") is None else float(entry["alpha"]) / entry["down"].shape[0]
    if entry.get("scalar") is not None:
        scale *= float(entry["scalar"])
    return scale


def bank_basis(entries: Sequence[dict], energy: float = 0.99, basis: str = "delta", tol: float = 1e-4) -> torch.Tensor:
    """Orthonormal rows (k x d_in, float32, CPU) spanning the bank's input subspace of one module; 0 rows when the
    bank's update of the module is identically zero (``from_config`` then treats the module as unmatched).

    ``delta``: right-singular vectors of the stacked updates s_k B_k A_k, computed without the dense product as SVD of
    C^{1/2} R with R = [A_1; ...], C = blockdiag(s_k^2 B_k^T B_k) (same right-singular vectors and singular values as
    the stacked dense updates). ``down``: right-singular vectors of the stacked row-normalised A_k (zero rows dropped).
    Both are unchanged by rescaling any adapter's factors (c A_k, B_k / c). Directions below ``tol * s_max`` are
    dropped; the smallest count reaching ``energy`` of sum(s^2) is kept (at least one).
    """
    if basis not in BASES:
        raise ValueError(f"ortho_bank_basis must be one of {BASES}")
    rows = [entry["down"] for entry in entries]
    if len({r.shape[1] for r in rows}) != 1:
        raise ValueError("bank modules for one target module have different input dimensions")
    stacked = torch.cat(rows).double()
    noise_floor = 0.0
    if basis == "delta":
        # Thin QR per bank entry: s_k R_B A_k has identical singular values and right-singular vectors as s_k B_k A_k
        # without squaring the condition number in B^T B, and gives an exact float64 cancellation floor.
        eps64 = float(torch.finfo(torch.float64).eps)
        projected = []
        factor_scale = 0.0
        for entry in entries:
            a, b = entry["down"].double(), entry["up"]
            if b is None:
                raise ValueError("ortho_bank_basis delta needs the up factor of every bank module")
            bd = b.double()
            scale = entry_scale(entry)
            if scale == 0.0 or not torch.count_nonzero(bd) or not torch.count_nonzero(a):
                continue
            factor_scale += abs(scale) * float(torch.linalg.norm(bd).item()) * float(torch.linalg.norm(a).item())
            _, rb = torch.linalg.qr(bd, mode="reduced")
            projected.append((rb @ a) * scale)
        if not projected:
            return torch.zeros(0, stacked.shape[1], dtype=torch.float32)
        stacked = torch.cat(projected, dim=0)
        noise_floor = 64.0 * eps64 * factor_scale
    else:
        norms = stacked.norm(dim=-1, keepdim=True)
        stacked = torch.where(norms > 0, stacked / norms.clamp_min(torch.finfo(stacked.dtype).tiny),
                              torch.zeros_like(stacked))
    if not torch.count_nonzero(stacked):
        return torch.zeros(0, stacked.shape[1], dtype=torch.float32)
    _, s, vh = torch.linalg.svd(stacked, full_matrices=False)
    if s.numel() == 0 or float(s[0].item()) <= noise_floor:
        return torch.zeros(0, stacked.shape[1], dtype=torch.float32)
    squares = s.square()
    cumulative = squares.cumsum(0) / squares.sum()
    by_energy = int(torch.searchsorted(cumulative, torch.tensor(energy, dtype=cumulative.dtype)).item()) + 1
    by_tol = int((s > max(tol * float(s[0].item()), noise_floor)).sum().item())
    k = max(1, min(by_energy, by_tol, s.numel()))
    return vh[:k].float().contiguous()


# ----------------------------------------------------------------------------- regulariser


class OrthoRegularizer:
    """Holds the module list, the weights and the (lazily device-placed) bank bases; ``penalty`` is one scalar."""

    def __init__(self, modules: Sequence[torch.nn.Module], self_weight: float, bank_weight: float,
                 bank_bases: Optional[Dict[int, torch.Tensor]] = None):
        if not modules:
            raise ValueError("ortho regularisation needs at least one LoRA module")
        if self_weight < 0 or bank_weight < 0 or not (math.isfinite(self_weight) and math.isfinite(bank_weight)):
            raise ValueError("ortho weights must be finite and nonnegative")
        if bank_weight > 0 and not bank_bases:
            raise ValueError("ortho_bank_weight > 0 needs matched bank bases")
        for index, basis in (bank_bases or {}).items():
            if basis.ndim != 2 or basis.shape[0] == 0 or not torch.count_nonzero(basis):
                raise ValueError(f"ortho bank basis for module {index} spans nothing (all-zero bank module); it is "
                                 f"not a match and cannot be regularised against")
        self.modules = list(modules)
        self.self_weight = float(self_weight)
        self.bank_weight = float(bank_weight)
        self.bank_bases = dict(bank_bases or {})
        self._placed: Dict[int, torch.Tensor] = {}

    def _basis_on(self, index: int, device) -> torch.Tensor:
        placed = self._placed.get(index)
        if placed is None or placed.device != device:
            placed = self.bank_bases[index].to(device)
            self._placed[index] = placed
        return placed

    def penalty(self, device=None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """(weighted scalar on ``device``, logs) for the current LoRA weights."""
        downs = [_effective_down(module) for module in self.modules]
        if device is None:
            device = downs[0].device
        logs = {}
        total = torch.zeros((), device=device, dtype=torch.float32)
        if self.self_weight > 0:
            value = self_ortho_loss(downs, device)
            logs["loss/ortho_self"] = value.detach()
            total = total + self.self_weight * value
        if self.bank_weight > 0:
            pairs = [(downs[i], self._basis_on(i, downs[i].device)) for i in sorted(self.bank_bases)]
            value = bank_ortho_loss(pairs, device)
            logs["loss/ortho_bank"] = value.detach()
            total = total + self.bank_weight * value
        return total, logs

    def apply_gradient(self, device=None, scale: float = 1.0) -> Dict[str, torch.Tensor]:
        """Add ``scale * d(penalty)/d(param)`` to every active module's pending gradient; returns the logs.

        Call once per optimizer step after the window's data backward has finished and the offloaded gradient
        transfers are joined (``SDTrainer.hook_train_loop``). Differentiates module-by-module so peak memory stays
        O(1 module) even at high ranks/module counts while producing identical gradients and logs to ``penalty()``.
        Only parameters with ``requires_grad=True`` are differentiated (safe under Adafactor
        ``do_paramiter_swapping`` and partially frozen adapters)."""
        if not (math.isfinite(scale) and scale > 0):
            raise ValueError("ortho gradient scale must be finite and positive")
        if self.self_weight == 0 and self.bank_weight == 0:
            return {}
        log_device = device if device is not None else self.modules[0].lora_down.weight.device
        n_mods = len(self.modules)
        n_bank = len(self.bank_bases)
        self_sum = torch.zeros((), device=log_device, dtype=torch.float32)
        bank_sum = torch.zeros((), device=log_device, dtype=torch.float32)
        eyes: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}

        for index, module in enumerate(self.modules):
            mod_params: List[torch.Tensor] = []
            seen = set()
            for p in _module_down_params(module):
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    mod_params.append(p)

            if not mod_params:
                with torch.no_grad():
                    flat = _effective_down(module).flatten(1).float()
                    unit = F.normalize(flat, dim=-1, eps=EPS)
                    if self.self_weight > 0:
                        r = flat.shape[0]
                        eye = eyes.setdefault((r, unit.device, unit.dtype),
                                              torch.eye(r, device=unit.device, dtype=unit.dtype))
                        stacked_unit = unit.unsqueeze(0)
                        gram = torch.bmm(stacked_unit, stacked_unit.transpose(1, 2))
                        self_sum = self_sum + ((gram - eye).square().sum(dim=(1, 2)) / r).sum().to(log_device)
                    if self.bank_weight > 0 and index in self.bank_bases:
                        basis = self._basis_on(index, unit.device)
                        bank_sum = bank_sum + ((unit @ basis.T).square().sum() / flat.shape[0]).to(log_device)
                continue

            flat = _effective_down(module).flatten(1).float()
            unit = F.normalize(flat, dim=-1, eps=EPS)
            mod_loss = None
            if self.self_weight > 0:
                r = flat.shape[0]
                eye = eyes.setdefault((r, unit.device, unit.dtype),
                                      torch.eye(r, device=unit.device, dtype=unit.dtype))
                stacked_unit = unit.unsqueeze(0)
                gram = torch.bmm(stacked_unit, stacked_unit.transpose(1, 2))
                s_val = ((gram - eye).square().sum(dim=(1, 2)) / r).sum()
                self_sum = self_sum + s_val.detach().to(log_device)
                term = (self.self_weight / n_mods) * s_val
                mod_loss = term
            if self.bank_weight > 0 and index in self.bank_bases:
                basis = self._basis_on(index, unit.device)
                b_val = (unit @ basis.T).square().sum() / flat.shape[0]
                bank_sum = bank_sum + b_val.detach().to(log_device)
                term = (self.bank_weight / n_bank) * b_val
                mod_loss = term if mod_loss is None else mod_loss + term

            if mod_loss is not None and mod_loss.requires_grad:
                grads = torch.autograd.grad(mod_loss, mod_params, allow_unused=True)
                with torch.no_grad():
                    for weight, grad in zip(mod_params, grads):
                        if grad is None:
                            continue
                        if scale != 1.0:
                            grad = grad * scale
                        grad = grad.to(dtype=weight.dtype)
                        if weight.grad is None:
                            weight.grad = grad.contiguous()
                        else:
                            weight.grad.add_(grad)

        logs: Dict[str, torch.Tensor] = {}
        if self.self_weight > 0:
            logs["loss/ortho_self"] = self_sum / n_mods
        if self.bank_weight > 0:
            logs["loss/ortho_bank"] = bank_sum / n_bank
        return logs

    def self_orthogonality(self) -> float:
        """Unweighted L_self for the current weights (monitoring/tests)."""
        with torch.no_grad():
            return self_ortho_loss([_effective_down(m) for m in self.modules], "cpu").item()

    def bank_overlap(self) -> Optional[float]:
        """Unweighted L_bank for the current weights, or None without a bank."""
        if not self.bank_bases:
            return None
        with torch.no_grad():
            downs = [_effective_down(m) for m in self.modules]
            return bank_ortho_loss([(downs[i], self._basis_on(i, downs[i].device)) for i in sorted(self.bank_bases)],
                                   "cpu").item()


def validate_config(train_config) -> None:
    """Config-time checks (also run by TrainConfig): finite nonnegative weights, bank paths present and readable."""
    self_weight, bank_weight = train_config.ortho_self_weight, train_config.ortho_bank_weight
    for name, value in (("ortho_self_weight", self_weight), ("ortho_bank_weight", bank_weight)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    paths = train_config.ortho_bank_paths
    if isinstance(paths, str):
        paths = [paths]
    if not isinstance(paths, (list, tuple)) or not all(isinstance(p, str) and p for p in paths):
        raise ValueError("ortho_bank_paths must be a list of .safetensors paths")
    train_config.ortho_bank_paths = list(paths)
    if bank_weight > 0 and not paths:
        raise ValueError("ortho_bank_weight > 0 needs ortho_bank_paths")
    if paths and bank_weight == 0:
        raise ValueError("ortho_bank_paths given but ortho_bank_weight is 0; set a weight or remove the paths")
    for path in paths:
        if not os.path.isfile(path):
            raise ValueError(f"ortho bank file not found: {path}")
    energy = train_config.ortho_bank_energy
    if isinstance(energy, bool) or not isinstance(energy, (int, float)) or not (0.0 < energy <= 1.0):
        raise ValueError("ortho_bank_energy must be in (0, 1]")
    if train_config.ortho_bank_basis not in BASES:
        raise ValueError(f"ortho_bank_basis must be one of {BASES}")


def enabled(train_config) -> bool:
    return float(getattr(train_config, "ortho_self_weight", 0.0) or 0.0) > 0 or \
        float(getattr(train_config, "ortho_bank_weight", 0.0) or 0.0) > 0


def check_optimizer_support(train_config, steps_in_backward) -> None:
    """Startup refusal: the penalty gradient is added after the window's data backward, which a fused
    backward-stepping optimizer has already consumed inside backward."""
    if not enabled(train_config):
        return
    if steps_in_backward:
        raise ValueError(f"ortho regularisation adds its penalty gradient after the window's data backward, but "
                         f"optimizer '{getattr(train_config, 'optimizer', '?')}' updates parameters inside backward "
                         f"(fused). Use an unfused optimizer (e.g. optimizer_params fused: false).")


def from_config(train_config, network) -> Optional[OrthoRegularizer]:
    """Build the regulariser at trainer startup (CPU work only), or None when both weights are 0."""
    validate_config(train_config)
    self_weight, bank_weight = float(train_config.ortho_self_weight), float(train_config.ortho_bank_weight)
    if self_weight == 0 and bank_weight == 0:
        return None
    if network is None:
        raise ValueError("ortho regularisation needs a LoRA network (network.type lora); none is configured")
    modules = lora_down_modules(network)
    if not modules:
        raise ValueError("ortho regularisation found no LoRA modules with lora_down/lora_up factors")
    bases: Dict[int, torch.Tensor] = {}
    if bank_weight > 0:
        bank = load_bank(train_config.ortho_bank_paths)
        names = [canonical_module_name(module.lora_name) for module in modules]
        zero_span = []
        for index, (module, name) in enumerate(zip(modules, names)):
            entries = bank.get(name)
            if not entries:
                continue
            basis = bank_basis(entries, train_config.ortho_bank_energy, train_config.ortho_bank_basis)
            with torch.no_grad():
                d_in = _effective_down(module).shape[1]
            if basis.shape[1] != d_in:
                raise ValueError(f"ortho bank module {module.lora_name} has input dim {basis.shape[1]}, the network "
                                 f"has {d_in}; the bank was trained for a different model or layout")
            if basis.shape[0] == 0:
                zero_span.append(module.lora_name)  # the bank's update of this module is identically zero: no match
                continue
            bases[index] = basis
        sample_net = ", ".join(names[:3])
        sample_bank = ", ".join(list(bank)[:3])
        if not bases:
            detail = (f"; {len(zero_span)} matched by name but their bank factors are all zero" if zero_span else "")
            raise ValueError(f"ortho_bank_weight > 0 but none of the {len(modules)} LoRA modules match the "
                             f"{len(bank)} bank modules{detail} (network e.g. {sample_net}; bank e.g. {sample_bank})")
        if len(bases) < len(modules):
            detail = (f" ({len(zero_span)} of them matched by name with all-zero bank factors)" if zero_span else "")
            warnings.warn(f"ortho bank matches {len(bases)} of the network's {len(modules)} LoRA modules; the other "
                          f"{len(modules) - len(bases)} are not regularised against the bank{detail}. Network e.g. "
                          f"{sample_net}; bank e.g. {sample_bank}", RuntimeWarning, stacklevel=2)
        unused = [key for key in bank if key not in set(names)]
        if unused:
            warnings.warn(f"{len(unused)} of the {len(bank)} ortho bank modules match no network module (e.g. "
                          f"{', '.join(unused[:3])}); the bank may cover more components than this network trains, "
                          f"or use another key layout", RuntimeWarning, stacklevel=2)
    return OrthoRegularizer(modules, self_weight, bank_weight, bases)
