"""RL-003 training-time orthogonal LoRA regularisation. Default off: nothing here runs unless
``train.ortho_self_weight`` or ``train.ortho_bank_weight`` is positive (docs/LORA_GEOMETRY.md).

Self-orthogonality of the row-normalised ``lora_down`` (A) factors:

    L_self = 1/|M| * sum_l 1/r_l * || Â_l Â_l^T - I_{r_l} ||_F^2,     Â_l = normalize(A_l, dim=-1, eps=1e-8)

Cross-LoRA bank orthogonality against a frozen bank of ``.safetensors`` LoRAs:

    L_bank = 1/|M_matched| * sum_l 1/r_l * || Â_l V_l^T ||_F^2

where ``V_l`` (k_l x d_in, orthonormal rows) spans the bank's input subspace of module ``l``: the row space of the
stacked bank ``A_k`` (``ortho_bank_basis: down``) or the energy-weighted right-singular space of the stacked bank
updates ``B_k A_k`` (``ortho_bank_basis: delta``), truncated at ``ortho_bank_energy`` of the spectrum.

Both terms depend on the LoRA weights only, so the trainer adds ``weight * L`` to every microbatch objective; with the
trainer's ``1/K`` accumulation scale the penalty enters each optimizer step exactly once, whatever K is (GA=1 and GA=K
accumulate the same gradient). Conv2d ``A`` is flattened to ``(r, in*kh*kw)``. A is Kaiming-initialised, so the
normalisation is well conditioned from step 0; ``eps`` keeps an all-zero row finite (its gradient is then 0).
Modules may live on any device (layer offloading keeps them on the CPU): each term is computed where its weight
lives and only the scalar moves to the loss device.
"""
import math
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

EPS = 1e-8
BASES = ("down", "delta")

_FACTOR_KEY = re.compile(
    r"(.+?)(\.(?:lora_A|lora_B|lora_down|lora_up)(?:\.[^.]+)?"
    r"|(?:\.lora|_lora|\.lora_linear_layer)\.(?:down|up))\.weight"
)
_PREFIXES = (
    ("lora_unet_", "unet"), ("lora_te1_", "te1"), ("lora_te2_", "te2"), ("lora_te3_", "te3"), ("lora_te_", "te1"),
    ("lora_transformer_", "transformer"), ("lora_dit_", "transformer"),
    ("model.diffusion_model.", "unet"), ("diffusion_model.", "transformer"), ("unet.", "unet"),
    ("text_encoder_2.", "te2"), ("text_encoder_3.", "te3"), ("text_encoder.", "te1"),
    ("te1.", "te1"), ("te2.", "te2"), ("transformer.", "transformer"), ("dit.", "transformer"),
)


def canonical_module_name(name: str) -> str:
    """One spelling for a module across Kohya (``lora_unet_a_b``), Diffusers/PEFT (``unet.a.b``) and ai-toolkit
    ``lora_name`` conventions: ``component:flat_module``. Unknown prefixes keep the flattened name."""
    name = name.removeprefix("base_model.model.").replace(".processor.", ".")
    for leader, component in _PREFIXES:
        if name.startswith(leader):
            return f"{component}:{name[len(leader):].replace('.', '_')}"
    return name.replace(".", "_")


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
    """``canonical name -> {'down': (r, d_in) fp32, 'up': (d_out, r) fp32 or None, 'alpha': float or None}``.
    Non-factor tensors (norms, embeddings) are ignored; a module missing its down factor is skipped."""
    from safetensors import safe_open
    pairs: Dict[str, dict] = {}
    alphas: Dict[str, float] = {}
    with safe_open(path, framework="pt", device="cpu") as handle:
        for key in handle.keys():
            match = _FACTOR_KEY.fullmatch(key)
            if match:
                prefix, suffix = match.groups()
                if suffix in ("_lora.down", "_lora.up") and prefix.endswith(".to_out"):
                    prefix += ".0"
                side = "down" if suffix.startswith((".lora_A", ".lora_down")) or suffix.endswith(".down") else "up"
                tensor = handle.get_tensor(key)
                if not tensor.is_floating_point() or tensor.ndim not in (2, 4):
                    continue
                if side == "up" and tensor.ndim == 4 and tuple(tensor.shape[2:]) != (1, 1):
                    continue  # non-1x1 up kernels have no (d_out, r) factor form
                pairs.setdefault(prefix, {})[side] = tensor.float().flatten(1)
            elif key.endswith(".alpha"):
                value = handle.get_tensor(key)
                if value.numel() == 1:
                    alphas[key[:-len(".alpha")]] = float(value.float().item())
    bank = {}
    for prefix, sides in pairs.items():
        if "down" not in sides:
            continue
        up = sides.get("up")
        if up is not None and up.shape[1] != sides["down"].shape[0]:
            up = None
        bank[canonical_module_name(prefix)] = {"down": sides["down"], "up": up, "alpha": alphas.get(prefix),
                                               "prefix": prefix}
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


def bank_basis(entries: Sequence[dict], energy: float = 0.99, basis: str = "down", tol: float = 1e-4) -> torch.Tensor:
    """Orthonormal rows (k x d_in, float32, CPU) spanning the bank's input subspace of one module.

    ``down``: right-singular vectors of the stacked A_k. ``delta``: right-singular vectors of the stacked updates
    s_k B_k A_k, computed without the dense product as SVD of C^{1/2} R with R = [A_1; ...], C = blockdiag(s_k^2
    B_k^T B_k) (same right-singular vectors and singular values as the stacked dense updates). Directions below
    ``tol * s_max`` are dropped; the smallest count reaching ``energy`` of sum(s^2) is kept (at least one).
    """
    if basis not in BASES:
        raise ValueError(f"ortho_bank_basis must be one of {BASES}")
    rows = [entry["down"] for entry in entries]
    if len({r.shape[1] for r in rows}) != 1:
        raise ValueError("bank modules for one target module have different input dimensions")
    stacked = torch.cat(rows).double()
    if basis == "delta":
        blocks = []
        for entry in entries:
            a, b = entry["down"], entry["up"]
            if b is None:
                raise ValueError("ortho_bank_basis delta needs the up factor of every bank module")
            scale = 1.0 if entry["alpha"] is None else entry["alpha"] / a.shape[0]
            blocks.append((b.double().T @ b.double()) * scale * scale)
        c = torch.block_diag(*blocks)
        evals, evecs = torch.linalg.eigh(c)
        root = (evecs * evals.clamp_min(0).sqrt()) @ evecs.T
        stacked = root @ stacked
    if not torch.count_nonzero(stacked):
        return torch.zeros(0, stacked.shape[1], dtype=torch.float32)
    _, s, vh = torch.linalg.svd(stacked, full_matrices=False)
    squares = s.square()
    cumulative = squares.cumsum(0) / squares.sum()
    by_energy = int(torch.searchsorted(cumulative, torch.tensor(energy, dtype=cumulative.dtype)).item()) + 1
    by_tol = int((s > tol * s[0]).sum().item())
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

    def penalty(self, device) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """(weighted scalar on ``device``, logs) for the current LoRA weights."""
        downs = [module.lora_down.weight for module in self.modules]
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

    def self_orthogonality(self) -> float:
        """Unweighted L_self for the current weights (monitoring/tests)."""
        with torch.no_grad():
            return self_ortho_loss([m.lora_down.weight for m in self.modules], "cpu").item()

    def bank_overlap(self) -> Optional[float]:
        """Unweighted L_bank for the current weights, or None without a bank."""
        if not self.bank_bases:
            return None
        with torch.no_grad():
            downs = [m.lora_down.weight for m in self.modules]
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
        for index, module in enumerate(modules):
            entries = bank.get(canonical_module_name(module.lora_name))
            if not entries:
                continue
            basis = bank_basis(entries, train_config.ortho_bank_energy, train_config.ortho_bank_basis)
            d_in = module.lora_down.weight.flatten(1).shape[1]
            if basis.shape[1] != d_in:
                raise ValueError(f"ortho bank module {module.lora_name} has input dim {basis.shape[1]}, the network "
                                 f"has {d_in}; the bank was trained for a different model or layout")
            bases[index] = basis
        if not bases:
            sample_net = ", ".join(canonical_module_name(m.lora_name) for m in modules[:3])
            sample_bank = ", ".join(list(bank)[:3])
            raise ValueError(f"ortho_bank_weight > 0 but none of the {len(modules)} LoRA modules match the "
                             f"{len(bank)} bank modules (network e.g. {sample_net}; bank e.g. {sample_bank})")
    return OrthoRegularizer(modules, self_weight, bank_weight, bases)
