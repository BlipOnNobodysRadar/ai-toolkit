"""RL-003 orthogonal LoRA regularisation (toolkit/lora_ortho.py) and RL-010 soft AND-mask gradient consensus
(toolkit/grad_consensus.py): math, default-off parity, trainer integration, OOM discard, RAWR mid-window state, and the
regressions of the Codex Astra 6.2 review (6 Dec 2026: capture scope, float32 accumulation, AMP-scale resume, the
offload first-backward race, bank key matching, bank subspace scale neutrality, trainer window modes).

Reuses the real-SDTrainer harness of tests/test_accumulation_window.py (real hook_train_loop, real accumulation
window, real RAWR serialisers). CPU only: run with CUDA_VISIBLE_DEVICES=-1.
"""
import copy
import json
import math
import os
import re
import warnings
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from safetensors import safe_open
from safetensors.torch import save_file

from test_accumulation_window import SCHEDULER, cpu_only, equal, iterate, target, trainer  # noqa: F401 (autouse)
from toolkit import config_modules as cm
from toolkit import grad_consensus as gc
from toolkit import lora_ortho as lo
from training_extras import rawr_checkpoint as rc
from training_extras.optim import create_scheduler

REAL_BANK = os.environ.get("AITK_RL010_REAL_BANK", "")
REAL_SOFT_EXPORT = os.environ.get("AITK_RL010_REAL_SOFT_EXPORT", "")


# ---------------------------------------------------------------- fixtures: fake LoRA modules and networks


class FakeLoRA(torch.nn.Module):
    """Duck-typed stand-in for toolkit.lora_special.LoRAModule: lora_name, lora_down, lora_up, full_rank."""

    def __init__(self, lora_name, down, up, dtype=torch.float32, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.lora_name = lora_name
        self.full_rank = False
        self.lora_down, self.lora_up = down, up
        with torch.no_grad():
            self.lora_down.weight.copy_(torch.randn(self.lora_down.weight.shape, generator=g) * 0.2)
            self.lora_up.weight.zero_()
        self.to(dtype)


def linear_lora(name, r=4, d_in=16, d_out=12, seed=0, **kw):
    return FakeLoRA(name, torch.nn.Linear(d_in, r, bias=False), torch.nn.Linear(r, d_out, bias=False), seed=seed, **kw)


def conv_lora(name, r=4, c_in=6, c_out=5, seed=1, **kw):
    return FakeLoRA(name, torch.nn.Conv2d(c_in, r, 3, padding=1, bias=False), torch.nn.Conv2d(r, c_out, 1, bias=False),
                    seed=seed, **kw)


class FakeNetwork:
    def __init__(self, modules):
        self.modules_ = list(modules)

    def get_all_modules(self):
        return self.modules_


def kohya_bank(path, names, r=4, d_in=16, d_out=12, seed=11, diffusers=False, conv_names=()):
    """Kohya keys (``lora_unet_x.lora_down.weight`` + alpha) or, with ``diffusers``, PEFT keys for the dotted
    ``names`` as given (``unet.down_blocks.1.attentions.0.proj_in.lora_A.weight``, no alpha)."""
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name in names:
        down, up = ("lora_A", "lora_B") if diffusers else ("lora_down", "lora_up")
        tensors[f"{name}.{down}.weight"] = torch.randn(r, d_in, generator=g)
        tensors[f"{name}.{up}.weight"] = torch.randn(d_out, r, generator=g)
        if not diffusers:
            tensors[f"{name}.alpha"] = torch.tensor(2.0)
    for name in conv_names:
        tensors[f"{name}.lora_down.weight"] = torch.randn(r, 6, 3, 3, generator=g)
        tensors[f"{name}.lora_up.weight"] = torch.randn(5, r, 1, 1, generator=g)
        tensors[f"{name}.alpha"] = torch.tensor(2.0)
    save_file(tensors, str(path), metadata={"format": "pt"})
    return str(path)


def train_config(**kw):
    base = dict(ortho_self_weight=0.0, ortho_bank_paths=[], ortho_bank_weight=0.0, ortho_bank_energy=0.99,
                ortho_bank_basis="delta", grad_consensus_mode=None, grad_consensus_power=1.0, grad_consensus_floor=0.0,
                gradient_accumulation_steps=1, gradient_accumulation=1, optimizer="adamw", do_paramiter_swapping=False)
    base.update(kw)
    return SimpleNamespace(**base)


def self_ortho_reference(weights, eps=lo.EPS):
    total = 0.0
    for w in weights:
        a = F.normalize(w.flatten(1).double(), dim=-1, eps=eps)
        total += ((a @ a.T - torch.eye(a.shape[0], dtype=a.dtype)).square().sum() / a.shape[0]).item()
    return total / len(weights)


def subspace(basis):
    """The projector of a basis with orthonormal rows: equal for equal spans, whatever the row choice."""
    return basis.T.double() @ basis.double()


# ================================================================ RL-003: orthogonal regularisation


def test_self_ortho_loss_matches_the_formula_for_linear_and_conv_and_handles_zero_rows():
    linear, conv = linear_lora("lora_unet_a"), conv_lora("lora_unet_b")
    weights = [linear.lora_down.weight, conv.lora_down.weight]
    value = lo.self_ortho_loss(weights, "cpu")
    assert value.item() == pytest.approx(self_ortho_reference(weights), rel=1e-5)
    # orthonormal rows score exactly zero
    q, _ = torch.linalg.qr(torch.randn(16, 4))
    assert lo.self_ortho_loss([torch.nn.Parameter(q.T.contiguous())], "cpu").item() == pytest.approx(0.0, abs=1e-10)
    # an all-zero row stays finite (eps) and its gradient is finite
    w = torch.nn.Parameter(torch.randn(4, 16))
    with torch.no_grad():
        w[2].zero_()
    loss = lo.self_ortho_loss([w], "cpu")
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(w.grad).all()
    assert loss.item() == pytest.approx(self_ortho_reference([w.detach()]), rel=1e-5)


def test_near_zero_rows_keep_a_bounded_gradient():
    """Astra probe: a single row of norm 5e-9 gave |grad| 1.5e8 with eps 1e-8. With eps 1e-6 every row's gradient is
    bounded by O(1/eps) and ordinary rows (norm >> eps) are unaffected."""
    assert lo.EPS == 1e-6
    direction = F.normalize(torch.randn(1, 16, generator=torch.Generator().manual_seed(4)), dim=-1)
    w = torch.nn.Parameter(direction * 5e-9)
    loss = lo.self_ortho_loss([w], "cpu")
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(w.grad).all()
    assert w.grad.norm().item() < 1e5  # 2e4 here; 1.5e8 before
    worst = 0.0
    for exponent in range(-9, 1):
        v = torch.nn.Parameter(direction * 10.0 ** exponent)
        lo.self_ortho_loss([v], "cpu").backward()
        worst = max(worst, v.grad.norm().item())
    assert worst < 8.0 / lo.EPS
    ordinary = torch.randn(4, 16, generator=torch.Generator().manual_seed(5))
    assert lo.self_ortho_loss([ordinary], "cpu").item() == pytest.approx(self_ortho_reference([ordinary], eps=1e-8), rel=1e-6)


@pytest.mark.parametrize("make", [linear_lora, conv_lora], ids=["linear", "conv2d"])
def test_self_ortho_penalty_strictly_decreases_over_ten_adam_steps(make):
    modules = [make(f"lora_unet_m{i}", seed=i) for i in range(3)]
    reg = lo.from_config(train_config(ortho_self_weight=0.5), FakeNetwork(modules))
    params = [m.lora_down.weight for m in modules]
    optimizer = torch.optim.Adam(params, lr=2e-3)
    history = [reg.self_orthogonality()]
    for _ in range(10):
        optimizer.zero_grad()
        penalty, logs = reg.penalty("cpu")
        assert penalty.item() == pytest.approx(0.5 * logs["loss/ortho_self"].item(), rel=1e-6)
        penalty.backward()
        assert all(torch.isfinite(p.grad).all() for p in params)
        optimizer.step()
        history.append(reg.self_orthogonality())
    assert all(b < a for a, b in zip(history, history[1:])), history
    assert "loss/ortho_bank" not in logs


def test_bank_penalty_drives_overlap_toward_zero_and_matches_diffusers_keys(tmp_path):
    names = ["lora_unet_down_blocks_1_attentions_0_proj_in", "lora_unet_up_blocks_1_attentions_0_proj_out"]
    bank_a = kohya_bank(tmp_path / "bank_a.safetensors", names, seed=3)
    bank_b = kohya_bank(tmp_path / "bank_b.safetensors", ["unet.down_blocks.1.attentions.0.proj_in"], seed=4, diffusers=True)
    modules = [linear_lora(name, seed=7 + i) for i, name in enumerate(names)] + [linear_lora("lora_unet_unmatched", seed=9)]
    cfg = train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank_a, bank_b], ortho_bank_energy=1.0)
    with pytest.warns(RuntimeWarning, match="matches 2 of the network's 3"):
        reg = lo.from_config(cfg, FakeNetwork(modules))
    assert sorted(reg.bank_bases) == [0, 1]
    assert reg.bank_bases[0].shape == (8, 16) and reg.bank_bases[1].shape == (4, 16)  # two files x r=4, one file x r=4
    for basis in reg.bank_bases.values():
        assert torch.allclose(basis @ basis.T, torch.eye(basis.shape[0]), atol=1e-5)
    # the penalty is the stated formula
    a = F.normalize(modules[0].lora_down.weight.flatten(1), dim=-1)
    expected0 = (a @ reg.bank_bases[0].T).square().sum().item() / 4
    a = F.normalize(modules[1].lora_down.weight.flatten(1), dim=-1)
    expected1 = (a @ reg.bank_bases[1].T).square().sum().item() / 4
    assert reg.bank_overlap() == pytest.approx((expected0 + expected1) / 2, rel=1e-5)
    params = [m.lora_down.weight for m in modules]
    optimizer = torch.optim.Adam(params, lr=2e-2)
    history = [reg.bank_overlap()]
    for _ in range(40):
        optimizer.zero_grad()
        penalty, logs = reg.penalty("cpu")
        penalty.backward()
        assert all(torch.isfinite(p.grad).all() for p in params[:2]) and params[2].grad is None
        optimizer.step()
        history.append(reg.bank_overlap())
    assert history[-1] < 0.05 * history[0] and all(b <= a + 1e-9 for a, b in zip(history, history[1:]))
    # principal angles between the trained rows and the bank subspace open up towards 90 degrees
    q, _ = torch.linalg.qr(modules[0].lora_down.weight.detach().T)
    assert torch.linalg.matrix_norm(q.T @ reg.bank_bases[0].T, ord=2).item() < 0.3
    assert "loss/ortho_bank" in logs and "loss/ortho_self" not in logs


def test_bank_with_zero_matches_or_wrong_width_is_refused_and_both_terms_combine(tmp_path):
    bank = kohya_bank(tmp_path / "bank.safetensors", ["lora_unet_x"], seed=5)
    cfg = train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank])
    with pytest.raises(ValueError, match="none of the 1 LoRA modules match"):
        lo.from_config(cfg, FakeNetwork([linear_lora("lora_unet_y")]))
    with pytest.raises(ValueError, match="input dim"):
        lo.from_config(cfg, FakeNetwork([linear_lora("lora_unet_x", d_in=32)]))
    with pytest.raises(ValueError, match="needs a LoRA network"):
        lo.from_config(cfg, None)
    with pytest.raises(ValueError, match="no LoRA modules"):
        lo.from_config(cfg, FakeNetwork([]))
    both = lo.from_config(train_config(ortho_self_weight=0.3, ortho_bank_weight=0.7, ortho_bank_paths=[bank]),
                          FakeNetwork([linear_lora("lora_unet_x")]))
    penalty, logs = both.penalty("cpu")
    assert penalty.item() == pytest.approx(0.3 * logs["loss/ortho_self"].item() + 0.7 * logs["loss/ortho_bank"].item(), rel=1e-6)
    assert lo.from_config(train_config(), FakeNetwork([linear_lora("lora_unet_x")])) is None


def test_delta_basis_keeps_only_the_bank_update_directions(tmp_path):
    # bank up factor with one dominant column: the update B A has one strong input direction
    g = torch.Generator().manual_seed(2)
    down = torch.randn(4, 16, generator=g)
    up = torch.zeros(12, 4)
    up[:, 0] = torch.randn(12, generator=g) * 10
    up[:, 1:] = torch.randn(12, 3, generator=g) * 1e-3
    save_file({"lora_unet_m.lora_down.weight": down, "lora_unet_m.lora_up.weight": up,
               "lora_unet_m.alpha": torch.tensor(4.0)}, str(tmp_path / "b.safetensors"), metadata={"format": "pt"})
    entries = lo.load_bank([str(tmp_path / "b.safetensors")])["unet:m"]
    delta = lo.bank_basis(entries, energy=0.99, basis="delta")
    plain = lo.bank_basis(entries, energy=0.99, basis="down")
    assert delta.shape[0] == 1 and plain.shape[0] == 4
    direction = F.normalize(down[0:1], dim=-1)
    assert abs((delta @ direction.T).item()) == pytest.approx(1.0, abs=1e-3)
    with pytest.raises(ValueError, match="ortho_bank_basis"):
        lo.bank_basis(entries, basis="svd")


def test_bank_bases_are_invariant_to_factor_rescaling_and_honour_scalar_and_lora_mid(tmp_path):
    """Astra probes: (cA, B/c) must not move the 99 %-truncated basis; a LyCORIS ``.scalar`` of 0 must contribute
    nothing; a LyCORIS CP ``lora_mid`` kernel must enter the update."""
    g = torch.Generator().manual_seed(8)
    down = torch.randn(4, 16, generator=g)
    up = torch.randn(12, 4, generator=g) * torch.tensor([10.0, 3.0, 1.0, 0.3])  # graded update energy per direction

    def bank(name, c=1.0, scalar=None, alpha=4.0, seed=None):
        d, u = (down, up) if seed is None else (torch.randn(4, 16, generator=torch.Generator().manual_seed(seed)),
                                                 torch.randn(12, 4, generator=torch.Generator().manual_seed(seed + 1)))
        t = {"lora_unet_m.lora_down.weight": d * c, "lora_unet_m.lora_up.weight": u / c,
             "lora_unet_m.alpha": torch.tensor(alpha)}
        if scalar is not None:
            t["lora_unet_m.scalar"] = torch.tensor(scalar)
        path = tmp_path / f"{name}.safetensors"
        save_file(t, str(path), metadata={"format": "pt"})
        return lo.load_bank([str(path)])["unet:m"]

    plain, scaled = bank("plain"), bank("scaled", c=37.0)
    for kind in ("delta", "down"):
        v1, v2 = lo.bank_basis(plain, 0.99, kind), lo.bank_basis(scaled, 0.99, kind)
        assert v1.shape == v2.shape, kind
        assert torch.allclose(subspace(v1), subspace(v2), atol=1e-5), kind
    assert lo.bank_basis(plain, 0.99, "delta").shape[0] < 4  # the truncation does bite: the weak directions drop out
    # the un-normalised row space Astra probed is not scale-neutral under truncation; row normalisation makes it so
    raw_rows = torch.cat([torch.randn(2, 16, generator=g) * 100.0, torch.randn(2, 16, generator=g)])
    _, s, _ = torch.linalg.svd(raw_rows)
    assert (s.square().cumsum(0) / s.square().sum())[1] > 0.99  # unnormalised: 2 directions reach 99 %
    normalised = lo.bank_basis([{"down": raw_rows, "up": None, "alpha": None, "scalar": None}], 0.99, "down")
    assert normalised.shape[0] == 4  # normalised: all four rows count alike
    # a saved scalar enters the update scale; scalar 0 spans nothing and cannot win the basis
    assert lo.entry_scale(plain[0]) == pytest.approx(1.0) and lo.entry_scale(bank("half", alpha=2.0)[0]) == pytest.approx(0.5)
    zero = bank("zero", scalar=0.0)
    assert lo.entry_scale(zero[0]) == 0.0 and lo.bank_basis(zero, 0.99, "delta").shape[0] == 0
    other = bank("other", seed=20)
    with_zero, alone = lo.bank_basis(zero + other, 1.0, "delta"), lo.bank_basis(other, 1.0, "delta")
    assert with_zero.shape == alone.shape and torch.allclose(subspace(with_zero), subspace(alone), atol=1e-5)
    # LyCORIS CP: W = up o mid o down with a 1x1 down, a (r, r, 3, 3) mid and a 1x1 up -> down_eff is (r, in*9)
    down4 = torch.randn(4, 6, 1, 1, generator=g)
    mid = torch.randn(4, 4, 3, 3, generator=g)
    up4 = torch.randn(5, 4, 1, 1, generator=g)
    save_file({"lora_unet_c.lora_down.weight": down4, "lora_unet_c.lora_mid.weight": mid,
               "lora_unet_c.lora_up.weight": up4, "lora_unet_c.alpha": torch.tensor(4.0)},
              str(tmp_path / "cp.safetensors"), metadata={"format": "pt"})
    entry = lo.load_bank([str(tmp_path / "cp.safetensors")])["unet:c"][0]
    assert entry["down"].shape == (4, 54) and entry["up"].shape == (5, 4)
    dense = torch.einsum("oa,abhw,bi->oihw", up4.flatten(1), mid, down4.flatten(1)).flatten(1)  # (5, in*kh*kw)
    assert torch.allclose(entry["up"] @ entry["down"], dense, atol=1e-5)
    basis = lo.bank_basis([entry], 1.0, "delta")
    _, _, vh = torch.linalg.svd(dense.double(), full_matrices=False)
    assert basis.shape == (4, 54) and torch.allclose(subspace(basis), vh[:4].T @ vh[:4], atol=1e-4)
    # the live Conv2d network module flattens to the same width
    assert conv_lora("lora_unet_c").lora_down.weight.flatten(1).shape[1] == 54


def test_all_zero_bank_is_refused_at_startup_and_partial_matches_warn(tmp_path):
    """Astra probe: an all-zero delta bank passed startup and gave exactly zero loss and gradient."""
    zero = tmp_path / "zero.safetensors"
    save_file({"lora_unet_x.lora_down.weight": torch.zeros(4, 16), "lora_unet_x.lora_up.weight": torch.zeros(12, 4),
               "lora_unet_x.alpha": torch.tensor(4.0)}, str(zero), metadata={"format": "pt"})
    cfg = train_config(ortho_bank_weight=1.0, ortho_bank_paths=[str(zero)])
    with pytest.raises(ValueError, match="all zero"):
        lo.from_config(cfg, FakeNetwork([linear_lora("lora_unet_x")]))
    with pytest.raises(ValueError, match="spans nothing"):
        lo.OrthoRegularizer([linear_lora("lora_unet_x")], 0.0, 1.0, {0: torch.zeros(0, 16)})
    with pytest.raises(ValueError, match="spans nothing"):
        lo.OrthoRegularizer([linear_lora("lora_unet_x")], 0.0, 1.0, {0: torch.zeros(2, 16)})
    # a bank covering only some of the network's modules warns and regularises the matched ones
    bank = kohya_bank(tmp_path / "bank.safetensors", ["lora_unet_x"])
    with pytest.warns(RuntimeWarning, match="matches 1 of the network's 2"):
        reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank]),
                             FakeNetwork([linear_lora("lora_unet_x"), linear_lora("lora_unet_y")]))
    assert list(reg.bank_bases) == [0]
    # a module matched by name whose bank factors are all zero counts as unmatched (and is counted in the warning)
    zero_y = tmp_path / "zero_y.safetensors"
    save_file({"lora_unet_y.lora_down.weight": torch.zeros(4, 16), "lora_unet_y.lora_up.weight": torch.zeros(12, 4),
               "lora_unet_y.alpha": torch.tensor(4.0)}, str(zero_y), metadata={"format": "pt"})
    with pytest.warns(RuntimeWarning, match="1 of them matched by name with all-zero bank factors"):
        reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank, str(zero_y)]),
                             FakeNetwork([linear_lora("lora_unet_x"), linear_lora("lora_unet_y")]))
    assert list(reg.bank_bases) == [0]
    # an all-zero file beside a real one for the same module adds nothing to the span and does not unmatch it
    reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank, str(zero)]),
                         FakeNetwork([linear_lora("lora_unet_x")]))
    assert list(reg.bank_bases) == [0]
    # bank modules the network lacks are reported too
    wide = kohya_bank(tmp_path / "wide.safetensors", ["lora_unet_x", "lora_unet_z"])
    with pytest.warns(RuntimeWarning, match="match no network module"):
        lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[wide]), FakeNetwork([linear_lora("lora_unet_x")]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a full match is silent
        lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank]), FakeNetwork([linear_lora("lora_unet_x")]))


def test_canonical_names_agree_across_peft_dollar_kohya_diffusers_and_comfy_sdxl_spellings(tmp_path):
    """Astra finding: live PEFT names use ``$$`` and SDXL Comfy/LDM block names did not canonicalise to the trainer's."""
    same = {lo.canonical_module_name(n) for n in (
        "unet$$down_blocks$$1$$attentions$$0$$proj_in",                 # live PEFT-format lora_name
        "unet.down_blocks.1.attentions.0.proj_in",                      # PEFT export
        "lora_unet_down_blocks_1_attentions_0_proj_in",                 # Kohya / ai-toolkit lora_name
        "lora_unet_input_blocks_4_1_proj_in",                           # Kohya-LDM
        "model.diffusion_model.input_blocks.4.1.proj_in",               # ComfyUI native
        "base_model.model.unet.down_blocks.1.attentions.0.proj_in")}    # PEFT with base_model prefix
    assert same == {"unet:input_blocks_4_1_proj_in"}
    assert lo.canonical_module_name("transformer$$transformer_blocks$$0$$attn$$to_q") == \
        lo.canonical_module_name("transformer.transformer_blocks.0.attn.to_q") == "transformer:transformer_blocks_0_attn_to_q"
    expected = {
        "lora_unet_down_blocks_1_resnets_0_conv1": "unet:input_blocks_4_0_in_layers_2",
        "lora_unet_down_blocks_2_resnets_1_time_emb_proj": "unet:input_blocks_8_0_emb_layers_1",
        "lora_unet_down_blocks_0_downsamplers_0_conv": "unet:input_blocks_3_0_op",
        "lora_unet_mid_block_attentions_0_transformer_blocks_0_attn1_to_k": "unet:middle_block_1_transformer_blocks_0_attn1_to_k",
        "lora_unet_mid_block_resnets_1_conv2": "unet:middle_block_2_out_layers_3",
        "lora_unet_up_blocks_0_attentions_2_proj_out": "unet:output_blocks_2_1_proj_out",
        "lora_unet_up_blocks_1_upsamplers_0_conv": "unet:output_blocks_5_2_conv",
        "lora_unet_conv_in": "unet:input_blocks_0_0",
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj": "te1:text_model_encoder_layers_0_self_attn_q_proj",
    }
    for name, canonical in expected.items():
        assert lo.canonical_module_name(name) == canonical, name
        comfy = "model.diffusion_model." + canonical[len("unet:"):].replace("_", ".") if canonical.startswith("unet:") else None
        if comfy is not None and "transformer.blocks" not in comfy and "in.layers" not in comfy and "out.layers" not in comfy \
                and "emb.layers" not in comfy and "proj.out" not in comfy and "proj.in" not in comfy:
            assert lo.canonical_module_name(comfy) == canonical, comfy
    # a Comfy-named bank and a PEFT export both regularise a Diffusers-named network, including a $$ module
    comfy = kohya_bank(tmp_path / "comfy.safetensors", ["lora_unet_input_blocks_4_1_proj_in", "lora_unet_middle_block_1_proj_out"], seed=2)
    peft = kohya_bank(tmp_path / "peft.safetensors", ["unet.up_blocks.1.attentions.0.proj_in"], seed=3, diffusers=True)
    modules = [linear_lora("lora_unet_down_blocks_1_attentions_0_proj_in"), linear_lora("lora_unet_mid_block_attentions_0_proj_out"),
               linear_lora("unet$$up_blocks$$1$$attentions$$0$$proj_in")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[comfy, peft]), FakeNetwork(modules))
    assert sorted(reg.bank_bases) == [0, 1, 2]


@pytest.mark.skipif(not os.path.isfile(REAL_SOFT_EXPORT), reason="local RL-010 soft export not present")
def test_all_722_modules_of_the_real_soft_export_match_a_live_sdxl_network_in_every_spelling(tmp_path):
    """Astra: 0/722 Comfy block names canonicalised to the trainer name. The export's own metadata carries the
    soup kit's LDM identities (independent of this module); every key must map onto them, and a live network named
    the Diffusers way, the PEFT ``$$`` way or the Comfy way must match all 722."""
    bank = lo.load_bank([REAL_SOFT_EXPORT])
    with safe_open(REAL_SOFT_EXPORT, framework="pt", device="cpu") as handle:
        identities = set(json.loads(handle.metadata()["layer_ranks"]))
        prefixes = sorted(k[:-len(".lora_down.weight")] for k in handle.keys() if k.endswith(".lora_down.weight"))
    assert len(bank) == len(prefixes) == len(identities) == 722
    assert set(bank) == identities  # Diffusers-spelled Kohya keys -> the soup kit's LDM identities, all 722
    diffusers_modules = [linear_lora(prefix, r=2, d_in=bank[lo.canonical_module_name(prefix)][0]["down"].shape[1], d_out=2)
                         for prefix in prefixes]

    def dotted(flat):
        """Kohya-flat -> the module path (``down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_k`` ->
        ``down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k``) for the SDXL attention/ff/proj modules."""
        path = re.sub(r"_(\d+)$", r".\1", re.sub(r"_(\d+)_", r".\1.", flat.replace("mid_block_", "mid_block.")))
        return re.sub(r"(attn\d)_to_", r"\1.to_", path).replace("ff_net", "ff.net")

    # the live PEFT-format lora_name (unet$$down_blocks$$1$$...) and the ComfyUI native key (model.diffusion_model.input_blocks.4.1...)
    dollar_modules = [linear_lora("unet$$" + dotted(prefix[len("lora_unet_"):]).replace(".", "$$"), r=2,
                                  d_in=m.lora_down.weight.shape[1], d_out=2) for prefix, m in zip(prefixes, diffusers_modules)]
    comfy_modules = [linear_lora("model.diffusion_model." + dotted(lo.canonical_module_name(prefix)[len("unet:"):]), r=2,
                                 d_in=m.lora_down.weight.shape[1], d_out=2) for prefix, m in zip(prefixes, diffusers_modules)]
    assert dollar_modules[0].lora_name.count("$$") >= 5 and "model.diffusion_model.input_blocks." in comfy_modules[0].lora_name
    cfg = train_config(ortho_bank_weight=1.0, ortho_bank_paths=[REAL_SOFT_EXPORT], ortho_bank_energy=0.99,
                       ortho_bank_basis="down")
    for modules in (diffusers_modules, dollar_modules, comfy_modules):
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # a full match emits no partial-match warning
            reg = lo.from_config(cfg, FakeNetwork(modules))
        assert len(reg.bank_bases) == 722
    assert all(1 <= basis.shape[0] <= 32 for basis in reg.bank_bases.values())
    # the soft gate zeroed lora_up for 60 of the 722 modules: their update is identically zero, so the (default)
    # delta basis spans nothing there and from_config reports them instead of counting them as matches
    gated_off = sum(1 for entries in bank.values() if not torch.count_nonzero(entries[0]["up"]))
    assert gated_off == 60
    with pytest.warns(RuntimeWarning, match="matches 662 of the network's 722 .*60 of them matched by name with all-zero"):
        reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[REAL_SOFT_EXPORT]), FakeNetwork(diffusers_modules))
    assert len(reg.bank_bases) == 722 - gated_off
    # a Comfy-named bank file (the same modules respelled the way ComfyUI's SDXL loader names them) matches too
    tensors = {}
    live = [prefix for prefix in prefixes if torch.count_nonzero(bank[lo.canonical_module_name(prefix)][0]["up"])][:40]
    for prefix in live:
        name = "lora_unet_" + lo.canonical_module_name(prefix)[len("unet:"):]
        entry = bank[lo.canonical_module_name(prefix)][0]
        tensors[f"{name}.lora_down.weight"] = entry["down"][:4].clone()
        tensors[f"{name}.lora_up.weight"] = entry["up"][:, :4].clone()
        tensors[f"{name}.alpha"] = torch.tensor(4.0)
    save_file(tensors, str(tmp_path / "comfy40.safetensors"), metadata={"format": "pt"})
    reg = lo.from_config(train_config(ortho_bank_weight=1.0, ortho_bank_paths=[str(tmp_path / "comfy40.safetensors")]),
                         FakeNetwork([diffusers_modules[prefixes.index(prefix)] for prefix in live]))
    assert len(reg.bank_bases) == 40


def test_apply_gradient_adds_exactly_one_penalty_gradient_and_backward_weighted_loss_never_carries_it():
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    accelerator = Accelerator(cpu=True)

    def fresh(reg):
        f = SDTrainer.__new__(SDTrainer)
        f.__dict__.update(accelerator=accelerator, timer=lambda _: nullcontext(), additional_logs={}, lora_ortho=reg)
        return f

    module = linear_lora("lora_unet_a", seed=5)
    reg = lo.from_config(train_config(ortho_self_weight=0.5), FakeNetwork([module]))
    x = torch.nn.Parameter(torch.tensor([0.3, -0.7]))

    def run(f):
        x.grad = None
        module.lora_down.weight.grad = None
        loss = (x * module.lora_down.weight[0, :2]).square().sum()
        returned = f.backward_weighted_loss(loss, torch.tensor([1.0, 3.0]), 0.5)
        return returned.detach().clone(), x.grad.clone(), module.lora_down.weight.grad.clone()

    plain_loss, plain_x, plain_w = run(fresh(None))
    loss = (x * module.lora_down.weight[0, :2]).square().sum()
    expected = loss * 2.0  # loss_multiplier mean
    assert torch.equal(plain_loss, expected.detach())
    x.grad = None
    module.lora_down.weight.grad = None
    (expected * 0.5).backward()
    assert torch.equal(plain_x, x.grad) and torch.equal(plain_w, module.lora_down.weight.grad)  # bit-for-bit
    on = fresh(reg)
    on_loss, on_x, on_w = run(on)
    # with the regulariser attached the microbatch backward is bit-for-bit the plain one: the penalty enters at step time
    assert torch.equal(on_loss, plain_loss) and torch.equal(on_x, plain_x) and torch.equal(on_w, plain_w)
    assert on.additional_logs == {}
    penalty, _ = reg.penalty("cpu")
    (penalty_grad,) = torch.autograd.grad(penalty, [module.lora_down.weight])
    logs = reg.apply_gradient("cpu")
    assert torch.allclose(module.lora_down.weight.grad, plain_w + penalty_grad, atol=1e-7)
    assert set(logs) == {"loss/ortho_self"} and x.grad is not None and torch.equal(x.grad, plain_x)
    # a parameter without a data gradient gets the penalty gradient alone; the AMP scale multiplies it
    module.lora_down.weight.grad = None
    reg.apply_gradient("cpu", scale=4096.0)
    assert torch.allclose(module.lora_down.weight.grad, 4096.0 * penalty_grad, rtol=1e-6)
    with pytest.raises(ValueError, match="scale"):
        reg.apply_gradient("cpu", scale=0.0)


def test_ortho_gradient_is_added_after_the_offloaded_data_gradient_has_landed():
    """Astra P1-4 (CPU reproduction): the layer offloader returns a pinned gradient whose async D2H copy may still be
    in flight; autograd adopts it as .grad only when it is the leaf's sole contribution. A stand-in Function returns a
    staging view that a later ``sync`` fills in place. Sharing the leaf with the penalty in one backward loses the data
    gradient; data backward, join, then ``apply_gradient`` keeps both exactly."""
    module = linear_lora("lora_unet_a", seed=3, dtype=torch.float64)
    w = module.lora_down.weight
    reg = lo.from_config(train_config(ortho_self_weight=0.5), FakeNetwork([module]))
    x = torch.randn(5, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    stage, pending = torch.zeros(w.numel(), dtype=torch.float64), []

    class DelayedCopyLinear(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inputs, weight):
            ctx.save_for_backward(inputs, weight)
            return inputs @ weight.T

        @staticmethod
        def backward(ctx, grad_out):
            inputs, weight = ctx.saved_tensors
            pending.append(grad_out.T @ inputs)   # the real gradient, "copied" later by sync()
            return grad_out @ weight, stage.view_as(weight)  # the not-yet-filled staging destination

    def sync():
        stage.copy_(pending.pop().flatten())

    expected_data = torch.ones(5, 4, dtype=torch.float64).T @ x
    (penalty_grad,) = torch.autograd.grad(reg.penalty("cpu")[0], [w])
    # the pre-fix wiring (penalty in the same backward): autograd sums the staging view into a fresh tensor before the
    # copy lands, so the data gradient is lost and only the penalty survives
    w.grad = None
    stage.zero_()
    (DelayedCopyLinear.apply(x, w).sum() + reg.penalty("cpu")[0]).backward()
    sync()
    assert torch.allclose(w.grad, penalty_grad, atol=1e-12) and not torch.allclose(w.grad, expected_data + penalty_grad)
    # the fixed wiring: data backward alone adopts the staging view, the join lands the copy, the penalty is added after
    w.grad = None
    stage.zero_()
    DelayedCopyLinear.apply(x, w).sum().backward()
    assert w.grad.data_ptr() == stage.data_ptr()
    sync()
    assert torch.allclose(w.grad, expected_data, atol=1e-12)
    logs = reg.apply_gradient("cpu")
    assert torch.allclose(w.grad, expected_data + penalty_grad, atol=1e-12) and set(logs) == {"loss/ortho_self"}


def test_ortho_refuses_fused_backward_stepping_optimizers():
    lo.check_optimizer_support(train_config(ortho_self_weight=0.5), steps_in_backward=False)
    lo.check_optimizer_support(train_config(), steps_in_backward=True)  # off: nothing to refuse
    with pytest.raises(ValueError, match="fused"):
        lo.check_optimizer_support(train_config(ortho_bank_weight=0.5), steps_in_backward=True)
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    host = SimpleNamespace(train_config=train_config(ortho_self_weight=0.5, loss_type=None, dpo_feedback=None), accelerator=None)
    with pytest.raises(ValueError, match="ortho regularisation adds its penalty gradient"):
        BaseSDTrainProcess._check_accumulation_support(host, SimpleNamespace(steps_in_backward=True, param_groups=[]))
    BaseSDTrainProcess._check_accumulation_support(host, SimpleNamespace(steps_in_backward=False, param_groups=[]))


@pytest.mark.skipif(not os.path.isfile(REAL_BANK), reason="local RL-010 LoRA not present")
def test_real_sdxl_lora_bank_parses_and_matches_toolkit_lora_names():
    bank = lo.load_bank([REAL_BANK])
    assert len(bank) == 722
    entry = bank["unet:input_blocks_4_1_proj_in"][0]
    assert entry["down"].shape == (32, 640) and entry["up"].shape == (640, 32) and entry["alpha"] == 16.0
    basis = lo.bank_basis(bank["unet:input_blocks_4_1_proj_in"], energy=0.99)
    assert 1 <= basis.shape[0] <= 32 and basis.shape[1] == 640
    # an ai-toolkit lora_name for the same module resolves to the same key, in both spellings
    assert lo.canonical_module_name("lora_unet_down_blocks_1_attentions_0_proj_in") in bank
    assert lo.canonical_module_name("lora_unet_input_blocks_4_1_proj_in") in bank


def test_train_config_validates_ortho_and_consensus_options(tmp_path):
    bank = kohya_bank(tmp_path / "bank.safetensors", ["lora_unet_x"])
    cfg = cm.TrainConfig()
    assert (cfg.ortho_self_weight, cfg.ortho_bank_paths, cfg.ortho_bank_weight, cfg.grad_consensus_mode) == (0.0, [], 0.0, None)
    assert cfg.ortho_bank_basis == "delta"
    for bad in (dict(ortho_self_weight=-1.0), dict(ortho_bank_weight=1.0), dict(ortho_bank_paths=["missing.safetensors"], ortho_bank_weight=1.0),
                dict(ortho_bank_paths=[bank]), dict(ortho_bank_paths=[bank], ortho_bank_weight=1.0, ortho_bank_energy=0.0),
                dict(ortho_bank_paths=[bank], ortho_bank_weight=1.0, ortho_bank_basis="svd"),
                dict(grad_consensus_mode="soft_and"), dict(grad_consensus_mode="hard", gradient_accumulation_steps=2),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, grad_consensus_floor=2.0),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, grad_consensus_power=-1.0),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=-1),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, single_item_batching=True)):
        with pytest.raises(ValueError):
            cm.TrainConfig(**bad)
    ok = cm.TrainConfig(ortho_bank_paths=bank, ortho_bank_weight=0.5, grad_consensus_mode="soft_and", gradient_accumulation=2)
    assert ok.ortho_bank_paths == [bank] and ok.grad_consensus_mode == "soft_and"
    assert cm.TrainConfig(grad_consensus_mode="off").grad_consensus_mode is None
    assert cm.TrainConfig(gradient_accumulation_steps=-1, single_item_batching=True).grad_consensus_mode is None  # off: both fine


# ---------------------------------------------------------------- RL-003 through the real SDTrainer loop


def ortho_trainer(tmp_path, gas=1, inner=1, weight=0.5):
    """The harness trainer plus one LoRA module in a second parameter group; the data loss touches both. ``inner``
    backward calls per microbatch mimic single_item_batching (one backward per item inside a microbatch)."""
    f, p, raw = trainer(tmp_path, gas=gas, rawr=False, optimizer="sgd")
    module = linear_lora("lora_unet_a", seed=5, dtype=torch.float64)
    w = module.lora_down.weight
    raw.add_param_group({"params": [w]})
    f.lr_scheduler = torch.optim.lr_scheduler.LambdaLR(raw, lambda _: 1.0)  # the harness scheduler knew one group
    f.lora_ortho = lo.from_config(train_config(ortho_self_weight=weight), FakeNetwork([module]))
    f.additional_logs = {}
    f.seen_w = []

    def train_one(target, accum_scale):
        for _ in range(inner):
            loss = (p - target).square().mean() + 0.1 * w.sum()
            f.accelerator.backward(loss * (accum_scale / inner))
        return loss.detach()

    f.train_single_accumulation = train_one
    raw.register_step_pre_hook(lambda opt, *a: f.seen_w.append(w.grad.detach().clone()))
    return f, p, w, raw


def reference_penalty_gradient(weight=0.5, seed=5):
    module = linear_lora("lora_unet_a", seed=seed, dtype=torch.float64)
    reg = lo.from_config(train_config(ortho_self_weight=weight), FakeNetwork([module]))
    (grad,) = torch.autograd.grad(reg.penalty("cpu")[0], [module.lora_down.weight])
    return grad, reg.self_orthogonality()


@pytest.mark.parametrize("gas,inner", [(1, 1), (4, 1), (1, 4), (2, 3)], ids=["ga1", "ga4", "ga1x4items", "ga2x3items"])
def test_ortho_penalty_enters_each_optimizer_step_exactly_once(tmp_path, gas, inner):
    """Astra P1-7 (ortho): single_item_batching's per-item backward used to add the penalty once per item (4x for a
    batch of four). The penalty now enters at step time, once, whatever the window shape."""
    f, p, w, raw = ortho_trainer(tmp_path, gas=gas, inner=inner)
    penalty_grad, self_ortho = reference_penalty_gradient()
    for step in range(gas):
        iterate(f, step, raw)
    assert len(f.seen_w) == 1 and len(f.seen_updates) == 1
    # data: sum over all backward calls of 0.1 * accum_scale / inner = 0.1; penalty: exactly one gradient
    assert torch.allclose(f.seen_w[0], 0.1 + penalty_grad, atol=1e-12)
    assert f.additional_logs["loss/ortho_self"].item() == pytest.approx(self_ortho, rel=1e-9)
    assert w.grad is None  # the step cleared it


def test_whole_epoch_window_adds_the_penalty_once_at_the_epoch_update(tmp_path):
    """Astra P1-7 (ortho): whole-epoch accumulation repeated the penalty at unit scale on every microbatch."""
    f, p, w, raw = ortho_trainer(tmp_path, gas=-1)
    penalty_grad, _ = reference_penalty_gradient()
    for step in range(3):
        iterate(f, step, raw)
    assert f.seen_w == [] and w.grad is not None
    assert torch.allclose(w.grad, torch.full_like(w, 0.3), atol=1e-12)  # three summed microbatches, no penalty yet
    # epoch rollover marks the next iteration as the update (the batch fetch does this in run())
    f.step_num = 3
    f.is_grad_accumulation_step = False
    f.grad_accumulation_step = 0
    f._run_train_step(3, [target(3)], raw)
    assert len(f.seen_w) == 1
    assert torch.allclose(f.seen_w[0], 0.4 + penalty_grad, atol=1e-12)  # four summed microbatches + one penalty


def test_ortho_gradient_is_scaled_like_the_data_gradient_under_amp(tmp_path):
    from accelerate.optimizer import AcceleratedOptimizer
    f, p, w, raw = ortho_trainer(tmp_path, gas=2)
    f.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=64.0)
    f.optimizer = AcceleratedOptimizer(raw, scaler=f.accelerator.scaler)
    penalty_grad, _ = reference_penalty_gradient()
    for step in range(2):
        iterate(f, step, raw)
    # the step pre-hook runs after unscale_: data 0.1 + one penalty gradient, both unscaled
    assert len(f.seen_w) == 1 and torch.allclose(f.seen_w[0], 0.1 + penalty_grad, atol=1e-10)


# ================================================================ RL-010: soft AND-mask consensus


def microbatches(consensus, p, grads):
    """Run one captured backward per listed gradient so p receives exactly those g_k, each as one vote."""
    for g in grads:
        with consensus.capture():
            (p * g.to(p.dtype)).sum().backward()


def test_identical_microbatches_keep_the_gradient_and_opposing_ones_cancel():
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    consensus = gc.GradConsensus([p])
    g = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    microbatches(consensus, p, [g, g, g])
    assert consensus.pending_votes() == 3
    mean = consensus.apply()
    assert torch.equal(p.grad, 3 * g) and mean.item() == pytest.approx(1.0)
    assert consensus.pending_votes() == 0 and all(not b.any() for b in consensus.abs_sum.values())
    p.grad = None
    microbatches(consensus, p, [g, -g])
    mean = consensus.apply()
    assert torch.equal(p.grad, torch.zeros_like(g)) and mean.item() == pytest.approx(0.0)
    consensus.remove()
    p.grad = None
    microbatches(consensus, p, [g])
    assert consensus.pending_votes() == 0  # hooks are gone


@pytest.mark.parametrize("power,floor", [(1.0, 0.0), (2.0, 0.0), (0.5, 0.1), (1.0, 1.0)])
def test_asymmetric_microbatches_follow_the_closed_form(power, floor):
    p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    consensus = gc.GradConsensus([p], power=power, floor=floor)
    g1 = torch.tensor([3.0, -1.0, 2.0, 0.0], dtype=torch.float64)
    g2 = torch.tensor([-1.0, -1.0, 0.5, 0.0], dtype=torch.float64)
    g3 = torch.tensor([0.5, 2.0, -2.5, 0.0], dtype=torch.float64)
    microbatches(consensus, p, [g1, g2, g3])
    s, a = g1 + g2 + g3, g1.abs() + g2.abs() + g3.abs()
    c = (s.abs() / a.clamp_min(torch.finfo(a.dtype).tiny)).clamp(0, 1)  # the never-moved coordinate scores 0
    m = floor + (1 - floor) * c ** power
    mean = consensus.apply()
    assert torch.allclose(p.grad, s * m, rtol=1e-12, atol=1e-12)
    assert mean.item() == pytest.approx(c.mean().item())
    assert c[3].item() == 0.0 and p.grad[3].item() == 0.0
    if floor == 1.0:
        assert torch.equal(p.grad, s)  # floor 1 is the identity mask


def test_scaled_gradients_give_the_same_agreement_as_unscaled():
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    grads = [torch.tensor([3.0, -1.0, 2.0], dtype=torch.float64), torch.tensor([-1.0, -1.0, 0.5], dtype=torch.float64)]
    consensus = gc.GradConsensus([p], power=2.0, floor=0.05)
    microbatches(consensus, p, grads)
    plain = consensus.apply().item(), p.grad.clone()
    p.grad = None
    microbatches(consensus, p, [g * 4096.0 for g in grads])  # what GradScaler.scale() does before backward
    scaled = consensus.apply().item(), p.grad.clone()
    assert scaled[0] == pytest.approx(plain[0], rel=1e-9)
    assert torch.allclose(scaled[1] / 4096.0, plain[1], rtol=1e-9)


def test_autograd_grad_diagnostics_outside_the_capture_scope_cast_no_votes():
    """Astra P1-1: GradNorm queries d(loss)/d(params) with torch.autograd.grad before the objective's backward; those
    hook firings used to count (2 agreeing microbatches -> 6 votes, A=6, S=2, update 0.667). Now exactly 2 votes and
    the update stays 2.0."""
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float64))
    consensus = gc.GradConsensus([p])
    for _ in range(2):
        loss = (p * 1.0).sum()
        for _ in range(2):  # the base and auxiliary GradNorm queries
            (g,) = torch.autograd.grad(loss, [p], retain_graph=True)
            assert g.item() == 1.0
        assert not consensus.capturing
        with consensus.capture():
            assert consensus.capturing
            loss.backward()
    assert consensus.pending_votes() == 2 and consensus.abs_sum[id(p)].item() == 2.0
    assert consensus.apply().item() == 1.0 and p.grad.item() == 2.0
    # a backward outside the scope records nothing, so its gradient is refused rather than miscounted
    p.grad = None
    (p * 1.0).sum().backward()
    assert consensus.pending_votes() == 0
    with pytest.raises(RuntimeError, match="without recorded microbatch votes"):
        consensus.apply()
    assert gc.capture_scope(None).__class__ is nullcontext


def test_backward_weighted_loss_captures_only_its_own_backward_as_the_vote():
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
    consensus = gc.GradConsensus([p])
    f = SDTrainer.__new__(SDTrainer)
    f.__dict__.update(accelerator=Accelerator(cpu=True), timer=lambda _: nullcontext(), additional_logs={},
                      grad_consensus=consensus, lora_ortho=None)
    g = torch.tensor([1.0, -2.0], dtype=torch.float64)
    for _ in range(2):
        loss = (p * g).sum()
        for _ in range(2):  # GradNorm-style diagnostics (training_extras.augment) before the objective backward
            torch.autograd.grad(loss, [p], retain_graph=True)
        f.backward_weighted_loss(loss, torch.tensor([1.0], dtype=torch.float64), 0.5)
    assert consensus.pending_votes() == 2
    assert consensus.apply().item() == 1.0 and torch.equal(p.grad, g)  # 2 x 0.5 x g, fully agreeing


def test_half_precision_gradients_accumulate_in_float32_without_overflow_or_a_half_floor():
    """Astra P1-2: fp16 +40000 and -30000 (S = 10000 finite, A overflowed to inf in fp16: masked update 0 instead of
    1428.57); two agreeing 2^-20 gradients (below the fp16 normal floor) were attenuated 32x."""
    p = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
    consensus = gc.GradConsensus([p])
    microbatches(consensus, p, [torch.tensor([40000.0]), torch.tensor([-30000.0])])
    assert p.grad.dtype == torch.float16 and p.grad.item() == 10000.0
    assert consensus.abs_sum[id(p)].dtype == torch.float32 and consensus.abs_sum[id(p)].item() == 70000.0
    mean = consensus.apply()
    assert p.grad.dtype == torch.float16 and p.grad.item() == pytest.approx(10000.0 / 7.0, rel=1e-3)  # 1428.57 -> 1429 in fp16
    assert mean.item() == pytest.approx(1.0 / 7.0, rel=1e-5)
    p.grad = None
    tiny = torch.tensor([2.0 ** -20])
    microbatches(consensus, p, [tiny, tiny])
    assert p.grad.item() == 2.0 ** -19
    assert consensus.apply().item() == 1.0 and p.grad.item() == 2.0 ** -19  # unattenuated (the fp16 floor gave 1/32)
    # bf16 and fp32 parameters accumulate in float32 too; float64 keeps float64
    for dtype, acc in ((torch.bfloat16, torch.float32), (torch.float16, torch.float32), (torch.float32, torch.float32),
                       (torch.float64, torch.float64)):
        assert gc.accumulation_dtype(dtype) == acc
    q = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    other = gc.GradConsensus([q])
    microbatches(other, q, [torch.tensor([1.0, -1.0]), torch.tensor([1.0, 1.0])])
    assert other.abs_sum[id(q)].dtype == torch.float32
    other.apply()
    assert q.grad.dtype == torch.bfloat16 and q.grad.tolist() == [2.0, 0.0]


def test_apply_refuses_a_gradient_without_votes_and_handles_untouched_parameters():
    p, q = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
    consensus = gc.GradConsensus([{"params": [p, q]}])
    microbatches(consensus, p, [torch.tensor([1.0, 2.0])])
    assert consensus.apply().item() == pytest.approx(1.0) and q.grad is None  # q never received a gradient
    p.grad = torch.ones(2)  # restored from elsewhere, never observed
    with pytest.raises(RuntimeError, match="without recorded microbatch votes"):
        consensus.apply()
    assert torch.equal(p.grad, torch.ones(2))  # a refused apply changes nothing
    consensus.reset()
    p.grad = None
    assert consensus.apply() is None


def test_refusals_for_fused_optimizers_parameter_swapping_and_single_microbatch_windows():
    cfg = train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2)
    gc.check_optimizer_support(cfg, None, steps_in_backward=False)
    with pytest.raises(ValueError, match="updates parameters inside backward"):
        gc.check_optimizer_support(cfg, None, steps_in_backward=True)
    with pytest.raises(ValueError, match="do_paramiter_swapping"):
        gc.check_optimizer_support(train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2,
                                                do_paramiter_swapping=True), None, steps_in_backward=False)
    gc.check_optimizer_support(train_config(), None, steps_in_backward=True)  # off: nothing to refuse
    with pytest.raises(ValueError, match="at least two microbatches"):
        gc.validate_config(train_config(grad_consensus_mode="soft_and"))
    assert gc.validate_config(train_config(grad_consensus_mode="soft_and", gradient_accumulation=3)) == "soft_and"
    assert gc.attach_from_config(train_config(), None) is None
    # the real trainer check refuses a fused backward-stepping optimizer before training
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    host = SimpleNamespace(train_config=train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2,
                                                     loss_type=None, dpo_feedback=None), accelerator=None)
    fused = SimpleNamespace(steps_in_backward=True, param_groups=[])
    with pytest.raises(ValueError, match="fused"):
        BaseSDTrainProcess._check_accumulation_support(host, fused)


def test_soft_and_refuses_single_item_batching_whole_epoch_windows_and_multi_process_launches():
    """Astra P1-7 (consensus): single_item_batching cast one vote per item, whole-epoch -1 has no fixed window, and
    under DDP the reduced S met each rank's local A (updates 2 and 1 on two ranks)."""
    with pytest.raises(ValueError, match="single_item_batching"):
        gc.validate_config(train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, single_item_batching=True))
    with pytest.raises(ValueError, match="whole-epoch"):
        gc.validate_config(train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=-1))
    gc.validate_config(train_config(gradient_accumulation_steps=-1, single_item_batching=True))  # off: both fine
    ok = train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2)
    gc.check_optimizer_support(ok, None, steps_in_backward=False, num_processes=1)
    with pytest.raises(ValueError, match="single-process"):
        gc.check_optimizer_support(ok, None, steps_in_backward=False, num_processes=2)
    gc.check_optimizer_support(train_config(gradient_accumulation_steps=-1), None, False, num_processes=4)  # off
    # the startup check sees fields set after the config-time validators (single_item_batching) and the process count
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    late = train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, loss_type=None, dpo_feedback=None)
    late.single_item_batching = True
    with pytest.raises(ValueError, match="single_item_batching"):
        BaseSDTrainProcess._check_accumulation_support(SimpleNamespace(train_config=late, accelerator=None),
                                                       SimpleNamespace(steps_in_backward=False, param_groups=[]))
    host = SimpleNamespace(train_config=train_config(grad_consensus_mode="soft_and", gradient_accumulation_steps=2,
                                                     loss_type=None, dpo_feedback=None),
                           accelerator=SimpleNamespace(num_processes=2, scaler=None))
    with pytest.raises(ValueError, match="single-process"):
        BaseSDTrainProcess._check_accumulation_support(host, SimpleNamespace(steps_in_backward=False, param_groups=[]))
    host.accelerator.num_processes = 1
    BaseSDTrainProcess._check_accumulation_support(host, SimpleNamespace(steps_in_backward=False, param_groups=[]))


# ---------------------------------------------------------------- through the real SDTrainer loop


def consensus_trainer(tmp_path, gas=2, rawr=False, optimizer="sgd", optimizer_params=None, power=1.0, floor=0.0,
                      attach=True, dtype=torch.float64, gradnorm_probe=False):
    """The harness trainer with consensus attached; its objective backward runs inside the capture scope exactly as
    SDTrainer.backward_weighted_loss does. ``gradnorm_probe`` adds GradNorm-style torch.autograd.grad queries of the
    loss before the backward (the hooks fire for those too)."""
    f, p, raw = trainer(tmp_path, gas=gas, rawr=rawr, optimizer=optimizer, optimizer_params=optimizer_params, dtype=dtype)
    f.additional_logs = {}
    f.train_config.grad_consensus_mode = "soft_and" if attach else None
    f.train_config.grad_consensus_power = power
    f.train_config.grad_consensus_floor = floor
    f.grad_consensus = gc.attach_from_config(f.train_config, f.optimizer)
    inner = f.train_single_accumulation

    def captured(target, accum_scale):
        if gradnorm_probe:
            x = p if p.dtype == torch.float64 else p.float()
            loss = (x - target).square().mean()
            for _ in range(2):
                torch.autograd.grad(loss, [p], retain_graph=True)
        with gc.capture_scope(f.grad_consensus):
            return inner(target, accum_scale)

    f.train_single_accumulation = captured
    return f, p, raw


def expected_window(p0, steps, gas, power=1.0, floor=0.0):
    """Closed form of the harness: g_k = accum_scale * (p - target(step_k)), accum_scale = 1 / gas."""
    grads = [(p0 - target(step)) / gas for step in steps]
    s = sum(grads)
    a = sum(g.abs() for g in grads)
    c = (s.abs() / (a + gc.EPS)).clamp(0, 1)
    return s * (floor + (1 - floor) * c ** power), c.mean()


@pytest.mark.parametrize("gradnorm_probe", [False, True], ids=["plain", "gradnorm_probe"])
def test_hook_train_loop_applies_the_mask_before_the_update_and_logs_the_agreement(tmp_path, gradnorm_probe):
    f, p, raw = consensus_trainer(tmp_path, gas=2, gradnorm_probe=gradnorm_probe)
    p0 = p.detach().clone()
    for step in range(2):
        iterate(f, step, raw)
    masked, mean_c = expected_window(p0, [0, 1], 2)
    assert len(f.seen_updates) == 1
    assert f.grad_consensus.last_votes == 2  # the diagnostics' hook firings cast no votes
    assert torch.allclose(f.seen_updates[0][1], masked, atol=1e-12)
    assert torch.allclose(p.detach(), p0 - masked, atol=1e-12)  # SGD lr 1
    assert f.additional_logs["grad/consensus_mean"].item() == pytest.approx(mean_c.item())
    assert mean_c.item() == pytest.approx(0.5)  # coordinate 0 flips sign between the two targets, coordinate 1 agrees
    assert f.grad_consensus.pending_votes() == 0 and p.grad is None
    # the next window starts clean and is masked on its own microbatches only
    p1 = p.detach().clone()
    for step in range(2, 4):
        iterate(f, step, raw)
    masked2, _ = expected_window(p1, [2, 3], 2)
    assert torch.allclose(f.seen_updates[1][1], masked2, atol=1e-12)


def test_default_off_is_bit_for_bit_the_plain_accumulation(tmp_path):
    a, pa, raw_a = trainer(tmp_path / "a", gas=2, rawr=False, optimizer="sgd")
    b, pb, raw_b = consensus_trainer(tmp_path / "b", gas=2, attach=False)
    assert b.grad_consensus is None
    for step in range(4):
        iterate(a, step, raw_a)
        iterate(b, step, raw_b)
        assert torch.equal(pa, pb)
    assert equal([u[1] for u in a.seen_updates], [u[1] for u in b.seen_updates])
    assert "grad/consensus_mean" not in b.additional_logs


def test_oom_discard_resets_the_window_accumulators(tmp_path):
    f, p, raw = consensus_trainer(tmp_path, gas=4)
    iterate(f, 0, raw)
    iterate(f, 1, raw)
    assert f.grad_consensus.pending_votes() == 2
    f.oom_plan = {2: "after_backward"}
    assert iterate(f, 2, raw)  # OOM: the whole window is discarded
    assert f.grad_consensus.pending_votes() == 0 and all(not b.any() for b in f.grad_consensus.abs_sum.values())
    assert p.grad is None
    p0 = p.detach().clone()
    for step in range(3, 7):
        iterate(f, step, raw)
    masked, _ = expected_window(p0, [3, 4, 5, 6], 4)
    assert torch.allclose(f.seen_updates[0][1], masked, atol=1e-12)


@pytest.mark.parametrize("name,params", [("automagic3", {"fused": False}), ("automagic4", {"fused": False})])
def test_hidden_buffer_optimizers_still_vote_per_microbatch(tmp_path, name, params):
    # bf16 parameters: these optimizers move each microbatch's gradient into a stochastic-rounding buffer
    # (Adafactor's accumulation path is CUDA-only, so it cannot be exercised here)
    f, p, raw = consensus_trainer(tmp_path, gas=2, optimizer=name, optimizer_params=params, dtype=torch.bfloat16)
    iterate(f, 0, raw)
    assert p.grad is None  # the gradient lives in the hidden buffer between microbatches
    assert f.grad_consensus.pending_votes() == 1  # the pre-hook saw g_1 even though p.grad moved to the hidden buffer
    assert f.grad_consensus.abs_sum[id(p)].dtype == torch.float32  # bf16 |g| summed in float32
    iterate(f, 1, raw)
    assert "grad/consensus_mean" in f.additional_logs
    assert f.additional_logs["grad/consensus_mean"].item() == pytest.approx(0.5, abs=0.02)
    assert f.grad_consensus.pending_votes() == 0


def test_rawr_mid_window_pair_carries_the_accumulators_and_resumes_exactly(tmp_path):
    gas, save_step = 4, 1
    a, pa, raw_a = consensus_trainer(tmp_path / "a", gas=gas, rawr=True, power=2.0, floor=0.1)
    for step in range(save_step + 1):
        iterate(a, step, raw_a, save_every=save_step)
    assert a.grad_consensus.pending_votes() == 2
    saved = torch.load(tmp_path / "a/optimizer.pt", map_location="cpu", weights_only=True)
    state = saved[rc.KEY]["training_state"]
    assert state["grad_consensus"]["votes"] == [[2]] and state["grad_scale"] == 1.0
    expected_abs = (pa.detach() - target(0)).abs() / gas + (pa.detach() - target(1)).abs() / gas
    assert torch.allclose(state["grad_consensus"]["abs_grad_sum"][0][0], expected_abs, atol=1e-12)
    resume_at = rc.completed_step(save_step, a._checkpoint_completed_step, a._rawr_checkpoint_config)
    b, pb, raw_b = consensus_trainer(tmp_path / "b", gas=gas, rawr=True, power=2.0, floor=0.1)
    pb.data.copy_(pa.data)
    b.optimizer.load_state_dict(saved)
    captured = rc.capture(saved)
    for g in b.optimizer.param_groups:
        g["lr"] = g["initial_lr"] = .01
    b.lr_scheduler = create_scheduler(b.optimizer, "easy:RAWR", 40, SCHEDULER)
    assert rc.restore(b.lr_scheduler, captured, b._rawr_checkpoint_config, resume_at)
    b.optimizer.zero_grad()
    b.grad_consensus.reset()
    b.grad_accumulation_step = rc.restore_training_state(b.optimizer, captured, b.train_config, resume_at)
    rc.restore_consensus_state(b, captured)
    assert b.grad_consensus.pending_votes() == 2
    assert torch.equal(b.grad_consensus.abs_sum[id(pb)], a.grad_consensus.abs_sum[id(pa)])
    for step in range(resume_at, resume_at + 6):
        iterate(a, step, raw_a)
        iterate(b, step, raw_b)
        assert torch.equal(pa, pb)
        assert equal(a.optimizer.state_dict(), b.optimizer.state_dict())
    assert len(a.seen_updates) == len(b.seen_updates) == 2
    assert all(torch.equal(x[1], y[1]) for x, y in zip(a.seen_updates, b.seen_updates))
    assert a.additional_logs["grad/consensus_mean"].item() == pytest.approx(b.additional_logs["grad/consensus_mean"].item())


def amp_consensus_trainer(tmp_path, init_scale, gas=2):
    """Consensus trainer under a CPU GradScaler whose objective is +p at even steps and -p at odd steps, so a window
    of two microbatches cancels exactly."""
    from accelerate.optimizer import AcceleratedOptimizer
    f, p, raw = consensus_trainer(tmp_path, gas=gas, rawr=True)
    f.accelerator.scaler = torch.amp.GradScaler("cpu", init_scale=init_scale)
    f.optimizer = AcceleratedOptimizer(raw, scaler=f.accelerator.scaler)

    def train_one(target, accum_scale):
        loss = (p * (1.0 if f.step_num % 2 == 0 else -1.0)).sum()
        with f.grad_consensus.capture():
            f.accelerator.backward(loss * accum_scale)
        return loss.detach()

    f.train_single_accumulation = train_one
    return f, p, raw


def test_rawr_partial_window_saved_at_one_amp_scale_resumes_at_another_and_still_cancels(tmp_path):
    """Astra P1-3A: +1 saved at GradScaler scale 8, -1 added after resuming at scale 16. Unfixed, the window gave an
    unscaled masked gradient of -1/6; the pending gradient and |g_k| sums are now rescaled to the resumed scale and
    the window cancels to exactly 0."""
    a, pa, raw_a = amp_consensus_trainer(tmp_path / "a", init_scale=8.0)
    iterate(a, 0, raw_a, save_every=1, start=-1)  # +1: saved mid-window right after the first microbatch
    saved = torch.load(tmp_path / "a/optimizer.pt", map_location="cpu", weights_only=True)
    state = saved[rc.KEY]["training_state"]
    assert state["grad_scale"] == 8.0 and state["next_accumulation_step"] == 2
    assert torch.equal(state["gradients"][0][0], torch.full_like(pa, 4.0))  # accum_scale 0.5 x scale 8 x (+1)
    assert torch.equal(state["grad_consensus"]["abs_grad_sum"][0][0], torch.full_like(pa, 4.0))
    resume_at = rc.completed_step(0, a._checkpoint_completed_step, a._rawr_checkpoint_config)
    b, pb, raw_b = amp_consensus_trainer(tmp_path / "b", init_scale=16.0)
    pb.data.copy_(pa.data)
    b.optimizer.load_state_dict(saved)
    captured = rc.capture(saved)
    for g in b.optimizer.param_groups:
        g["lr"] = g["initial_lr"] = .01
    b.lr_scheduler = create_scheduler(b.optimizer, "easy:RAWR", 40, SCHEDULER)
    assert rc.restore(b.lr_scheduler, captured, b._rawr_checkpoint_config, resume_at)
    b.optimizer.zero_grad()
    b.grad_consensus.reset()
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the scaler state is recorded: no "assumed" warning
        b.grad_accumulation_step = rc.restore_training_state(b.optimizer, captured, b.train_config, resume_at)
        rc.restore_consensus_state(b, captured)
    # Full GradScaler state was restored (scale 8.0, not fresh 16.0), so pending grads stay at 4.0 and the next
    # microbatch runs at the exact saved scale 8.0 (preventing post-resume FP16 overflow).
    assert b.optimizer.scaler.get_scale() == 8.0
    assert rc.pending_grad_rescale(b.optimizer, state) == 1.0
    assert torch.equal(pb.grad, torch.full_like(pb, 4.0))
    assert torch.equal(b.grad_consensus.abs_sum[id(pb)], torch.full_like(pb, 4.0))
    p_before = pb.detach().clone()
    iterate(b, resume_at, raw_b)  # -1 at restored scale 8: S = 4 - 4 = 0, A = 8, c = 0
    assert len(b.seen_updates) == 1 and torch.equal(b.seen_updates[0][1], torch.zeros_like(pb))
    assert torch.equal(pb, p_before) and b.additional_logs["grad/consensus_mean"].item() == 0.0
    # A partial AMP checkpoint missing full grad_scaler state (even if grad_scale is present) is refused under AMP
    # so a fresh scaler at a different scale cannot overflow the next backward or corrupt a BF16 signed sum.
    scale_only = dict(state)
    del scale_only["grad_scaler"]
    b2, pb2, raw_b2 = amp_consensus_trainer(tmp_path / "b2", init_scale=16.0)
    pb2.data.copy_(pa.data)
    saved2 = copy.deepcopy(saved)
    del saved2[rc.KEY]["training_state"]["grad_scaler"]
    b2.optimizer.load_state_dict(saved2)
    cap2 = rc.capture(saved2)
    with pytest.raises(ValueError, match="missing saved AMP GradScaler"):
        rc.restore_training_state(b2.optimizer, cap2, b2.train_config, resume_at)
    with pytest.raises(ValueError, match="missing saved AMP GradScaler"):
        rc.pending_grad_rescale(b2.optimizer, scale_only)
    # a legacy partial pair missing grad_scale/grad_scaler is also REFUSED when AMP is enabled
    legacy = dict(state)
    del legacy["grad_scale"]
    del legacy["grad_scaler"]
    with pytest.raises(ValueError, match="missing saved AMP GradScaler"):
        rc.pending_grad_rescale(b.optimizer, legacy)
    # when AMP is disabled, a legacy pair warns and uses 1.0
    plain_opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)
    with pytest.warns(RuntimeWarning, match="predates the saved AMP gradient scale"):
        assert rc.pending_grad_rescale(plain_opt, legacy) == 1.0
    with pytest.raises(ValueError, match="gradient scale"):
        rc.pending_grad_rescale(b.optimizer, {**state, "grad_scale": 0.0})
    assert rc.pending_grad_rescale(b.optimizer, {**state, "gradients": [[None]]}) == 1.0  # nothing pending


def test_restore_refuses_a_pending_gradient_with_zero_votes_and_votes_without_a_gradient(tmp_path):
    """Astra P1-3B: a malformed partial payload with a saved gradient but zero votes for that parameter passed
    validation and would have applied an undefined mask."""
    a, pa, raw_a = consensus_trainer(tmp_path / "a", gas=4, rawr=True)
    for step in range(2):
        iterate(a, step, raw_a, save_every=1)
    saved = torch.load(tmp_path / "a/optimizer.pt", map_location="cpu", weights_only=True)
    assert saved[rc.KEY]["training_state"]["grad_consensus"]["votes"] == [[2]]
    saved[rc.KEY]["training_state"]["grad_consensus"] = {"abs_grad_sum": [[None]], "votes": [[0]], "power": 1.0, "floor": 0.0}
    b, pb, raw_b = consensus_trainer(tmp_path / "b", gas=4, rawr=True)
    captured = rc.capture(saved)
    b.grad_accumulation_step = rc.restore_training_state(b.optimizer, captured, b.train_config, 2)
    assert pb.grad is not None
    with pytest.raises(ValueError, match="pending gradient disagree"):
        rc.restore_consensus_state(b, captured)
    assert b.grad_consensus.pending_votes() == 0  # a refused restore changes nothing
    # the reverse: votes and an accumulator for a parameter that has no pending gradient
    b.optimizer.zero_grad(set_to_none=True)
    with pytest.raises(ValueError, match="pending gradient disagree"):
        b.grad_consensus.load_state_dict({"abs_grad_sum": [[torch.ones_like(pb)]], "votes": [[2]], "power": 1.0, "floor": 0.0},
                                         b.optimizer)


def test_rawr_pair_without_accumulators_is_refused_mid_window_and_accepted_at_a_boundary(tmp_path):
    a, pa, raw_a = trainer(tmp_path / "a", gas=4, rawr=True)  # consensus off while saving
    for step in range(2):
        iterate(a, step, raw_a, save_every=1)
    saved = torch.load(tmp_path / "a/optimizer.pt", map_location="cpu", weights_only=True)
    assert "grad_consensus" not in saved[rc.KEY]["training_state"]
    b, pb, raw_b = consensus_trainer(tmp_path / "b", gas=4, rawr=True)
    captured = rc.capture(saved)
    b.grad_accumulation_step = rc.restore_training_state(b.optimizer, captured, b.train_config, 2)
    with pytest.raises(ValueError, match="without grad consensus accumulators"):
        rc.restore_consensus_state(b, captured)
    # a boundary pair (saved right after the window's update at step 3: no pending gradients) needs nothing
    c, pc, raw_c = trainer(tmp_path / "c", gas=4, rawr=True)
    for step in range(4):
        iterate(c, step, raw_c, save_every=3)
    saved = torch.load(tmp_path / "c/optimizer.pt", map_location="cpu", weights_only=True)
    d, pd, raw_d = consensus_trainer(tmp_path / "d", gas=4, rawr=True)
    rc.restore_consensus_state(d, rc.capture(saved))
    assert d.grad_consensus.pending_votes() == 0
    rc.restore_consensus_state(d, None)  # no pair at all


def test_consensus_state_dict_round_trip_validates_shapes_and_groups():
    p, q = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3))
    optimizer = torch.optim.SGD([{"params": [p]}, {"params": [q]}], lr=1.0)
    consensus = gc.GradConsensus(optimizer, power=1.5, floor=0.2)
    microbatches(consensus, p, [torch.tensor([1.0, -1.0]), torch.tensor([2.0, 0.5])])
    state = consensus.state_dict(optimizer)
    assert state["votes"] == [[2], [0]] and state["abs_grad_sum"][1] == [None]
    assert torch.equal(state["abs_grad_sum"][0][0], torch.tensor([3.0, 1.5]))
    assert (state["power"], state["floor"]) == (1.5, 0.2)
    other = gc.GradConsensus(optimizer)
    other.load_state_dict(state, optimizer)
    assert other.pending_votes() == 2 and torch.equal(other.abs_sum[id(p)], torch.tensor([3.0, 1.5]))
    bad = {"abs_grad_sum": [[torch.zeros(5)], [None]], "votes": [[2], [0]]}
    with pytest.raises(ValueError, match="shape"):
        other.load_state_dict(bad, optimizer)
    with pytest.raises(ValueError, match="groups"):
        other.load_state_dict({"abs_grad_sum": [[None]], "votes": [[0]]}, optimizer)
    with pytest.raises(ValueError, match="disagree"):
        other.load_state_dict({"abs_grad_sum": [[None], [None]], "votes": [[2], [0]]}, optimizer)
    with pytest.raises(ValueError, match="pending gradient disagree"):  # p holds a gradient, the payload says no votes
        other.load_state_dict({"abs_grad_sum": [[None], [None]], "votes": [[0], [0]]}, optimizer)
    assert other.pending_votes() == 2  # failed loads change nothing
    other.rescale(2.0)
    assert torch.equal(other.abs_sum[id(p)], torch.tensor([6.0, 3.0]))
    with pytest.raises(ValueError):
        other.rescale(0.0)


def test_astra_reaudit_bf16_all_positive_votes_are_not_attenuated():
    p = torch.nn.Parameter(torch.zeros(2, dtype=torch.bfloat16))
    opt = torch.optim.SGD([p], lr=1.0)
    cons = gc.GradConsensus(opt, power=1.0, floor=0.0)
    # 256 + 1 rounds to 256 in bf16 p.grad, while fp32 A = 257 -> wide signed sum keeps c = 1.0
    microbatches(cons, p, [torch.tensor([256.0, 1.0], dtype=torch.bfloat16),
                           torch.tensor([1.0, 256.0], dtype=torch.bfloat16)])
    mean_c = cons.apply()
    assert mean_c.item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(p.grad, torch.tensor([256.0, 256.0], dtype=torch.bfloat16))
    # 512 votes of +1 saturate bf16 p.grad at 256; wide signed sum keeps c = 1.0 (not 0.5 -> 128)
    p.grad = None
    microbatches(cons, p, [torch.ones(2, dtype=torch.bfloat16)] * 512)
    mean_c = cons.apply()
    assert mean_c.item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(p.grad, torch.tensor([256.0, 256.0], dtype=torch.bfloat16))


def test_astra_reaudit_guided_loss_refused_with_grad_consensus():
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    cfg = cm.TrainConfig(grad_consensus_mode="soft_and", gradient_accumulation_steps=2)
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(2))], lr=0.1)
    with pytest.raises(ValueError, match="guided loss"):
        gc.check_optimizer_support(cfg, opt, steps_in_backward=False, num_processes=1, do_guided_loss=True)
    fake = SimpleNamespace(grad_consensus=object())
    with pytest.raises(ValueError, match="guided"):
        SDTrainer.get_guided_loss(fake, None, None, False, [], None, {}, None, None)


def test_astra_reaudit_ortho_apply_gradient_handles_parameter_swapping_and_frozen_modules():
    m1 = linear_lora("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q", 4, 8, seed=1)
    m2 = linear_lora("lora_unet_down_blocks_0_attentions_0_transformer_blocks_0_attn1_to_k", 4, 8, seed=2)
    reg = lo.OrthoRegularizer([m1, m2], self_weight=0.1, bank_weight=0.0)
    # Simulate Adafactor parameter swapping freezing m2
    m2.lora_down.weight.requires_grad_(False)
    logs = reg.apply_gradient()
    assert "loss/ortho_self" in logs
    assert m1.lora_down.weight.grad is not None and m2.lora_down.weight.grad is None
    # All frozen: returns logs cleanly without raising
    m1.lora_down.weight.requires_grad_(False)
    m1.lora_down.weight.grad = None
    logs2 = reg.apply_gradient()
    assert "loss/ortho_self" in logs2 and m1.lora_down.weight.grad is None


def test_astra_reaudit_comfy_diffusion_model_sdxl_and_live_cp_target_and_exact_zero_ba(tmp_path):
    # 1. Native ComfyUI SDXL diffusion_model.* routes to unet:, while DiT diffusion_model.* stays transformer:
    assert lo.canonical_module_name("diffusion_model.input_blocks.4.1.proj_in") == \
        lo.canonical_module_name("unet.down_blocks.1.attentions.0.proj_in")
    assert lo.canonical_module_name("diffusion_model.middle_block.1.proj_in") == \
        lo.canonical_module_name("lora_unet_mid_block_attentions_0_proj_in")
    assert lo.canonical_module_name("diffusion_model.layers.0.proj.q") == "transformer:layers_0_proj_q"
    # 2. Live LyCORIS CP Conv2d target (with lora_mid 3x3) matches identical CP bank (54 == 54) and gets gradients
    cp_mod = SimpleNamespace(
        lora_name="lora_unet_down_blocks_0_resnets_0_conv1",
        lora_down=torch.nn.Conv2d(6, 4, kernel_size=1, bias=False),
        lora_mid=torch.nn.Conv2d(4, 4, kernel_size=3, bias=False),
        lora_up=torch.nn.Conv2d(4, 8, kernel_size=1, bias=False),
    )
    bank_path = tmp_path / "cp_bank.safetensors"
    save_file({
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_down.weight": cp_mod.lora_down.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_mid.weight": cp_mod.lora_mid.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_up.weight": cp_mod.lora_up.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.alpha": torch.tensor(4.0),
    }, str(bank_path))
    net = FakeNetwork([cp_mod])
    cfg = cm.TrainConfig(ortho_self_weight=0.0, ortho_bank_weight=0.1, ortho_bank_paths=[str(bank_path)])
    reg = lo.from_config(cfg, net)
    assert reg is not None and reg.bank_bases[0].shape[1] == 6 * 3 * 3
    reg.apply_gradient()
    assert cp_mod.lora_down.weight.grad is not None and cp_mod.lora_mid.weight.grad is not None
    # 3. Exactly zero BA (3 identical A rows and B=[1, 1, -2]) returns 0-row basis instead of roundoff rank-1
    a_row = torch.randn(1, 16, dtype=torch.float32)
    zero_entry = {
        "down": a_row.repeat(3, 1),
        "up": torch.tensor([[1.0, 1.0, -2.0], [2.0, 2.0, -4.0]], dtype=torch.float32),
        "alpha": 3.0, "scalar": None,
    }
    assert lo.bank_basis([zero_entry], basis="delta").shape == (0, 16)


def test_apply_gradient_per_module_matches_penalty_across_dtypes_bank_and_cp(tmp_path):
    """Per-module apply_gradient() must match single-graph penalty() backward across bf16/fp32, frozen & CP modules."""
    cp_mod = SimpleNamespace(
        lora_name="lora_unet_down_blocks_0_resnets_0_conv1",
        lora_down=torch.nn.Conv2d(6, 4, kernel_size=1, bias=False),
        lora_mid=torch.nn.Conv2d(4, 4, kernel_size=3, bias=False),
        lora_up=torch.nn.Conv2d(4, 8, kernel_size=1, bias=False),
    )
    cp_ref = SimpleNamespace(
        lora_name="lora_unet_down_blocks_0_resnets_0_conv1",
        lora_down=copy.deepcopy(cp_mod.lora_down),
        lora_mid=copy.deepcopy(cp_mod.lora_mid),
        lora_up=copy.deepcopy(cp_mod.lora_up),
    )
    m_fp32 = linear_lora("lora_unet_down_blocks_1_attentions_0_proj_in", r=4, d_in=16, seed=3, dtype=torch.float32)
    m_bf16 = linear_lora("lora_unet_up_blocks_1_attentions_0_proj_out", r=4, d_in=16, seed=4, dtype=torch.bfloat16)
    m_frozen = linear_lora("lora_unet_unmatched", r=4, d_in=16, seed=5, dtype=torch.float32)
    m_frozen.lora_down.weight.requires_grad_(False)

    bank_path = tmp_path / "mixed_bank.safetensors"
    save_file({
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_down.weight": cp_mod.lora_down.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_mid.weight": cp_mod.lora_mid.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.lora_up.weight": cp_mod.lora_up.weight.detach().clone(),
        "lora_unet_down_blocks_0_resnets_0_conv1.alpha": torch.tensor(4.0),
        "lora_unet_down_blocks_1_attentions_0_proj_in.lora_down.weight": m_fp32.lora_down.weight.detach().clone(),
        "lora_unet_down_blocks_1_attentions_0_proj_in.lora_up.weight": torch.randn(12, 4),
        "lora_unet_down_blocks_1_attentions_0_proj_in.alpha": torch.tensor(4.0),
    }, str(bank_path), metadata={"format": "pt"})

    mods_new = [cp_mod, m_fp32, m_bf16, m_frozen]
    mods_ref = [cp_ref, copy.deepcopy(m_fp32), copy.deepcopy(m_bf16), copy.deepcopy(m_frozen)]
    cfg = cm.TrainConfig(ortho_self_weight=0.25, ortho_bank_weight=0.6, ortho_bank_paths=[str(bank_path)])
    with pytest.warns(RuntimeWarning, match="matches 2 of the network's 4"):
        reg_new = lo.from_config(cfg, FakeNetwork(mods_new))
    with pytest.warns(RuntimeWarning, match="matches 2 of the network's 4"):
        reg_ref = lo.from_config(cfg, FakeNetwork(mods_ref))

    scale = 2.5
    logs_new = reg_new.apply_gradient("cpu", scale=scale)
    loss_ref, logs_ref = reg_ref.penalty("cpu")
    ref_params = [p for m in mods_ref for p in lo._module_down_params(m) if p.requires_grad]
    ref_grads = torch.autograd.grad(loss_ref * scale, ref_params, allow_unused=True)
    for p, g in zip(ref_params, ref_grads):
        p.grad = g.to(dtype=p.dtype) if g is not None else None

    assert logs_new["loss/ortho_self"].item() == pytest.approx(logs_ref["loss/ortho_self"].item(), rel=1e-6, abs=1e-6)
    assert logs_new["loss/ortho_bank"].item() == pytest.approx(logs_ref["loss/ortho_bank"].item(), rel=1e-6, abs=1e-6)
    assert m_frozen.lora_down.weight.grad is None

    new_params = [p for m in mods_new for p in lo._module_down_params(m) if p.requires_grad]
    for p_new, p_ref in zip(new_params, ref_params):
        assert p_new.grad is not None and p_ref.grad is not None
        if p_new.dtype == torch.float32:
            assert (p_new.grad - p_ref.grad).abs().max().item() < 1e-6
        else:
            # bf16 has 7 mantissa bits (~7.8e-3 ULP step), so scaling before vs after fp32 autograd can differ by 1 ULP
            assert torch.allclose(p_new.grad.float(), p_ref.grad.float(), rtol=1e-2, atol=1e-4)
