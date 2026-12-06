"""RL-003 orthogonal LoRA regularisation (toolkit/lora_ortho.py) and RL-010 soft AND-mask gradient consensus
(toolkit/grad_consensus.py): math, default-off parity, trainer integration, OOM discard and RAWR mid-window state.

Reuses the real-SDTrainer harness of tests/test_accumulation_window.py (real hook_train_loop, real accumulation
window, real RAWR serialisers). CPU only: run with CUDA_VISIBLE_DEVICES=-1.
"""
import math
import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from test_accumulation_window import SCHEDULER, cpu_only, equal, iterate, target, trainer  # noqa: F401 (autouse)
from toolkit import config_modules as cm
from toolkit import grad_consensus as gc
from toolkit import lora_ortho as lo
from training_extras import rawr_checkpoint as rc
from training_extras.optim import create_scheduler

REAL_BANK = r"E:\ai_training\rl010\loras\ms_02_s202.safetensors"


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
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name in names:
        prefix = name.replace("lora_unet_", "unet.").replace("_", ".") if diffusers else name
        down, up = ("lora_A", "lora_B") if diffusers else ("lora_down", "lora_up")
        tensors[f"{prefix}.{down}.weight"] = torch.randn(r, d_in, generator=g)
        tensors[f"{prefix}.{up}.weight"] = torch.randn(d_out, r, generator=g)
        if not diffusers:
            tensors[f"{prefix}.alpha"] = torch.tensor(2.0)
    for name in conv_names:
        tensors[f"{name}.lora_down.weight"] = torch.randn(r, 6, 3, 3, generator=g)
        tensors[f"{name}.lora_up.weight"] = torch.randn(5, r, 1, 1, generator=g)
        tensors[f"{name}.alpha"] = torch.tensor(2.0)
    save_file(tensors, str(path), metadata={"format": "pt"})
    return str(path)


def train_config(**kw):
    base = dict(ortho_self_weight=0.0, ortho_bank_paths=[], ortho_bank_weight=0.0, ortho_bank_energy=0.99,
                ortho_bank_basis="down", grad_consensus_mode=None, grad_consensus_power=1.0, grad_consensus_floor=0.0,
                gradient_accumulation_steps=1, gradient_accumulation=1, optimizer="adamw", do_paramiter_swapping=False)
    base.update(kw)
    return SimpleNamespace(**base)


def self_ortho_reference(weights):
    total = 0.0
    for w in weights:
        a = F.normalize(w.flatten(1).double(), dim=-1, eps=1e-8)
        total += ((a @ a.T - torch.eye(a.shape[0], dtype=a.dtype)).square().sum() / a.shape[0]).item()
    return total / len(weights)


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
    bank_b = kohya_bank(tmp_path / "bank_b.safetensors", names[:1], seed=4, diffusers=True)
    modules = [linear_lora(name, seed=7 + i) for i, name in enumerate(names)] + [linear_lora("lora_unet_unmatched", seed=9)]
    cfg = train_config(ortho_bank_weight=1.0, ortho_bank_paths=[bank_a, bank_b], ortho_bank_energy=1.0)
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


def test_ga1_and_ga4_accumulate_the_same_ortho_gradient():
    modules = [linear_lora("lora_unet_a", seed=3, dtype=torch.float64), conv_lora("lora_unet_b", seed=4, dtype=torch.float64)]
    reg = lo.from_config(train_config(ortho_self_weight=0.25), FakeNetwork(modules))
    params = [m.lora_down.weight for m in modules]

    def accumulate(k):
        for p in params:
            p.grad = None
        for _ in range(k):  # the trainer adds penalty * accum_scale, accum_scale = 1 / k, to every microbatch
            penalty, _ = reg.penalty("cpu")
            (penalty * (1.0 / k)).backward()
        return [p.grad.clone() for p in params]

    one, four = accumulate(1), accumulate(4)
    for a, b in zip(one, four):
        assert torch.allclose(a, b, rtol=1e-12, atol=1e-14)


def test_backward_weighted_loss_is_unchanged_when_off_and_adds_the_penalty_when_on():
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    from accelerate import Accelerator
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
    assert torch.equal(on_loss, plain_loss)  # the logged data loss excludes the penalty
    assert torch.equal(on_x, plain_x)  # the penalty does not touch non-LoRA parameters
    penalty, _ = reg.penalty("cpu")
    module.lora_down.weight.grad = None
    (penalty * 0.5).backward()
    assert torch.allclose(on_w - plain_w, module.lora_down.weight.grad, atol=1e-7)
    assert set(on.additional_logs) == {"loss/ortho_self"}


@pytest.mark.skipif(not os.path.isfile(REAL_BANK), reason="local RL-010 LoRA not present")
def test_real_sdxl_lora_bank_parses_and_matches_toolkit_lora_names():
    bank = lo.load_bank([REAL_BANK])
    assert len(bank) == 722
    entry = bank["unet:down_blocks_1_attentions_0_proj_in"][0]
    assert entry["down"].shape == (32, 640) and entry["up"].shape == (640, 32) and entry["alpha"] == 16.0
    basis = lo.bank_basis(bank["unet:down_blocks_1_attentions_0_proj_in"], energy=0.99)
    assert 1 <= basis.shape[0] <= 32 and basis.shape[1] == 640
    # an ai-toolkit lora_name for the same module resolves to the same key
    assert lo.canonical_module_name("lora_unet_down_blocks_1_attentions_0_proj_in") in bank


def test_train_config_validates_ortho_and_consensus_options(tmp_path):
    bank = kohya_bank(tmp_path / "bank.safetensors", ["lora_unet_x"])
    cfg = cm.TrainConfig()
    assert (cfg.ortho_self_weight, cfg.ortho_bank_paths, cfg.ortho_bank_weight, cfg.grad_consensus_mode) == (0.0, [], 0.0, None)
    for bad in (dict(ortho_self_weight=-1.0), dict(ortho_bank_weight=1.0), dict(ortho_bank_paths=["missing.safetensors"], ortho_bank_weight=1.0),
                dict(ortho_bank_paths=[bank]), dict(ortho_bank_paths=[bank], ortho_bank_weight=1.0, ortho_bank_energy=0.0),
                dict(grad_consensus_mode="soft_and"), dict(grad_consensus_mode="hard", gradient_accumulation_steps=2),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, grad_consensus_floor=2.0),
                dict(grad_consensus_mode="soft_and", gradient_accumulation_steps=2, grad_consensus_power=-1.0)):
        with pytest.raises(ValueError):
            cm.TrainConfig(**bad)
    ok = cm.TrainConfig(ortho_bank_paths=bank, ortho_bank_weight=0.5, grad_consensus_mode="soft_and", gradient_accumulation=2)
    assert ok.ortho_bank_paths == [bank] and ok.grad_consensus_mode == "soft_and"
    assert cm.TrainConfig(grad_consensus_mode="off").grad_consensus_mode is None
    assert cm.TrainConfig(grad_consensus_mode="soft_and", gradient_accumulation_steps=-1).grad_consensus_mode == "soft_and"


# ================================================================ RL-010: soft AND-mask consensus


def microbatches(p, grads):
    """Run one backward per listed gradient so p receives exactly those g_k."""
    for g in grads:
        (p * g.to(p.dtype)).sum().backward()


def test_identical_microbatches_keep_the_gradient_and_opposing_ones_cancel():
    p = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
    consensus = gc.GradConsensus([p])
    g = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    microbatches(p, [g, g, g])
    assert consensus.pending_votes() == 3
    mean = consensus.apply()
    assert torch.equal(p.grad, 3 * g) and mean.item() == pytest.approx(1.0)
    assert consensus.pending_votes() == 0 and all(not b.any() for b in consensus.abs_sum.values())
    p.grad = None
    microbatches(p, [g, -g])
    mean = consensus.apply()
    assert torch.equal(p.grad, torch.zeros_like(g)) and mean.item() == pytest.approx(0.0)
    consensus.remove()
    p.grad = None
    microbatches(p, [g])
    assert consensus.pending_votes() == 0  # hooks are gone


@pytest.mark.parametrize("power,floor", [(1.0, 0.0), (2.0, 0.0), (0.5, 0.1), (1.0, 1.0)])
def test_asymmetric_microbatches_follow_the_closed_form(power, floor):
    p = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
    consensus = gc.GradConsensus([p], power=power, floor=floor)
    g1 = torch.tensor([3.0, -1.0, 2.0, 0.0], dtype=torch.float64)
    g2 = torch.tensor([-1.0, -1.0, 0.5, 0.0], dtype=torch.float64)
    g3 = torch.tensor([0.5, 2.0, -2.5, 0.0], dtype=torch.float64)
    microbatches(p, [g1, g2, g3])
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
    microbatches(p, grads)
    plain = consensus.apply().item(), p.grad.clone()
    p.grad = None
    microbatches(p, [g * 4096.0 for g in grads])  # what GradScaler.scale() does before backward
    scaled = consensus.apply().item(), p.grad.clone()
    assert scaled[0] == pytest.approx(plain[0], rel=1e-9)
    assert torch.allclose(scaled[1] / 4096.0, plain[1], rtol=1e-9)


def test_apply_refuses_a_gradient_without_votes_and_handles_untouched_parameters():
    p, q = torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(2))
    consensus = gc.GradConsensus([{"params": [p, q]}])
    (p * torch.tensor([1.0, 2.0])).sum().backward()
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


# ---------------------------------------------------------------- through the real SDTrainer loop


def consensus_trainer(tmp_path, gas=2, rawr=False, optimizer="sgd", optimizer_params=None, power=1.0, floor=0.0,
                      attach=True, dtype=torch.float64):
    f, p, raw = trainer(tmp_path, gas=gas, rawr=rawr, optimizer=optimizer, optimizer_params=optimizer_params, dtype=dtype)
    f.additional_logs = {}
    f.train_config.grad_consensus_mode = "soft_and" if attach else None
    f.train_config.grad_consensus_power = power
    f.train_config.grad_consensus_floor = floor
    f.grad_consensus = gc.attach_from_config(f.train_config, f.optimizer)
    return f, p, raw


def expected_window(p0, steps, gas, power=1.0, floor=0.0):
    """Closed form of the harness: g_k = accum_scale * (p - target(step_k)), accum_scale = 1 / gas."""
    grads = [(p0 - target(step)) / gas for step in steps]
    s = sum(grads)
    a = sum(g.abs() for g in grads)
    c = (s.abs() / (a + gc.EPS)).clamp(0, 1)
    return s * (floor + (1 - floor) * c ** power), c.mean()


def test_hook_train_loop_applies_the_mask_before_the_update_and_logs_the_agreement(tmp_path):
    f, p, raw = consensus_trainer(tmp_path, gas=2)
    p0 = p.detach().clone()
    for step in range(2):
        iterate(f, step, raw)
    masked, mean_c = expected_window(p0, [0, 1], 2)
    assert len(f.seen_updates) == 1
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
    assert state["grad_consensus"]["votes"] == [[2]]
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
    microbatches(p, [torch.tensor([1.0, -1.0]), torch.tensor([2.0, 0.5])])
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
    assert other.pending_votes() == 2  # failed loads change nothing
