"""CPU acceptance tests for the training forward, its compiled VJP and metric reads."""
from contextlib import nullcontext
import sqlite3
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from toolkit.lora_special import LoRAModule
from toolkit.network_mixins import ToolkitNetworkMixin


class Network(SimpleNamespace, ToolkitNetworkMixin):
    """LoRAModule holds a weak reference to its network."""


def adapter_fixture(dtype, scalar=True, alpha=5, multiplier=.75, compute_dtype=None, **kwargs):
    torch.manual_seed(327)
    net = Network(network_type="lora", is_active=True, is_lorm=False, is_merged_in=False,
                  _multiplier=multiplier, network_config=SimpleNamespace(compute_dtype=compute_dtype))
    base = nn.Linear(23, 41, bias=kwargs.get("use_bias", False)).to(dtype).requires_grad_(False)
    mod = LoRAModule("test", base, lora_dim=7, alpha=alpha, network=net, use_scalar=scalar,
                     scalar_init_value=.63, **kwargs)
    mod.to(torch.float32 if compute_dtype else dtype)
    net.get_all_modules = lambda: [mod]
    ToolkitNetworkMixin._update_torch_multiplier(net)
    nn.init.normal_(mod.lora_up.weight, std=.12)
    mod.apply_to()
    return base, mod, net  # keep the weakref's owner alive through backward


def forward_vjp(base, mod, x, grad, recompute=False):
    x = x.detach().requires_grad_()
    torch.manual_seed(89)
    out = checkpoint(base, x, use_reentrant=False) if recompute else base(x)
    return (out.detach(), *torch.autograd.grad(out, (x, *mod.parameters()), grad, allow_unused=True))


def check_parity(actual, expected, dtype):
    tol = .008 if dtype == torch.bfloat16 else 4e-6
    for a, b in zip(actual, expected, strict=True):
        if b is None:
            assert a is None
        else:
            torch.testing.assert_close(a, b, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scalar", [False, True])
@pytest.mark.parametrize("alpha,mult", [(14, -.5), (5, .75)])
def test_forward_and_all_gradients(monkeypatch, dtype, scalar, alpha, mult):
    base, mod, net = adapter_fixture(dtype, scalar, alpha, mult)
    x = torch.randn(2, 13, 23, dtype=dtype)
    grad = torch.randn(2, 13, 41, dtype=dtype) / 8
    with monkeypatch.context() as mp:
        mp.setenv("AITK_LORA_FUSED_ADDMM", "0")
        expected = forward_vjp(base, mod, x, grad)
    addmm = Mock(wraps=torch.addmm)
    monkeypatch.setattr(torch, "addmm", addmm)
    actual = forward_vjp(base, mod, x, grad)
    assert addmm.call_count == int(not scalar)
    assert all(v is not None for v in actual)
    check_parity(actual, expected, dtype)


@pytest.mark.parametrize("case", ["inactive", "zero", "bias", "dropout", "rank_dropout", "module_dropout",
                                  "hook", "off", "compute_dtype", "mixed", "autocast"])
def test_public_forward_routes(monkeypatch, case):
    kwargs = {"scalar": False, "use_bias": case == "bias"}
    if case in ("dropout", "rank_dropout"):
        kwargs[case] = .25
    if case == "module_dropout":
        kwargs[case] = 1.
    if case == "compute_dtype":
        kwargs["compute_dtype"] = "bf16"
    dtype = torch.bfloat16 if case in ("mixed", "compute_dtype") else torch.float32
    base, mod, net = adapter_fixture(dtype, multiplier=0. if case == "zero" else .75, **kwargs)
    net.is_active = case != "inactive"
    if case == "hook":
        mod.lora_up.register_forward_hook(lambda module, args, result: result + .125)
    if case == "mixed":
        mod.float()
    autocast = torch.autocast("cpu", dtype=torch.bfloat16, enabled=case == "autocast")
    x = torch.randn(2, 9, 23, dtype=dtype)
    grad = torch.randn(2, 9, 41, dtype=dtype) / 8
    addmm = Mock(wraps=torch.addmm)
    monkeypatch.setattr(torch, "addmm", addmm)
    with autocast:
        with monkeypatch.context() as mp:
            mp.setenv("AITK_LORA_FUSED_ADDMM", "0")
            expected = forward_vjp(base, mod, x, grad)
        assert not addmm.called
        if case == "off":
            monkeypatch.setenv("AITK_LORA_FUSED_ADDMM", "0")
        actual = forward_vjp(base, mod, x, grad)
    assert addmm.call_count == int(case in ("dropout", "compute_dtype"))
    check_parity(actual, expected, torch.bfloat16 if case == "autocast" else dtype)
    if case in ("inactive", "zero", "module_dropout"):
        assert all(g is None for g in actual[2:])


def test_checkpoint_replays_fused_dropout_with_active_network(monkeypatch):
    base, mod, net = adapter_fixture(torch.float32, dropout=.3)
    x = torch.randn(2, 17, 23)
    grad = torch.randn(2, 17, 41) / 8
    with monkeypatch.context() as mp:
        mp.setenv("AITK_LORA_FUSED_ADDMM", "0")
        expected = forward_vjp(base, mod, x, grad)
    calls = []
    mod.lora_down.register_forward_hook(lambda *args: calls.append(net.is_active))
    check_parity(forward_vjp(base, mod, x, grad, recompute=True), expected, x.dtype)
    assert calls == [True, True]


def test_residual_vjp_is_a_view_and_base_can_save_its_output():
    base, mod, net = adapter_fixture(torch.float32)
    leaf = torch.randn(2, 11, 41, requires_grad=True)
    residual = leaf.sigmoid()  # saves its output and checks its version in backward
    mod.org_forward = lambda x: residual
    grad = torch.randn_like(residual)
    output = base(torch.randn(2, 11, 23))
    d_residual, d_leaf = torch.autograd.grad(output, (residual, leaf), grad)
    assert d_residual.data_ptr() == grad.data_ptr()
    torch.testing.assert_close(d_leaf, grad * residual * (1 - residual))


def test_runtime_scale_and_multiplier_refresh_without_checkpoint_keys():
    base, mod, net = adapter_fixture(torch.float32)
    keys = set(mod.state_dict())
    x = torch.randn(2, 5, 23)
    for scale, multiplier in [(1., 1.), (2., -.5), (3/7, .75), (float("inf"), .75), (0., .75)]:
        mod._set_runtime_scale(scale)
        net._multiplier = multiplier
        ToolkitNetworkMixin._update_torch_multiplier(net)
        expected = mod.org_forward(x) + mod.lora_up(mod.lora_down(x)) * mod.scalar * scale * multiplier
        torch.testing.assert_close(base(x), expected, rtol=4e-6, atol=4e-6, equal_nan=True)
    assert set(mod.state_dict()) == keys == {"alpha", "scalar", "lora_down.weight", "lora_up.weight"}


def test_sigma_lookup_preserves_order_and_rejects_missing_or_duplicate_matches():
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess

    schedule = SimpleNamespace(timesteps=torch.tensor([500., 125., 750.]), sigmas=torch.tensor([.5, .125, .75]))
    trainer = SimpleNamespace(sd=SimpleNamespace(noise_scheduler=schedule), device="cpu")
    lookup = BaseSDTrainProcess.get_sigmas
    actual = lookup(trainer, torch.tensor([750., 125., 750.]), n_dim=3)
    assert torch.equal(actual, torch.tensor([.75, .125, .75]).view(-1, 1, 1))
    with pytest.raises(RuntimeError, match="exactly one"):
        lookup(trainer, torch.tensor([100.]))
    schedule.timesteps[0] = 750.
    with pytest.raises(RuntimeError, match="exactly one"):
        lookup(trainer, torch.tensor([750.]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_inductor_single_dynamic_graph_and_residual_epilogue(dtype):
    from torch._inductor import compile_fx
    from torch._inductor.utils import run_and_get_code

    base, mod, net = adapter_fixture(dtype, scalar=False, alpha=7, multiplier=1.)
    graphs = []

    def backend(gm, examples):
        graphs.append(gm)
        return compile_fx.compile_fx(gm, examples)

    compiled = torch.compile(base, backend=backend, fullgraph=True, dynamic=True)

    def steps():
        for length in (9, 13, 17):
            x = torch.randn(2, length, 23, dtype=dtype)
            grad = torch.randn(2, length, 41, dtype=dtype) / 8
            check_parity(forward_vjp(compiled, mod, x, grad), forward_vjp(base, mod, x, grad), dtype)

    try:
        _, code = run_and_get_code(steps)
        assert len(graphs) == 1
        forward, backward = code
        assert forward.count("extern_kernels.addmm(") == 1 and "alpha=1, beta=1" in forward
        assert forward.count("extern_kernels.mm(") == 2  # base and down
        assert backward.count("extern_kernels.mm(") == 5  # two VJPs for each factor, one for base input
        # The base and adapter consume the incoming tangent directly. No residual-sized copy/save.
        assert backward.count("extern_kernels.mm(reinterpret_tensor(tangents_1,") == 3
        assert not any(", 41)" in line and "empty_strided_cpu" in line for line in backward.splitlines())
    finally:
        torch.compiler.reset()


def test_dpo_microsteps_defer_reads_and_keep_guard_before_update(monkeypatch):
    from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
    from jobs.process.BaseSDTrainProcess import materialize_log_scalars
    from toolkit.diffusion_dpo import accumulate_dpo_metrics

    p, q = (nn.Parameter(torch.ones(())) for _ in range(2))
    optimizer = torch.optim.SGD([{"params": [p]}, {"params": [q]}], lr=.01)
    trainer = SimpleNamespace(
        train_config=SimpleNamespace(gradient_accumulation_steps=2, optimizer="sgd", max_grad_norm=1.,
                                     dpo_anchor_weight=.1, dpo_sft_weight=0., dpo_beta=2.),
        sd=SimpleNamespace(is_multistage=False), steps_this_boundary=0, params=optimizer.param_groups,
        optimizer=optimizer, accelerator=SimpleNamespace(clip_grad_norm_=torch.nn.utils.clip_grad_norm_),
        timer=lambda _: nullcontext(), adapter=None, embedding=None, ema=None, additional_logs={},
        lr_scheduler=Mock(), end_of_training_loop=Mock(), is_grad_accumulation_step=True)

    def microstep(value, accum_scale):
        loss = (p + q) * value
        (loss * accum_scale).backward()
        v = value.reshape(1)
        accumulate_dpo_metrics(trainer, torch.ones_like(v), v, v, v)
        return loss.detach()

    trainer.train_single_accumulation = microstep
    reads = []
    for name in ("item", "tolist", "__bool__", "cpu"):
        original = getattr(torch.Tensor, name)
        def count(t, *args, _op=original, _name=name, **kwargs):
            reads.append(_name)
            return _op(t, *args, **kwargs)
        monkeypatch.setattr(torch.Tensor, name, count)
    SDTrainer.hook_train_loop(trainer, [torch.tensor(1.), torch.tensor(2.)])
    assert reads == []
    trainer.is_grad_accumulation_step = False
    loss = SDTrainer.hook_train_loop(trainer, torch.tensor(3.))
    assert reads == ["__bool__"]  # both norms, before the optimizer mutates either group
    materialize_log_scalars(loss, trainer.additional_logs)
    assert reads == ["__bool__", "tolist"]
    assert loss["loss"] == 6 and trainer.additional_logs["dpo/margin"] == 2
    state = (p.detach().clone(), q.detach().clone())
    with pytest.raises(FloatingPointError, match="Non-finite DPO gradient norm"):
        SDTrainer.hook_train_loop(trainer, torch.tensor(float("inf")))
    assert torch.equal(p, state[0]) and torch.equal(q, state[1])


def test_deferred_loss_and_dpo_values_reach_ui_database(tmp_path):
    from jobs.process.BaseSDTrainProcess import materialize_log_scalars
    from toolkit.logging_aitk import UILogger

    loss = {"loss": torch.tensor(.125, dtype=torch.bfloat16)}
    logs = {"dpo/margin": torch.tensor(.25, dtype=torch.float64), "val/dpo/accuracy": .75}
    materialize_log_scalars(loss, logs)
    assert f"{loss['loss']:.3e}" == "1.250e-01"
    path = tmp_path / "ui.db"
    ui = UILogger(str(path))
    ui.log({"loss/loss": loss["loss"], **logs})
    ui.commit(step=8)
    ui.finish()
    with sqlite3.connect(path) as db:
        rows = dict(db.execute("SELECT key, value_real FROM metrics WHERE step=8 AND value_text IS NULL"))
    assert rows == {"loss/loss": .125, "dpo/margin": .25, "val/dpo/accuracy": .75}
    progress_only = {"loss": torch.tensor(.375)}
    materialize_log_scalars(progress_only)
    assert type(progress_only["loss"]) is float and progress_only["loss"] == .375
