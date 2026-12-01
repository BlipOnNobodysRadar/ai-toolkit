"""Adafactor with stochastic_rounding off must still write its update into bf16/fp16 parameters (docs/STATE_MACHINES.md
P-03; Codex adafactor-disabled-rounding-probe). Real toolkit Adafactor on CPU; the fp32 run of the same step is the
reference, rounded to nearest. (The stochastic-rounding path asserts a CUDA device and is not exercised here.)
"""
from types import SimpleNamespace

import pytest
import torch

from toolkit.optimizers.adafactor import Adafactor

SETTINGS = dict(lr=.1, relative_step=False, scale_parameter=False, warmup_init=False)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_enabled_grad_scaler_refuses_fused_before_backward_and_skips_unfused_overflow(dtype):
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess

    scaler = torch.amp.GradScaler("cpu", init_scale=8)
    trainer = SimpleNamespace(accelerator=SimpleNamespace(scaler=scaler), train_config=SimpleNamespace(
        optimizer="adafactor", gradient_accumulation_steps=1, gradient_accumulation=1))
    p = torch.nn.Parameter(torch.ones(1, dtype=dtype))
    fused = Adafactor([p], fused=True, **SETTINGS)
    assert scaler.is_enabled()
    with pytest.raises(ValueError, match="before GradScaler can unscale"):
        BaseSDTrainProcess._check_accumulation_support(trainer, fused)
    assert p.item() == 1 and not fused.state

    q = torch.nn.Parameter(torch.ones(1, dtype=dtype))
    optimizer = Adafactor([q], fused=False, stochastic_accumulation=False, stochastic_rounding=False, **SETTINGS)
    BaseSDTrainProcess._check_accumulation_support(trainer, optimizer)
    scaler.scale(q.sum() * float("inf")).backward()
    scaler.step(optimizer)
    scaler.update()
    assert q.item() == 1 and not optimizer.state
    optimizer.zero_grad()
    scaler.scale(q.sum()).backward()
    assert q.item() == 1
    scaler.step(optimizer)
    scaler.update()
    assert q.item() == torch.tensor(.9, dtype=dtype).item()


def one_step(dtype, stochastic_rounding):
    p = torch.nn.Parameter(torch.tensor([[1., -2.], [.5, 3.]], dtype=dtype))
    opt = Adafactor([p], stochastic_rounding=stochastic_rounding, **SETTINGS)
    p.grad = torch.tensor([[1., -1.], [.5, 2.]], dtype=dtype)  # exactly representable in bf16/fp16
    opt.step()
    return p, opt


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
def test_low_precision_parameters_receive_the_update_without_stochastic_rounding(dtype):
    p, opt = one_step(dtype, stochastic_rounding=False)
    reference, ref_opt = one_step(torch.float32, stochastic_rounding=False)
    start = torch.tensor([[1., -2.], [.5, 3.]], dtype=dtype)
    assert not torch.equal(p.detach(), start)  # the original left them untouched
    assert torch.equal(p.detach(), reference.detach().to(dtype))  # round to nearest of the fp32 result
    assert opt.state[p]['step'] == ref_opt.state[reference]['step'] == 1
    assert torch.equal(opt.state[p]['exp_avg_sq_row'], ref_opt.state[reference]['exp_avg_sq_row'])


def test_fp32_parameters_are_unchanged_by_the_fix():
    p, _ = one_step(torch.float32, stochastic_rounding=False)
    q, _ = one_step(torch.float32, stochastic_rounding=True)
    assert torch.equal(p, q) and not torch.equal(p.detach(), torch.tensor([[1., -2.], [.5, 3.]]))


@pytest.mark.parametrize("fused", [False, True])
def test_chunked_step_writes_low_precision_and_advertises_backward_updates(fused):
    from toolkit.optimizers.pending_grads import steps_in_backward
    p = torch.nn.Parameter(torch.arange(1, 13, dtype=torch.bfloat16).reshape(4, 3))
    original = p.detach().clone()
    opt = Adafactor([p], fused=fused, stochastic_rounding=False, **SETTINGS)
    opt.CHUNK_ABOVE, opt.CHUNK_NUMEL = 1, 3
    assert steps_in_backward(opt) == fused
    p.float().sum().backward()
    # Unfused accumulation also clears .grad, but defers the parameter update.
    assert (not torch.equal(p, original)) == fused
    opt.step()
    assert opt.state[p]["step"] == 1
    assert (p != original).all()
