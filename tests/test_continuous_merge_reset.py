from types import SimpleNamespace

import pytest
import torch
from torch import nn

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
from toolkit.ema import ExponentialMovingAverage
from toolkit.network_mixins import ToolkitModuleMixin


class Adapter(nn.Module):
    restart_params = ToolkitModuleMixin.restart_params
    reset_weights = ToolkitModuleMixin.reset_weights
    full_rank = False

    def __init__(self, scalar):
        super().__init__()
        self.lora_down = nn.Linear(4, 2, bias=False)
        self.lora_up = nn.Linear(2, 4, bias=False)
        self.use_scalar = scalar
        if scalar:
            self.scalar = nn.Parameter(torch.ones(()))

    def forward(self, x):
        return self.lora_up(self.lora_down(x)) * getattr(self, "scalar", 1.0)


@pytest.mark.parametrize("scalar", [False, True])
def test_continuous_merge_restarts_live_factors_optimizer_and_ema(scalar):
    adapter = Adapter(scalar)
    other = nn.Parameter(torch.ones(()))
    opt = torch.optim.AdamW([{"params": adapter.parameters(), "lr": .01},
                             {"params": [other], "lr": .04}])
    x = torch.ones(1, 4)
    (adapter(x).sum() + other).backward()
    opt.step()
    opt.zero_grad()
    ema = ExponentialMovingAverage([*adapter.parameters(), other])
    ema.eval()
    restarted = adapter.reset_weights()
    BaseSDTrainProcess.drop_optimizer_state(SimpleNamespace(optimizer=opt, ema=ema), restarted)
    ema.train()
    assert list(opt.state) == [other]
    assert [g["lr"] for g in opt.param_groups] == [.01, .04]
    assert torch.count_nonzero(adapter(x)) == 0
    for p, shadow in zip(adapter.parameters(), ema.shadow_params):
        torch.testing.assert_close(p, shadow)
    adapter(x).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in restarted)
    opt.step()
    assert torch.count_nonzero(adapter(x)) > 0
