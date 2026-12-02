"""Round 5 audit counterexamples through the trainer, resume loader and actual CPU writer."""
import io
import os
import signal
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess as Base
from toolkit import async_saver, checkpoint_identity, lora_scalar_export as scalar, save_root_lease as lease
from toolkit.lora_special import LoRAModule
from toolkit.network_mixins import ToolkitNetworkMixin
from toolkit.optimizer import get_optimizer
from toolkit.optimizers.optimizer_utils import Auto8bitTensor
from training_extras import rawr_checkpoint as rc, rawr_pair
from test_accumulation_window import cpu_only  # shared Accelerator reset and CUDA initialization guard
from test_async_saver_and_scalar_export import loop_trainer, periodic
from test_core_resume_identity import resume, train, trainer
from test_lora_addmm_and_sync import Network, adapter_fixture


@pytest.mark.parametrize('learned', [False, True])
def test_fp16_counterexample(learned):
    net = Network(network_type='lora', is_active=True, is_lorm=False, is_merged_in=False,
                  _multiplier=1., network_config=SimpleNamespace(compute_dtype='fp16'))
    base = torch.nn.Linear(1, 1, bias=False, dtype=torch.float16).requires_grad_(False)
    base.weight.zero_()
    mod = LoRAModule('audit', base, lora_dim=1, alpha=1 if learned else .125,
                     network=net, use_scalar=learned, scalar_init_value=.125)
    mod.float()
    with torch.no_grad():
        mod.lora_down.weight.fill_(1.)
        mod.lora_up.weight.fill_(32768.)
    net.get_all_modules = lambda: [mod]
    ToolkitNetworkMixin._update_torch_multiplier(net)
    mod.apply_to()
    y = base(torch.tensor([[1/16]], dtype=torch.float16))
    (4*y).backward()
    assert y.item() == 256 and mod.lora_down.weight.grad.item() == 1024
    if learned:
        assert mod.scalar.grad.item() == 8192
    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1., error_if_nonfinite=True)
    torch.optim.SGD(mod.parameters(), lr=.1).step()
    assert all(torch.isfinite(p).all() for p in mod.parameters())


def test_mutable_multiplier_and_rollback(monkeypatch):
    base, mod, net = adapter_fixture(torch.float32, scalar=False, alpha=7, multiplier=1.)
    net._update_torch_multiplier = lambda: ToolkitNetworkMixin._update_torch_multiplier(net)
    set_value = lambda value: ToolkitNetworkMixin.multiplier.fset(net, value)
    values = [.75, .75]
    set_value(values)
    x = torch.ones(2, 3, 23)
    update = mod.lora_up(mod.lora_down(x))
    net.torch_multiplier[1] = .25
    torch.testing.assert_close(base(x), mod.org_forward(x) + update * torch.tensor([.75, .25]).view(2, 1, 1))
    values[0] = .125
    set_value(values)
    assert net.torch_multiplier.tolist() == [.125, .75]
    cached = net.torch_multiplier
    def fail():
        ToolkitNetworkMixin._update_torch_multiplier(net)
        raise RuntimeError('after cache update')
    monkeypatch.setattr(net, '_update_torch_multiplier', fail)
    with pytest.raises(RuntimeError, match='after cache update'):
        set_value(1.)
    assert net._multiplier == values and net._multiplier is not values
    assert net.torch_multiplier is cached and net._uniform_multiplier_src is cached
    assert not mod._fold_rank_scale


def test_weighted_loss_and_ordinary_gradient_guard(tmp_path):
    from test_accumulation_window import trainer as accumulation_trainer
    t, p, raw = accumulation_trainer(tmp_path, rawr=False, optimizer='sgd')
    original = p.detach().clone()
    with pytest.raises(FloatingPointError, match='weighted'):
        SDTrainer.backward_weighted_loss(t, p.sum(), torch.tensor(float('inf')), 1.)
    assert p.grad is None
    for clip in (0., 1.):
        t.train_config.max_grad_norm = clip
        p.grad = torch.full_like(p, float('inf'))
        t.train_single_accumulation = lambda *args, **kw: torch.tensor(1.)
        with pytest.raises(FloatingPointError, match='training gradient'):
            t.hook_train_loop(None)
        assert torch.equal(p, original) and not raw.state

    aux_param = torch.nn.Parameter(torch.ones(1))
    aux_param.grad = torch.full_like(aux_param, float('nan'))
    t.training_extras = SimpleNamespace(edm=SimpleNamespace(aux_optimizer=torch.optim.SGD([aux_param], lr=.1)))
    p.grad = torch.ones_like(p)
    with pytest.raises(FloatingPointError, match='auxiliary'):
        t.hook_train_loop(None)
    assert torch.equal(p, original) and not raw.state


def test_bf16_sigma_comparison_and_oom_trim(tmp_path, monkeypatch):
    from test_accumulation_window import trainer as accumulation_trainer, iterate
    from toolkit.memory_management import MemoryManager
    schedule = SimpleNamespace(timesteps=torch.tensor([992], dtype=torch.bfloat16), sigmas=torch.tensor([.5]))
    assert Base.get_sigmas(SimpleNamespace(sd=SimpleNamespace(noise_scheduler=schedule), device='cpu'),
                           torch.tensor([991.])).item() == .5
    t, _, raw = accumulation_trainer(tmp_path, rawr=False, optimizer='sgd')
    trim = Mock()
    monkeypatch.setattr(MemoryManager, '_cuda_managers', {'device': [SimpleNamespace(trim_prefetch_on_oom=trim)]})
    t.additional_logs = {'stale': 1}
    t.oom_plan = {0: 'forward'}
    assert iterate(t, 0, raw) and not t.additional_logs
    trim.assert_called_once_with()


@pytest.mark.parametrize('interrupt', ['exception', 'signal'])
def test_interrupt_at_first_spawn_joins_before_release(tmp_path, monkeypatch, interrupt):
    from jobs.process.BaseTrainProcess import BaseTrainProcess
    t = loop_trainer(trainer(tmp_path))
    joined = []
    finished = threading.Event()
    release = threading.Event()
    original = threading.Thread.start
    def start(thread):
        original(thread)
        if thread.name == 'aitk-checkpoint':
            assert t._async_saver._pending is not None
            release.set()
            if interrupt == 'signal':
                signal.raise_signal(signal.SIGINT)
            else:
                raise KeyboardInterrupt
    def write(_):
        assert release.wait(10)
        finished.set()
    monkeypatch.setattr(threading.Thread, 'start', start)
    monkeypatch.setattr(async_saver.CheckpointSnapshot, 'write', write)
    monkeypatch.setattr(BaseTrainProcess, 'release_save_root',
                        lambda _: joined.append(finished.is_set() and
                                                not any(th.name == 'aitk-checkpoint' for th in threading.enumerate())))
    t._run_training = lambda: periodic(t, 1)
    with pytest.raises(KeyboardInterrupt):
        t.run()
    assert joined == [True]


@pytest.mark.parametrize('opt', ['adam8', 'adamw8', 'prodigy8bit'])
def test_8bit_state_roundtrip_and_next_step(opt):
    p = torch.nn.Parameter(torch.tensor([1., -.25, .3]))
    original = get_optimizer([p], opt, .01, {})
    p.grad = torch.tensor([.1, -.3, .25])
    original.step()
    before = original.state[p]['exp_avg']
    buffer = io.BytesIO()
    torch.save(original.state_dict(), buffer)
    assert original.state[p]['exp_avg'] is before and isinstance(before, Auto8bitTensor)
    q = torch.nn.Parameter(p.detach().clone())
    restored = get_optimizer([q], opt, .01, {})
    buffer.seek(0)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    moment = restored.state[q]['exp_avg']
    assert moment.quantized.dtype == torch.int8 and torch.equal(before.quantized, moment.quantized)
    assert before.scale == moment.scale
    q.grad = p.grad.clone()
    original.step()
    restored.step()
    assert torch.equal(p, q) and torch.isfinite(q).all()


@pytest.mark.parametrize('prior', [False, True])
def test_optimizer_disk_full_same_step_keeps_pair(tmp_path, monkeypatch, prior):
    t = loop_trainer(trainer(tmp_path))
    train(t, 2)
    model = tmp_path / 'run_000000002.safetensors'
    opt = tmp_path / 'optimizer.pt'
    if prior:
        periodic(t, 2)
        t.flush_async_saves()
        before = model.read_bytes(), opt.read_bytes()
        train(t, 1)
    def full(*_):
        raise OSError('disk full')
    monkeypatch.setattr(rc, 'atomic_save', full)
    periodic(t, 2)
    with pytest.raises(OSError, match='disk full'):
        t.flush_async_saves(close=True)
    if prior:
        assert (model.read_bytes(), opt.read_bytes()) == before
        assert resume(trainer(tmp_path)) == str(model)
    else:
        assert not model.exists() and not opt.exists()


def test_interrupted_publication_recovers_before_resume(tmp_path, monkeypatch):
    t = loop_trainer(trainer(tmp_path))
    train(t, 2)
    periodic(t, 2)
    t.flush_async_saves()
    real_replace = rc.durable_replace
    def interrupt(source, target):
        if Path(source).parent.name == rawr_pair.COMMITTED and Path(target).name == 'optimizer.pt':
            raise OSError('after model rename')
        real_replace(source, target)
    with monkeypatch.context() as m:
        m.setattr(rc, 'durable_replace', interrupt)
        train(t, 1)
        periodic(t, 2)
        with pytest.raises(OSError, match='after model rename'):
            t.flush_async_saves(close=True)
    restored = trainer(tmp_path)
    path = resume(restored)
    assert checkpoint_identity.read_checkpoint_generation(path) == checkpoint_identity.read_optimizer_generation(tmp_path/'optimizer.pt')
    assert restored.step_num == 3 and not (tmp_path/rawr_pair.COMMITTED).exists()
    (tmp_path/'optimizer.pt').unlink()
    with pytest.raises(RuntimeError, match='matching optimizer'):
        resume(trainer(tmp_path))
    torch.save(None, tmp_path/'optimizer.pt')
    with pytest.raises(RuntimeError, match='state dictionary'):
        resume(trainer(tmp_path))


@pytest.mark.parametrize('fold', ['0', '1'])
def test_foreign_folded_file_survives_overwrite_and_prune(tmp_path, monkeypatch, fold):
    monkeypatch.setenv('AITK_AUTO_FOLD_SCALAR', fold)
    t = loop_trainer(trainer(tmp_path))
    t.save_config.max_step_saves_to_keep = 1
    t.network.unet_loras[0].scalar = torch.nn.Parameter(torch.tensor(.25))
    foreign = tmp_path/'run_000000001-comfy.safetensors'
    save_file({'foreign': torch.ones(1)}, foreign, {scalar.SOURCE_STEM: 'other', scalar.GENERATION: 'other'})
    original = foreign.read_bytes()
    for step in (1, 1, 2):
        periodic(t, step)
        t.flush_async_saves()
    assert foreign.read_bytes() == original and not (tmp_path/'run_000000001.safetensors').exists()
    t.flush_async_saves(close=True)


def test_owned_sibling_bias_retirement_and_locked_prune(tmp_path, monkeypatch):
    path = tmp_path/'model.safetensors'
    dst = tmp_path/'model-comfy.safetensors'
    weights = {'m.lora_up.weight': torch.zeros(1, 1), 'm.lora_up.bias': torch.tensor([2.]), 'm.scalar': torch.tensor(.25)}
    meta = {scalar.GENERATION: 'one'}
    save_file(weights, path, meta)
    scalar.write_folded_sibling(path, weights, meta)
    assert load_file(dst)['m.lora_up.bias'].item() == .5
    with safe_open(dst, framework='pt') as f:
        assert f.metadata()[scalar.SOURCE_STEM] == 'model' and f.metadata()[scalar.GENERATION] == 'one'
    previous = scalar.previous_source(path)
    with monkeypatch.context() as m:
        m.setattr(os, 'unlink', Mock(side_effect=PermissionError('locked')))
        with pytest.warns(RuntimeWarning, match='locked'):
            scalar.remove_owned_sibling(path)
    del weights['m.scalar']
    save_file(weights, path, {scalar.GENERATION: 'two'})
    scalar.write_folded_sibling(path, weights, {scalar.GENERATION: 'two'}, previous)
    assert not dst.exists()


def test_foreign_export_created_during_serialization_is_preserved(tmp_path, monkeypatch):
    import safetensors.torch
    path = tmp_path/'raw.safetensors'
    dst = tmp_path/'raw-comfy.safetensors'
    weights = {'m.lora_up.weight': torch.zeros(1, 1), 'm.scalar': torch.tensor(.25)}
    save_file(weights, path)
    def racing_save(*args, **kwargs):
        save_file(*args, **kwargs)
        save_file({'other': torch.tensor(42)}, dst)
    monkeypatch.setattr(safetensors.torch, 'save_file', racing_save)
    with pytest.warns(RuntimeWarning, match='could not update scalar export'):
        scalar.write_folded_sibling(path, weights, {})
    assert load_file(dst)['other'].item() == 42


def test_wan_folds_after_both_raw_halves_and_optimizer(tmp_path, monkeypatch):
    from test_core_save_discovery import wan
    t = loop_trainer(trainer(tmp_path))
    t.sd = wan()
    t.network.base_model_ref = lambda: t.sd
    weights = {}
    for stage in (1, 2):
        prefix = f'diffusion_model.transformer_{stage}.layer'
        weights[prefix + '.lora_up.weight'] = torch.ones(2, 1)
        weights[prefix + '.scalar'] = torch.tensor(.25)
    monkeypatch.setattr(t.network, 'get_state_dict', lambda **kw: weights)
    real_fold = scalar._write_folded
    def fail_high(dst, *args):
        generation = checkpoint_identity.read_optimizer_generation(tmp_path/'optimizer.pt')
        for stage in ('high', 'low'):
            assert checkpoint_identity.read_checkpoint_generation(str(tmp_path/f'run_000000002_{stage}_noise.safetensors')) == generation
        if 'high_noise-comfy' in dst:
            raise OSError('derivative full')
        return real_fold(dst, *args)
    monkeypatch.setattr(scalar, '_write_folded', fail_high)
    with pytest.warns(RuntimeWarning, match='derivative full'):
        periodic(t, 2)
    low = load_file(tmp_path/'run_000000002_low_noise-comfy.safetensors')
    assert torch.equal(low['diffusion_model.layer.lora_up.weight'], torch.full((2, 1), .25))


def test_cgroup_uses_effective_ancestor_headroom(tmp_path):
    leaf = tmp_path/'group'
    leaf.mkdir()
    (tmp_path/'memory.max').write_text('1000')
    (tmp_path/'memory.current').write_text('950')
    (leaf/'memory.max').write_text('max')
    assert min(async_saver._cgroup_headroom(tmp_path, '/group', 'memory.max', 'memory.current')) == 50


def test_lease_path_stability_and_windows_aliases(tmp_path):
    assert lease._windows_key(r'\\?\UNC\Server\Share\job') == lease._windows_key(r'\\server\share\job')
    assert lease._windows_key(r'\\?\C:\run\job') == lease._windows_key(r'c:\run\job')
    root = str(tmp_path/'job')
    owner = object()
    first = lease.acquire(root, owner, owner)
    inode = os.stat(lease.windows_extended_path(first.path)).st_ino
    lease.release(first, owner)
    assert os.stat(lease.windows_extended_path(first.path)).st_ino == inode
    second = lease.acquire(root, owner, owner)
    try:
        with pytest.raises(lease.SaveRootBusy):
            lease.acquire(root, object(), object())
        assert os.stat(lease.windows_extended_path(second.path)).st_ino == inode
    finally:
        lease.release(second, owner)


def test_snapshot_memory_error_falls_back_after_ema_restore(tmp_path, monkeypatch):
    t = loop_trainer(trainer(tmp_path, ema=True))
    train(t, 2)
    monkeypatch.setattr(async_saver, 'cpu_snapshot', Mock(side_effect=MemoryError('host exhausted')))
    periodic(t, 2)
    assert getattr(t, '_async_saver', None) is None and t.ema._is_train_mode
    assert resume(trainer(tmp_path, ema=True))


def test_ema_eval_interrupt_and_stage_reaping(tmp_path, monkeypatch):
    t = loop_trainer(trainer(tmp_path, ema=True))
    train(t, 2)
    original = [p.detach().clone() for p in t.network.parameters()]
    evaluate = t.ema.eval
    def interrupted():
        evaluate()
        raise KeyboardInterrupt()
    monkeypatch.setattr(t.ema, 'eval', interrupted)
    stale = tmp_path/'.aitk-stage-crashed.safetensors'
    cli = tmp_path/'.aitk-export.concurrent.safetensors'
    stale.touch()
    cli.touch()
    with pytest.raises(KeyboardInterrupt):
        t.save(2)
    assert all(torch.equal(old, p) for old, p in zip(original, t.network.parameters()))
    assert t.ema._is_train_mode and not stale.exists() and cli.exists()
