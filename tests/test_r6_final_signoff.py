"""CPU fault injections at the publication, resume, and optimizer boundaries in the final audit."""
import json
import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from accelerate.optimizer import AcceleratedOptimizer
from safetensors import safe_open
from safetensors.torch import save_file

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess as Base
from toolkit import async_saver, checkpoint_identity, lora_scalar_export as scalar, save_root_lease
from toolkit.ema import ExponentialMovingAverage
from toolkit.optimizer import get_optimizer
from toolkit.optimizers.optimizer_utils import Auto8bitTensor
from training_extras import rawr_checkpoint, rawr_pair
from test_accumulation_window import cpu_only, iterate, trainer as step_trainer
from test_async_saver_and_scalar_export import loop_trainer, periodic
from test_core_resume_identity import resume, train, trainer
from test_lora_addmm_and_sync import adapter_fixture
from test_training_extras_resume_step import _extras


def folded_fixture(root):
    path = root / 'run.safetensors'
    weights = {'m.scalar': torch.tensor(.25), 'm.lora_up.weight': torch.ones(1)}
    meta = {scalar.GENERATION: 'A'}
    save_file(weights, path, meta)
    scalar.write_folded_sibling(path, weights, meta)
    return path, root / 'run-comfy.safetensors', weights, meta


@pytest.mark.parametrize('operation', ['prune', 'retire', 'replace'])
def test_swap_after_public_ownership_check(tmp_path, monkeypatch, operation):
    raw, sibling, weights, meta = folded_fixture(tmp_path)
    rename = os.rename
    injected = []

    def swap_before_claim(source, destination):
        if Path(destination).name.startswith('.aitk-claimed-') and not injected:
            foreign = tmp_path / 'other'
            foreign.write_bytes(b'foreign replacement')
            os.replace(foreign, sibling)
            injected.append(True)
        return rename(source, destination)

    monkeypatch.setattr(os, 'rename', swap_before_claim)
    with pytest.warns(RuntimeWarning):
        if operation == 'prune':
            scalar.remove_owned_sibling(raw)
        else:
            scalar.write_folded_sibling(raw, weights if operation == 'replace' else {}, meta)
    assert injected and sibling.read_bytes() == b'foreign replacement'
    assert not list(tmp_path.glob('.aitk-claimed-*'))


def test_arrival_while_owned_entry_is_claimed(tmp_path, monkeypatch):
    raw, sibling, weights, meta = folded_fixture(tmp_path)
    original = scalar._owned

    def arrive(claimed, *args):
        owned = original(claimed, *args)
        if Path(claimed).name.startswith('.aitk-claimed-'):
            assert owned and not sibling.exists()
            sibling.write_bytes(b'new owner')
        return owned

    monkeypatch.setattr(scalar, '_owned', arrive)
    with pytest.warns(RuntimeWarning, match='could not update scalar export'):
        scalar.write_folded_sibling(raw, weights, meta)
    assert sibling.read_bytes() == b'new owner'


def test_retry_fold_preserves_last_owned_generation(tmp_path, monkeypatch):
    raw, sibling, weights, meta = folded_fixture(tmp_path)
    a = sibling.read_bytes()
    previous = scalar.previous_source(raw)
    meta[scalar.GENERATION] = 'B'
    save_file(weights, raw, meta)
    with monkeypatch.context() as m, pytest.warns(RuntimeWarning, match='disk full'):
        m.setattr(scalar, '_write_folded', Mock(side_effect=OSError('disk full')))
        scalar.write_folded_sibling(raw, weights, meta, previous)
    assert sibling.read_bytes() == a
    previous = scalar.previous_source(raw)
    meta[scalar.GENERATION] = 'C'
    save_file(weights, raw, meta)
    scalar.write_folded_sibling(raw, weights, meta, previous)
    with safe_open(sibling, framework='pt') as f:
        assert f.metadata()[scalar.GENERATION] == 'C'
    assert set(tmp_path.iterdir()) == {raw, sibling}


@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('failure', ['optimizer write', 'committed rename'])
def test_extras_and_optimizer_resume_one_step(tmp_path, monkeypatch, asynchronous, failure):
    monkeypatch.setenv('AITK_ASYNC_SAVE', str(int(asynchronous)))
    t = loop_trainer(trainer(tmp_path))
    t.training_extras = _extras()
    train(t, 7)
    periodic(t, 7)
    t.flush_async_saves()
    assert (getattr(t, '_async_saver', None) is not None) == asynchronous
    exports = [tmp_path / name for name in ('run_000000007.safetensors', 'training_extras.pt', 'optimizer.pt')]
    before = [p.read_bytes() for p in exports]
    train(t, 1)
    with monkeypatch.context() as m:
        if failure == 'optimizer write':
            m.setattr(rawr_checkpoint, 'atomic_save', Mock(side_effect=OSError('disk full')))
        else:
            replace = rawr_checkpoint.durable_replace
            def fail_stage(source, target):
                if Path(source).parent.name == rawr_pair.COMMITTED and Path(target).name == 'training_extras.pt':
                    raise OSError('rename interrupted')
                replace(source, target)
            m.setattr(rawr_checkpoint, 'durable_replace', fail_stage)
        periodic(t, 7)  # the same public model name as the old checkpoint
        if asynchronous:
            with pytest.raises(OSError, match='disk full|rename interrupted'):
                t.flush_async_saves(close=True)
    expected = 7 if failure == 'optimizer write' else 8
    if expected == 7:
        assert [p.read_bytes() for p in exports] == before
    else:
        assert (tmp_path / rawr_pair.COMMITTED).is_dir()
    restored = trainer(tmp_path)
    assert resume(restored) == str(exports[0]) and restored.step_num == expected
    assert _extras().restore_for_step(exports[1], expected) == 'restored'
    assert not (tmp_path / rawr_pair.COMMITTED).exists()


def test_interrupt_between_shadow_copies_restores_all_weights(tmp_path, monkeypatch):
    t = trainer(tmp_path, ema=True)
    live = list(t.network.parameters())
    raw = [p.detach().clone() for p in live]
    for shadow in t.ema.shadow_params:
        shadow.fill_(7)
    def partial_copy():
        live[0].copy_(t.ema.shadow_params[0])
        assert not t.ema._is_train_mode and len(live) > 1
        raise KeyboardInterrupt()
    monkeypatch.setattr(t.ema, 'copy_to', partial_copy)
    with pytest.raises(KeyboardInterrupt):
        Base.save(t, 1)
    assert all(torch.equal(p, old) for p, old in zip(live, raw))
    assert t.ema.collected_params is None and t.ema._is_train_mode


def test_async_worker_owns_extras_tensors(tmp_path, monkeypatch):
    t = loop_trainer(trainer(tmp_path))
    t.training_extras = _extras()
    train(t, 7)
    before = [p.detach().clone() for p in t.training_extras.parameters()]
    assert before
    entered, release = threading.Event(), threading.Event()
    write = async_saver.CheckpointSnapshot.write

    def blocked(snapshot):
        entered.set()
        assert release.wait(15)
        write(snapshot)

    monkeypatch.setattr(async_saver.CheckpointSnapshot, 'write', blocked)
    try:
        periodic(t, 7)
        assert entered.wait(15)
        with torch.no_grad():
            for param in t.training_extras.parameters():
                param.add_(4)
    finally:
        release.set()
        t.flush_async_saves(close=True)
    recovered = _extras()
    recovered.restore(tmp_path / 'training_extras.pt', expected_step=7)
    assert all(torch.equal(param, old) for param, old in zip(recovered.parameters(), before, strict=True))


def test_folder_checkpoint_rolls_forward_with_extras(tmp_path, monkeypatch):
    t = trainer(tmp_path)
    t.is_fine_tuning = t.train_config.train_unet = True
    t.sd.refiner_unet = None
    t.save_config.save_format = 'diffusers'
    t.training_extras = _extras()

    def write_folder(path, metadata, dtype):
        folder = Path(path) / 'unet'
        folder.mkdir(parents=True, exist_ok=True)
        (folder / 'step').write_text(str(metadata['training_info']['completed_steps']))

    t.sd.save = write_folder
    train(t, 7)
    Base.save(t)
    train(t, 1)
    replace = rawr_checkpoint.durable_replace

    def interrupt(source, dest):
        if Path(dest) == tmp_path / 'optimizer.pt':
            raise OSError('publication interrupted')
        replace(source, dest)

    with monkeypatch.context() as m:
        m.setattr(rawr_checkpoint, 'durable_replace', interrupt)
        Base.save(t)
    assert (tmp_path / rawr_pair.COMMITTED).exists()
    Base._recover_before_resume(t)
    assert (tmp_path / 'run/unet/step').read_text() == '8'
    assert _extras().restore_for_step(tmp_path / 'training_extras.pt', 8) == 'restored'
    assert torch.load(tmp_path / 'optimizer.pt', weights_only=True)[checkpoint_identity.KEY]['step'] == 8


@pytest.mark.parametrize('enabled,overflow,fused', [(True, True, False), (True, False, False),
                                                    (False, False, False), (True, True, True)])
def test_scaler_controls_all_update_hooks(tmp_path, enabled, overflow, fused):
    from toolkit.custom_adapter import CustomAdapter
    t, p, opt = step_trainer(tmp_path, rawr=False, optimizer='sgd')
    if fused:
        opt = torch.optim.AdamW([p], fused=True)
    scaler = torch.amp.GradScaler('cpu', enabled=enabled, init_scale=8.)
    t.accelerator.scaler = scaler
    t.optimizer = AcceleratedOptimizer(opt, scaler=scaler)
    t.ema = ExponentialMovingAverage([p], decay=.9, param_multiplier=.5, use_num_updates=True)
    t.adapter = Mock(spec=CustomAdapter)
    t.embedding = Mock()
    t.lr_scheduler = Mock()
    before = p.detach().clone()
    def backward(*args, **kwargs):
        loss = p.sum()
        scaler.scale(loss).backward()
        if overflow:
            p.grad.fill_(float('inf'))
        return loss.detach()
    t.train_single_accumulation = backward
    assert not iterate(t, 0, opt)
    assert torch.equal(p, before) == overflow
    if not fused:
        assert t.optimizer.step_was_skipped == overflow
        assert len(t.seen_updates) == int(not overflow)
    assert t.ema.num_updates == int(not overflow)
    for hook in (t.adapter.post_weight_update, t.embedding.restore_embeddings, t.lr_scheduler.step):
        assert hook.call_count == int(not overflow)


def test_discard_after_unscale_preserves_growth_and_next_batch(tmp_path, monkeypatch):
    t, p, opt = step_trainer(tmp_path, rawr=False, optimizer='sgd', max_grad_norm=1.)
    scaler = torch.amp.GradScaler('cpu', init_scale=8., growth_interval=3)
    t.accelerator.scaler = scaler
    t.optimizer = AcceleratedOptimizer(opt, scaler=scaler)
    assert not iterate(t, 0, opt)
    before = scaler.state_dict()
    assert before['_growth_tracker'] == 1
    with monkeypatch.context() as m:
        m.setattr(torch.nn.utils, 'clip_grad_norm_', Mock(side_effect=torch.OutOfMemoryError('CUDA out of memory')))
        assert iterate(t, 1, opt)
    assert scaler.state_dict() == before and p.grad is None
    assert not iterate(t, 2, opt)
    assert scaler.state_dict()['_growth_tracker'] == 2 and len(t.seen_updates) == 2


@pytest.mark.parametrize('mode', ['inplace', 'swap', 'zero'])
def test_unit_fast_path_observes_mutable_strength(mode):
    base, mod, net = adapter_fixture(torch.float32, scalar=False, alpha=7, multiplier=0. if mode == 'zero' else 1.)
    x = torch.ones(2, 3, 23)
    if mode == 'swap':
        net.torch_multiplier = torch.tensor([.25])
    else:
        net.torch_multiplier.view(-1).fill_(.25)
    expected = mod.org_forward(x) + .25 * mod.lora_up(mod.lora_down(x))
    torch.testing.assert_close(base(x), expected)


def test_compiled_unit_path_invalidates_on_mutable_borrow():
    base, mod, net = adapter_fixture(torch.float32, scalar=False, alpha=7, multiplier=1.)
    x = torch.ones(2, 3, 23)
    compiled = torch.compile(base, backend='eager', fullgraph=True)
    try:
        compiled(x)  # specialize on the unit strength
        net.torch_multiplier.fill_(.25)
        torch.testing.assert_close(compiled(x), mod.org_forward(x) + .25 * mod.lora_up(mod.lora_down(x)))
    finally:
        torch.compiler.reset()


@pytest.mark.parametrize('asynchronous', [False, True])
def test_save_restores_exact_strength_object_and_flags(tmp_path, monkeypatch, asynchronous):
    monkeypatch.setenv('AITK_ASYNC_SAVE', str(int(asynchronous)))
    t = loop_trainer(trainer(tmp_path))
    net = t.network
    net.multiplier = [.75, .75]
    original = net.torch_multiplier
    original[1] = .25
    mod = net.get_all_modules()[0]
    flags = (net._uniform_multiplier_src, net._zero_multiplier, mod._fold_rank_scale, mod._unit_multiplier)
    periodic(t, 1)
    t.flush_async_saves(close=True)
    assert net.torch_multiplier is original and original.tolist() == [.75, .25]
    assert net.multiplier == [.75, .75]
    assert (net._uniform_multiplier_src, net._zero_multiplier, mod._fold_rank_scale, mod._unit_multiplier) == flags


def test_main_recovery_precedes_discovery_on_both_ranks(tmp_path, monkeypatch):
    t = trainer(tmp_path)
    train(t, 7)
    Base.save(t, 7)
    train(t, 1)
    replace = rawr_checkpoint.durable_replace
    def interrupt(source, dest):
        if Path(source).parent.name == rawr_pair.COMMITTED:
            raise OSError('committed but unpublished')
        replace(source, dest)
    with monkeypatch.context() as m:
        m.setattr(rawr_checkpoint, 'durable_replace', interrupt)
        Base.save(t, 8)
    assert (tmp_path / rawr_pair.COMMITTED).exists()
    main, follower = trainer(tmp_path), trainer(tmp_path)
    main._save_root_lease = save_root_lease.acquire(str(tmp_path), main, main)
    follower.accelerator.is_main_process = False
    ready = threading.Event()
    both = threading.Barrier(2, timeout=15)
    def barrier():
        ready.set()
        both.wait()
    recover = Mock(wraps=rawr_pair.recover_ordinary)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'barrier', barrier)
    monkeypatch.setattr(rawr_pair, 'recover_ordinary', recover)
    try:
        with ThreadPoolExecutor(1) as pool:
            secondary = pool.submit(Base.get_latest_save_path, follower)
            assert ready.wait(15) and not secondary.done() and not recover.called
            primary = Base.get_latest_save_path(main)
            assert primary == secondary.result() == str(tmp_path / 'run_000000008.safetensors')
        for rank in (main, follower):
            assert resume(rank) == primary and rank.step_num == 8
        recover.assert_called_once_with(str(tmp_path))
    finally:
        save_root_lease.release(main._save_root_lease, main)


@pytest.mark.parametrize('platform,physical,expected', json.loads(
    (Path(__file__).parents[1] / 'ui/tests/fixtures/save-root-keys.json').read_text()))
def test_python_lease_key_uses_ui_fixtures(monkeypatch, platform, physical, expected):
    monkeypatch.setattr(save_root_lease, '_physical', lambda _: physical)
    assert save_root_lease.canonical_root(physical, platform) == expected


def test_legacy_prodigy_moments_resume_and_remain_restricted(tmp_path):
    t = trainer(tmp_path)
    t.optimizer = get_optimizer(t.network.parameters(), 'prodigy8bit', .01, {})
    train(t, 2)
    Base.save(t, 2)
    path = tmp_path / 'optimizer.pt'
    state = torch.load(path, weights_only=True)
    state['state'] = torch.optim.Optimizer.state_dict(t.optimizer)['state']
    torch.save(state, path)
    with pytest.raises(pickle.UnpicklingError):
        checkpoint_identity.load_optimizer_file(path)
    fresh = trainer(tmp_path)
    fresh.train_config.optimizer = 'prodigy8bit'
    fresh.optimizer = get_optimizer(fresh.network.parameters(), 'prodigy8bit', .01, {})
    assert resume(fresh) and fresh.step_num == 2
    for old, restored in zip(t.optimizer.state.values(), fresh.optimizer.state.values()):
        for key in ('s', 'p0', 'exp_avg', 'exp_avg_sq'):
            a, b = old[key], restored[key]
            assert isinstance(b, Auto8bitTensor) and torch.equal(a.quantized, b.quantized) and a.scale == b.scale
    train(fresh, 1)
    state['unrelated'] = Mock  # another GLOBAL remains disallowed even on the legacy route
    torch.save(state, path)
    with pytest.raises(pickle.UnpicklingError):
        checkpoint_identity.load_optimizer_file(path, legacy_prodigy=True)
    assert Auto8bitTensor not in torch.serialization.get_safe_globals()


@pytest.mark.parametrize('error,fallback', [
    (MemoryError('snapshot'), True),
    (RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 65536 bytes."), True),
    (RuntimeError('unrelated conversion failure'), False),
])
def test_snapshot_cpu_allocator_falls_back_only_for_allocation(tmp_path, monkeypatch, error, fallback):
    t = loop_trainer(trainer(tmp_path, ema=True))
    train(t, 2)
    monkeypatch.setattr(async_saver, 'cpu_snapshot', Mock(side_effect=error))
    if fallback:
        periodic(t, 2)
        assert getattr(t, '_async_saver', None) is None
        fresh = trainer(tmp_path, ema=True)
        assert resume(fresh) and fresh.step_num == 2
    else:
        with pytest.raises(RuntimeError, match='unrelated conversion failure'):
            periodic(t, 2)
    assert t.ema._is_train_mode
