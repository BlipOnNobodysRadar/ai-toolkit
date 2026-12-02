"""Exercise the real trainer save entry point with isolated, CPU-only checkpoints."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess as Base
from toolkit import async_saver, checkpoint_identity as identity
from toolkit.network_mixins import ToolkitNetworkMixin
from training_extras import rawr_checkpoint as rc, rawr_pair
from training_extras.optim import create_scheduler
from test_core_resume_identity import trainer, train, weights, moments, same
from test_rawr_trainer_continuity import advance, equal, trainer as rawr_trainer


def loop_trainer(namespace):
    t = Base.__new__(Base)
    t.__dict__.update(vars(namespace))
    # The production loop uses the base hooks; discard fixture-specific no-op replacements.
    for name in ('save', 'clean_up_saves', 'post_save_hook'):
        t.__dict__.pop(name, None)
    t.progress_bar = None
    t.ensure_params_requires_grad = lambda: None
    t.update_training_metadata = lambda: t.meta['training_info'].update(step=t.step_num)
    return t


@pytest.fixture
def job(tmp_path, monkeypatch):
    monkeypatch.delenv('AITK_ASYNC_SAVE', raising=False)
    monkeypatch.delenv('AITK_AUTO_FOLD_SCALAR', raising=False)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=64 * 2**30))
    t = loop_trainer(trainer(tmp_path, ema=True))
    yield t
    writer = getattr(t, '_async_saver', None)
    if writer is not None:
        writer.close()


def periodic(t, step):
    t.step_num = step
    t._save_at_loop_step()


def delayed_disk(monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original = async_saver.CheckpointSnapshot.write
    def slow(snapshot):
        started.set()
        assert release.wait(20), 'training thread did not return while disk was blocked'
        time.sleep(.3)
        original(snapshot)
        finished.set()
    monkeypatch.setattr(async_saver.CheckpointSnapshot, 'write', slow)
    return started, release, finished


def test_save_returns_during_slow_disk_and_owns_ema_and_optimizer(job, tmp_path, monkeypatch):
    train(job, 10)
    raw, shadow, saved_moments = weights(job), [p.clone() for p in job.ema.shadow_params], moments(job)
    job.ema.eval()
    expected_export = job.network.get_state_dict(dtype=torch.float16)
    job.ema.train()
    started, release, finished = delayed_disk(monkeypatch)
    try:
        periodic(job, 10)
        assert started.wait(10) and not finished.is_set()
        assert job.ema._is_train_mode and job.ema.collected_params is None
        assert same(raw, weights(job))
        path = tmp_path / 'run_000000010.safetensors'
        assert not path.exists()
        train(job, 1)
        job.optimizer.param_groups[0]['lr'] = .123
    finally:
        release.set()
    job.flush_async_saves()
    saved = torch.load(tmp_path / 'optimizer.pt', weights_only=True)
    assert equal(expected_export, load_file(path))
    assert finished.is_set() and same(raw, saved[identity.EMA_KEY]['raw'])
    assert same(shadow, saved[identity.EMA_KEY]['shadow'])
    assert same(saved_moments, [s['exp_avg'] for s in saved['state'].values()])
    assert saved['param_groups'][0]['lr'] != .123
    assert identity.read_checkpoint_generation(str(path)) == saved[identity.KEY]['generation']
    resumed = trainer(tmp_path, ema=True)
    from test_core_resume_identity import resume
    resume(resumed)
    assert same(raw, weights(resumed)) and same(shadow, resumed.ema.shadow_params)
    assert same(saved_moments, moments(resumed))


@pytest.mark.parametrize('boundary', ['flush', 'next save'])
def test_writer_failure_propagates_before_another_save_or_prune(tmp_path, monkeypatch, boundary):
    t = loop_trainer(trainer(tmp_path))
    t.save_config.max_step_saves_to_keep = 1
    periodic(t, 1)
    t.flush_async_saves()
    def fail(*args):
        raise OSError('injected full disk')
    monkeypatch.setattr(rc, 'atomic_save', fail)
    periodic(t, 2)
    with pytest.raises(OSError, match='injected full disk'):
        t.flush_async_saves() if boundary == 'flush' else t.save(3)
    assert (tmp_path / 'run_000000001.safetensors').exists()
    assert not (tmp_path / 'run_000000003.safetensors').exists()
    with pytest.raises(OSError, match='injected full disk'):
        t._async_saver.close()


@pytest.mark.parametrize('available', [0, 1])
def test_low_ram_saves_synchronously(job, tmp_path, monkeypatch, capsys, available):
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=available))
    periodic(job, 10)
    assert 'Saving synchronously' in capsys.readouterr().out
    assert getattr(job, '_async_saver', None) is None and (tmp_path / 'optimizer.pt').exists()


def test_ram_gate_accounts_for_optimizer_bytes(job, monkeypatch, capsys):
    # A storage-free expanded view represents a large moment for the estimate.
    # Stop at the synchronous writer; serializing this synthetic view would materialize it.
    p = next(job.network.parameters())
    job.optimizer.state[p]['moment'] = torch.zeros(1).expand(2**30)
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=3 * 2**30))
    monkeypatch.setattr(rc, 'atomic_save', lambda *args: None)
    periodic(job, 4)
    assert 'Saving synchronously' in capsys.readouterr().out
    assert getattr(job, '_async_saver', None) is None


def test_available_memory_without_psutil(monkeypatch):
    monkeypatch.setitem(sys.modules, 'psutil', None)
    assert async_saver.available_ram() > 0


def test_atomic_stage_can_be_longer_than_windows_max_path(tmp_path):
    # The published model fits a legacy Windows path while its random same-directory temp does not.
    root = tmp_path / ('d' * max(1, 239 - len(str(tmp_path))))
    root.mkdir()
    path = root / 'm.safetensors'
    import safetensors.torch
    def serialize(temp):
        assert len(os.path.abspath(temp)) >= 260
        safetensors.torch.save_file({'p': torch.ones(1)}, temp)
    rawr_pair.publish_file(str(path), serialize)
    rc.atomic_save({'step': 1}, root / 'optimizer.pt')
    assert load_file(path)['p'].item() == 1
    assert torch.load(root / 'optimizer.pt', weights_only=True) == {'step': 1}


def test_nonstandard_post_save_hook_runs_synchronously(job, tmp_path):
    threads = []
    job.post_save_hook = lambda path: threads.append((threading.get_ident(), Path(path).exists()))
    periodic(job, 2)
    assert threads == [(threading.get_ident(), True)]
    assert getattr(job, '_async_saver', None) is None


def test_second_periodic_snapshot_waits_for_first_commit(job, tmp_path, monkeypatch):
    started, release, finished = delayed_disk(monkeypatch)
    periodic(job, 1)
    assert started.wait(10)
    original = job.update_training_metadata
    def snapshot_metadata():
        assert finished.is_set() and (tmp_path / 'optimizer.pt').exists()
        original()
    job.update_training_metadata = snapshot_metadata
    release.set()
    periodic(job, 2)
    job.flush_async_saves()
    assert identity.read_optimizer_generation(tmp_path / 'optimizer.pt') == identity.read_checkpoint_generation(
        str(tmp_path / 'run_000000002.safetensors'))


def test_model_conversion_cannot_lend_live_storage_to_writer(job, tmp_path, monkeypatch):
    borrowed = torch.arange(4, dtype=torch.float16)
    def convert(state):
        return {**state, 'borrowed': borrowed[:2]}
    model = SimpleNamespace(convert_lora_weights_before_save=convert)
    job.network.base_model_ref = lambda: model
    started, release, _ = delayed_disk(monkeypatch)
    try:
        periodic(job, 3)
        assert started.wait(10)
        borrowed.zero_()
    finally:
        release.set()
    job.flush_async_saves()
    assert load_file(tmp_path / 'run_000000003.safetensors')['borrowed'].tolist() == [0., 1.]


def test_custom_optimizer_payload_falls_back_without_losing_it(job, tmp_path):
    # An extension can use a pickleable object containing tensors; only the synchronous writer owns that contract.
    job.optimizer.param_groups[0]['extension'] = SimpleNamespace(value=torch.tensor(17))
    periodic(job, 7)
    assert getattr(job, '_async_saver', None) is None
    state = torch.load(tmp_path / 'optimizer.pt', weights_only=False)
    assert state['param_groups'][0]['extension'].value.item() == 17


def test_just_committed_file_survives_future_dated_save(job, tmp_path):
    job.save_config.max_step_saves_to_keep = 1
    periodic(job, 2)
    job.flush_async_saves()
    future = time.time() + 3600
    os.utime(tmp_path / 'run_000000002.safetensors', (future, future))
    periodic(job, 3)
    job.flush_async_saves()
    path = tmp_path / 'run_000000003.safetensors'
    assert identity.read_checkpoint_generation(str(path)) == identity.read_optimizer_generation(tmp_path / 'optimizer.pt')


def test_failed_partial_model_write_keeps_existing_file_and_removes_temp(job, tmp_path, monkeypatch):
    periodic(job, 7)
    job.flush_async_saves()
    path = tmp_path / 'run_000000007.safetensors'
    before = path.read_bytes()
    files = set(tmp_path.iterdir())
    def fail(state, temp, metadata):
        Path(temp).write_bytes(b'partial safetensors')
        assert path.read_bytes() == before
        raise OSError('failed during serialization')
    monkeypatch.setattr(async_saver, 'save_file', fail)
    periodic(job, 7)
    with pytest.raises(OSError, match='failed during serialization'):
        job.flush_async_saves(close=True)
    assert path.read_bytes() == before
    assert set(tmp_path.iterdir()) == files


@pytest.mark.parametrize('boundary', ['final', 'hub-enabled periodic', 'publish', 'manual', 'opt-out', 'sample', 'prune'])
def test_synchronous_boundaries_drain(job, tmp_path, monkeypatch, boundary):
    started, release, finished = delayed_disk(monkeypatch)
    periodic(job, 1)
    assert started.wait(10)
    release.set()
    if boundary == 'publish':
        # Reach publication's preflight without contacting a hub.
        job.sd.arch = 'toy'
        with pytest.raises(ValueError, match='final export'):
            job.push_to_hub('unused')
    elif boundary == 'sample':
        with pytest.raises(AttributeError, match='sample_config'):
            job.sample(2)
    elif boundary == 'prune':
        assert job.clean_up_saves() == str(tmp_path / 'run_000000001.safetensors')
    elif boundary == 'final':
        job.save()
        assert (tmp_path / 'run.safetensors').exists()
    elif boundary == 'manual':
        job.save(2)
    else:
        if boundary == 'opt-out':
            monkeypatch.setenv('AITK_ASYNC_SAVE', '0')
        else:
            job.save_config.push_to_hub = True
        periodic(job, 2)
    assert finished.is_set()
    assert (tmp_path / 'run_000000001.safetensors').exists()
    if boundary in ('hub-enabled periodic', 'manual', 'opt-out'):
        assert (tmp_path / 'run_000000002.safetensors').exists()
        assert job._async_saver._pending is None


@pytest.mark.parametrize('error', [None, RuntimeError, KeyboardInterrupt])
def test_run_drains_before_releasing_root(job, monkeypatch, error):
    _, release, finished = delayed_disk(monkeypatch)
    from jobs.process.BaseTrainProcess import BaseTrainProcess
    released = []
    monkeypatch.setattr(BaseTrainProcess, 'release_save_root', lambda _: released.append(finished.is_set()))
    def run():
        periodic(job, 10)
        release.set()
        if error:
            raise error('injected stop')
    job._run_training = run
    if error:
        with pytest.raises(error, match='injected stop'):
            job.run()
    else:
        job.run()
    assert released == [True] and job._async_saver is None


def test_interpreter_exit_drains_writer(tmp_path):
    marker = tmp_path / 'closed'
    script = """
import sys, time
from pathlib import Path
from types import SimpleNamespace
from toolkit.async_saver import AsyncCheckpointWriter
w = AsyncCheckpointWriter()
w.submit(SimpleNamespace(write=lambda: time.sleep(.3)), lambda: Path(sys.argv[1]).write_text('committed'))
"""
    subprocess.run([sys.executable, '-B', '-c', script, str(marker)], check=True)
    assert marker.read_text() == 'committed'


class SingleWeight(ToolkitNetworkMixin, torch.nn.Module):
    """Use the actual checkpoint converter and writer for the scalar RAWR trainer fixture."""
    def __init__(self, param):
        torch.nn.Module.__init__(self)
        self.weight = param
        self._multiplier = 1.
        self.peft_format = False
        self.network_type = 'lora'
        self.base_model_ref = None

    def get_keymap(self):
        return {}


@pytest.mark.parametrize('asynchronous', [True, False])
def test_rawr_scalar_only_folds_the_public_export(tmp_path, monkeypatch, asynchronous):
    monkeypatch.setenv('AITK_ASYNC_SAVE', '1' if asynchronous else '0')
    f, p, _ = rawr_trainer(tmp_path)
    f.network = SingleWeight(p)
    layer = torch.nn.Module()
    layer.lora_up = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    layer.scalar = torch.nn.Parameter(torch.tensor(.12013, dtype=torch.float64))
    f.network.add_module('proj', layer)
    f.network_config = SimpleNamespace(pretrained_lora_path=None)
    f.save_config.dtype = 'float16'
    f.save_config.max_step_saves_to_keep = 1
    t = loop_trainer(f)
    advance(f, 0)
    t._checkpoint_completed_step = 1
    periodic(t, 0)
    t.flush_async_saves(close=True)
    selected = rawr_pair.select(t.save_root, 'tiny')
    slot = load_file(selected['model'])
    raw = load_file(tmp_path / 'tiny_000000000.safetensors')
    folded = load_file(tmp_path / 'tiny_000000000-comfy.safetensors')
    from toolkit.lora_scalar_export import fold_scalars
    assert torch.equal(slot['proj.scalar'], layer.scalar)
    assert raw['proj.scalar'].dtype == torch.float16
    assert equal(folded, fold_scalars(raw)[0])
    assert not list((tmp_path / rawr_pair.DIRECTORY).rglob('*-comfy.safetensors'))


def test_real_moss_pair_conversion_matches_each_legacy_dtype_and_folds_qkv(job, tmp_path):
    from test_moss_image import _network
    from toolkit.lora_scalar_export import fold_scalars
    job.network = net = _network(network_kwargs={'use_scalar': True, 'scalar_init_value': .17343},
                                 respect_alpha=True)
    native, public = net.get_pair_state_dicts(torch.float16)
    assert equal(native, net.get_state_dict(dtype=None))
    assert equal(public, net.get_state_dict(dtype=torch.float16))
    assert any(k.endswith('.proj.qkv.scalar') for k in public)
    assert net.save_weights(tmp_path / 'direct.safetensors', dtype=torch.float16) is None
    assert equal(fold_scalars(public)[0], load_file(tmp_path / 'direct-comfy.safetensors'))
    job.ema = job.optimizer = None
    periodic(job, 10)
    job.flush_async_saves()
    path = tmp_path / 'run_000000010.safetensors'
    assert equal(public, load_file(path))
    assert equal(fold_scalars(public)[0], load_file(tmp_path / 'run_000000010-comfy.safetensors'))


@pytest.mark.parametrize('failure', ['slot model', 'optimizer', 'manifest', 'public alias'])
def test_rawr_async_interruption_and_exact_next_update(tmp_path, monkeypatch, failure):
    f, p, scheduler_params = rawr_trainer(tmp_path)
    f.network = SingleWeight(p)
    f.network_config = SimpleNamespace(pretrained_lora_path=None)
    f.save_config.max_step_saves_to_keep = 1
    f.save_config.dtype = 'float16'
    t = loop_trainer(f)
    # The fixture's update closure uses f; the production objects and accumulation position are shared below.
    advance(f, 0)
    t._checkpoint_completed_step = 1
    t._save_at_loop_step()
    t.flush_async_saves()
    first = rawr_pair.select(str(tmp_path), 'tiny')
    state = torch.load(first['optimizer'], weights_only=True)
    assert load_file(first['model'])['weight'].dtype == torch.float64
    assert load_file(tmp_path / 'tiny_000000000.safetensors')['weight'].dtype == torch.float16
    assert state[rc.KEY]['generation'] == first['generation']
    assert identity.read_checkpoint_generation(first['model']) == state[identity.KEY]['generation']
    with safe_open(first['model'], framework='pt') as file:
        assert json.loads(file.metadata()['aitk_rawr_generation']) == first['generation']
    f.grad_accumulation_step += 1
    advance(f, 1)
    t.grad_accumulation_step = f.grad_accumulation_step
    t._checkpoint_completed_step = 2
    def fail(*args, **kwargs):
        raise OSError('injected interruption')
    if failure == 'slot model':
        monkeypatch.setattr(async_saver, 'save_file', fail)
    elif failure == 'optimizer':
        monkeypatch.setattr(rc, 'atomic_save', fail)
    elif failure == 'manifest':
        monkeypatch.setattr(rawr_pair, '_write_manifest', fail)
    else:
        original = rawr_pair._publish
        def fail_alias(source, target, *args, **kwargs):
            if target.endswith('tiny_000000001.safetensors'):
                fail()
            return original(source, target, *args, **kwargs)
        monkeypatch.setattr(rawr_pair, '_publish', fail_alias)
    periodic(t, 1)
    if failure == 'public alias':
        with pytest.warns(RuntimeWarning, match='pair committed'):
            t._async_saver.close()
    else:
        with pytest.raises(OSError, match='injected interruption'):
            t._async_saver.close()
    selected = rawr_pair.select(str(tmp_path), 'tiny')
    assert (tmp_path / 'tiny_000000000.safetensors').exists()
    if failure == 'public alias':
        assert selected['step'] == 2 and selected['generation'] != first['generation']
        return
    assert selected == first
    b, pb, _ = rawr_trainer(tmp_path / 'recovery')
    pb.data.copy_(load_file(selected['model'])['weight'])
    b.optimizer.load_state_dict(state)
    captured = rc.capture(state)
    for group in b.optimizer.param_groups:
        group['lr'] = group['initial_lr'] = .01
    b.lr_scheduler = create_scheduler(b.optimizer, 'easy:RAWR', 12, scheduler_params)
    rc.restore(b.lr_scheduler, captured, b._rawr_checkpoint_config, 1)
    b.grad_accumulation_step = rc.restore_training_state(b.optimizer, captured, b.train_config, 1)
    advance(b, 1)
    assert torch.equal(p, pb) and equal(f.optimizer.state_dict(), b.optimizer.state_dict())


@pytest.mark.parametrize('asynchronous', [False, True])
def test_scalar_cli_parity_pruning_and_opt_out(job, tmp_path, monkeypatch, asynchronous):
    monkeypatch.setenv('AITK_ASYNC_SAVE', str(int(asynchronous)))
    job.save_config.max_step_saves_to_keep = 1
    periodic(job, 1)
    job.flush_async_saves()
    assert not list(tmp_path.glob('*-comfy.safetensors'))
    module = job.network.unet_loras[0]
    module.scalar = torch.nn.Parameter(torch.tensor(-.375))
    module.lora_up.weight.data.fill_(1.25)
    job.ema = None
    disk_threads = []
    from toolkit import lora_scalar_export
    original = lora_scalar_export._write_folded
    def observe(*args):
        disk_threads.append(threading.get_ident())
        return original(*args)
    monkeypatch.setattr(lora_scalar_export, '_write_folded', observe)
    periodic(job, 2)
    job.flush_async_saves()
    assert (disk_threads[0] != threading.get_ident()) == asynchronous
    raw = tmp_path / 'run_000000002.safetensors'
    comfy = tmp_path / 'run_000000002-comfy.safetensors'
    reference = tmp_path / 'cli.safetensors'
    subprocess.run([sys.executable, '-B', '-m', 'toolkit.lora_scalar_export', str(raw), str(reference)], check=True)
    assert any(k.endswith('.scalar') for k in load_file(raw))
    assert equal(load_file(reference), load_file(comfy))
    with safe_open(comfy, framework='pt') as file:
        assert file.metadata()['aitk_scalar_folded'] == '1'
        assert not any(k.endswith('.scalar') for k in file.keys())
    periodic(job, 3)
    job.flush_async_saves()
    assert not raw.exists() and not comfy.exists()
    assert (tmp_path / 'run_000000003-comfy.safetensors').exists() and reference.exists()
    job.save()
    assert (tmp_path / 'run-comfy.safetensors').exists()
    monkeypatch.setenv('AITK_AUTO_FOLD_SCALAR', '0')
    periodic(job, 4)
    job.flush_async_saves()
    assert (tmp_path / 'run_000000004.safetensors').exists()
    assert not (tmp_path / 'run_000000004-comfy.safetensors').exists()


def test_256_mib_rank_512_slow_disk_benchmark(tmp_path, monkeypatch):
    import safetensors.torch
    from extensions_built_in.diffusion_models.moss_image.moss_image import MossImageModel
    # 8 blocks of fused QKV and O. The real MOSS conversion emits 32 pairs of rank-512 factors.
    t = loop_trainer(trainer(tmp_path))
    t.optimizer = None
    t.network = SingleWeight(torch.nn.Parameter(torch.zeros(1, dtype=torch.float16)))
    model = MossImageModel.__new__(MossImageModel)
    model.lora_keys_use_comfy_prefix = True
    t.network.base_model_ref = lambda: model
    def factors(rows):
        module = torch.nn.Module()
        for name, shape in [('lora_A', (512, 4096)), ('lora_B', (rows, 512))]:
            factor = torch.nn.Module()
            factor.register_buffer('weight', torch.zeros(shape, dtype=torch.float16))
            module.add_module(name, factor)
        return module
    for i in range(8):
        block = torch.nn.Module()
        block.proj = torch.nn.ModuleDict({'qkv': factors(3 * 4096), 'o': factors(4096)})
        t.network.add_module(f'block_{i}', block)
    real_save = safetensors.torch.save_file
    def slow_disk(*args, **kwargs):
        time.sleep(.3)
        real_save(*args, **kwargs)
    monkeypatch.setattr(safetensors.torch, 'save_file', slow_disk)
    monkeypatch.setattr(async_saver, 'save_file', slow_disk)
    times = {}
    with tempfile.TemporaryDirectory(dir=tmp_path) as root:
        t.save_root = root
        try:
            for mode in ('sync', 'async'):
                monkeypatch.setenv('AITK_ASYNC_SAVE', '1' if mode == 'async' else '0')
                start = time.perf_counter()
                periodic(t, 1)
                returned = time.perf_counter()
                t.flush_async_saves()
                times[mode] = (returned - start, time.perf_counter() - start)
                assert os.stat(Path(root) / 'run_000000001.safetensors').st_size >= 256 * 2**20
        finally:
            if getattr(t, '_async_saver', None) is not None:
                t._async_saver.close()
    print('256 MiB benchmark (main-thread seconds, drained seconds):', times)
    assert times['async'][1] - times['async'][0] >= .29
    assert times['async'][0] < times['sync'][0]
