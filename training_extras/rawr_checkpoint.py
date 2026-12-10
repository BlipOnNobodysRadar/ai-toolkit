"""RAWR-only checkpoint continuation helpers; no trainer or model imports."""
import copy
import math
import os
import tempfile
import warnings

from toolkit.save_root_lease import windows_extended_path

KEY = '_aitk_rawr_checkpoint'
FIELDS = ('lr', 'warmup_steps', 'current_cycle_max_steps', 'min_lr',
          'current_cycle', 'current_cycle_step', 'initial_lr', 'current_max_lr')


def completed_step(trainer_step, completed_update_step, config):
    """RAWR metadata counts completed updates; other schedulers are unchanged."""
    if config is not None and completed_update_step is not None:
        return int(completed_update_step)
    return int(trainer_step)


def grad_scale(optimizer):
    """The AMP GradScaler scale the pending gradients carry (1.0 without AMP)."""
    scaler = getattr(optimizer, 'scaler', None)
    if scaler is not None and scaler.is_enabled():
        return float(scaler.get_scale())
    return 1.0


def pending_grad_rescale(optimizer, state, warn=True):
    """current / saved AMP scale of a partial window. Under enabled AMP, a partial window requires full saved
    ``grad_scaler`` state (restored by ``restore_training_state`` so continuation runs at the exact saved scale,
    ratio 1.0); partial windows missing ``grad_scaler`` under enabled AMP are refused because a fresh scaler can
    overflow the next backward or mismatch wide consensus sums. Without AMP, ratio is 1.0 (legacy pairs warn)."""
    pending = any(g is not None for group in (state.get('gradients') or []) for g in group)
    if not pending:
        return 1.0
    scaler = getattr(optimizer, 'scaler', None)
    amp_enabled = scaler is not None and scaler.is_enabled()
    if amp_enabled and not isinstance(state.get('grad_scaler'), dict):
        raise ValueError('RAWR partial checkpoint is missing saved AMP GradScaler state and cannot safely '
                         'resume under enabled AMP; resume from an optimizer boundary or without AMP')
    saved = state.get('grad_scale')
    if saved is None:
        if amp_enabled:
            raise ValueError('RAWR partial checkpoint predates saved AMP gradient scale/scaler state and cannot '
                             'safely resume under enabled AMP; resume from an optimizer boundary or without AMP')
        if warn:
            warnings.warn('RAWR checkpoint predates the saved AMP gradient scale; its partial window is assumed to '
                          'have been saved at the current scale', RuntimeWarning, stacklevel=2)
        return 1.0
    if isinstance(saved, bool) or not isinstance(saved, (int, float)) or not math.isfinite(saved) or saved <= 0:
        raise ValueError('Invalid RAWR gradient scale')
    return grad_scale(optimizer) / float(saved)


def is_rawr_name(name):
    if not isinstance(name, str):
        return False
    name = name.strip().lower().removeprefix('easy:')
    dotted = 'rexannealingwarmrestarts.rexannealingwarmrestarts'
    return name in ('rawr', 'rexannealingwarmrestarts', dotted) or name.endswith('.' + dotted)


def underlying_scheduler(scheduler):
    # The trainer's prepare_accelerator() uses this specific supported wrapper.
    # Do not follow arbitrary objects' scheduler/module attributes.
    from accelerate.scheduler import AcceleratedScheduler
    if isinstance(scheduler, AcceleratedScheduler):
        return scheduler.scheduler
    return scheduler


def is_rawr(scheduler):
    scheduler = underlying_scheduler(scheduler)
    return any(cls.__name__ == 'RexAnnealingWarmRestarts'
               and cls.__module__.rsplit('.', 1)[-1] == 'RexAnnealingWarmRestarts'
               for cls in type(scheduler).__mro__)


def configuration(optimizer, total_steps, scheduler_params):
    # Compare declared settings conservatively. Even equivalent spelling changes
    # may require review; silently ignoring an LR/config change is unsafe.
    params = copy.deepcopy(dict(scheduler_params))
    params.pop('total_iters', None)
    params.pop('total_steps', None)
    return {'total_steps': int(total_steps), 'scheduler_params': params,
            'configured_groups': [{k: copy.deepcopy(g[k]) for k in FIELDS if k in g}
                                  for g in optimizer.param_groups]}


def capture(optimizer_state):
    # Capture BEFORE the trainer resets LR and the constructor advances groups.
    if KEY in optimizer_state and not isinstance(optimizer_state[KEY], dict):
        raise ValueError('Malformed RAWR checkpoint payload')
    if not isinstance(optimizer_state.get('param_groups'), list) or not all(
            isinstance(g, dict) for g in optimizer_state['param_groups']):
        raise ValueError('Malformed RAWR optimizer parameter groups')
    return {'groups': [{k: copy.deepcopy(g[k]) for k in FIELDS if k in g}
                       for g in optimizer_state['param_groups']],
            'payload': copy.deepcopy(optimizer_state.get(KEY))}


def add_state(optimizer_state, scheduler, config, trainer_step, training_state=None):
    scheduler = underlying_scheduler(scheduler)
    if not is_rawr(scheduler):
        if config is not None:
            raise TypeError('Configured RAWR has an unsupported scheduler wrapper; refusing to omit checkpoint metadata')
        return optimizer_state
    result = dict(optimizer_state)
    result[KEY] = {'version': 2 if training_state is not None else 1, 'config': copy.deepcopy(config),
                   'trainer_step': int(trainer_step),
                   'scheduler': copy.deepcopy(scheduler.state_dict()),
                   'groups': capture(optimizer_state)['groups']}
    if training_state is not None:
        result[KEY]['training_state'] = training_state
        if 'stochastic' in training_state:
            result[KEY]['version'] = 3
    return result


def restore(scheduler, captured, config, trainer_step):
    """Undo construction and restore RAWR; return whether startup must be skipped.

    Legacy optimizer-only state can continue its retained group trajectory under
    the CURRENT scheduler settings, but cannot certify the original settings,
    scheduler bookkeeping, or pairing with the selected model checkpoint.
    """
    scheduler = underlying_scheduler(scheduler)
    if captured is None or not is_rawr(scheduler):
        return False
    groups = captured['groups']
    if len(groups) != len(scheduler.optimizer.param_groups):
        raise ValueError('RAWR checkpoint parameter-group count changed')
    for group in groups:
        if any(k not in group for k in FIELDS):
            raise ValueError('RAWR resume requires complete optimizer cycle fields; start a new run')
        if not (0 <= group['current_cycle_step'] < group['current_cycle_max_steps']
                and 0 <= group['warmup_steps'] < group['current_cycle_max_steps']
                and group['current_cycle'] >= 0):
            raise ValueError('Invalid RAWR checkpoint cycle position')
    payload = captured['payload']
    if payload is not None:
        if payload.get('version') not in (1, 2, 3):
            raise ValueError('Unsupported RAWR checkpoint version')
        if payload['version'] >= 2 and not isinstance(payload.get('training_state'), dict):
            raise ValueError('Missing RAWR training checkpoint state')
        if payload['version'] == 3:
            stochastic = payload['training_state'].get('stochastic')
            if not isinstance(stochastic, dict) or type(stochastic.get('supported')) is not bool:
                raise ValueError('Missing RAWR stochastic checkpoint state')
        # The loop target can change after saving. The optimizer groups already
        # hold the cycle length, including when it originally defaulted to train.steps.
        saved_config = payload.get('config')
        if not isinstance(saved_config, dict) or {**saved_config, 'total_steps': config['total_steps']} != config:
            raise ValueError('RAWR resume configuration changed; use the saved configuration or start a new run')
        if payload.get('trainer_step') != int(trainer_step):
            raise ValueError('RAWR optimizer checkpoint step does not match selected training metadata')
        if payload.get('groups') != groups:
            raise ValueError('RAWR optimizer groups do not match scheduler checkpoint metadata')
        state = payload.get('scheduler')
        if not isinstance(state, dict):
            raise ValueError('Malformed RAWR scheduler checkpoint state')
        if state.get('base_lrs') != [g['initial_lr'] for g in groups] or state.get('_last_lr') != [g['lr'] for g in groups]:
            raise ValueError('RAWR scheduler LR metadata does not match optimizer groups')
        for name in ('d', 'gamma', 'cycle_multiplier'):
            if state.get(name) != getattr(scheduler, name):
                raise ValueError('RAWR scheduler settings do not match current configuration')
        scheduler.load_state_dict(copy.deepcopy(state))
    else:
        configured = config['configured_groups']
        if len(configured) != len(groups) or any(
                current['lr'] != saved['initial_lr']
                for current, saved in zip(configured, groups)):
            raise ValueError('Legacy RAWR configured LR differs from saved initial LR; start a new run')
        warnings.warn(
            'Legacy RAWR optimizer-only checkpoint: retaining saved LR/cycle fields '
            'under current d/gamma/cycle_multiplier settings. Original scheduler '
            'settings, bookkeeping, and model/optimizer step pairing are unavailable; '
            f'exact continuation cannot be certified (trainer step {trainer_step}).', RuntimeWarning, stacklevel=2)
        # These diagnostic labels cannot be recovered exactly from old files.
        # RAWR future arithmetic uses optimizer cycle fields, not last_epoch.
        scheduler.last_epoch = int(trainer_step)
        scheduler._step_count = max(2, int(trainer_step) + 2)
        scheduler.base_lrs = [copy.deepcopy(g['initial_lr']) for g in groups]
        scheduler._last_lr = [copy.deepcopy(g['lr']) for g in groups]
    for target, saved in zip(scheduler.optimizer.param_groups, groups):
        target.update(copy.deepcopy(saved))
    scheduler.validate_optimizer()
    return True


def training_state(trainer, checkpoint_step):
    """Serialize unfinished microbatches, with the counter for the NEXT loop.

    Periodic saves precede the host's counter increment. UI/end-step/final
    saves follow it. Completed loop metadata disambiguates those phases (an
    OOM-skipped loop step counts as completed, see docs/STATE_MACHINES.md M1).
    Pending gradients are read wherever they live: p.grad, or the hidden
    stochastic-accumulation buffer of low-precision optimizers, whose location
    is recorded so restore puts it back there.
    RNG, dataset iterators, and auxiliary optimizers are not captured here.
    """
    from toolkit.memory_management.manager_modules import sync_grad_transfers
    from toolkit.optimizers import pending_grads
    gas = trainer.train_config.gradient_accumulation_steps
    counter = trainer.grad_accumulation_step + int(checkpoint_step > trainer.step_num)
    if counter < 1 or (gas != -1 and counter > max(1, gas)):
        # restore_training_state would reject this pair; refuse to commit it as the resume point
        raise ValueError(f'Refusing to checkpoint invalid RAWR accumulation position {counter} '
                         f'(gradient_accumulation_steps={gas})')
    # Memory-managed (offloaded) parameters get their grads by async D2H copies; join them before reading on the host.
    sync_grad_transfers()
    gradients, locations = [], []
    for g in trainer.optimizer.param_groups:
        captured = [pending_grads.capture(p) for p in g['params']]
        gradients.append([None if grad is None else grad.detach().cpu().clone() for grad, _ in captured])
        locations.append([location for _, location in captured])
    result = {
        'gradient_accumulation_steps': gas,
        'gradient_accumulation': trainer.train_config.gradient_accumulation,
        'next_accumulation_step': counter,
        'gradients': gradients,
        'gradient_locations': locations,
        # the AMP scale (and full GradScaler state when AMP is enabled) for exact post-resume continuation
        'grad_scale': grad_scale(trainer.optimizer),
        # the pair count of the unfinished preference window's first iteration (None outside a window), so the
        # continuation keeps refusing an iteration with another count
        'dpo_window_pair_count': getattr(trainer, '_dpo_window_pair_count', None),
    }
    scaler = getattr(trainer.optimizer, 'scaler', None)
    if scaler is not None and scaler.is_enabled():
        result['grad_scaler'] = scaler.state_dict()
    consensus = getattr(trainer, 'grad_consensus', None)
    if consensus is not None:
        # RL-010 soft AND-mask: the window's |g_k| sums and vote counts, laid out like the gradients above
        result['grad_consensus'] = consensus.state_dict(trainer.optimizer)
    stochastic = getattr(trainer, '_rawr_stochastic', None)
    if stochastic is not None:
        result['stochastic'] = stochastic.state_dict()
    if stochastic is None or not result['stochastic'].get('supported'):
        # Outside the recorded-state path (e.g. with per-step reseeding) the learnable SNR state and the data
        # identity still travel with the pair; the recorded path keeps its own copies. A custom SNR class is
        # left to its legacy JSON, as before.
        from training_extras.rawr_stochastic import loader_identities, snr_capturable, snr_state
        if snr_capturable(trainer):
            result['snr'] = snr_state(trainer)
        result['dataset_identity'] = loader_identities(trainer)
    return result


def restore_auxiliary_state(trainer, captured):
    """Restore learnable SNR and check the data identity for checkpoints saved outside the recorded-state path."""
    payload = captured['payload'] if captured is not None else None
    state = payload.get('training_state') if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        return
    # the unfinished preference window's pair count travels with its pending gradients (both paths)
    count = state.get('dpo_window_pair_count')
    trainer._dpo_window_pair_count = int(count) if isinstance(count, int) and not isinstance(count, bool) else None
    stochastic = state.get('stochastic')
    if isinstance(stochastic, dict) and stochastic.get('supported'):
        return  # StochasticResume restored SNR and validated the datasets itself
    from training_extras.rawr_stochastic import loader_identities, restore_snr, snr_capturable
    if 'snr' in state:
        restore_snr(trainer, state['snr'])
    elif getattr(trainer, 'snr_gos', None) is not None and snr_capturable(trainer):
        warnings.warn('RAWR checkpoint predates learnable SNR capture; SNR state restarts', RuntimeWarning)
    saved = state.get('dataset_identity')
    if saved is not None and saved != loader_identities(trainer):
        warnings.warn('Training images, captions or dataset configuration changed since this checkpoint; '
                      'the continuation cannot match an uninterrupted run', RuntimeWarning)


def restore_consensus_state(trainer, captured):
    """Put the RL-010 soft AND-mask accumulators (toolkit/grad_consensus.py) back beside the restored pending
    gradients. Call after restore_training_state. A pair saved mid-window without them cannot resume with consensus
    on: the window's |g_k| sums are gone, so the mask would be undefined for that update."""
    consensus = getattr(trainer, 'grad_consensus', None)
    if consensus is None:
        return
    payload = captured['payload'] if captured is not None else None
    state = payload.get('training_state') if isinstance(payload, dict) else None
    if not isinstance(state, dict):
        consensus.reset()
        return
    saved = state.get('grad_consensus')
    if saved is None:
        counter = state.get('next_accumulation_step', 1)
        pending = any(g is not None for group in (state.get('gradients') or []) for g in group)
        if pending or (type(counter) is int and counter > 1):
            raise ValueError('RAWR checkpoint holds a partial accumulation window without grad consensus accumulators; '
                             'resume with grad_consensus_mode off or from an optimizer boundary')
        consensus.reset()
        return
    consensus.load_state_dict(saved, trainer.optimizer)
    consensus.rescale(pending_grad_rescale(trainer.optimizer, state, warn=False))  # restore_training_state warned


def restore_training_state(optimizer, captured, config, trainer_step):
    """Restore after startup zero_grad/Accelerate preparation, before training.

    Old files have no partial gradients. Version-1 completed-loop labels can
    certify a fixed accumulation boundary; legacy labels cannot certify one.
    """
    import torch
    if captured is None:
        return 1
    payload = captured['payload']
    state = payload.get('training_state') if payload is not None else None
    gas = config.gradient_accumulation_steps
    if gas == -1 and trainer_step > 0:
        raise ValueError('RAWR whole-epoch accumulation resume requires dataset position, which is not saved')
    if state is None:
        if gas > 1 and trainer_step > 0:
            if payload is None or int(trainer_step) % gas:
                raise ValueError('RAWR checkpoint has no partial gradients; resume from a known optimizer boundary')
        return 1
    if (state.get('gradient_accumulation_steps') != gas or
            state.get('gradient_accumulation') != config.gradient_accumulation):
        raise ValueError('RAWR gradient accumulation configuration changed')
    counter = state.get('next_accumulation_step')
    if type(counter) is not int or not (1 <= counter <= max(1, gas)):
        raise ValueError('Invalid RAWR accumulation position')
    gradients = state.get('gradients')
    groups = optimizer.param_groups
    if not isinstance(gradients, list) or len(gradients) != len(groups):
        raise ValueError('Invalid RAWR gradient groups')
    # Older pairs have no locations: their gradients were read from p.grad and go back there.
    locations = state.get('gradient_locations')
    if locations is None:
        locations = [[None] * len(saved) if isinstance(saved, list) else None for saved in gradients]
    from toolkit.optimizers import pending_grads
    if not isinstance(locations, list) or len(locations) != len(groups):
        raise ValueError('Invalid RAWR gradient locations')
    # Validate everything before changing any gradients.
    for group, saved, where in zip(groups, gradients, locations):
        if not isinstance(saved, list) or len(saved) != len(group['params']):
            raise ValueError('Invalid RAWR gradient parameter count')
        if not isinstance(where, list) or len(where) != len(saved) or any(
                w not in (None, pending_grads.GRAD, pending_grads.HIDDEN) for w in where):
            raise ValueError('Invalid RAWR gradient locations')
        for p, grad in zip(group['params'], saved):
            if grad is not None and (not torch.is_tensor(grad) or grad.shape != p.shape or grad.dtype != p.dtype):
                raise ValueError('Invalid RAWR gradient shape or dtype')
    count = state.get('dpo_window_pair_count')
    if (getattr(config, 'loss_type', None) == 'dpo' and (type(count) is not int or count < 1)
            and any(grad is not None for group in gradients for grad in group)):
        raise ValueError('RAWR partial DPO resume has pending gradients but no saved DPO pair count; '
                         'resume from a completed accumulation window')
    saved_scaler = state.get('grad_scaler')
    if saved_scaler is not None and not isinstance(saved_scaler, dict):
        raise ValueError('Invalid RAWR gradient scaler state')
    scaler = getattr(optimizer, 'scaler', None)
    # Validate AMP scale/scaler state before mutating scaler or gradients.
    amp_enabled = scaler is not None and scaler.is_enabled()
    pending_grad_rescale(optimizer, state, warn=False)
    # Restore the saved GradScaler state so the next microbatch runs at the exact saved scale (preventing
    # post-resume FP16 overflow when a fresh scaler starts higher than the saved scale).
    if saved_scaler is not None and amp_enabled:
        scaler.load_state_dict(copy.deepcopy(saved_scaler))
    # A hidden buffer only means something to an optimizer that consumes it; anything else gets p.grad.
    hidden_ok = isinstance(getattr(optimizer, 'optimizer', optimizer), pending_grads.PendingGradZeroGradMixin)
    ratio = pending_grad_rescale(optimizer, state)
    for group, saved, where in zip(groups, gradients, locations):
        for p, grad, location in zip(group['params'], saved, where):
            if location == pending_grads.HIDDEN and not hidden_ok:
                location = pending_grads.GRAD
            restored = None if grad is None else grad.to(device=p.device).clone()
            if restored is not None and ratio != 1.0:
                restored.mul_(ratio)  # saved under another AMP scale: bring it to the resumed scale
            pending_grads.restore(p, restored, location)
    return counter


def sync_directory(directory):
    """Persist renamed entries on POSIX. Windows fsync uses the writable file handle."""
    if os.name == 'posix':
        fd = os.open(directory or '.', os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def durable_replace(src, dst):
    """Publish flushed bytes. On Windows include the rename in the write-through request."""
    src, dst = windows_extended_path(src), windows_extended_path(dst)
    if os.name != 'nt':
        os.replace(src, dst)
        return
    import ctypes
    from ctypes import wintypes
    move = ctypes.WinDLL('kernel32', use_last_error=True).MoveFileExW
    move.argtypes = (wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD)
    move.restype = wintypes.BOOL
    if not move(src, dst, 0x1 | 0x8):  # MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH
        raise ctypes.WinError(ctypes.get_last_error())


def atomic_save(optimizer_state, path):
    """Replace a complete optimizer file, preserving the previous one on error.

    This is a single-file transaction, not an atomic model/optimizer pair.
    """
    import torch
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', prefix='.aitk-stage-', suffix='.tmp',
                                         dir=windows_extended_path(os.path.dirname(os.path.abspath(path))), delete=False) as f:
            tmp_path = f.name
            torch.save(optimizer_state, f)
            f.flush()
            os.fsync(f.fileno())
        durable_replace(tmp_path, path)
        tmp_path = None
        sync_directory(os.path.dirname(path))
    finally:
        if tmp_path is not None:
            os.unlink(tmp_path)
