"""Bounded stochastic continuation for serial CPU image training.

No worker replay, private DataLoader internals, GPU state, or cached stochastic
latents. Unsupported modes keep ordinary continuation and record the reason.
"""
import copy
import hashlib
import json
import os
import random
import warnings

import numpy as np
import torch
from torch.utils.data import BatchSampler, ConcatDataset, DataLoader, RandomSampler


def rng_state():
    n = np.random.get_state()
    return {'torch': torch.get_rng_state(), 'python': random.getstate(),
            'numpy': [n[0], n[1].tolist(), int(n[2]), int(n[3]), float(n[4])]}


def restore_rng(state):
    torch.set_rng_state(state['torch'].cpu())
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))


class RecordedSampler:
    """Record actual indices, not fetched batches or an estimate of RNG draws."""
    def __init__(self, sampler):
        self.sampler = sampler
        self.order = None
        self.cursor = 0

    def __len__(self):
        return len(self.sampler)

    def __iter__(self):
        if self.order is None:
            self.order = list(self.sampler)
            self.cursor = 0
        while self.cursor < len(self.order):
            index = self.order[self.cursor]
            self.cursor += 1
            yield index
        self.order = None
        self.cursor = 0

    def state_dict(self):
        return {'order': copy.deepcopy(self.order), 'cursor': self.cursor}

    def load_state_dict(self, state):
        order, cursor = state.get('order'), state.get('cursor')
        if type(cursor) is not int or cursor < 0 or (order is None and cursor != 0):
            raise ValueError('Invalid RAWR sampler cursor')
        if order is not None:
            if not isinstance(order, list) or len(order) != len(self) or cursor > len(order):
                raise ValueError('Invalid RAWR sampler order')
            source = self.sampler.sampler if isinstance(self.sampler, BatchSampler) else self.sampler
            flat = [i for batch in order for i in batch] if isinstance(self.sampler, BatchSampler) else order
            if any(type(i) is not int or not 0 <= i < len(source.data_source) for i in flat):
                raise ValueError('Invalid RAWR sampler index')
        self.order, self.cursor = copy.deepcopy(order), cursor


ITEM_FIELDS = ('crop_x', 'crop_y', 'crop_width', 'crop_height',
               'scale_to_width', 'scale_to_height', 'flip_x', 'flip_y')


def _file_stamp(path):
    try:
        stat = os.stat(path)
        return [os.path.abspath(path), stat.st_size, stat.st_mtime_ns]
    except FileNotFoundError:
        return [os.path.abspath(path), None, None]


def _datasets(loader):
    return loader.dataset.datasets if isinstance(loader.dataset, ConcatDataset) else [loader.dataset]


def effective_pair_controls(dataset_config, path, manifest_control, sd=None):
    """The control files a preference item actually conditions on: the manifest row's control when it has one,
    else the dataset-level ``control_path`` folder matches for its file stem (images, then videos the model takes),
    resolved through the same lookup the item itself uses. Generated controls (``controls:``) are tracked by the
    caller from the file list's control tables."""
    if manifest_control:
        return list(manifest_control) if isinstance(manifest_control, (list, tuple)) else [manifest_control]
    if getattr(dataset_config, 'control_path', None) is None:
        return []
    from toolkit.dataloader_mixins import find_control_media
    allow_video = bool(getattr(sd, 'supports_video_control_images', False)) if sd is not None else False
    images, videos = find_control_media(dataset_config.control_path, path, allow_video)
    return images + videos


def dataset_identity(dataset):
    files = []
    captions = dataset.caption_dict or {}
    from toolkit.cache_identity import file_generation
    from toolkit.lazy_file_list import LazyFileList
    records = dataset.file_list
    for pos in range(len(records)):
        weight = control = None
        controls = []
        if isinstance(records, LazyFileList):
            rid = records.get_rid(pos)
            path, cfg = records.path(rid), records.config(rid)
            fx, fy = bool(records.flip_x[rid]), bool(records.flip_y[rid])
            pair = records.preference_pairs[records.src[rid]].get(path)
            rejected, signature = (pair[0], pair[4]) if pair else (None, None)
            if pair:
                extras = pair[5] if len(pair) > 5 and pair[5] else {}
                weight = float(cfg.loss_multiplier) * float(extras.get('pair_weight', 1.0))
                # the manifest override, else the folder-resolved controls the built item would carry
                controls = effective_pair_controls(cfg, path, extras.get('control_path'),
                                                   getattr(records, 'sd_view', None))
                for control_type in getattr(cfg, 'controls', None) or []:
                    table = (getattr(records, 'control_tables', None) or {}).get(control_type)
                    if table is not None and table[rid]:
                        controls.append(table[rid])
        else:
            item = records[pos]
            path, cfg, fx, fy = item.path, item.dataset_config, item.flip_x, item.flip_y
            rejected, signature = getattr(item, 'rejected_path', None), getattr(item, 'dpo_pair_signature', None)
            weight, control = getattr(item, 'loss_multiplier', None), getattr(item, 'control_path', None)
            controls = list(control) if isinstance(control, (list, tuple)) else ([control] if control else [])
            controls.extend(getattr(item, 'control_video_paths', None) or [])
        from_dict = 'caption' in (captions.get(path) or {})
        caption = os.path.splitext(path)[0] + cfg.caption_ext
        entry = [_file_stamp(path), None if from_dict else _file_stamp(caption), fx, fy]
        if rejected:
            # the pair's effective weight (dataset multiplier x manifest row weight) and its ordered control
            # conditioning (manifest override or control_path folder match) change the next update as much as
            # the clips do
            entry.extend([_file_stamp(rejected), signature, weight, [file_generation(c) for c in controls]])
        files.append(entry)
    configs = [vars(c).copy() for c in dataset.source_configs]
    for config in configs:
        # Preserve identities recorded by versions predating preference or named curriculum datasets
        # (DatasetConfig.name is purely a display/curriculum label and never changes loaded media or order).
        if not config.get('rejected_path'):
            config.pop('rejected_path', None)
        config.pop('name', None)
        if not config.get('dpo_pairs_path'):
            config.pop('dpo_pairs_path', None)
    encoded = json.dumps({'files': files, 'configs': configs, 'captions': dataset.caption_dict},
                         sort_keys=True, default=lambda obj: vars(obj)).encode()
    return hashlib.sha256(encoded).hexdigest()


def _dataset_state(dataset):
    from toolkit.lazy_file_list import LazyFileList
    records = dataset.file_list
    items = ([records.resume_geometry(rid) for rid in records.order] if isinstance(records, LazyFileList)
             else [{k: getattr(item, k) for k in ITEM_FIELDS if hasattr(item, k)} for item in records])
    return {'identity': dataset_identity(dataset), 'epoch': dataset.epoch_num,
            'batches': copy.deepcopy(dataset.batch_indices), 'items': items}


def _restore_dataset(dataset, state):
    if state['identity'] != dataset_identity(dataset):
        raise ValueError('RAWR dataset files, captions, order or configuration changed')
    batches, items = state['batches'], state['items']
    if len(items) != len(dataset.file_list) or len(batches) != len(dataset.batch_indices):
        raise ValueError('RAWR dataset layout changed')
    if any(type(i) is not int or not 0 <= i < len(items) for batch in batches for i in batch):
        raise ValueError('Invalid RAWR dataset batch index')
    dataset.batch_indices = copy.deepcopy(batches)
    from toolkit.lazy_file_list import LazyFileList
    for pos, saved in enumerate(items):
        if isinstance(dataset.file_list, LazyFileList):
            dataset.file_list.restore_geometry(dataset.file_list.get_rid(pos), saved)
            continue
        item = dataset.file_list[pos]
        for key in ITEM_FIELDS:
            if key in saved:
                setattr(item, key, saved[key])
        if getattr(item, 'rejected_item', None) is not None:
            dataset.sync_dpo_geometry(item)
    dataset.epoch_num = state['epoch']


SNR_PARAMETERS = ('offset_1', 'offset_2', 'gamma', 'scale')


def snr_capturable(trainer):
    """Only the standard LearnableSNRGamma's state is known; a custom SNR class keeps its own legacy JSON."""
    snr = getattr(trainer, 'snr_gos', None)
    if snr is None:
        return True
    from toolkit.train_tools import LearnableSNRGamma
    return type(snr) is LearnableSNRGamma


def snr_state(trainer):
    snr = getattr(trainer, 'snr_gos', None)
    if snr is None:
        return None
    return {'version': 1,
            'parameters': {key: getattr(snr, key).detach().cpu().clone() for key in SNR_PARAMETERS},
            'optimizer': copy.deepcopy(snr.optimizer.state_dict()),
            'buffer': [value.detach().cpu().clone() for value in snr.buffer],
            'max_buffer_size': snr.max_buffer_size}


def restore_snr(trainer, saved):
    snr = getattr(trainer, 'snr_gos', None)
    if (snr is None) != (saved is None):
        raise ValueError('Cannot restore RAWR stochastic state: learnable SNR configuration changed')
    if snr is None:
        return
    if (saved.get('version') != 1 or saved.get('max_buffer_size') != snr.max_buffer_size
            or set(saved.get('parameters', {})) != set(SNR_PARAMETERS)
            or not isinstance(saved.get('buffer'), list)
            or len(saved['buffer']) > snr.max_buffer_size):
        raise ValueError('Invalid RAWR learnable SNR state')
    for key in SNR_PARAMETERS:
        value, parameter = saved['parameters'][key], getattr(snr, key)
        if not torch.is_tensor(value) or value.shape != parameter.shape or value.dtype != parameter.dtype:
            raise ValueError('RAWR learnable SNR parameter layout changed')
    if any(not torch.is_tensor(value) or value.numel() != 1 for value in saved['buffer']):
        raise ValueError('Invalid RAWR learnable SNR loss history')
    snr.optimizer.load_state_dict(saved['optimizer'])
    with torch.no_grad():
        for key in SNR_PARAMETERS:
            getattr(snr, key).copy_(saved['parameters'][key])
    snr.optimizer.zero_grad()
    snr.buffer = [value.to(snr.device).clone() for value in saved['buffer']]


# train.reseed_per_step (BaseSDTrainProcess._rng_seed) already makes every step's draws and the data position a
# function of (training_seed, step/epoch), on GPU too. Exactly one mechanism may own the data stream, so this
# recorded-state path stands aside while reseeding is active and serves runs with reseeding off.
RESEEDED = 'per-step reseeding (train.reseed_per_step) owns the RNG and data position'


def loader_identities(trainer):
    """dataset_identity for every dataset of the training and reg loaders (file stamps, captions, config)."""
    result = []
    for attr in ('data_loader', 'data_loader_reg'):
        loader = getattr(trainer, attr, None)
        if loader is None:
            result.append(None)
            continue
        try:
            result.append([dataset_identity(d) for d in _datasets(loader)])
        except Exception:  # custom datasets without file_list/caption_dict
            result.append('unavailable')
    return result


def unsupported_reason(trainer):
    rng_seed = getattr(trainer, '_rng_seed', None)
    if getattr(trainer, 'training_seed', None) is not None and rng_seed is not None and rng_seed(0, 0) is not None:
        return RESEEDED
    if str(trainer.accelerator.device) != 'cpu' or trainer.accelerator.num_processes != 1:
        return 'only single-process CPU execution is supported'
    trainer_module = type(trainer).__module__
    # A GUI launch wraps the standard trainer with DB callbacks. Its saved config keeps the original type.
    standard_ui = (trainer_module == 'extensions_built_in.sd_trainer.DiffusionTrainer'
                   and trainer.config.get('type') in ('sd_trainer', 'textual_inversion_trainer'))
    if ((trainer_module != 'extensions_built_in.sd_trainer.SDTrainer' and not standard_ui)
            or type(trainer.sd).__module__ != 'toolkit.stable_diffusion_model'):
        return 'requires the standard SDTrainer/StableDiffusion path; custom model and hook state is unavailable'
    if not trainer.train_config.disable_sampling or trainer.train_config.validation_config is not None:
        return 'sampling/validation after a checkpoint may consume unsaved RNG'
    if trainer.ema is not None or getattr(trainer, 'training_extras', None) is not None:
        return 'EMA/auxiliary state is outside this continuation path'
    if not snr_capturable(trainer):
        return 'custom learnable SNR state is unavailable'
    if getattr(trainer.sd, 'is_multistage', False):
        return 'multistage model state is not recorded'
    if trainer.train_config.do_paramiter_swapping:
        return 'parameter-swapping state is not recorded'
    for loader in (trainer.data_loader, trainer.data_loader_reg):
        if loader is None:
            continue
        if type(loader) is not DataLoader or loader.num_workers != 0 or loader.generator is not None:
            return 'requires standard DataLoader, num_workers=0 and its default generator'
        if (type(loader.sampler) is not RandomSampler or loader.sampler.replacement
                or loader.sampler.generator is not None
                or (loader.batch_sampler is not None and type(loader.batch_sampler) is not BatchSampler)):
            return 'requires the standard non-replacement random sampler'
        for dataset in _datasets(loader):
            if type(dataset).__name__ != 'AiToolkitDataset' or type(dataset).__module__ != 'toolkit.data_loader':
                return 'custom dataset state is unavailable'
            if dataset.is_video or dataset.is_audio_model or dataset.is_multimodal_llm:
                return 'only image datasets are supported'
            for c in dataset.source_configs:
                if min(c.batch_load_threads, dataset.batch_size) > 1:
                    return 'parallel batch loading has independent RNG consumption'
                if any(getattr(c, k, False) for k in ('cache_latents', 'cache_latents_to_disk',
                        'cache_text_embeddings', 'cache_clip_vision_to_disk', 'cache_tensors_to_disk',
                        'augmentations', 'augments', 'clip_image_augmentations', 'controls',
                        'control_path', 'mask_path')):
                    return 'cached data, controls or stateful augmentations are unsupported'
    return None


class StochasticResume:
    def __init__(self, trainer, saved=None):
        self.trainer = trainer
        self.reason = unsupported_reason(trainer)
        self.streams = []
        if saved is not None and saved.get('reason') == RESEEDED and self.reason != RESEEDED:
            raise ValueError('Cannot restore RAWR stochastic state: this checkpoint was saved with per-step reseeding '
                             '(train.reseed_per_step with a training_seed); resume it with reseeding on, or start a '
                             'new output folder')
        if saved is not None and saved.get('supported') and self.reason:
            hint = ('; this checkpoint recorded its RNG and data state with train.reseed_per_step off, so resume it '
                    'with reseed_per_step: false' if self.reason == RESEEDED else '')
            raise ValueError('Cannot restore RAWR stochastic state: ' + self.reason + hint)
        if self.reason:
            if self.reason != RESEEDED:  # reseeding is the intended path, not a degradation
                warnings.warn('RAWR stochastic continuation unavailable: ' + self.reason, RuntimeWarning)
            return
        if saved is not None and saved.get('supported'):
            if saved.get('version') not in (1, 2):
                raise ValueError('Unsupported RAWR stochastic state version')
            if saved['version'] == 2 and 'snr' not in saved:
                raise ValueError('Missing RAWR learnable SNR state')
            # Version 1 did not capture SNR optimizer/history. Never silently
            # resume an SNR run from its lossy four-value legacy JSON instead.
            restore_snr(trainer, saved.get('snr'))
        elif getattr(trainer, 'snr_gos', None) is not None and getattr(trainer, 'step_num', 0) > 0:
            raise ValueError('Cannot restore RAWR stochastic state: checkpoint has no complete learnable SNR state')
        for attr in ('data_loader', 'data_loader_reg'):
            loader = getattr(trainer, attr)
            if loader is None:
                self.streams.append(None)
                continue
            sampler = RecordedSampler(loader.batch_sampler if loader.batch_sampler is not None else loader.sampler)
            kwargs = {'dataset': loader.dataset, 'collate_fn': loader.collate_fn, 'num_workers': 0}
            if loader.batch_sampler is None:
                kwargs.update(batch_size=None, sampler=sampler)
            else:
                kwargs['batch_sampler'] = sampler
            replacement = DataLoader(**kwargs)
            setattr(trainer, attr, replacement)
            self.streams.append((replacement, sampler))
        if saved is not None and saved.get('supported'):
            if len(saved['streams']) != len(self.streams):
                raise ValueError('RAWR data streams changed')
            for live, previous in zip(self.streams, saved['streams']):
                if (live is None) != (previous is None):
                    raise ValueError('RAWR data streams changed')
                if live is None:
                    continue
                loader, sampler = live
                if len(_datasets(loader)) != len(previous['datasets']):
                    raise ValueError('RAWR datasets changed')
                for dataset, state in zip(_datasets(loader), previous['datasets']):
                    _restore_dataset(dataset, state)
                sampler.load_state_dict(previous['sampler'])

    def state_dict(self):
        if self.reason:
            return {'supported': False, 'reason': self.reason}
        return {'supported': True, 'version': 2, 'rng': rng_state(), 'snr': snr_state(self.trainer),
                'streams': [None if stream is None else {
                    'sampler': stream[1].state_dict(),
                    'datasets': [_dataset_state(d) for d in _datasets(stream[0])]}
                    for stream in self.streams]}

    def restore_rng(self, saved):
        # Call only AFTER constructing DataLoader iterators and all startup work.
        if saved is not None and saved.get('supported'):
            restore_rng(saved['rng'])
        elif self.trainer.step_num > 0 and self.reason != RESEEDED:
            warnings.warn('RAWR checkpoint has no restorable RNG/data state; stochastic continuation is approximate',
                          RuntimeWarning)
