"""Fixed held-out batches through the host's native image/video/audio path."""
import copy
import json
import os
import random
from copy import copy as shallow_copy
from time import perf_counter
import warnings
from contextlib import contextmanager, nullcontext
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.multiprocessing.reductions import StorageWeakRef

from .optim import evaluation_optimizer
from toolkit.noise_augmentation import disable_noise_augmentation


@contextmanager
def fixed_rng(seed, device):
    py, np_state = random.getstate(), np.random.get_state()
    devices = [device] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)


def _raw_value(raw, key, default=None):
    if isinstance(raw, dict):
        return raw.get(key, default)
    return getattr(raw, key, default)


def _is_preference_dataset(raw):
    return bool(_raw_value(raw, 'rejected_path') or _raw_value(raw, 'dpo_pairs_path'))


def _manifest_rows(manifest_path):
    if not manifest_path or not os.path.isfile(str(manifest_path)):
        return []
    try:
        from toolkit.data_loader import read_dpo_pairs_manifest
        return read_dpo_pairs_manifest(str(manifest_path), default_caption='(revision probe)')
    except Exception:
        return []


def _manifest_media_paths(manifest_path):
    """Chosen/rejected/control files named by a JSONL pair manifest (for overlap checks)."""
    paths = []
    for row in _manifest_rows(manifest_path):
        for key in ('chosen', 'rejected', 'control_path'):
            if row.get(key):
                paths.append(row[key])
    return paths


def _is_paired_validation(cfg):
    datasets = list(getattr(cfg, 'datasets', None) or [])
    return any(_is_preference_dataset(d) for d in datasets)


def _normalized_root(path):
    if path is None or not str(path).strip():
        return None
    return os.path.normcase(os.path.realpath(os.path.abspath(str(path))))


def _roots_overlap(left, right):
    left, right = _normalized_root(left), _normalized_root(right)
    if left is None or right is None:
        return False
    try:
        common = os.path.commonpath([left, right])
    except ValueError:
        # Different drives cannot overlap.
        return False
    return common in (left, right)


def _training_roots(trainer):
    roots = []
    datasets = (
        list(getattr(trainer, 'datasets', None) or [])
        + list(getattr(trainer, 'datasets_reg', None) or [])
        + list(getattr(trainer, 'dataset_configs', None) or [])
    )
    for dataset in datasets:
        roots.extend([
            getattr(dataset, 'folder_path', None) or getattr(dataset, 'dataset_path', None),
            getattr(dataset, 'rejected_path', None),
        ])
        roots.extend(_manifest_media_paths(getattr(dataset, 'dpo_pairs_path', None)))
    return [root for root in roots if root]


def _validate_paired_validation_config(trainer, cfg):
    """Validate the first paired-validation constraints before loading data.

    Native held-out validation remains a separate loader.  Preference
    validation still needs the same pair invariants as training: one caption
    per chosen image, a rejected mate with matching geometry, and no
    conditioning/control branch that exists on only one arm.
    """
    datasets = list(getattr(cfg, 'datasets', None) or [])
    flags = [_is_preference_dataset(raw) for raw in datasets]
    if any(flags) and not all(flags):
        raise ValueError(
            'Cannot mix paired and unpaired validation datasets: either every '
            'validation dataset has rejected_path / dpo_pairs_path or none do'
        )
    if not any(flags):
        return False
    if getattr(trainer.train_config, 'loss_type', None) != 'dpo' and getattr(trainer.train_config, 'dpo_feedback', None) is None:
        raise ValueError(
            "Validation datasets[].rejected_path requires train.loss_type: dpo"
        )
    if getattr(trainer, 'network', None) is None:
        raise ValueError('Paired DPO validation requires a trainable LoRA network')

    # Reuse the production DPO option guard so held-out validation rejects the
    # same masks, controls, augmentations, and auxiliary branches as training.
    from toolkit.config_modules import DatasetConfig
    from toolkit.data_loader import validate_dpo_config_options, validate_dpo_roots

    train_arms = _training_roots(trainer)
    allow_control = bool(getattr(getattr(trainer, 'sd', None), 'encode_control_in_text_embeddings', False))
    for raw in datasets:
        if isinstance(raw, DatasetConfig):
            probe = raw
            chosen = raw.folder_path or raw.dataset_path
            rejected = raw.rejected_path
            manifest = raw.dpo_pairs_path
        else:
            probe = DatasetConfig(**raw)
            chosen = raw.get('folder_path') or raw.get('dataset_path')
            rejected = raw.get('rejected_path')
            manifest = raw.get('dpo_pairs_path')
        if getattr(probe, 'is_reg', False):
            raise ValueError('Paired DPO validation cannot use regression datasets')
        validate_dpo_config_options(probe, allow_control=allow_control)
        if manifest:
            # manifest pairs: every named file is a validation arm
            val_arms = tuple(('manifest', path) for path in _manifest_media_paths(manifest))
            if not val_arms:
                raise ValueError(f'Paired DPO validation manifest has no readable pairs: {manifest}')
        else:
            validate_dpo_roots(chosen, rejected)
            val_arms = (
                ('chosen', chosen),
                ('rejected', rejected),
            )
        for arm_name, arm_root in val_arms:
            for train_root in train_arms:
                if _roots_overlap(arm_root, train_root):
                    raise ValueError(
                        f'Validation {arm_name} root overlaps a training root: '
                        f'validation={arm_root}, training={train_root}'
                    )
    return True


def _relative_chosen_image_id(file_item):
    """Return the chosen image path relative to its chosen dataset root."""
    path = getattr(file_item, 'path', None)
    if not path:
        return ''
    candidates = [getattr(file_item, 'dataset_root', None)]
    dataset_config = getattr(file_item, 'dataset_config', None)
    if dataset_config is not None:
        candidates.append(
            getattr(dataset_config, 'folder_path', None)
            or getattr(dataset_config, 'dataset_path', None)
        )
    for root in candidates:
        if not root:
            continue
        try:
            rel = os.path.relpath(os.path.abspath(str(path)), os.path.abspath(str(root)))
        except ValueError:
            continue
        if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
            return rel.replace(os.sep, '/')
    return os.path.basename(str(path))


def _embedding_batch_size(embeds, expected):
    """Validate that every cached caption tensor has one row per pair."""
    if not hasattr(embeds, 'keys'):
        return
    for key in embeds.keys():
        values = embeds[key]
        if isinstance(values, (list, tuple)) and len(values) != expected:
            raise ValueError(
                f'DPO validation caption embedding {key!r} has {len(values)} '
                f'rows for {expected} pairs'
            )
        if isinstance(values, torch.Tensor) and values.ndim > 0 and values.shape[0] not in (1, expected):
            raise ValueError(
                f'DPO validation caption embedding {key!r} has '
                f'{values.shape[0]} rows for {expected} pairs'
            )


def _validate_paired_batch_cache(batch, paired, prompts, noise, timesteps):
    pair_count = len(batch.file_items)
    if pair_count < 1:
        raise ValueError('DPO validation batch has no image pairs')
    if len(prompts) != pair_count:
        raise ValueError(
            'DPO validation requires exactly one chosen caption per image pair'
        )
    if any(getattr(item, 'rejected_item', None) is None for item in batch.file_items):
        raise ValueError('DPO validation batch has a chosen image without a rejected mate')
    if paired.latents is None:
        raise ValueError('DPO validation did not produce paired latents')
    expected_rows = pair_count * 2
    if paired.latents.shape[0] != expected_rows:
        raise ValueError(
            f'DPO validation produced {paired.latents.shape[0]} latents for '
            f'{pair_count} pairs; expected {expected_rows}'
        )
    if noise.shape[0] != expected_rows or timesteps.shape[0] != expected_rows:
        raise ValueError('DPO validation must return shared noise and timesteps for both arms')
    if not torch.equal(noise[:pair_count], noise[pair_count:]):
        raise ValueError('DPO validation chosen/rejected halves did not share noise')
    if not torch.equal(timesteps[:pair_count], timesteps[pair_count:]):
        raise ValueError('DPO validation chosen/rejected halves did not share timesteps')


def _timesteps_for_sigma(sd, sigma, batch_size, device):
    if not 0 <= sigma <= 1:
        raise ValueError('Validation sigmas must be in [0,1]')
    t = float(sigma) * sd.noise_scheduler.config.num_train_timesteps
    if not sd.is_flow_matching:
        t = min(round(t), sd.noise_scheduler.config.num_train_timesteps - 1)
    return torch.full(
        (batch_size,),
        t,
        device=device,
        dtype=torch.float32 if sd.is_flow_matching else torch.long,
    )


def _loss_target(sd, noise, batch, timesteps):
    """Use the same target entry point as the production training path."""
    if hasattr(sd, 'get_loss_target'):
        return sd.get_loss_target(noise=noise, batch=batch, timesteps=timesteps)
    if sd.is_flow_matching:
        return noise - batch.latents
    if sd.prediction_type == 'v_prediction':
        return sd.noise_scheduler.get_velocity(batch.latents, noise, timesteps)
    return noise


def _canonical_path(path):
    """Canonical, case-normalized path for component-wise containment checks."""
    if path is None:
        return None
    try:
        return os.path.normcase(os.path.realpath(os.path.abspath(os.fspath(path))))
    except (TypeError, ValueError, OSError):
        return None


def _path_contains(parent, child):
    """True when child is parent or below parent, comparing path components."""
    parent = _canonical_path(parent)
    child = _canonical_path(child)
    if parent is None or child is None:
        return False
    try:
        return os.path.commonpath([parent, child]) == parent
    except ValueError:
        return False


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _config_path(obj):
    if isinstance(obj, dict):
        for key in ("folder_path", "dataset_path"):
            value = obj.get(key)
            if value:
                return value
        return None
    for key in ("folder_path", "dataset_path"):
        value = getattr(obj, key, None)
        if value:
            return value
    return None


def _iter_configs(obj, seen=None):
    """Yield configs reachable from a dataset/config/loader object."""
    if obj is None:
        return
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _iter_configs(value, seen)
        return
    if isinstance(obj, dict):
        yield obj
        return
    yield obj
    # A prepared AiToolkitDataset keeps its first source on dataset_config and
    # any pooled sources on source_configs.  Including both lets the root check
    # see the admitted folder(s), not only the per-file list.
    for attr in ("source_configs", "dataset_config", "datasets", "dataset"):
        value = getattr(obj, attr, None)
        if value is not None:
            yield from _iter_configs(value, seen)


def _iter_dataset_objects(obj, seen=None):
    """Yield actual dataset objects with admitted file lists, if present."""
    if obj is None:
        return
    if seen is None:
        seen = set()
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, (list, tuple, set)):
        for value in obj:
            yield from _iter_dataset_objects(value, seen)
        return
    if isinstance(obj, dict):
        return
    if hasattr(obj, "file_list"):
        yield obj
    for attr in ("datasets", "dataset", "source_configs"):
        value = getattr(obj, attr, None)
        if value is not None:
            yield from _iter_dataset_objects(value, seen)


def _file_identity(path):
    """Stable file identity separate from path equality.

    Canonical path equality catches symlink aliases.  A hardlink has a different
    canonical path, so it is detected by the OS file identity instead.  Inode 0
    is not a usable identity on every filesystem; return None rather than making
    unrelated files compare equal through a sentinel (0, 0).
    """
    if path is None:
        return None
    try:
        st = os.stat(os.fspath(path))
    except (TypeError, ValueError, OSError):
        return None
    inode = int(getattr(st, "st_ino", 0))
    if inode == 0:
        return None
    return int(st.st_dev), inode


def _collect_files_from_root(root):
    """All regular files below a validation root, including JSON dataset keys."""
    canonical = _canonical_path(root)
    if canonical is None:
        return []
    if os.path.isfile(canonical):
        if canonical.lower().endswith(".json"):
            try:
                with open(canonical, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    paths = [p for p in data.keys() if isinstance(p, str) and os.path.isfile(p)]
                    if paths:
                        return paths
            except Exception:
                pass
        return [canonical]
    if not os.path.isdir(canonical):
        return []
    files = []
    for dirpath, dirnames, filenames in os.walk(canonical):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            full = os.path.join(dirpath, name)
            if os.path.isfile(full):
                files.append(full)
    return files


def _check_validation_disjoint(trainer):
    """Refuse held-out validation roots that overlap training data.

    Root containment is checked by path components, so a sibling with a shared
    string prefix (``data`` vs ``data2``) is accepted.  The actual admitted
    training file list and actual validation files are also compared by
    canonical path and by device/inode, which catches symlink aliases and
    hardlinks under disjoint roots.

    This is a conservative refusal.  A validation folder nested inside a
    training root is refused even when the training walker would skip hidden
    directories or ``_controls``; the layout is ambiguous and cannot be shown
    safe without an exact walk.  A refusal does not by itself prove every file
    in that layout leaked.
    """
    cfg = getattr(getattr(trainer, "train_config", None), "validation_config", None)
    if cfg is None:
        return
    validation_datasets = _as_list(getattr(cfg, "datasets", None))
    if not validation_datasets:
        return

    training_roots = []
    for attr in ("datasets", "datasets_reg", "dataset_configs"):
        for obj in _as_list(getattr(trainer, attr, None)):
            for config in _iter_configs(obj):
                path = _config_path(config)
                if path:
                    training_roots.append(path)
                rejected = _raw_value(config, "rejected_path")
                if rejected:
                    training_roots.append(rejected)
    # Some callers keep actual dataset objects on the loader rather than in
    # trainer.datasets; include their admitted file lists as well.
    for attr in ("datasets", "datasets_reg", "data_loader", "data_loader_reg"):
        for obj in _as_list(getattr(trainer, attr, None)):
            for dataset in _iter_dataset_objects(obj):
                for item in _as_list(getattr(dataset, "file_list", None)):
                    path = getattr(item, "path", None) or item
                    if path:
                        training_roots.append(path)
                    mate = getattr(item, "rejected_path", None)
                    if mate:
                        training_roots.append(mate)

    validation_roots = []
    for config in _iter_configs(validation_datasets):
        path = _config_path(config)
        if path:
            validation_roots.append(path)
        rejected = _raw_value(config, "rejected_path")
        if rejected:
            validation_roots.append(rejected)

    canonical_training = []
    for path in training_roots:
        canonical = _canonical_path(path)
        if canonical and canonical not in canonical_training:
            canonical_training.append(canonical)
    canonical_validation = []
    for path in validation_roots:
        canonical = _canonical_path(path)
        if canonical and canonical not in canonical_validation:
            canonical_validation.append(canonical)

    nested_warnings = []
    for training in canonical_training:
        for validation in canonical_validation:
            if training == validation:
                raise ValueError(
                    "Validation data overlaps training data: "
                    f"training root {training!r} and validation root {validation!r} "
                    "are equal. Put validation files outside the training tree."
                )
            if _path_contains(training, validation) or _path_contains(validation, training):
                nested_warnings.append((training, validation))

    # Actual-file overlap catches canonical aliases, hardlinks, and nested dirs
    # whose files were actually admitted into training.
    training_paths = set()
    training_identities = set()
    for attr in ("datasets", "datasets_reg", "data_loader", "data_loader_reg"):
        for obj in _as_list(getattr(trainer, attr, None)):
            for dataset in _iter_dataset_objects(obj):
                for item in _as_list(getattr(dataset, "file_list", None)):
                    for path in (getattr(item, "path", None) or item, getattr(item, "rejected_path", None)):
                        if path is not None:
                            canonical = _canonical_path(path)
                            if canonical:
                                training_paths.add(canonical)
                            identity = _file_identity(path)
                            if identity:
                                training_identities.add(identity)
    for validation in canonical_validation:
        for path in _collect_files_from_root(validation):
            canonical = _canonical_path(path)
            identity = _file_identity(path)
            if canonical in training_paths or (identity is not None and identity in training_identities):
                raise ValueError(
                    "Validation data overlaps training data: "
                    f"validation file {canonical!r} is also an admitted training file"
                )

    # Nested directories with zero overlapping admitted files (e.g. `_controls/validation`
    # skipped by the training walker) warn by default instead of hard-blocking.
    for training, validation in nested_warnings:
        msg = (
            "Validation root is nested with a training root "
            f"(training={training!r}, validation={validation!r}), though no admitted "
            "training files currently overlap. Keep validation outside the training tree "
            "to avoid accidental leakage (set AITK_STRICT_INVARIANTS=1 to refuse nested roots)."
        )
        if os.environ.get("AITK_STRICT_INVARIANTS") == "1":
            raise ValueError(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)


def _config_revision(config):
    # Take a value snapshot, including nested dataset/model options that can be
    # edited in place. Toolkit configs contain JSON values, paths and dtype names.
    return json.dumps(config, sort_keys=True, default=lambda obj: vars(obj) if hasattr(obj, '__dict__') else str(obj))


def _setup_revision(cfg, sd=None):
    # setup() freezes a loader draw. Rebuild it if either arm, its captions, or
    # a JSON dataset index changes on disk between validation passes.
    from toolkit.config_modules import DatasetConfig, preprocess_dataset_raw_config
    from toolkit.data_loader import _list_image_files, image_extensions, video_extensions
    from .rawr_stochastic import effective_pair_controls

    options = [d if isinstance(d, dict) else vars(d) for d in cfg.datasets]
    datasets = [DatasetConfig(**d) for d in preprocess_dataset_raw_config(options)]
    extensions = image_extensions + (video_extensions if getattr(sd, 'is_video', True) else [])
    files = set()
    for dataset in datasets:
        pairs_path = dataset.dpo_pairs_path
        if pairs_path:
            files.add(os.fspath(pairs_path))
            for row in _manifest_rows(pairs_path):
                files.update((row['chosen'], row['rejected']))
                files.update(effective_pair_controls(dataset, row['chosen'], row['control_path'], sd))
            continue
        chosen_root = _config_path(dataset)
        for root in (chosen_root, dataset.rejected_path):
            if root:
                files.update(_collect_files_from_root(root))
                if os.path.isfile(root):
                    files.add(os.fspath(root))
        if dataset.control_path and chosen_root:
            for path in _list_image_files(chosen_root, extensions):
                files.update(effective_pair_controls(dataset, path, None, sd))
    manifest = []
    for path in sorted(files):
        try:
            stat = os.stat(path)
        except FileNotFoundError:
            continue
        manifest.append((path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return (_config_revision(datasets), cfg.seed, cfg.max_batches,
            getattr(cfg, 'resolution', None), tuple(manifest))


def setup(trainer):
    _check_validation_disjoint(trainer)
    from toolkit.data_loader import get_dataloader_from_datasets

    cfg = trainer.train_config.validation_config
    paired_validation = _is_paired_validation(cfg)
    if paired_validation:
        _validate_paired_validation_config(trainer, cfg)
    # Paired video validation may condition on the chosen clip's first frame
    # (i2v keyframe); it is cached below like the latents. Control images are
    # admitted for paired validation when the model folds them into its text
    # embedding (per item, as the training cache pass does); otherwise out.
    controls_in_te = paired_validation and bool(getattr(trainer.sd, 'encode_control_in_text_embeddings', False))
    if trainer.train_config.train_text_encoder or getattr(trainer.sd, 'is_edit', False) or any(
            (_raw_value(d, 'do_i2v', False) and not paired_validation)
            or (_raw_value(d, 'control_path') and not controls_in_te)
            for d in cfg.datasets):
        raise ValueError(
            'Cached held-out validation requires a frozen text encoder and '
            'plain image/video conditioning'
        )

    configs = []
    for raw in cfg.datasets:
        data = dict(raw) if isinstance(raw, dict) else vars(raw).copy()
        data.update(
            random_crop=False,
            shuffle_tokens=False,
            caption_dropout_rate=0,
            flip_x=False,
            flip_y=False,
            augments=[],
            augmentations=[],
            num_workers=0,
            cache_latents=not paired_validation,
            cache_latents_to_disk=False,
        )
        if paired_validation:
            # Encode only the selected held-out pairs, then keep their tensors on CPU.
            data.update(cache_text_embeddings=False, cache_tensors_to_disk=False,
                        random_crop_percent=0)
        if not paired_validation:
            if Path(data['folder_path']).resolve() in {
                    Path(d.folder_path).resolve() for d in trainer.datasets}:
                raise ValueError('Training and validation folders must be separate')
        configs.append(data)

    cache = []
    device, dtype = trainer.device_torch, trainer.sd.torch_dtype
    if paired_validation:
        cache = _setup_paired(trainer, cfg, configs, device, dtype)
    else:
        trainer.sd.set_device_state_preset('cache_latents')
        try:
            with torch.no_grad(), fixed_rng(cfg.seed, device), disable_noise_augmentation(trainer):
                loader = get_dataloader_from_datasets(configs, 1, trainer.sd)
                for batch in islice(loader, cfg.max_batches):
                    # Validation uses explicit fixed sigmas below, never advances curriculum.
                    batch._clean_share_validation = True
                    _, noise, _, prompts, _ = trainer.process_general_training_batch(batch)
                    trainer.sd.text_encoder_to(device)
                    embeds = trainer.sd.encode_prompt(prompts).detach().to(
                        'cpu', dtype=torch.float32
                    )
                    batch.latents = batch.latents.detach().to('cpu', dtype=torch.float32)
                    noise = noise.detach().to('cpu', dtype=torch.float32)
                    cache.append((batch, noise, embeds))
        finally:
            trainer.sd.restore_device_state()
    if not cache:
        raise ValueError('Validation dataset has no usable batches')
    trainer._validation_cache = {'native_batches': cache}
    if paired_validation:
        trainer._validation_cache['paired'] = True
        trainer._validation_cache['setup_revision'] = _setup_revision(cfg, trainer.sd)


def _conditioning_item(item):
    """What the text-encoder stage needs from a pair's chosen item, without its pixels."""
    return SimpleNamespace(
        path=getattr(item, 'path', None),
        rejected_path=getattr(item, 'rejected_path', None),
        dpo_pair_paths=getattr(item, 'dpo_pair_paths', None),
        control_path=getattr(item, 'control_path', None),
        crop_width=getattr(item, 'crop_width', None),
        crop_height=getattr(item, 'crop_height', None),
    )


def _encode_paired_arms(trainer, batch, device, dtype):
    """VAE stage for one held pair batch whose arms arrived as pixels.

    Each arm goes through the trainer's own preprocessing and VAE on its own,
    and its raw pixels are released before the other arm is encoded, so at most
    one arm's raw video is alive next to the VAE. The chosen clips' first frames
    (i2v) go through the model's keyframe recipe. Cached latents pass through.
    """
    if getattr(batch, 'latents', None) is not None:
        return
    dataset_config = getattr(batch, 'dataset_config', None)
    num_frames = int(getattr(batch, 'num_frames', 1) or 1)
    do_i2v = bool(getattr(dataset_config, 'do_i2v', False)) and num_frames > 1
    for arm in ('chosen', 'rejected'):
        pixels = batch.tensor if arm == 'chosen' else batch.rejected_tensor
        if pixels is None:
            raise ValueError(f'DPO validation batch has neither latents nor pixels for its {arm} arm')
        if arm == 'chosen' and do_i2v and getattr(batch, 'first_frame_latents', None) is None:
            if pixels.ndim != 5:
                raise ValueError('i2v paired validation needs the chosen clips\' first frames')
            # one keyframe per call, as the latent cacher does: the H3 recipe reseeds its
            # posterior draw per call, so a B>1 call would give row 2 another latent than
            # the one cached for that clip during training
            from toolkit.dataloader_mixins import encode_first_frame_latents_per_item
            batch.first_frame_latents = encode_first_frame_latents_per_item(
                trainer.sd, pixels[:, 0].to(device, dtype=dtype)).detach()
        view = shallow_copy(batch)
        view.tensor = pixels
        view.latents = None
        view.rejected_tensor = None
        view.rejected_latents = None
        trainer.process_general_training_batch(view)
        latents = view.latents.detach()
        if arm == 'chosen':
            batch.latents, batch.tensor = latents, None
        else:
            batch.rejected_latents, batch.rejected_tensor = latents, None
        del view, pixels, latents


def _setup_paired(trainer, cfg, configs, device, dtype):
    """Two device stages: VAE (arms one at a time) for every held batch, then the text encoder."""
    from toolkit.data_loader import get_dataloader_from_datasets
    from toolkit.diffusion_dpo import encode_pair_prompts, paired_batch

    cache, pending = [], []
    with torch.no_grad(), fixed_rng(cfg.seed, device), disable_noise_augmentation(trainer):
        # stage 1: the VAE is the only active module; the text encoder stays parked
        trainer.sd.set_device_state_preset('cache_latents')
        try:
            loader = get_dataloader_from_datasets(configs, 1, trainer.sd)
            for batch in islice(loader, cfg.max_batches):
                # Validation uses explicit fixed sigmas below, never advances curriculum.
                batch._clean_share_validation = True
                _encode_paired_arms(trainer, batch, device, dtype)
                paired = paired_batch(batch)
                _, noise, timesteps, prompts, _ = trainer.process_general_training_batch(
                    paired, shared_pair_noise=True
                )
                _validate_paired_batch_cache(batch, paired, prompts, noise, timesteps)
                pair_count = len(batch.file_items)
                entry = {
                    'latents': paired.latents.detach().to('cpu', dtype=torch.float32),
                    'noise': noise[:pair_count].detach().to('cpu', dtype=torch.float32),
                    'loss_multipliers': list(batch.loss_multiplier_list),
                    'chosen_image_ids': [
                        _relative_chosen_image_id(item) for item in batch.file_items
                    ],
                }
                dataset_config = getattr(batch, 'dataset_config', None)
                if paired.latents.ndim == 5:
                    # video pairs: the model needs the frame count and, for
                    # i2v, the chosen clip's keyframe latent on both arms
                    entry['num_frames'] = int(getattr(batch, 'num_frames', 1) or 1)
                    entry['do_i2v'] = bool(getattr(dataset_config, 'do_i2v', False)) and entry['num_frames'] > 1
                    if entry['do_i2v']:
                        first_frames = getattr(batch, 'first_frame_latents', None)
                        if first_frames is None:
                            raise ValueError('i2v paired validation needs the chosen clips\' first frames')
                        entry['first_frame_latents'] = first_frames.detach().to('cpu')
                # the batch (and its items' pixels) is released here; the text stage
                # keeps only captions, control paths and the pair geometry
                pending.append((entry, list(prompts), [_conditioning_item(item) for item in batch.file_items]))
                del paired, batch
        finally:
            trainer.sd.restore_device_state()
        if not pending:
            return cache
        # stage 2: the text encoder is the only active module, after the VAE is parked
        trainer.sd.set_device_state_preset('cache_text_encoder')
        try:
            restore_encoder = getattr(trainer.sd, 'validation_text_encoder', nullcontext)
            with restore_encoder():
                for entry, prompts, items in pending:
                    embeds = encode_pair_prompts(trainer.sd, items, prompts).detach().to('cpu', dtype=torch.float32)
                    _embedding_batch_size(embeds, len(items))
                    entry['embeds'] = embeds
                    cache.append(entry)
        finally:
            trainer.sd.restore_device_state()
    return cache


def _tensor_revision(tensor):
    # Held-out tensors are immutable snapshots from setup. Track replacement and
    # in-place edits without reading image-sized payloads on every validation.
    version = object() if torch.is_inference(tensor) else tensor._version
    # Ostris._apply can recreate typed FP8 views on a no-op device move.
    # A weak storage handle survives re-wrapping and prevents address reuse
    # from aliasing a previous checkpoint, without retaining the weight bytes.
    if hasattr(tensor, "__tensor_flatten__"):
        names, _ = tensor.__tensor_flatten__()
        storage = tuple(_tensor_revision(getattr(tensor, name)) for name in names)
    else:
        storage = StorageWeakRef(tensor.untyped_storage())
    return (type(tensor), tensor.dtype, tensor.device, tensor.shape, tensor.stride(),
            tensor.storage_offset(), version, storage)


def _reference_revision(trainer, cfg):
    sd = trainer.sd
    assistant = getattr(sd, "assistant_lora", None)
    modules = [m for m in (sd.unet, assistant) if isinstance(m, torch.nn.Module)]
    policy_ids = {id(p) for p in trainer.network.parameters()} if isinstance(trainer.network, torch.nn.Module) else set()
    predictor = trainer.predict_noise
    model = getattr(trainer, 'model_config', getattr(sd, 'model_config', None))
    return (_config_revision(model), _config_revision(cfg), getattr(sd, 'is_flow_matching', None),
            tuple(getattr(trainer.train_config, k, None) for k in ('dtype', 'cfg_scale', 'cfg_rescale', 'bypass_guidance_embedding')),
            _config_revision(sd.noise_scheduler.config),
            torch.get_float32_matmul_precision(), id(sd), id(sd.unet), id(getattr(predictor, "__func__", predictor)),
            id(sd.noise_scheduler), sd.noise_scheduler.config.num_train_timesteps,
            getattr(sd, "prediction_type", None), getattr(trainer, "_merged_base_generation", 0),
            id(assistant), getattr(assistant, "is_active", None), repr(getattr(assistant, "multiplier", None)),
            tuple(_tensor_revision(t) for module in modules for t in (*module.parameters(), *module.buffers())
                  if id(t) not in policy_ids))


def _conditioning_revision(embeds):
    def revision(value):
        if isinstance(value, torch.Tensor):
            return _tensor_revision(value)
        if isinstance(value, (list, tuple)):
            return tuple(revision(v) for v in value)
        return None

    if hasattr(embeds, "keys"):
        return (tuple(getattr(embeds, "frozen_dtype_keys", ())),
                tuple((key, revision(embeds[key])) for key in embeds.keys()))
    return tuple(revision(getattr(embeds, key, None)) for key in ("text_embeds", "pooled_embeds", "attention_mask"))


def _validate_paired(trainer, cfg, phase, device, dtype):
    from toolkit.diffusion_dpo import (
        prediction_errors,
        preference_logits,
        composite_loss,
        pair_weights,
        reference_errors,
    )
    from toolkit.prompt_utils import concat_prompt_embeds

    cache = list(trainer._validation_cache.get('native_batches') or [])
    if not cache:
        raise ValueError('Validation dataset has no usable batches')
    if not getattr(cfg, 'validation_sigmas', None):
        raise ValueError('validation_sigmas must contain at least one sigma')
    for sigma in cfg.validation_sigmas:
        if not 0 <= sigma <= 1:
            raise ValueError('Validation sigmas must be in [0,1]')

    network = trainer.network
    if network is None:
        raise ValueError('Paired DPO validation requires a trainable LoRA network')
    was_training = trainer.sd.unet.training
    old_multiplier, old_active = network.multiplier, network.is_active
    optimizer = getattr(trainer, 'optimizer', None)
    optimizer_ctx = evaluation_optimizer(optimizer) if optimizer is not None else nullcontext()
    results = []
    cache_hits = 0
    global_pair_index = 0
    try:
        trainer.sd.unet.eval()
        network.multiplier = 1.0
        with torch.no_grad(), optimizer_ctx, network:
            use_cache = os.environ.get("AITK_DPO_VAL_REF_CACHE", "1") != "0"
            revision = _reference_revision(trainer, cfg) if use_cache else None
            if not use_cache or revision != trainer._validation_cache.get("reference_revision"):
                for cached in cache:
                    cached.pop("reference_errors", None)
                    cached.pop("reference_inputs", None)
                trainer._validation_cache["reference_revision"] = revision
            for batch_index, cached in enumerate(cache):
                pair_latents_cpu = cached['latents']
                noise_cpu = cached['noise']
                embeds_cpu = cached['embeds']
                chosen_ids = cached['chosen_image_ids']
                pair_count = len(chosen_ids)
                if pair_latents_cpu.shape[0] != pair_count * 2:
                    raise ValueError('Cached DPO validation latents are not 2 x pair count')
                if noise_cpu.shape[0] == pair_count * 2:
                    if not torch.equal(noise_cpu[:pair_count], noise_cpu[pair_count:]):
                        raise ValueError('Cached DPO validation noise arms are not shared')
                    noise_cpu = noise_cpu[:pair_count]
                elif noise_cpu.shape[0] != pair_count:
                    raise ValueError('Cached DPO validation noise is not one value per pair')

                # Video pairs run each arm as its own pass (one graph-free
                # forward per arm) with the chosen clip's keyframe on both.
                sequential = pair_latents_cpu.ndim == 5
                first_frames_cpu = cached.get('first_frame_latents')
                arm_condition = None
                if sequential:
                    arm_condition = SimpleNamespace(
                        num_frames=cached.get('num_frames', 1),
                        dataset_config=SimpleNamespace(do_i2v=bool(cached.get('do_i2v', False)), do_audio=False),
                        first_frame_latents=None,
                        tensor=None,
                        audio_latents=None,
                        audio_data=None,
                    )

                # Each cache entry belongs to this dataset batch, including both arms and its prompt.
                reference_by_sigma = {}
                if use_cache:
                    data_key = (tuple(chosen_ids), _tensor_revision(pair_latents_cpu),
                                _tensor_revision(cached['noise']), _conditioning_revision(embeds_cpu),
                                getattr(cfg, 'seed', 42) + batch_index, dtype, device,
                                torch.is_autocast_enabled(device.type), torch.get_autocast_dtype(device.type),
                                None if first_frames_cpu is None else _tensor_revision(first_frames_cpu),
                                cached.get('num_frames'), cached.get('do_i2v'))
                    if cached.get("reference_inputs") != data_key:
                        cached["reference_inputs"] = data_key
                        cached.pop("reference_errors", None)
                    reference_by_sigma = cached.setdefault("reference_errors", {})
                batch_start = global_pair_index
                global_pair_index += pair_count
                for sigma in cfg.validation_sigmas:
                    with fixed_rng(getattr(cfg, 'seed', 42) + batch_index, device):
                        # Every pair gets the same cached noise and timestep on
                        # both arms, and a fresh batch view leaves the cache
                        # reusable for the next sigma/pass.
                        latents = pair_latents_cpu.to(device, dtype=dtype, copy=True)
                        noise = noise_cpu.to(device, dtype=dtype)
                        noise_pair = torch.cat((noise, noise), dim=0)
                        timesteps = _timesteps_for_sigma(
                            trainer.sd, sigma, pair_count * 2, device
                        )
                        noisy = trainer.sd.add_noise(latents, noise_pair, timesteps).detach()

                        target = _loss_target(trainer.sd, noise_pair, SimpleNamespace(latents=latents), timesteps)
                        embeds = embeds_cpu.clone().to(device, dtype=dtype)
                        conditioning = concat_prompt_embeds([embeds, embeds])

                        if sequential:
                            # one aux-noise store per (batch, sigma): the reference
                            # and policy passes of both arms share the same draw
                            arm_condition.aux_noise = {}
                            arm_condition.aux_noise_rows = pair_count
                            arm_condition.latents = latents[:pair_count]
                            if first_frames_cpu is not None:
                                arm_condition.first_frame_latents = first_frames_cpu.to(device)
                            arm_slices = (slice(0, pair_count), slice(pair_count, 2 * pair_count))

                        reference = reference_by_sigma.get(float(sigma))
                        cache_miss = reference is None
                        if cache_miss:
                            # Isolate reference RNG so a hit and a miss leave the same policy draw.
                            with fixed_rng(getattr(cfg, 'seed', 42) + batch_index, device):
                                if sequential:
                                    parts = []
                                    for arm, s in zip(('chosen', 'rejected'), arm_slices):
                                        arm_condition.dpo_arm = arm
                                        parts.append(reference_errors(
                                            trainer, noisy[s], timesteps[s], embeds, target[s], batch=arm_condition))
                                    reference = torch.cat(parts)
                                else:
                                    reference = reference_errors(trainer, noisy, timesteps, conditioning, target)
                        else:
                            cache_hits += 1
                            reference = reference.to(device)
                        if sequential:
                            parts = []
                            for arm, s in zip(('chosen', 'rejected'), arm_slices):
                                arm_condition.dpo_arm = arm
                                parts.append(prediction_errors(
                                    trainer.predict_noise(noisy[s], timesteps[s], embeds, batch=arm_condition),
                                    target[s]))
                            policy = torch.cat(parts)
                        else:
                            policy_pred = trainer.predict_noise(noisy, timesteps, conditioning)
                            policy = prediction_errors(policy_pred, target)
                        margins = preference_logits(
                            policy, reference, trainer.train_config.dpo_beta
                        )
                        losses = -F.logsigmoid(margins)

                        chosen_delta, rejected_delta = (policy - reference).chunk(2)
                        positive_drift = chosen_delta.relu()
                        composite = None
                        if (getattr(trainer.train_config, 'dpo_anchor_weight', 0.0) > 0
                                or getattr(trainer.train_config, 'dpo_sft_weight', 0.0) > 0):
                            # As in training, multiply by dataset weight and average over pairs.
                            weights = pair_weights(margins, cached.get('loss_multipliers', [1.0] * pair_count))
                            composite = weights * composite_loss(
                                trainer.train_config, losses, positive_drift, policy[:pair_count])

                        # One device-to-host read for every pair and metric at this sigma.
                        columns = [losses, margins, *policy.chunk(2), *reference.chunk(2),
                                   chosen_delta, rejected_delta, positive_drift,
                                   *(reference - policy).chunk(2)]
                        if composite is not None:
                            columns.append(composite)
                        host_metrics = torch.stack(columns, dim=1).cpu()
                        if use_cache and cache_miss:
                            # Reuse this transfer. Store only the two B-wide error columns.
                            reference_by_sigma[float(sigma)] = torch.cat((host_metrics[:, 4], host_metrics[:, 5]))
                        for pair_index, row in enumerate(host_metrics.tolist()):
                            loss, margin, pc, pr, rc, rr, dc, dr, drift, gc, gr, *extra = row
                            results.append({
                                'item': batch_start + pair_index,
                                'batch': batch_index,
                                'pair_in_batch': pair_index,
                                'chosen_image_id': chosen_ids[pair_index],
                                'relative_chosen_image_id': chosen_ids[pair_index],
                                'sigma': float(sigma),
                                'loss': loss, 'dpo_loss': loss,
                                'margin': margin, 'scaled_margin': margin,
                                'accuracy': float(margin > 0), 'strict_preference_correct': margin > 0,
                                'policy_chosen_error': pc, 'policy_rejected_error': pr,
                                'reference_chosen_error': rc, 'reference_rejected_error': rr,
                                'chosen_delta': dc, 'rejected_delta': dr, 'chosen_drift_pos': drift,
                                **({'composite_loss': extra[0]} if extra else {}),
                                'chosen_gain': gc, 'rejected_gain': gr,
                            })

        for name in ('chosen_delta', 'rejected_delta', 'chosen_drift_pos', 'composite_loss'):
            if name in results[0]:
                trainer.additional_logs[f'val/dpo/{name}'] = float(np.mean([r[name] for r in results]))
        trainer.additional_logs['val/loss'] = float(np.mean([r['dpo_loss'] for r in results]))
        trainer.additional_logs['val/dpo/loss'] = float(np.mean([r['dpo_loss'] for r in results]))
        trainer.additional_logs['val/dpo/margin'] = float(np.mean([r['margin'] for r in results]))
        trainer.additional_logs['val/dpo/accuracy'] = float(np.mean(
            [r['strict_preference_correct'] for r in results]
        ))
        for sigma in cfg.validation_sigmas:
            sigma_rows = [r for r in results if r['sigma'] == float(sigma)]
            suffix = f'/sigma_{sigma:g}'
            trainer.additional_logs[f'val/dpo/loss{suffix}'] = float(
                np.mean([r['dpo_loss'] for r in sigma_rows])
            )
            trainer.additional_logs[f'val/dpo/margin{suffix}'] = float(
                np.mean([r['margin'] for r in sigma_rows])
            )
            trainer.additional_logs[f'val/dpo/accuracy{suffix}'] = float(np.mean(
                [r['strict_preference_correct'] for r in sigma_rows]
            ))

        if getattr(getattr(trainer, 'accelerator', None), 'is_main_process', True):
            path = Path(trainer.save_root) / 'validation.jsonl'
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps({'step': trainer.step_num, 'phase': phase, 'raw_metrics': results}) + '\n')
    finally:
        network.multiplier, network.is_active = old_multiplier, old_active
        trainer.sd.unet.train(was_training)

    return cache_hits, len(cache) * len(cfg.validation_sigmas)


def validate(trainer, phase='periodic'):
    started = perf_counter()
    hits = total = 0
    cfg = trainer.train_config.validation_config
    cache = getattr(trainer, '_validation_cache', None) or {}
    if isinstance(cache, dict) and (
        ('setup_revision' in cache and cache['setup_revision'] != _setup_revision(cfg, trainer.sd))
        or (cache.get('native_batches') and not cache.get('paired') and _is_paired_validation(cfg))
    ):
        setup(trainer)
        cache = trainer._validation_cache
    paired_cache = bool(cache.get('paired')) if isinstance(cache, dict) else False
    if _is_paired_validation(cfg) or paired_cache:
        if getattr(trainer.train_config, 'loss_type', None) != 'dpo' and getattr(trainer.train_config, 'dpo_feedback', None) is None:
            raise ValueError(
                "Validation datasets[].rejected_path requires train.loss_type: dpo"
            )
        if not cache or not cache.get('native_batches'):
            raise ValueError('Paired validation cache was not initialized by setup()')
        hits, total = _validate_paired(
            trainer, cfg, phase, trainer.device_torch, trainer.sd.torch_dtype
        )
    else:
        _validate_unpaired(trainer, cfg, phase)
    if getattr(getattr(trainer, 'accelerator', None), 'is_main_process', True):
        print(f"[val] step={trainer.step_num} dpo_ref_cache_hits={hits}/{total} wall_s={perf_counter() - started:.2f}",
              flush=True)


def _validate_unpaired(trainer, cfg, phase):
    device, dtype = trainer.device_torch, trainer.sd.torch_dtype
    network = trainer.network
    was_training = trainer.sd.unet.training
    old_multiplier = network.multiplier if network is not None else None
    # `with network` below forces is_active True then False; give back the entry value instead
    was_active = network.is_active if network is not None else None
    results = []
    try:
        trainer.sd.unet.eval()
        if network is not None:
            network.multiplier = 1.0
        from toolkit.stable_diffusion_model import BlankNetwork
        with torch.no_grad(), evaluation_optimizer(trainer.optimizer), network if network is not None else BlankNetwork():
            for item, (cached, noise_cpu, embeds_cpu) in enumerate(trainer._validation_cache['native_batches']):
                for sigma in cfg.validation_sigmas:
                    if not 0 <= sigma <= 1:
                        raise ValueError('Validation sigmas must be in [0,1]')
                    with fixed_rng(getattr(cfg, 'seed', 42) + item, device):
                        batch = copy.copy(cached)
                        batch.latents = cached.latents.clone().to(device, dtype=dtype)
                        noise = noise_cpu.to(device, dtype=dtype)
                        timesteps = _timesteps_for_sigma(
                            trainer.sd, sigma, batch.latents.shape[0], device
                        )
                        noisy = trainer.sd.add_noise(batch.latents, noise, timesteps).detach()
                        pred = trainer.sd.predict_noise(
                            latents=noisy,
                            conditional_embeddings=embeds_cpu.clone().to(device, dtype=dtype),
                            timestep=timesteps,
                            guidance_scale=1.0,
                            batch=batch,
                            guidance_embedding_scale=trainer.train_config.cfg_scale,
                            bypass_guidance_embedding=trainer.train_config.bypass_guidance_embedding,
                        )
                        target = _loss_target(trainer.sd, noise, batch, timesteps)
                        row = {
                            'sigma': sigma,
                            'item': item,
                            'video_mse': float((pred.float() - target.float()).square().mean()),
                        }
                        if hasattr(pred, 'get') and pred.get('audio') is not None:
                            row['audio_mse'] = float(
                                (pred.get('audio').float() - pred.get('audio_target').float()).square().mean()
                            )
                        results.append(row)
        trainer.additional_logs['val/loss'] = float(np.mean([r['video_mse'] for r in results]))
        for sigma in cfg.validation_sigmas:
            trainer.additional_logs[f'val/raw_mse/sigma_{sigma:g}'] = float(np.mean(
                [r['video_mse'] for r in results if r['sigma'] == sigma]
            ))
        audio = [r['audio_mse'] for r in results if 'audio_mse' in r]
        if audio:
            trainer.additional_logs['val/audio_mse'] = float(np.mean(audio))
        path = Path(trainer.save_root) / 'validation.jsonl'
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({
                'step': trainer.step_num,
                'phase': phase,
                'raw_metrics': results,
            }) + '\n')
    finally:
        if network is not None:
            network.multiplier = old_multiplier
            network.is_active = was_active
        trainer.sd.unet.train(was_training)
