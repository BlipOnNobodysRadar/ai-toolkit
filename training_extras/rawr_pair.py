"""Two-slot committed LoRA/optimizer pairs; export filenames are only aliases.

The active slot is never written. A manifest replacement commits the inactive
slot only after both files are complete and flushed. This bounds internal
storage to two generations without pruning user checkpoints.
"""
from contextlib import contextmanager
import glob
import re
import hashlib
import json
import os
import shutil
import tempfile
import uuid
import warnings

from training_extras import rawr_checkpoint as rc
from toolkit.save_root_lease import windows_extended_path

MANIFEST = 'rawr-resume.json'
DIRECTORY = '.rawr-checkpoints'


def _hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(root):
    path = os.path.join(root, MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        value = json.load(f)
    if (value.get('version') != 1 or value.get('slot') not in ('a', 'b')
            or not isinstance(value.get('generation'), str) or len(value['generation']) != 32):
        raise ValueError('Invalid RAWR committed-pair manifest')
    return value


def _paths(root, slot):
    base = os.path.join(root, DIRECTORY, slot)
    return os.path.join(base, 'model.safetensors'), os.path.join(base, 'optimizer.pt')


def refuse_stale_manifest(root):
    """Ordinary (non-RAWR) training must not share a folder with a committed pair: the manifest would stay the
    resume point, so switching back to RAWR later would silently rewind past this run's saves. The pair is the
    user's data, so refuse instead of deleting or renaming it."""
    if _manifest(root) is not None:
        raise ValueError(f'{root} holds a committed RAWR resume pair ({MANIFEST}). Training here without the RAWR '
                         'scheduler would leave that pair as the resume point, and a later RAWR resume would discard '
                         'this run. Use a new output folder, or keep the RAWR scheduler.')


def _pair_mode(trainer):
    # Learnable SNR state now travels in the pair either way (recorded-state path or training_state['snr']);
    # only custom SNR classes, whose state isn't captured, keep the pair off.
    from training_extras.rawr_stochastic import snr_capturable
    return not (trainer.network is None or trainer.is_fine_tuning
                or trainer.train_config.merge_network_on_save
                or _split_lora_layout(trainer)
                or not snr_capturable(trainer)
                # training_extras state (EDM2 etc.) travels in the pair as a third, hashed file (commit extras=).
                or any(getattr(trainer, attr, None) is not None for attr in
                       ('embedding', 'adapter', 'decorator', 'ema')))


def _split_lora_layout(trainer):
    declared = getattr(getattr(trainer, 'sd', None), 'lora_save_suffixes', None)
    return declared is not None and tuple(declared()) != ('',)


def check_existing_pair(trainer):
    """A run using ordinary checkpoint files must not leave a stale slot as its resume point."""
    previous = _manifest(trainer.save_root)
    if previous is not None and not _pair_mode(trainer):
        raise ValueError('Cannot replace a committed RAWR pair with an unsupported save mode; use a new output folder')
    return previous


# Rename a directory of complete, flushed files to commit. Recovery is idempotent:
# every remaining entry still needs its public name. Optimizer is published last.
COMMITTED = '.aitk-stage-committed'


def _directory_link(path):
    return os.path.islink(path) or getattr(os.path, 'isjunction', lambda _: False)(path)


def _checkpoint_entry(directory, name):
    path = os.path.join(directory, name)
    return (not name.startswith('.') and os.path.normcase(name) != MANIFEST and not _directory_link(path)
            and (os.path.isfile(path) or os.path.isdir(path)))


def staged_model_artifacts(stage, previous):
    """Collect a model saver's weights and companion files before any trainer sidecars are written."""
    names = set(os.listdir(stage)) - previous
    if {'optimizer.pt', 'training_extras.pt', 'learnable_snr.json'}.intersection(map(os.path.normcase, names)) or any(
            not _checkpoint_entry(stage, name) for name in names):
        raise ValueError(f'Unexpected model artifact in {stage}')

    def contains_weights(path):
        if _directory_link(path):
            raise ValueError(f'Unexpected link in checkpoint staging directory: {path}')
        if os.path.isdir(path):
            return any(contains_weights(os.path.join(path, child)) for child in os.listdir(path))
        return path.lower().endswith(('.safetensors', '.pt', '.pth', '.ckpt', '.bin', '.msgpack', '.onnx', '.h5'))

    if not any(contains_weights(os.path.join(stage, name)) for name in names):
        raise ValueError(f'Model saver wrote no model artifact containing weights in {stage}')
    return names


def _sync_staged_entry(path):
    if _directory_link(path):
        raise ValueError(f'Unexpected link in checkpoint staging directory: {path}')
    if os.path.isdir(path):
        for name in os.listdir(path):
            _sync_staged_entry(os.path.join(path, name))
        rc.sync_directory(path)
    else:
        with open(path, 'r+b') as f:
            os.fsync(f.fileno())


def _publish_staged_entry(source, target):
    # Folder-format savers update their own files and leave unrelated files in place.
    # The committed directory remains the recovery journal until its last entry moves.
    if _directory_link(source):
        raise ValueError(f'Unexpected link in committed checkpoint: {source}')
    if os.path.isdir(source) and os.path.isdir(target):
        if _directory_link(target):
            raise ValueError(f'Invalid checkpoint destination directory: {target}')
        for name in os.listdir(source):
            _publish_staged_entry(os.path.join(source, name), os.path.join(target, name))
        rc.sync_directory(target)
        rc.sync_directory(source)
        os.rmdir(source)
    else:
        rc.durable_replace(source, target)


def recover_ordinary(root):
    committed = windows_extended_path(os.path.join(root, COMMITTED))
    if not os.path.isdir(committed):
        return
    if _directory_link(committed):
        raise ValueError(f'Invalid checkpoint staging directory: {committed}')
    names = os.listdir(committed)
    if any(not _checkpoint_entry(committed, name) for name in names):
        raise ValueError(f'Unexpected file in committed LoRA checkpoint: {committed}')
    for name in sorted(names, key=lambda n: n == 'optimizer.pt'):
        src = os.path.join(committed, name)
        _publish_staged_entry(src, os.path.join(root, name))
    rc.sync_directory(root)
    rc.sync_directory(committed)
    os.rmdir(committed)
    rc.sync_directory(root)


@contextmanager
def ordinary_stage(root):
    stage = windows_extended_path(os.path.join(root, '.aitk-stage-' + uuid.uuid4().hex))
    os.mkdir(stage)
    try:
        yield stage
    finally:
        if os.path.isdir(stage):
            shutil.rmtree(stage)


def commit_ordinary(root, stage, artifacts):
    names = os.listdir(stage)
    if set(names) != {'optimizer.pt', *artifacts}:
        raise ValueError(f'Incomplete staged checkpoint: expected {artifacts} and optimizer.pt')
    if any(not _checkpoint_entry(stage, name) for name in names):
        raise ValueError(f'Unexpected staged checkpoint entry in {stage}')
    _sync_staged_entry(stage)
    rc.durable_replace(stage, os.path.join(root, COMMITTED))
    rc.sync_directory(root)
    recover_ordinary(root)


def _reap_staging(root):
    recover_ordinary(root)
    for directory in (root, *(os.path.join(root, DIRECTORY, slot) for slot in ('a', 'b'))):
        for path in glob.iglob(os.path.join(glob.escape(windows_extended_path(directory)), '.aitk-stage-*')):
            if os.path.isfile(path):
                os.unlink(path)
            elif re.fullmatch(r'\.aitk-stage-[a-f0-9]{32}', os.path.basename(path)) and not os.path.islink(path):
                shutil.rmtree(path)


def begin(trainer):
    _reap_staging(trainer.save_root)
    if getattr(trainer, '_rawr_checkpoint_config', None) is None:
        refuse_stale_manifest(trainer.save_root)
        return None
    previous = check_existing_pair(trainer)
    if not _pair_mode(trainer):
        return None
    slot = 'b' if previous is not None and previous['slot'] == 'a' else 'a'
    model, optimizer = _paths(trainer.save_root, slot)
    os.makedirs(os.path.dirname(model), exist_ok=True)
    # A crash between creating an alias temp and replacing the alias leaves a .rawr-export.* name, which as a hard
    # link pins a whole old optimizer (and atomic_save can leave .optimizer.*.tmp). The save-root lease
    # (toolkit/save_root_lease.py) makes this trainer the folder's only writer, so nothing else owns these now.
    for stale in (glob.glob(os.path.join(glob.escape(trainer.save_root), '.rawr-export.*'))
                  + glob.glob(os.path.join(glob.escape(os.path.dirname(model)), '.optimizer.*.tmp'))):
        try:
            os.unlink(stale)
        except OSError:
            pass
    return {'slot': slot, 'generation': uuid.uuid4().hex, 'model': model, 'optimizer': optimizer}


def _write_manifest(value, path):
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.aitk-stage-', suffix='.tmp',
                                         dir=windows_extended_path(os.path.dirname(path)), delete=False) as f:
            temp = f.name
            json.dump(value, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        rc.durable_replace(temp, path)
        temp = None
        rc.sync_directory(os.path.dirname(path))
    finally:
        if temp is not None:
            os.unlink(temp)


def _hard_link(source, temp):
    """Point temp at source's bytes instead of copying them: an optimizer slot runs to gigabytes, and a full copy per
    save doubled the bytes written. Safe only because nothing rewrites these files in place: atomic_save gives a slot
    a new file and swaps the name, and the trainer's plain optimizer.pt save is atomic too. False where links aren't
    available (FAT/exFAT, another volume); the caller then copies."""
    try:
        os.unlink(temp)
        os.link(source, temp)
        return True
    except OSError:
        return False


def _move_no_clobber(source, target):
    if os.name == 'nt':
        os.rename(source, target)  # Windows rename refuses an occupied destination.
    else:
        os.link(source, target, follow_symlinks=False)
        os.unlink(source)


@contextmanager
def claim_owned(target, owns):
    """Keep unverified entries in place. Recheck the moved entry in case it was swapped before the rename."""
    target = windows_extended_path(target)
    if not os.path.lexists(target):
        yield
        return
    if not owns(target):
        raise FileExistsError(f'Preserving scalar export with unverified ownership: {target}')
    claimed = os.path.join(os.path.dirname(target), '.aitk-claimed-' + uuid.uuid4().hex)
    try:
        os.rename(target, claimed)
    except FileNotFoundError:
        yield
        return
    try:
        if not owns(claimed):
            raise FileExistsError(f'Preserving scalar export with unverified ownership: {target}')
        yield
        os.unlink(claimed)
    except BaseException:
        try:
            _move_no_clobber(claimed, target)
        except OSError as exc:
            warnings.warn(f'Preserved claimed scalar export at {claimed}; could not restore {target}: {exc}',
                          RuntimeWarning)
        raise


def _publish(source, target, writer=None, link=False, *, trainer_owned=True, replace_owned=None):
    temp = None
    temp_is_link = False
    try:
        # Standalone CLI exports can overlap training and own a separate temporary namespace.
        prefix = '.aitk-stage-' if trainer_owned else '.aitk-export.'
        with tempfile.NamedTemporaryFile(mode='wb', prefix=prefix, suffix=os.path.splitext(target)[1],
                                         dir=windows_extended_path(os.path.dirname(target)), delete=False) as f:
            temp = f.name
        # Close the temporary handle before serializers reopen it on Windows.
        if writer is not None:
            writer(temp)
        elif link and _hard_link(source, temp):
            temp_is_link = True
        else:
            with open(source, 'rb') as src, open(temp, 'wb') as f:
                shutil.copyfileobj(src, f, 1024 * 1024)
        if not temp_is_link:
            # A link is the committed slot itself, already flushed by atomic_save; don't open it for writing.
            with open(temp, 'r+b') as f:
                os.fsync(f.fileno())
        if replace_owned is None:
            rc.durable_replace(temp, target)
        else:
            target = windows_extended_path(target)
            try:
                _move_no_clobber(temp, target)
            except FileExistsError:
                with claim_owned(target, replace_owned):
                    _move_no_clobber(temp, target)
        temp = None
        rc.sync_directory(os.path.dirname(target))
    finally:
        if temp is not None and os.path.lexists(temp):
            os.unlink(temp)


def extras_path(pair):
    return os.path.join(os.path.dirname(pair['model']), 'training_extras.pt')


def publish_file(target, writer, *, trainer_owned=True, replace_owned=None):
    """Close the serializer and fsync its temporary file before replacing the destination."""
    _publish(None, target, writer, trainer_owned=trainer_owned, replace_owned=replace_owned)


def commit(root, pair, state, model_alias, name, step, export_model=None, extras=None, strict_aliases=False):
    # Model serializers close their file before returning. Explicitly flush it
    # before publishing a pointer that promises both files are complete.
    # Windows fsync requires a writable descriptor, even though no bytes change.
    for path in (pair['model'],) + ((extras,) if extras is not None else ()):
        with open(path, 'r+b') as f:
            os.fsync(f.fileno())
    model_hash = _hash(pair['model'])
    state = {**state, rc.KEY: {**state[rc.KEY], 'generation': pair['generation'], 'model_sha256': model_hash}}
    rc.atomic_save(state, pair['optimizer'])
    manifest = {'version': 1, 'slot': pair['slot'], 'generation': pair['generation'],
                'name': name, 'step': int(step), 'model_sha256': model_hash,
                'optimizer_sha256': _hash(pair['optimizer'])}
    if extras is not None:
        manifest['training_extras_sha256'] = _hash(extras)
    # On the first use of a slot the directories themselves are new entries.
    rc.sync_directory(os.path.join(root, DIRECTORY))
    rc.sync_directory(root)
    _write_manifest(manifest, os.path.join(root, MANIFEST))
    # The transaction is committed. Alias errors must not turn a committed save
    # into a reported failed transaction; native resume uses the manifest.
    # The optimizer alias is a hard link to its slot where the volume allows it (the model alias is a separate
    # export at the save dtype, and the slot model is written in place, so it is never linked).
    # training_extras.pt is likewise replaced by name, never rewritten in place, so its legacy alias can be a link too.
    aliases = [(pair['model'], model_alias, export_model, False),
               (pair['optimizer'], os.path.join(root, 'optimizer.pt'), None, True)]
    if extras is not None:
        aliases.append((extras, os.path.join(root, 'training_extras.pt'), None, True))
    alias_error = None
    model_published = False
    for source, target, writer, link in aliases:
        try:
            _publish(source, target, writer, link)
            if target == model_alias:
                model_published = True
        except Exception as exc:
            warnings.warn(f'RAWR pair committed, but export alias {target} could not be updated: {exc}', RuntimeWarning)
            if alias_error is None:
                alias_error = exc
    if strict_aliases and alias_error is not None:
        raise alias_error
    return model_published


def select(root, name):
    manifest = _manifest(root)
    if manifest is None or manifest['name'] != name:
        return None
    model, optimizer = _paths(root, manifest['slot'])
    if _hash(model) != manifest['model_sha256'] or _hash(optimizer) != manifest['optimizer_sha256']:
        raise ValueError('RAWR committed model/optimizer pair is missing or corrupt; refusing mixed resume')
    extras = None
    if 'training_extras_sha256' in manifest:  # older manifests carry no extras state
        extras = extras_path({'model': model})
        if not os.path.exists(extras) or _hash(extras) != manifest['training_extras_sha256']:
            raise ValueError('RAWR committed training_extras state is missing or corrupt; refusing mixed resume')
    return {**manifest, 'model': model, 'optimizer': optimizer, 'training_extras': extras}
