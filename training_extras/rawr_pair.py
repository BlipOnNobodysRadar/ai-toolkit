"""Two-slot committed LoRA/optimizer pairs; export filenames are only aliases.

The active slot is never written. A manifest replacement commits the inactive
slot only after both files are complete and flushed. This bounds internal
storage to two generations without pruning user checkpoints.
"""
import glob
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


def begin(trainer):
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
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='.rawr.', suffix='.tmp',
                                         dir=windows_extended_path(os.path.dirname(path)), delete=False) as f:
            temp = f.name
            json.dump(value, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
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


def _publish(source, target, writer=None, link=False):
    temp = None
    temp_is_link = False
    try:
        # A standalone scalar CLI export can run alongside training. begin() only reaps RAWR-owned alias temps.
        prefix = '.aitk-export.' if source is None else '.rawr-export.'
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
        os.replace(temp, target)
        temp = None
        rc.sync_directory(os.path.dirname(target))
    finally:
        if temp is not None and os.path.lexists(temp):
            os.unlink(temp)


def extras_path(pair):
    return os.path.join(os.path.dirname(pair['model']), 'training_extras.pt')


def publish_file(target, writer):
    """Close the serializer and fsync its temporary file before replacing the destination."""
    _publish(None, target, writer)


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
