"""Inference export for LoRAs trained with ``use_scalar`` (network_kwargs.use_scalar: true).

A module trained with the learned scalar computes ``up(down(x)) * scalar * alpha / rank`` and its save keeps the raw
``<module>.scalar`` beside the two factors, which is what resume needs (toolkit/lora_special.py). Loaders outside this
trainer do not know the key: ComfyUI logs it as not loaded and applies ``up @ down`` without the scalar, so a LoRA
whose scalar ended near 0.1 is applied about ten times too strong. This module folds every scalar into its up factor
and drops the key, which gives a file any LoRA loader reads correctly. The folded file is for inference only: do not
resume from it (the trainer would start a fresh scalar on top of the folded factors).

MOSS: the trainer's q/k/v projection is one fused module, saved as three projections that share the down factor
(MossImageModel.convert_lora_weights_before_save) while the scalar stays on the fused name (``<block>.proj.qkv.scalar``).
That one scalar is folded into all three up factors.

    python -m toolkit.lora_scalar_export <in.safetensors> [<out.safetensors>]     (default out: <in>-comfy.safetensors)
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import os
import warnings
import sys
from collections import OrderedDict
from collections.abc import Mapping

import torch

SCALAR_SUFFIX = ".scalar"
UP_SUFFIXES = ("lora_B.weight", "lora_up.weight")
FUSED_QKV = ".proj.qkv"
QKV_PARTS = ("q", "k", "v")
SOURCE_STEM = 'aitk_scalar_source_stem'
SOURCE_DIGEST = 'aitk_scalar_source_sha256'
GENERATION = 'aitk_resume_generation'
_deferred = ContextVar('defer_scalar_export', default=False)


@contextmanager
def defer_sibling():
    token = _deferred.set(True)
    try:
        yield
    finally:
        _deferred.reset(token)



def _up_keys(state_dict, prefix: str) -> list:
    """The up-factor keys a scalar at ``prefix`` scales: the module's own, or q/k/v of a fused MOSS projection."""
    own = [f"{prefix}.{s}" for s in UP_SUFFIXES if f"{prefix}.{s}" in state_dict]
    if own:
        return own
    if prefix.endswith(FUSED_QKV):
        base = prefix[: -len("qkv")]
        for s in UP_SUFFIXES:
            keys = [f"{base}{p}.{s}" for p in QKV_PARTS]
            if all(k in state_dict for k in keys):
                return keys
    return []


def fold_scalars(state_dict) -> tuple:
    """Return (new state dict without ``.scalar`` keys, {scalar key: value}). Up factors keep their dtype; the
    product is taken in float32. Raises when a scalar has no up factor to fold into, or is not a single finite value."""
    out = OrderedDict((k, v) for k, v in state_dict.items() if not k.endswith(SCALAR_SUFFIX))
    folded = {}
    for key, value in state_dict.items():
        if not key.endswith(SCALAR_SUFFIX):
            continue
        if value.numel() != 1:
            raise ValueError(f"{key}: expected one value, got shape {tuple(value.shape)}")
        scalar = float(value.detach().float().reshape(()).item())
        if scalar != scalar or scalar in (float("inf"), float("-inf")):
            raise ValueError(f"{key}: scalar is not finite ({scalar})")
        ups = _up_keys(state_dict, key[: -len(SCALAR_SUFFIX)])
        if not ups:
            raise KeyError(f"{key}: no up factor found to fold the scalar into")
        for up_key in ups:
            up = state_dict[up_key]
            out[up_key] = (up.detach().float() * scalar).to(up.dtype)
            bias_key = up_key.removesuffix('weight') + 'bias'
            if bias_key in state_dict:
                bias = state_dict[bias_key]
                out[bias_key] = (bias.detach().float() * scalar).to(bias.dtype)
        folded[key] = scalar
    return out, folded


def _sibling(path):
    return os.path.splitext(path)[0] + '-comfy.safetensors'


def _source_id(path, meta):
    from toolkit.checkpoint_identity import sha256
    return (GENERATION, meta[GENERATION]) if meta.get(GENERATION) else (SOURCE_DIGEST, sha256(path))


def previous_source(path):
    """Capture the raw generation before replacing the parent of an existing sibling."""
    from safetensors import safe_open
    if os.path.isfile(_sibling(path)) and os.path.isfile(path):
        try:
            with safe_open(path, framework='pt') as f:
                return _source_id(path, f.metadata() or {})
        except Exception:
            pass  # An unreadable raw file cannot establish ownership.
    return None


def _owned(dst, path, identities):
    from safetensors import safe_open
    if os.path.islink(dst):
        return False
    with safe_open(dst, framework='pt') as f:
        meta = f.metadata() or {}
    return (meta.get(SOURCE_STEM) == os.path.splitext(os.path.basename(path))[0]
            and any(i and meta.get(i[0]) == i[1] for i in identities))


def remove_owned_sibling(path):
    dst = _sibling(path)
    try:
        if os.path.isfile(dst) and _owned(dst, path, [previous_source(path)]):
            os.unlink(dst)
    except FileNotFoundError:
        pass
    except OSError as exc:
        warnings.warn(f'Could not prune scalar export {dst}: {exc}', RuntimeWarning)
        return False
    except Exception as exc:
        warnings.warn(f'Preserving unreadable scalar export {dst}: {exc}', RuntimeWarning)
    return True


def _write_folded(dst, state, metadata, trainer_owned=False, replace_owned=None):
    from safetensors.torch import save_file
    from training_extras.rawr_pair import publish_file
    out, folded = fold_scalars(state)
    meta = dict(metadata or {})
    for key in ('sshs_model_hash', 'sshs_legacy_hash', 'aitk_rawr_generation'):
        meta.pop(key, None)
    meta.update(scalar_folded=str(len(folded)), aitk_scalar_folded=str(len(folded)))
    publish_file(dst, lambda temp: save_file(out, temp, meta), trainer_owned=trainer_owned, replace_owned=replace_owned)
    return folded


def write_folded_sibling(path, state, metadata, previous=None):
    if _deferred.get() or not isinstance(state, Mapping):
        return
    dst = _sibling(path)
    try:
        fold = os.environ.get('AITK_AUTO_FOLD_SCALAR', '1') != '0' and any(k.endswith(SCALAR_SUFFIX) for k in state)
        occupied = os.path.lexists(dst)
        if not occupied and not fold:
            return
        meta = dict(metadata or {})
        source = _source_id(path, meta)
        if occupied and not _owned(dst, path, [source, previous]):
            warnings.warn(f'Preserving scalar export with unverified ownership: {dst}', RuntimeWarning)
            return
        if fold:
            meta[SOURCE_STEM] = os.path.splitext(os.path.basename(path))[0]
            meta[source[0]] = source[1]
            _write_folded(dst, state, meta, True, lambda: _owned(dst, path, [source, previous]))
        elif occupied:
            os.unlink(dst)
    except Exception as exc:
        warnings.warn(f'Raw checkpoint saved; could not update scalar export {dst}: {exc}', RuntimeWarning)


def fold_saved_file(path, previous):
    from safetensors import safe_open
    try:
        with safe_open(path, framework='pt', device='cpu') as f:
            keys = f.keys()
            state = ({key: f.get_tensor(key) for key in keys}
                     if os.environ.get('AITK_AUTO_FOLD_SCALAR', '1') != '0' and any(k.endswith(SCALAR_SUFFIX) for k in keys)
                     else {})
            write_folded_sibling(path, state, f.metadata(), previous)
    except Exception as exc:
        warnings.warn(f'Could not read raw checkpoint for scalar export {path}: {exc}', RuntimeWarning)


def export_file(src: str, dst: str | None = None) -> tuple:
    """Write the folded copy of a .safetensors LoRA. Returns (dst, number of scalars folded, their min, their max)."""
    from safetensors import safe_open

    if dst is None:
        root, ext = os.path.splitext(src)
        dst = f"{root}-comfy{ext}"
    if os.path.abspath(dst) == os.path.abspath(src):
        raise ValueError("the folded copy must not overwrite the training file (resume needs the raw scalar)")
    state = OrderedDict()
    with safe_open(src, framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            state[k] = f.get_tensor(k)
    replace_owned = None
    if os.path.basename(dst).endswith('-comfy.safetensors'):
        source = _source_id(src, meta)
        replace_owned = lambda: _owned(dst, src, [source])
        if os.path.lexists(dst) and not replace_owned():
            raise FileExistsError(f'Unverified scalar export ownership: {dst}')
        meta[SOURCE_STEM] = os.path.splitext(os.path.basename(src))[0]
        meta[source[0]] = source[1]
    folded = _write_folded(dst, state, meta, False, replace_owned)
    vals = list(folded.values())
    return dst, len(vals), (min(vals) if vals else None), (max(vals) if vals else None)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    path, n, lo, hi = export_file(*sys.argv[1:])
    print(f"{path}: folded {n} scalars" + (f" (values {lo:.4f} to {hi:.4f})" if n else " (the file had none; plain copy)"))
