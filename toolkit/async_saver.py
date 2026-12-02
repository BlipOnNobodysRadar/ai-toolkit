"""A single outstanding CPU snapshot. Only the training thread submits or drains."""
import atexit
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial

import torch
from safetensors.torch import save_file

from toolkit.lora_scalar_export import write_folded_sibling
from training_extras import rawr_checkpoint, rawr_pair


def available_ram():
    try:
        import psutil
        return psutil.virtual_memory().available
    except (ImportError, OSError):
        pass
    if os.name == 'nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        ('total', ctypes.c_uint64), ('available', ctypes.c_uint64),
                        ('remaining_fields', ctypes.c_uint64 * 5)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.available
    else:
        try:
            with open('/proc/meminfo') as info:
                for line in info:
                    if line.startswith('MemAvailable:'):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        try:
            return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError, AttributeError):
            pass
    return 0  # Unknown capacity: use the synchronous path.


def tensor_bytes(tree):
    if isinstance(tree, torch.Tensor):
        return tree.numel() * tree.element_size()
    if isinstance(tree, dict):
        tree = tree.values()
    elif not isinstance(tree, (tuple, list)):
        return 0
    return sum(tensor_bytes(value) for value in tree)


class UnsupportedSnapshot(TypeError):
    """An extension's serializer needs its original state on the training thread."""


def cpu_snapshot(tree):
    """Optimizer state_dict tensors can still alias parameters, moments and group metadata."""
    if type(tree) in (torch.Tensor, torch.nn.Parameter):
        return tree.detach().to(device='cpu', copy=True)
    if type(tree) in (dict, OrderedDict):
        return type(tree)((cpu_snapshot(key), cpu_snapshot(value)) for key, value in tree.items())
    if type(tree) is list:
        return [cpu_snapshot(value) for value in tree]
    if type(tree) is tuple:
        return tuple(cpu_snapshot(value) for value in tree)
    if tree is None or type(tree) in (bool, int, float, str, bytes, torch.dtype, torch.device):
        return tree
    raise UnsupportedSnapshot(f'unsupported checkpoint value {type(tree).__name__}')


def own_converted_weights(weights):
    """A model-specific conversion hook may return views of, or inject, model-owned tensors."""
    return {key: value.detach().to(device='cpu', copy=True, memory_format=torch.contiguous_format)
            for key, value in weights.items()}


@dataclass(frozen=True)
class CheckpointSnapshot:
    root: str
    name: str
    path: str
    step: int
    metadata: dict
    export: dict
    optimizer: dict | None
    pair: dict | None
    resume_weights: dict | None

    def write(self):
        from toolkit.metadata import add_model_hash_to_meta
        export_meta = add_model_hash_to_meta(self.export, self.metadata.copy())
        export = partial(save_file, self.export, metadata=export_meta)
        if self.pair is None:
            rawr_pair.publish_file(self.path, export)
            if self.optimizer is not None:
                rawr_checkpoint.atomic_save(self.optimizer, os.path.join(self.root, 'optimizer.pt'))
        else:
            raw_meta = add_model_hash_to_meta(self.resume_weights, self.metadata.copy())
            rawr_pair.publish_file(self.pair['model'], partial(save_file, self.resume_weights, metadata=raw_meta))
            rawr_pair.commit(self.root, self.pair, self.optimizer, self.path, self.name, self.step,
                             export_model=export, strict_aliases=True)
        write_folded_sibling(self.path, self.export, export_meta)


class AsyncCheckpointWriter:
    def __init__(self):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='aitk-checkpoint')
        self._pending = None
        atexit.register(self.close)

    def submit(self, snapshot, prune):
        self.wait_for_pending()

        def write():
            snapshot.write()
            prune()

        self._pending = self._pool.submit(write)

    def wait_for_pending(self):
        if self._pending is not None:
            self._pending.result()
            self._pending = None

    def close(self):
        try:
            self.wait_for_pending()
        finally:
            try:
                self._pool.shutdown(wait=True)
            finally:
                atexit.unregister(self.close)
