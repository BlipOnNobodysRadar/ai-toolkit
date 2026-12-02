"""A single outstanding CPU snapshot. Only the training thread submits or drains."""
import atexit
import os
import signal
import threading
from contextlib import contextmanager
from pathlib import Path
from collections import OrderedDict
from concurrent.futures import Future
from dataclasses import dataclass
from functools import partial

import torch
from safetensors.torch import save_file

from toolkit.lora_scalar_export import previous_source, write_folded_sibling
from training_extras import rawr_checkpoint, rawr_pair


def _cgroup_headroom(base, group, limit_file, usage_file):
    # Ancestors can impose a tighter limit than the leaf. A container may
    # expose its own cgroup as the root of the mounted hierarchy.
    current = base.joinpath(*[p for p in group.split('/') if p not in ('', '.', '..')])
    values = []
    for directory in (current, *current.parents):
        try:
            limit = (directory / limit_file).read_text().strip()
            if limit != 'max':
                used = int((directory / usage_file).read_text())
                values.append(max(0, int(limit) - used))
        except (ValueError, OSError):
            pass
        if directory == base:
            break
    return values


def available_ram():
    limits = []
    try:
        import psutil
        limits.append(psutil.virtual_memory().available)
    except (ImportError, OSError):
        pass
    if os.name == 'nt':
        import ctypes
        class MemoryStatus(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                        ('total', ctypes.c_uint64), ('available', ctypes.c_uint64),
                        ('total_page', ctypes.c_uint64), ('available_commit', ctypes.c_uint64),
                        ('remaining_fields', ctypes.c_uint64 * 3)]
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            limits.extend((status.available, status.available_commit))
    else:
        if not limits:
            try:
                with open('/proc/meminfo') as info:
                    limits.extend(int(line.split()[1]) * 1024 for line in info if line.startswith('MemAvailable:'))
            except OSError:
                pass
        if not limits:
            try:
                limits.append(os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE'))
            except (OSError, ValueError, AttributeError):
                pass
        try:
            for entry in Path('/proc/self/cgroup').read_text().splitlines():
                _, controllers, group = entry.split(':', 2)
                if not controllers:
                    limits.extend(_cgroup_headroom(Path('/sys/fs/cgroup'), group, 'memory.max', 'memory.current'))
                elif 'memory' in controllers.split(','):
                    limits.extend(_cgroup_headroom(Path('/sys/fs/cgroup/memory'), group,
                                                  'memory.limit_in_bytes', 'memory.usage_in_bytes'))
        except (ValueError, OSError):
            pass
    return min(limits, default=0)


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


def is_host_allocation_error(error):
    if isinstance(error, MemoryError):
        return True
    message = str(error).lower()
    return isinstance(error, RuntimeError) and ('defaultcpuallocator' in message or 'alloc_cpu.cpp' in message) and any(
        marker in message for marker in ("can't allocate", 'cannot allocate', 'not enough memory', 'out of memory',
                                         'failed to allocate', 'you tried to allocate'))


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
    extras: dict | None = None

    def write(self):
        from toolkit.metadata import add_model_hash_to_meta
        export_meta = add_model_hash_to_meta(self.export, self.metadata.copy())
        export = partial(save_file, self.export, metadata=export_meta)
        previous = previous_source(self.path)
        if self.pair is None:
            if self.optimizer is None:
                rawr_pair.publish_file(self.path, export)
            else:
                with rawr_pair.ordinary_stage(self.root) as stage:
                    export(os.path.join(stage, os.path.basename(self.path)))
                    rawr_checkpoint.atomic_save(self.optimizer, os.path.join(stage, 'optimizer.pt'))
                    files = [os.path.basename(self.path)]
                    if self.extras is not None:
                        files.append('training_extras.pt')
                        torch.save(self.extras, os.path.join(stage, 'training_extras.pt'))
                    rawr_pair.commit_ordinary(self.root, stage, files)
        else:
            raw_meta = add_model_hash_to_meta(self.resume_weights, self.metadata.copy())
            rawr_pair.publish_file(self.pair['model'], partial(save_file, self.resume_weights, metadata=raw_meta))
            if not rawr_pair.commit(self.root, self.pair, self.optimizer, self.path, self.name, self.step,
                                    export_model=export):
                return
        write_folded_sibling(self.path, self.export, export_meta, previous)


@contextmanager
def defer_sigint():
    # A real SIGINT may land inside Thread.start or join, between CPython's
    # native thread operation and its bookkeeping. Deliver it after both agree.
    if threading.current_thread() is not threading.main_thread() or not callable(signal.getsignal(signal.SIGINT)):
        yield
        return
    pending = []
    previous = signal.signal(signal.SIGINT, lambda signum, frame: pending.append((signum, frame)))
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if pending:
            previous(*pending[0])


class AsyncCheckpointWriter:
    def __init__(self):
        self._thread = None
        self._pending = None
        atexit.register(self.close)

    def submit(self, snapshot, prune):
        self.wait_for_pending()
        result = Future()

        def write():
            if not result.set_running_or_notify_cancel():
                return
            try:
                snapshot.write()
                prune()
            except BaseException as error:
                result.set_exception(error)
            else:
                result.set_result(None)

        try:
            with defer_sigint():
                thread = threading.Thread(target=write, name='aitk-checkpoint', daemon=False)
                self._pending, self._thread = result, thread
                try:
                    thread.start()
                except BaseException:
                    if thread.ident is None and result.cancel():
                        # Even a fault inside native startup before Python assigns
                        # ident cannot let a late-starting thread touch the files.
                        self._pending = self._thread = None
                    raise
        except KeyboardInterrupt as primary:
            try:
                self.close()
            except BaseException as secondary:
                primary.add_note(f'Checkpoint drain also reported {secondary!r}')
            raise

    def wait_for_pending(self):
        if self._pending is not None:
            with defer_sigint():
                self._thread.join()
                self._pending.result()
                self._pending = self._thread = None

    def close(self):
        interrupt = None
        with defer_sigint():
            try:
                while self._thread is not None:
                    try:
                        self.wait_for_pending()
                    except KeyboardInterrupt as exc:
                        if self._thread is None or (self._pending.done() and not self._thread.is_alive()):
                            raise
                        interrupt = exc  # Interrupted join. Finish draining before propagating.
                if interrupt is not None:
                    raise interrupt
            finally:
                atexit.unregister(self.close)
