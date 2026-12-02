"""
This code was heavily inspired by the work of Lodestone-Rock, pretty much all credit goes
to them. The original code can be found here:
https://github.com/lodestone-rock/RamTorch/blob/main/ramtorch/modules/linear.py

I simply modified it to work with a memory management model and with AI Toolkit's models
"""

import os
import warnings
from contextlib import contextmanager
from functools import partial
from threading import Lock, RLock
from types import SimpleNamespace
from weakref import WeakSet

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import TYPE_CHECKING, Optional, Tuple
from torch.overrides import has_torch_function_unary  # (ADD) torchao detection

if TYPE_CHECKING:
    from .manager import MemoryManager

# --- Per-device global state registry ---
_DEVICE_STATE = {}
PREFETCH_MIN_BYTES = 4 * 1024 * 1024

# Depth of the original on-demand staging rings.
PIPELINE_DEPTH = int(os.environ.get("AI_TOOLKIT_OFFLOAD_DEPTH", "4"))


def _get_device_state(device: torch.device):
    """Get or initialize per-device state."""
    if isinstance(device, str):
        device = torch.device(device)

    # CPU path needs no CUDA state
    if device.type != "cuda":
        if device not in _DEVICE_STATE:
            _DEVICE_STATE[device] = {}
        return _DEVICE_STATE[device]

    if device not in _DEVICE_STATE:
        d = max(1, PIPELINE_DEPTH)
        with torch.cuda.device(device):
            transfer = torch.cuda.Stream(device=device)
            _DEVICE_STATE[device] = {
                "depth": d,
                # streams
                "transfer_stream": transfer,
                "transfer_grad_stream": torch.cuda.Stream(device=device),
                "forward": _WeightRing(d, transfer),
                "backward": _WeightRing(d, transfer),
                "slab_rings": WeakSet(),
                # backward grad-staging ring (device-side grads -> CPU).
                "grad_compute_done": [torch.cuda.Event() for _ in range(d)],
                "grad_xfer_done": [torch.cuda.Event() for _ in range(d)],
            }
    return _DEVICE_STATE[device]


def _compute_dtype(x):
    return x.dtype if x.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16


def _linear_weight(cpu, device, dtype):
    weight = cpu.to(device, non_blocking=True)
    if _is_quantized_tensor(cpu):
        try:
            weight = weight.dequantize()
        except torch.OutOfMemoryError:
            raise
        except Exception:
            weight = weight.to(torch.float32)
        weight = weight.to(dtype)
    return weight


class _WeightRing:
    """One directional FIFO on the copy stream. A prediction occupies an ordinary evictable slot."""

    __slots__ = ("depth", "stream", "ready", "free", "values", "cursor", "pending", "pending_slot",
                 "_selection", "_reserved")

    def __init__(self, depth, stream):
        self.depth = depth
        self.stream = stream
        self.ready = [torch.cuda.Event() for _ in range(depth)]
        self.free = [torch.cuda.Event() for _ in range(depth)]
        self.values = [None] * depth
        self.cursor = 0
        self._selection = RLock()
        self._reserved = set()
        self.pending = None
        self.pending_slot = -1

    def discard(self):
        with self._selection:
            self._discard_pending()

    def _discard_pending(self):
        if self.pending is not None:
            # No consumer has seen this copy. Reuse on its allocating stream is safe.
            self.values[self.pending_slot] = None
            self.pending_slot = -1
            self.pending = None

    def put(self, copy, sources, dtype, backward):
        # Called under _selection. A live consumer may already own the next
        # slot, including during recursive calls from wait_event or compute.
        i = self.cursor
        if i in self._reserved:
            return None
        self.cursor = (i + 1) % self.depth
        if self.pending_slot == i:
            self._discard_pending()
        self._reserved.add(i)
        try:
            with torch.cuda.stream(self.stream), torch.no_grad():
                self.stream.wait_event(self.free[i])
                self.values[i] = None
                self.values[i] = self.copy_into_slot(i, copy, sources, dtype, backward)
                self.ready[i].record(self.stream)
        except BaseException:
            self._reserved.remove(i)
            raise
        return i

    def copy_into_slot(self, i, copy, sources, dtype, backward):
        return copy(sources, dtype, backward)

    def demand(self, copy, sources, dtype, backward, compute):
        return self._stage(copy, sources, dtype, backward, compute, None)

    def lookahead(self, copy, sources, dtype, backward, compute, entry):
        return self._stage(copy, sources, dtype, backward, compute, entry)

    def _claim(self, copy, sources, dtype, backward, entry):
        if entry is not None:
            if self.pending is entry and entry.matches(sources):
                i = self.pending_slot
                self.pending, self.pending_slot = None, -1
                self._reserved.add(i)
                return i
            self._discard_pending()
        try:
            return self.put(copy, sources, dtype, backward)
        except torch.OutOfMemoryError:
            if self.pending is None:
                raise
            self._discard_pending()
            return self.put(copy, sources, dtype, backward)

    def _predict(self, entry, dtype, backward):
        successor = entry.plan[entry.index + 1]
        if self.depth <= 1 or successor is None or not successor.enabled:
            return
        # A hit can leave the cursor pointing at the just-claimed slot.
        if self.cursor in self._reserved:
            self.cursor = (self.cursor + 1) % self.depth
        versions = (successor.slab._version if successor.slab is not None else
                    tuple(t._version for t in successor.tensors))
        try:
            slot = self.put(successor.copy, successor.sources, dtype, backward)
        except torch.OutOfMemoryError:
            return
        if slot is not None:
            successor.versions = versions
            self._reserved.remove(slot)
            self.pending, self.pending_slot = successor, slot

    @contextmanager
    def _stage(self, copy, sources, dtype, backward, compute, entry):
        i = None
        try:
            with self._selection:
                i = self._claim(copy, sources, dtype, backward, entry)
                if i is not None and entry is not None:
                    self._predict(entry, dtype, backward)
            if i is None:
                # Allocate on the consumer stream. This call neither waits for
                # nor replaces the buffer owned by an interleaved consumer.
                with torch.cuda.stream(compute), torch.no_grad():
                    value = copy(sources, dtype, backward)
                yield None, value
            else:
                compute.wait_event(self.ready[i])
                yield i, self.values[i]
        except BaseException:
            self.discard()
            raise
        finally:
            if i is not None:
                with self._selection:
                    self.free[i].record(compute)
                    self._reserved.remove(i)


class _SlabRing(_WeightRing):
    """One manager's packed forward and backward transfers share these fixed slots."""

    def __init__(self, slots, stream, device, retries):
        super().__init__(len(slots), stream)
        self.slots = slots
        self.lock = Lock()
        self.device = device
        self.retries = retries if len(slots) > 1 else None
        self._oom_trim_requested = False

    def copy_into_slot(self, i, copy, sources, dtype, backward):
        host, = sources
        return self.slots[i][:host.numel()].copy_(host, non_blocking=True)

    @contextmanager
    def stage(self, transfer, copy, slab, dtype, backward, compute, reusable):
        if reusable and self.lock.acquire(blocking=False):
            try:
                if self.slots:
                    with transfer(copy, (slab,), dtype, backward, compute) as (idx, gpu):
                        gpu.record_stream(compute)
                        yield idx, gpu
                    return
            finally:
                self._release_lock()
        # Custom consumers, recursive calls and a backward after detach need
        # private storage. The consumer stream owns the allocation in this case.
        with torch.cuda.stream(compute):
            gpu = copy((slab,), dtype, backward)
        yield None, gpu

    def trim(self, depth):
        self.discard()
        for event in self.free[depth:]:
            self.stream.wait_event(event)
        del self.values[depth:], self.slots[depth:], self.free[depth:], self.ready[depth:]
        self.depth, self.cursor = depth, 0

    def trim_prefetch_on_oom(self):
        if self.retries is None:
            self._oom_trim_requested = False
            return
        # An OOM handler may run inside a recursive forward. Let the owner
        # record free before trimming, without waiting on its own host lock.
        self._oom_trim_requested = True
        if self.lock.acquire(blocking=False):
            try:
                if self.retries is not None:
                    self.trim(1)
                    self.retries = None
                self._oom_trim_requested = False
            finally:
                self.lock.release()

    def _release_lock(self):
        self.lock.release()
        if self._oom_trim_requested:
            self.trim_prefetch_on_oom()

    def finish_step(self):
        if not self.lock.acquire(blocking=False):
            return
        try:
            self.discard()
            if self.retries is not None:
                retries = torch.cuda.memory_stats(self.device).get("num_alloc_retries", self.retries)
                if retries > self.retries:
                    # The allocator had to flush its cache and retry under live
                    # training pressure. Give the speculative slot back permanently.
                    self.trim(1)
                    self.retries = None
                else:
                    self.retries = retries
        finally:
            self._release_lock()


def _configure_transfers(manager, layers, mode):
    packed = [layer for layer in layers if getattr(layer, "packed", None) is not None
              and layer.backward_transfer]
    if packed:
        stream = manager.state["transfer_stream"]
        size = max(layer.packed.nbytes for layer in packed)
        slots = []
        with torch.cuda.stream(stream):
            # One demand and one lookahead can be live. Both directions use the
            # same slots, including during interleaved checkpoint replay.
            predict = mode != "0" and sum(any(t.nbytes >= PREFETCH_MIN_BYTES for t in layer.sources(True))
                                           for layer in packed) > 1
            retries = None
            for index in range(2 if predict else 1):
                if index == 1 and mode == "auto":
                    retries = torch.cuda.memory_stats(manager.process_device).get("num_alloc_retries", 0)
                try:
                    slots.append(torch.empty(size, dtype=torch.uint8, device=manager.process_device))
                except torch.OutOfMemoryError:
                    warnings.warn(f"Offload staging reserved {len(slots)} slots of {size} bytes; "
                                  "using demand transfers for packed weights", RuntimeWarning)
                    break
        if slots:
            pool = manager.slab_ring = _SlabRing(slots, stream, manager.process_device, retries)
            manager.state["slab_rings"].add(pool)
            for layer in packed:
                layer.slab_ring = layer.forward_ring = layer.backward_ring = pool
                layer.stage_forward = layer.stage_backward = pool.demand
            if len(slots) == 2:
                _bind_lookahead(packed)
    # Auto only predicts transfers with guaranteed storage. Explicit 1 also
    # enables the existing dynamic lookahead for the other layers.
    if mode == "1":
        packed_set = set(packed)
        _bind_lookahead([layer for layer in layers if layer not in packed_set])


class _AheadEntry:
    """Attach-time index into a flat forward or reverse plan of large frozen transfers."""

    __slots__ = ("plan", "index", "copy", "sources", "tensors", "versions", "enabled", "slab")

    def __init__(self, plan, layer, sources):
        self.plan = plan
        self.index = len(plan)
        self.slab = getattr(layer, "packed", None)
        self.copy = layer.materialize if self.slab is None else layer.copy_slab
        # Detached aliases retain the bound storage even if a registration's .data
        # is replaced. In-place writes share their version counters.
        self.sources = ((self.slab,) if self.slab is not None else
                        tuple(t.detach() if t is not None else None for t in sources))
        self.tensors = tuple(t for t in self.sources if t is not None)
        self.versions = ()
        self.enabled = True

    def retire(self):
        self.enabled = False
        self.slab = None
        self.sources = self.tensors = ()

    def matches(self, live):
        # Only a predicted large frozen layer pays this guard. Checkpoint-saved
        # aliases may be different Python objects over exactly the same storage.
        if self.slab is not None:
            return live[0] is self.slab and self.slab._version == self.versions
        if len(live) != len(self.sources):
            self.retire()
            return False
        for actual, bound in zip(live, self.sources):
            if actual is None or bound is None:
                if actual is bound:
                    continue
            elif (not actual.requires_grad and actual.data_ptr() == bound.data_ptr()
                  and actual.dtype == bound.dtype and actual.shape == bound.shape and actual.is_contiguous()):
                continue
            self.retire()
            return False
        return all(t._version == v for t, v in zip(self.tensors, self.versions))


def _bind_lookahead(layers):
    # Registration order is a hint. Branches, skipped layers and replay can evict
    # any prediction. Neither a root hook nor a graph-task callback is required.
    for backward in (False, True):
        plan = []
        for layer in (reversed(layers) if backward else layers):
            if backward and not layer.backward_transfer:
                continue
            sources = layer.sources(backward)
            weights = sources if backward else sources[:-1]
            if not any(t is not None and t.nbytes >= PREFETCH_MIN_BYTES for t in weights):
                continue
            if any(t is not None and (type(t) not in (torch.Tensor, nn.Parameter) or t.requires_grad
                   or t.device.type != "cpu" or not t.is_contiguous() or torch.is_inference(t)
                   or not t.is_pinned()) for t in sources):
                continue
            entry = _AheadEntry(plan, layer, sources)
            if backward:
                layer.ahead_backward = entry
                layer.stage_backward = partial(layer.backward_ring.lookahead, entry=entry)
            else:
                layer.ahead_forward = entry
                layer.stage_forward = partial(layer.forward_ring.lookahead, entry=entry)
            plan.append(entry)
        plan.append(None)  # no prediction across the end of a pass


def _dense_slot(state, device, layer, dtype, weight, bias, backward, compute):
    sources = (weight,) if backward else (weight, bias)
    if layer is not None:
        stage = layer.stage_backward if backward else layer.stage_forward
        return stage(layer.materialize, sources, dtype, backward, compute)
    # Also support direct calls to the bouncing autograd Functions.
    def copy(tensors, dt, bwd):
        return _dense_values(tensors, dt, bwd, device)

    ring = state["backward" if backward else "forward"]
    return ring.demand(copy, sources, dtype, backward, compute)


def _dense_values(sources, dtype, backward, device):
    weight = _linear_weight(sources[0], device, dtype)
    if backward:
        return (weight,)
    bias = sources[1]
    return weight, bias.to(device, non_blocking=True) if bias is not None else None


def _match_param_layout(grad, param):
    """A grad whose strides or dtype differ from its param's (conv2d_weight can return channels_last) is not adopted
    as .grad by autograd: it is cast or copied on the host as soon as backward returns, before the async D2H below
    has landed. Give it the param's layout on the device first (empty_like keeps a dense param's strides and falls
    back to contiguous otherwise, as autograd's own layout contract does), so the CPU tensor is adopted as is."""
    if grad is None or (grad.stride() == param.stride() and grad.dtype == param.dtype):
        return grad
    return torch.empty_like(param, device=grad.device).copy_(grad)


def _reads_grad_on_return(param):
    """Grad hooks run on the autograd engine thread as soon as backward returns, before sync_grad_transfers(). Fused
    optimizers (Automagic 3/4 with fused=True, the default; adafactor and adam8bit stochastic accumulation) step
    inside a post-accumulate hook, so the staged copy must have landed before we return it."""
    return param is not None and bool(
        getattr(param, "_post_accumulate_grad_hooks", None) or getattr(param, "_backward_hooks", None)
    )


def _stage_grads_to_cpu(state, idx, grad_w_gpu, grad_b_gpu, weight_param, bias_param, compute):
    """Copy freshly-computed device grads (in staging slot idx) to CPU on the
    grad stream, overlapping the next H2D. Returns (grad_w_cpu, grad_b_cpu).

    The returned tensors are pinned-memory destinations of an ASYNC copy: their
    contents are undefined until the grad stream reaches grad_xfer_done. GPU
    consumers are ordered by that event; host consumers must join it first —
    the optimizer/clip path does so via sync_grad_transfers(). The one host
    read we can't defer is grad accumulation: when the param already holds a
    .grad, AccumulateGrad does `grad += returned` on the engine thread the
    moment backward returns, so block here until the copy has landed.

    weight_param/bias_param must be the Parameters themselves (ctx.params), not
    ctx.saved_tensors: under gradient checkpointing the unpacked saved tensor is
    a recomputed alias whose .grad is always None, which skipped this sync and
    let every accumulated micro-batch add a half-copied buffer.

    The staged grads take the param's strides and dtype first (_match_param_layout): otherwise autograd copies or
    casts the returned tensor on the host straight away, which on the first micro-batch (no .grad yet, so no sync
    here) read the pinned buffer before the copy landed. Adoption without a host read also assumes an ordinary
    backward (no create_graph). A param with grad hooks is synchronized here too (_reads_grad_on_return): its
    hooks read .grad before any caller could join the grad stream."""
    gs = state["transfer_grad_stream"]
    if grad_w_gpu is not None:
        grad_w_gpu = _match_param_layout(grad_w_gpu, weight_param)
    if grad_b_gpu is not None:
        grad_b_gpu = _match_param_layout(grad_b_gpu, bias_param)
    ready = torch.cuda.Event() if idx is None else state["grad_compute_done"][idx]
    done = torch.cuda.Event() if idx is None else state["grad_xfer_done"][idx]
    ready.record(compute)  # on the compute stream
    grad_w_cpu = grad_b_cpu = None
    with torch.cuda.stream(gs):
        gs.wait_event(ready)
        if grad_w_gpu is not None:
            grad_w_gpu.record_stream(gs)
            grad_w_cpu = grad_w_gpu.to("cpu", non_blocking=True)
        if grad_b_gpu is not None:
            grad_b_gpu.record_stream(gs)
            grad_b_cpu = grad_b_gpu.to("cpu", non_blocking=True)
        done.record(gs)
    if (grad_w_cpu is not None and (weight_param.grad is not None or _reads_grad_on_return(weight_param))) or (
        grad_b_cpu is not None and (bias_param.grad is not None or _reads_grad_on_return(bias_param))
    ):
        done.synchronize()
    return grad_w_cpu, grad_b_cpu


def sync_grad_transfers():
    """Host-join every device's grad D2H stream.

    Staged weight/bias grads of memory-managed layers are async copies into
    pinned CPU tensors; nothing else orders those copies against the host.
    Call this after backward and before anything on the CPU reads .grad of a
    memory-managed parameter (grad clipping, optimizer step). No-op when no
    offloading is active."""
    for state in _DEVICE_STATE.values():
        if "forward" in state:
            state["forward"].discard()
            state["backward"].discard()
            for pool in state.get("slab_rings", ()):
                pool.finish_step()
        stream = state.get("transfer_grad_stream")
        if stream is not None:
            stream.synchronize()


def trim_active_prefetch_on_oom():
    """Trim adaptive staging across attached managers during OOM recovery."""
    for state in tuple(_DEVICE_STATE.values()):
        for pool in tuple(state.get("slab_rings", ())):
            pool.trim_prefetch_on_oom()


# (ADD) detect torchao wrapper tensors
def _is_ao_quantized_tensor(t: Optional[torch.Tensor]) -> bool:
    if t is None:
        return False
    try:
        if has_torch_function_unary(t):
            return t.__class__.__module__.startswith("torchao.")
    except Exception:
        pass
    for attr in (
        "_scale",
        "_scales",
        "_zero_point",
        "_zp",
        "_block_size",
        "_group_size",
        "_pack_dim",
    ):
        if hasattr(t, attr):
            return True
    return False


def _is_quantized_tensor(t: Optional[torch.Tensor]) -> bool:
    if t is None:
        return False
    # torch quantized tensors
    try:
        if torch.is_quantized(t):  # type: ignore[attr-defined]
            return True
    except Exception:
        pass
    # (ADD) torchao quantized wrappers
    if _is_ao_quantized_tensor(t):
        return True
    # packed/int formats (weight-only)
    return not t.dtype.is_floating_point


def _pin_inner_tensors(t: torch.Tensor) -> None:
    """Pin the leaf storage of a tensor-subclass (e.g. torchao float8) in place.

    Quantized wrappers can't be pin_memory()'d directly, but they expose their
    real data as inner tensors via __tensor_flatten__. Pinning those lets the
    per-layer H2D bounce run async and overlap with compute instead of blocking.
    """
    try:
        names, _ = t.__tensor_flatten__()
    except Exception:
        return
    for name in names:
        inner = getattr(t, name, None)
        if inner is None:
            continue
        if hasattr(inner, "__tensor_flatten__"):
            _pin_inner_tensors(inner)  # recurse: AQT -> tensor_impl -> data/scale
        elif (
            isinstance(inner, torch.Tensor)
            and inner.device.type == "cpu"
            and not inner.is_pinned()
        ):
            setattr(t, name, _pin_leaf(inner))


def _pin_leaf(t):
    if t.is_pinned() or not t.numel():
        return t
    try:
        return t.pin_memory()
    except RuntimeError as exc:
        warnings.warn(f"Layer offloading is using pageable CPU storage: {exc}", RuntimeWarning)
        return t


def _pinned_ostris_source(t):
    """An Ostris DMA must either have a pinned source or surface the allocation error."""
    if t.device.type != "cpu":
        t = t.to("cpu")
    if t.numel() and not t.is_pinned():
        t = t.pin_memory()
        if not t.is_pinned():
            raise RuntimeError("Ostris H2D staging requires pinned CPU memory")
    return t


def _ensure_cpu_pinned(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is None:
        return None
    if t.device.type != "cpu":
        t = t.to("cpu")
    if torch.cuda.is_available():
        if hasattr(t, "__tensor_flatten__"):
            _pin_inner_tensors(t)
        else:
            # Packed int8/uint8 codes are ordinary pinnable storage too.
            t = _pin_leaf(t)
    return t


def _storage_device(t: torch.Tensor) -> torch.device:
    """Device of a tensor's actual storage. A wrapper subclass (torchao) can report one
    device on the outside while its inner tensors sit elsewhere (a `.data =` move updates
    only the outer metadata), so walk __tensor_flatten__ down to the leaves."""
    try:
        names, _ = t.__tensor_flatten__()
    except Exception:
        return t.device
    for name in names:
        inner = getattr(t, name, None)
        if isinstance(inner, torch.Tensor):
            return _storage_device(inner)
    return t.device


def _move_own_param(module: nn.Module, name: str, param: nn.Parameter, device) -> None:
    """Move one of ``module``'s direct parameters to ``device``. Plain tensors go through
    `.data =`; quantized tensor subclasses (torchao AffineQuantizedTensor) get the whole
    Parameter replaced -- `.data =` on them moves only the outer metadata, leaving the
    inner storage behind (same reason _move_params_to_cpu_and_pin replaces them)."""
    with torch.no_grad():
        moved = param.data.to(device)
        if _is_quantized_tensor(param.data):
            setattr(module, name, nn.Parameter(moved, requires_grad=param.requires_grad))
        else:
            param.data = moved


def _move_params_to_cpu_and_pin(module: nn.Module):
    """Force parameters to CPU (+pinned) so we can 'bounce' them per forward/backward."""
    with torch.no_grad():
        for name in ("weight", "bias"):
            param = getattr(module, name, None)
            if not isinstance(param, nn.Parameter):
                continue
            cpu_data = _ensure_cpu_pinned(param.data).detach()
            if _is_quantized_tensor(param.data):
                # Tensor-subclass weights (e.g. torchao float8 AffineQuantizedTensor)
                # ignore `param.data = ...`: the wrapper reports CPU but its inner
                # storage stays on the GPU, so the weight never actually offloads.
                # Replace the whole Parameter so the device move sticks.
                setattr(
                    module,
                    name,
                    nn.Parameter(cpu_data, requires_grad=param.requires_grad),
                )
            else:
                param.data = cpu_data


# ==========================
# Autograd functions (CUDA)
# ==========================


class _BouncingLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight_cpu, bias_cpu, device: torch.device, layer=None):
        # choose compute dtype to match activations
        target_dtype = _compute_dtype(x)
        ctx.layer = layer

        if device.type != "cuda":
            out = F.linear(
                x.to("cpu"),
                _linear_weight(weight_cpu, torch.device("cpu"), target_dtype),
                bias_cpu,
            )
            # same frozen-base rule as the CUDA branch below: x is only read for grad_weight
            need_w = getattr(weight_cpu, "requires_grad", False) and weight_cpu.dtype.is_floating_point
            ctx.save_for_backward(x.to("cpu") if need_w else None, weight_cpu, bias_cpu)
            ctx.device = torch.device("cpu")
            return out.to(x.device)

        if x.device != device:
            # a pipeline that derives its execution device from the module's
            # (fully offloaded -> "cpu") parameters can feed cpu activations;
            # compute happens on the staged device and the output stays there
            x = x.to(device, non_blocking=True)

        state = layer.state if layer is not None else _get_device_state(device)
        # the guard makes current_stream() (used by the staging helpers' event
        # waits/records) resolve to the process device; without it they hit
        # device 0's streams when training on another gpu and nothing orders
        # the H2D against the compute
        with torch.cuda.device(device):
            with _dense_slot(state, device, layer, target_dtype, weight_cpu, bias_cpu,
                             False, torch.cuda.current_stream()) as (_, (w_gpu, b_gpu)):
                out = F.linear(x, w_gpu, b_gpu)

        # x is read in backward only for grad_weight, which a frozen or quantized base skips (backward's need_w);
        # saving it anyway kept every frozen base input alive until its backward, as native linear does not.
        # Same predicate in the forward and the checkpoint recompute, so the saved-tensor count stays consistent.
        need_w = getattr(weight_cpu, "requires_grad", False) and weight_cpu.dtype.is_floating_point
        ctx.save_for_backward(x if need_w else None, weight_cpu, bias_cpu)
        # the Parameters themselves, for the .grad check in _stage_grads_to_cpu
        # (saved_tensors may be checkpoint-recomputed aliases)
        ctx.params = (weight_cpu, bias_cpu)
        ctx.device = device
        ctx.target_dtype = target_dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight_cpu, bias_cpu = ctx.saved_tensors
        device = ctx.device
        target_dtype = getattr(ctx, "target_dtype", grad_out.dtype)

        if device.type != "cuda":
            go_cpu = grad_out.to("cpu")
            x_cpu = x.to("cpu") if x is not None else None
            w_mat = (
                weight_cpu.dequantize()
                if _is_quantized_tensor(weight_cpu)
                else weight_cpu
            )
            if w_mat.dtype != target_dtype and target_dtype in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                w_mat = w_mat.to(target_dtype)
            # explicit casts: under autocast the forward ran in bf16 but backward runs without it, so grad_out,
            # x and the float weight can differ in dtype (no-ops when nothing is autocast)
            grad_input = go_cpu.to(w_mat.dtype) @ w_mat
            grad_weight = (
                go_cpu.flatten(0, -2).T @ x_cpu.to(go_cpu.dtype).flatten(0, -2)
                if getattr(weight_cpu, "requires_grad", False)
                and weight_cpu.dtype.is_floating_point
                else None
            )
            grad_bias = (
                go_cpu.sum(dim=tuple(range(go_cpu.ndim - 1)))
                if (bias_cpu is not None and getattr(bias_cpu, "requires_grad", False))
                else None
            )
            return (grad_input.to(grad_out.device), grad_weight, grad_bias, None, None)[:len(ctx.needs_input_grad)]

        state = ctx.layer.state if ctx.layer is not None else _get_device_state(device)

        compute = torch.cuda.current_stream(device)
        with torch.cuda.device(device), _dense_slot(
            state, device, ctx.layer, target_dtype, weight_cpu, None, True, compute
        ) as (idx, (w_bwd,)):
            # grad wrt input (GPU). Explicit casts: under autocast the forward computed in bf16 (grad_out is bf16) while
            # backward runs without autocast and the float path stages the weight uncast, so grad_out, w_bwd and x can
            # differ in dtype. Every cast is a no-op when nothing is autocast.
            go = grad_out.to(dtype=target_dtype)
            grad_input = go @ w_bwd.to(go.dtype)

            # compute grads if float masters exist (frozen/quantized bases skip this)
            grad_weight = None
            grad_bias = None
            need_w = (
                getattr(weight_cpu, "requires_grad", False)
                and weight_cpu.dtype.is_floating_point
            )
            need_b = bias_cpu is not None and getattr(bias_cpu, "requires_grad", False)
            if need_w or need_b:
                if idx is not None:
                    compute.wait_event(state["grad_xfer_done"][idx])
                w_grad_gpu = b_grad_gpu = None
                if need_w:
                    w_grad_gpu = grad_out.flatten(0, -2).T @ x.flatten(0, -2).to(grad_out.dtype)
                if need_b:
                    b_grad_gpu = grad_out.sum(dim=tuple(range(grad_out.ndim - 1)))
                grad_weight, grad_bias = _stage_grads_to_cpu(
                    state, idx, w_grad_gpu, b_grad_gpu, *ctx.params, compute
                )

        return (grad_input.to(dtype=grad_out.dtype), grad_weight, grad_bias, None, None)[:len(ctx.needs_input_grad)]


class _BouncingConv2dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight_cpu,
        bias_cpu,
        device: torch.device,
        stride: Tuple[int, int],
        padding: Tuple[int, int],
        dilation: Tuple[int, int],
        groups: int,
        layer=None,
    ):
        target_dtype = _compute_dtype(x)
        ctx.layer = layer

        if device.type != "cuda":
            out = F.conv2d(
                x.to("cpu"),
                _linear_weight(weight_cpu, torch.device("cpu"), target_dtype),
                bias_cpu,
                stride,
                padding,
                dilation,
                groups,
            )
            # frozen-base rule and x_shape as in the CUDA branch below
            need_w = getattr(weight_cpu, "requires_grad", False) and weight_cpu.dtype.is_floating_point
            ctx.x_shape = x.shape
            ctx.save_for_backward(x.to("cpu") if need_w else None, weight_cpu, bias_cpu)
            ctx.meta = ("cpu", stride, padding, dilation, groups, target_dtype)
            return out.to(x.device)

        if x.device != device:
            # cpu activations from a fully-offloaded pipeline: see
            # _BouncingLinearFn.forward
            x = x.to(device, non_blocking=True)

        state = layer.state if layer is not None else _get_device_state(device)
        # device guard: see _BouncingLinearFn.forward
        with torch.cuda.device(device):
            with _dense_slot(state, device, layer, target_dtype, weight_cpu, bias_cpu,
                             False, torch.cuda.current_stream()) as (_, (w_gpu, b_gpu)):
                out = F.conv2d(x, w_gpu, b_gpu, stride, padding, dilation, groups)

        # frozen/quantized bases never read x in backward: see _BouncingLinearFn.forward (conv2d_input needs only
        # its shape)
        need_w = getattr(weight_cpu, "requires_grad", False) and weight_cpu.dtype.is_floating_point
        ctx.x_shape = x.shape
        ctx.save_for_backward(x if need_w else None, weight_cpu, bias_cpu)
        ctx.params = (weight_cpu, bias_cpu)  # see _BouncingLinearFn.forward
        ctx.meta = (device, stride, padding, dilation, groups, target_dtype)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight_cpu, bias_cpu = ctx.saved_tensors
        device, stride, padding, dilation, groups, target_dtype = ctx.meta

        if (
            isinstance(device, torch.device) and device.type != "cuda"
        ) or device == "cpu":
            go = grad_out.to("cpu")
            x_cpu = x.to("cpu") if x is not None else None
            w_cpu = (
                weight_cpu.dequantize()
                if _is_quantized_tensor(weight_cpu)
                else weight_cpu
            )
            if w_cpu.dtype != target_dtype and target_dtype in (
                torch.bfloat16,
                torch.float16,
                torch.float32,
            ):
                w_cpu = w_cpu.to(target_dtype)
            from torch.nn.grad import conv2d_input, conv2d_weight  # type: ignore

            # explicit casts, see _BouncingLinearFn.backward (autocast does not cover convolution_backward)
            grad_input = conv2d_input(
                ctx.x_shape,
                w_cpu,
                go.to(w_cpu.dtype),
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )
            grad_weight = (
                conv2d_weight(
                    x_cpu.to(go.dtype),
                    w_cpu.shape,
                    go,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                if getattr(weight_cpu, "requires_grad", False)
                and weight_cpu.dtype.is_floating_point
                else None
            )
            grad_bias = (
                go.sum(dim=(0, 2, 3))
                if (bias_cpu is not None and getattr(bias_cpu, "requires_grad", False))
                else None
            )
            return (
                grad_input.to(grad_out.device),
                grad_weight,
                grad_bias,
                None,
                None,
                None,
                None,
                None,
                None,
            )[:len(ctx.needs_input_grad)]

        state = ctx.layer.state if ctx.layer is not None else _get_device_state(device)

        compute = torch.cuda.current_stream(device)
        with torch.cuda.device(device), _dense_slot(
            state, device, ctx.layer, target_dtype, weight_cpu, None, True, compute
        ) as (idx, (w_bwd,)):
            from torch.nn.grad import conv2d_input, conv2d_weight  # type: ignore

            # explicit casts, see _BouncingLinearFn.backward (autocast does not cover convolution_backward)
            go = grad_out.to(dtype=target_dtype)
            grad_input = conv2d_input(
                ctx.x_shape,
                w_bwd.to(go.dtype),
                go,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            )

            # Compute heavy grads on GPU into staging buffers (frozen bases skip this)
            grad_weight = None
            grad_bias = None
            need_w = (
                getattr(weight_cpu, "requires_grad", False)
                and weight_cpu.dtype.is_floating_point
            )
            need_b = bias_cpu is not None and getattr(bias_cpu, "requires_grad", False)
            if need_w or need_b:
                if idx is not None:
                    compute.wait_event(state["grad_xfer_done"][idx])
                w_grad_gpu = b_grad_gpu = None
                if need_w:
                    w_grad_gpu = conv2d_weight(
                        x.to(grad_out.dtype),
                        weight_cpu.shape,
                        grad_out,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                    )
                if need_b:
                    b_grad_gpu = grad_out.sum(dim=(0, 2, 3))
                grad_weight, grad_bias = _stage_grads_to_cpu(
                    state, idx, w_grad_gpu, b_grad_gpu, *ctx.params, compute
                )

        return (
            grad_input.to(dtype=grad_out.dtype),
            grad_weight,
            grad_bias,
            None,
            None,
            None,
            None,
            None,
            None,
        )[:len(ctx.needs_input_grad)]


class BaseLayerMemoryManager:
    backward_transfer = True

    def __init__(
        self,
        module: nn.Module,
        manager: "MemoryManager",
    ):
        self.module: nn.Module = module
        self.manager: "MemoryManager" = manager

        self.state = manager.state
        self.forward_ring = self.state["forward"] if self.state else None
        self.backward_ring = self.state["backward"] if self.state else None
        self.ahead_forward = self.ahead_backward = None
        self.stage_forward = self.forward_ring.demand if self.state else None
        self.stage_backward = self.backward_ring.demand if self.state else None

    def sources(self, backward):
        if backward:
            return (self.module.weight,)
        return self.module.weight, self.module.bias

    def materialize(self, sources, dtype, backward):
        return _dense_values(sources, dtype, backward, self.manager.process_device)

    @classmethod
    def attach(cls, module: nn.Module, manager: "MemoryManager"):
        if hasattr(module, "_layer_memory_manager"):
            return
        module._layer_memory_manager = cls(module, manager)

        # mark parameters as memory managed
        for param in module.parameters(recurse=False):
            param._is_memory_managed = True


class EmbeddingLayerMemoryManager(BaseLayerMemoryManager):
    """Offloads a (large, frozen) nn.Embedding by keeping the weight on cpu
    and doing the row gather THERE: instead of staging a multi-GB vocab table
    to the gpu, only the looked-up rows (tokens x dim, ~KBs) cross the bus.
    Lookups happen once per prompt, so the cpu gather is free."""

    def __init__(self, module: nn.Module, manager: "MemoryManager"):
        super().__init__(module, manager)

        # cpu-resident weight; no pinning — the weight never crosses the bus
        module.weight.data = module.weight.data.to("cpu")
        # subclass buffers (gemma's embed_scale) must join the cpu-side math
        for buf_name, buf in module._buffers.items():
            if buf is not None:
                module._buffers[buf_name] = buf.to("cpu")

        self._original_forward = module.forward

        def _mm_forward(input_ids, *args, **kwargs):
            if args or kwargs:
                return self._original_forward(input_ids, *args, **kwargs)
            out_device = (
                input_ids.device
                if input_ids.device.type == "cuda"
                else self.manager.process_device
            )
            # the original forward preserves subclass behavior (scaled word
            # embeddings multiply by embed_scale; raw F.embedding would not)
            out = self._original_forward(input_ids.to("cpu"))
            return out.to(out_device, non_blocking=True)

        module.forward = _mm_forward


class LinearLayerMemoryManager(BaseLayerMemoryManager):
    def __init__(
        self,
        module: nn.Module,
        manager: "MemoryManager",
    ):
        super().__init__(module, manager)

        # 1) Move params to CPU + pin memory for fast H2D
        _move_params_to_cpu_and_pin(self.module)

        # 2) Hijack forward
        if hasattr(self.module, "ara_lora_ref"):
            # ARA, we need to replace the lora forward
            self._original_forward = getattr(self.module.ara_lora_ref(), "org_forward")
        else:
            self._original_forward = getattr(self.module, "forward")

        def _mm_forward(x, *args, **kwargs):
            # ensure we only use expected signature (Linear: x)
            if args or kwargs:
                # fall back to original if a custom signature is used
                return self._original_forward(x, *args, **kwargs)

            weight_cpu = self.module.weight
            bias_cpu = getattr(self.module, "bias", None)
            device = self.manager.process_device

            # NOTE: do NOT move params to device here; autograd fn streams & bounces them
            return _BouncingLinearFn.apply(x, weight_cpu, bias_cpu, device, self)

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward
        
        self.module._memory_management_device = self.manager.process_device


class _BouncingFP8Fn(torch.autograd.Function):
    """Use the native dynamic-FP8 forward and VJP, staging its two saved CPU tensors together."""

    @staticmethod
    def forward(ctx, x, host_bias, staged_bias, weight, scale, host_weight, host_scale, layer):
        from toolkit.util.dynamic_fp8_quant import _frozen_fp8_linear
        if x.dtype != torch.float64 and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        ctx.layer, ctx.dtype = layer, x.dtype
        ctx.bias_device = host_bias.device if host_bias is not None else None
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(
                host_weight if host_weight is not None else weight,
                host_scale if host_scale is not None else scale,
            )
        return _frozen_fp8_linear(x, weight, scale, staged_bias, None, None)

    @staticmethod
    def backward(ctx, grad):
        from toolkit.util.dynamic_fp8_quant import _frozen_fp8_dx
        dx = db = None
        if ctx.needs_input_grad[0] and torch.is_grad_enabled():
            # A differentiable VJP saves these inputs for double backward.
            dx = _frozen_fp8_dx(grad, *ctx.saved_tensors)
        elif ctx.needs_input_grad[0]:
            layer = ctx.layer
            with torch.cuda.device(layer.manager.process_device), layer.stage(
                ctx.saved_tensors, ctx.dtype, True, torch.cuda.current_stream(), reusable=True
            ) as (staged, _):
                dx = _frozen_fp8_dx(grad, *staged)
        if ctx.needs_input_grad[1]:
            db = grad.sum_to_size(grad.shape[-1]).to(ctx.bias_device)
        return dx, db, None, None, None, None, None, None


class _BouncingConvRot8Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, host_bias, staged_bias, weight, scale, host_weight, host_scale, layer):
        from toolkit.util.convrot_quant import _int8_linear_ste_op
        ctx.layer = layer
        ctx.rot = layer.module.cr8_rot_size
        ctx.bias_device = host_bias.device if host_bias is not None else None
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(host_weight, host_scale)
        return _int8_linear_ste_op(x, weight, scale, staged_bias, layer.module.ostris_quantizer.act_qmax,
                                   str(x.dtype).split(".")[-1], rot=ctx.rot)

    @staticmethod
    def backward(ctx, grad):
        from toolkit.util.convrot_quant import _int8_dx_op
        dx = db = None
        if ctx.needs_input_grad[0]:
            if torch.is_grad_enabled():
                dx = _int8_dx_op(grad, *ctx.saved_tensors, True, ctx.rot)
            else:
                layer = ctx.layer
                with torch.cuda.device(layer.manager.process_device), layer.stage(
                    ctx.saved_tensors, grad.dtype, True, torch.cuda.current_stream(), reusable=True
                ) as (staged, _):
                    dx = _int8_dx_op(grad, *staged, True, ctx.rot)
        if ctx.needs_input_grad[1]:
            db = grad.sum(0).to(ctx.bias_device)
        return dx, db, None, None, None, None, None, None


class OstrisLinearLayerMemoryManager(BaseLayerMemoryManager):
    """Offload manager for OstrisLinear (custom-quantized) layers.

    The generic linear bounce is wrong for these: module.weight is a property that
    fully dequantizes on access, so bouncing it ships a full-precision weight over
    PCIe every forward and bypasses the quantizer's hardware kernels. Instead this
    keeps the (much smaller) quantized buffers pinned on CPU, stages them H2D into
    the same forward ring the float path uses, swaps them onto the module, and runs
    the quantizer's own forward on device — so fp4/int8 GEMM paths and the STE
    training path work unchanged under offloading. Buffers are read live off the
    module each forward (not cached) so requantize_ during merge/reset stays valid.
    """

    def __init__(
        self,
        module: nn.Module,
        manager: "MemoryManager",
    ):
        super().__init__(module, manager)

        # Allocate packed pinned storage directly, avoiding a second full set of
        # individually pinned weights in the host caching allocator.
        self.packed = None
        self.slab_ring = None
        if module in manager.packable:
            self.pack()
        if self.packed is None:
            pin = _pinned_ostris_source if manager.process_device.type == "cuda" else _ensure_cpu_pinned
            with torch.no_grad():
                for name, buf in module._buffers.items():
                    if buf is not None:
                        module._buffers[name] = pin(buf)
                bias = module._parameters.get("bias")
                if bias is not None:
                    bias.data = pin(bias.data).detach()

        # 2) Hijack forward
        if hasattr(self.module, "ara_lora_ref"):
            # ARA, we need to replace the lora forward
            self._original_forward = getattr(self.module.ara_lora_ref(), "org_forward")
        else:
            self._original_forward = getattr(self.module, "forward")

        from toolkit.util.ostris_quant import OstrisLinear
        self.native_quant = (getattr(module.ostris_quantizer, "qtype", None)
                             if getattr(self._original_forward, "__func__", None) is OstrisLinear.forward else None)

        buffer_lock = RLock()
        host_state = None

        @contextmanager
        def swap(buffers, bias_data):
            old_buffers = {name: module._buffers[name] for name in buffers}
            old_bias = module.bias.data if bias_data is not None else None
            try:
                module._buffers.update(buffers)
                if bias_data is not None:
                    module.bias.data = bias_data
                yield old_buffers, old_bias
            finally:
                module._buffers.update(old_buffers)
                if old_bias is not None:
                    module.bias.data = old_bias

        def _mm_forward(x, *args, **kwargs):
            nonlocal host_state
            with buffer_lock:
                if host_state is None:
                    return forward_locked(x, *args, **kwargs)
                # A recursive forward on this thread can use a different CUDA
                # stream. Stage from the host masters again inside its scope.
                outer = host_state
                with swap(*outer):
                    host_state = None
                    del self.staged_cpu_buffers
                    try:
                        return forward_locked(x, *args, **kwargs)
                    finally:
                        host_state = outer
                        self.staged_cpu_buffers = outer[0]

        def forward_locked(x, *args, **kwargs):
            nonlocal host_state
            # ensure we only use expected signature (Linear: x)
            if args or kwargs:
                return self._original_forward(x, *args, **kwargs)

            module = self.module
            device = self.manager.process_device
            if device.type != "cuda":
                return self._original_forward(x)

            # Both native STEs save the host masters. Their forward slots
            # can be released as soon as this compute stream records free.
            if self.backward_transfer:
                weight, scale = self.sources(True)
                bias = module.bias
                if (weight.device.type == scale.device.type == "cpu"
                        and (bias is None or bias.device.type == "cpu")):
                    if x.device != device:
                        x = x.to(device, non_blocking=True)
                    fp8 = self.native_quant == "dynamic_fp8"
                    if fp8 or module.ostris_quantizer.uses_rotated_ste(x, x.numel() // module.in_features):
                        with torch.cuda.device(device), self.stage(
                            (weight, scale, bias), x.dtype, False, torch.cuda.current_stream(), reusable=True
                        ) as ((gpu_weight, gpu_scale, gpu_bias), _):
                            args = (bias, gpu_bias, gpu_weight, gpu_scale, weight, scale, self)
                            if fp8:
                                return _BouncingFP8Fn.apply(x, *args)
                            result = _BouncingConvRot8Fn.apply(x.reshape(-1, module.in_features), *args)
                            return result.reshape(*x.shape[:-1], module.out_features)

            cpu_bufs = {
                n: b
                for n, b in module._buffers.items()
                if b is not None and b.device.type == "cpu"
            }
            bias = module._parameters.get("bias", None)
            bias_cpu = bias if bias is not None and bias.device.type == "cpu" else None
            if not cpu_bufs and bias_cpu is None:
                # already resident on device
                return self._original_forward(x)

            if x.device != device:
                # cpu activations from a fully-offloaded pipeline: see
                # _BouncingLinearFn.forward
                x = x.to(device, non_blocking=True)

            sources = (*cpu_bufs.values(), bias if bias_cpu is not None else None)
            with torch.cuda.device(device):
                compute_stream = torch.cuda.current_stream()
                with self.stage(sources, x.dtype, False, compute_stream) as (staged, single_storage):
                    gpu_bufs = dict(zip(cpu_bufs, staged[:-1]))
                    gpu_bias = staged[-1]
                    # These buffers are allocated on the transfer stream but consumed
                    # on the compute stream. ConvRot's training operators also save the
                    # quantized buffers for their custom autograd backward, which can
                    # outlive the forward-only fwd_slot_free event below. Register the
                    # consuming stream so the caching allocator cannot recycle their
                    # storage while either forward or backward kernels still use it.
                    if single_storage:
                        staged[0].record_stream(compute_stream)
                    else:
                        for tensor in staged:
                            if tensor is not None:
                                tensor.record_stream(compute_stream)

                    # swap the quantized state onto the device, run the quantizer's own
                    # forward, then swap the pinned CPU state back
                    with swap(gpu_bufs, gpu_bias) as host_state:
                        self.staged_cpu_buffers = host_state[0]
                        try:
                            return self._original_forward(x)
                        finally:
                            del self.staged_cpu_buffers
                            host_state = None

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward

        self.module._memory_management_device = self.manager.process_device

    @property
    def backward_transfer(self):
        return self.native_quant in ("dynamic_fp8", "convrot8")

    def sources(self, backward):
        if backward:
            if self.module.ostris_quantizer.qtype == "convrot8":
                return self.module.cr8_qdata, self.module.cr8_scales
            return self.module.weight_fp8, self.module.weight_scale
        return (*(b for b in self.module._buffers.values() if b is not None and b.device.type == "cpu"),
                self.module.bias)

    def pack(self):
        """Re-home independent frozen contiguous buffers once, preserving their typed registrations."""
        module = self.module
        buffers = [(name, t) for name, t in module._buffers.items() if t is not None]
        bias = module.bias
        live = [t for _, t in buffers] + ([] if bias is None else [bias])
        if len(live) < 2 or any(t.requires_grad or not t.numel() or not t.is_contiguous() or
                                type(t) not in (torch.Tensor, nn.Parameter) for t in live):
            return
        offsets, end = [], 0
        for t in live:
            offset = (end + 255) // 256 * 256
            offsets.append(offset)
            end = offset + t.nbytes
        try:
            slab = torch.empty(end, dtype=torch.uint8, pin_memory=True)
        except RuntimeError as exc:
            warnings.warn(f"Could not pack offloaded buffers; using individual pinned copies: {exc}", RuntimeWarning)
            return
        if not slab.is_pinned():
            raise RuntimeError("Ostris packed staging requires pinned CPU memory")
        with torch.no_grad():
            if bias is not None:
                view = slab.narrow(0, offsets[-1], bias.nbytes).view(bias.dtype).view(bias.shape)
                view.copy_(bias)
                bias.data = view
                # Keep the Parameter object and use its version counter for the whole
                # slab. Writes through any registered view now invalidate one stamp.
                slab = bias.detach().reshape(-1).view(torch.uint8).as_strided((end,), (1,), 0)
            for (name, buf), offset in zip(buffers, offsets):
                view = slab.narrow(0, offset, buf.nbytes).view(buf.dtype).view(buf.shape)
                view.copy_(buf)
                module._buffers[name] = view
        self.packed = slab
        self.packed_forward = self.sources(False)
        if getattr(module.ostris_quantizer, "qtype", None) in ("dynamic_fp8", "convrot8"):
            self.packed_backward = self.sources(True)

    def copy_slab(self, sources, dtype, backward):
        return sources[0].to(self.manager.process_device, non_blocking=True)

    def _pin_replacement(self, t):
        # Requantization, a dtype change, or a load can install pageable storage.
        # Re-home an independent registration once. Keep externally supplied views
        # and shared registrations intact and stage those through a pinned copy.
        pinned = _pinned_ostris_source(t)
        if t._base is not None or not any(t is obj for obj in (*self.module._buffers.values(), self.module.bias)):
            return pinned
        storage = t.untyped_storage()
        if t.nbytes != storage.nbytes():
            return pinned
        for child in self.manager.module.modules():
            for other in (*child._buffers.values(), *child._parameters.values()):
                if (other is not t and type(other) in (torch.Tensor, nn.Parameter)
                        and other.layout == torch.strided and other.untyped_storage()._cdata == storage._cdata):
                    return pinned
        t.data = pinned
        return t

    def materialize(self, sources, dtype, backward):
        device = self.manager.process_device
        staged = []
        for t in sources:
            if t is not None:
                if not t.is_pinned():
                    t = self._pin_replacement(t)
                t = t.to(device, non_blocking=True)
            staged.append(t)
        return tuple(staged)

    @contextmanager
    def stage(self, sources, dtype, backward, compute, reusable=False):
        ring = self.backward_ring if backward else self.forward_ring
        entry = self.ahead_backward if backward else self.ahead_forward
        stage = self.stage_backward if backward else self.stage_forward
        slab = self.packed
        if slab is not None:
            storage = slab.untyped_storage()._cdata
            if all(t is None or (t.is_contiguous() and t.untyped_storage()._cdata == storage) for t in sources):
                bound = self.packed_backward if backward else self.packed_forward
                # Equivalent replacement views can still coalesce. Only known views
                # share the authoritative counter used by the speculative bulk copy.
                if entry is not None and not all(t is b for t, b in zip(sources, bound)):
                    stage = ring.demand
                pool = self.slab_ring
                if pool is None:
                    context = stage(self.copy_slab, (slab,), dtype, backward, compute)
                else:
                    context = pool.stage(stage, self.copy_slab, slab, dtype, backward, compute, reusable)
                with context as (_, gpu):
                    views = tuple(None if t is None else gpu.narrow(0, t.storage_offset() * t.element_size(),
                                  t.nbytes).view(t.dtype).view(t.shape) for t in sources)
                    yield views, True
                return
            if not backward:
                # Requantization or a dtype move installed a different allocation.
                self.packed = self.packed_forward = self.packed_backward = None
                for old in (self.ahead_forward, self.ahead_backward):
                    if old is not None:
                        old.retire()
                self.ahead_forward = self.ahead_backward = None
                self.slab_ring = None
                self.forward_ring, self.backward_ring = self.state["forward"], self.state["backward"]
                self.stage_forward = self.forward_ring.demand
                self.stage_backward = self.backward_ring.demand
            stage = self.state["backward" if backward else "forward"].demand
        with stage(self.materialize, sources, dtype, backward, compute) as (_, values):
            yield values, False


class ConvLayerMemoryManager(BaseLayerMemoryManager):
    def __init__(
        self,
        module: nn.Module,
        manager: "MemoryManager",
    ):
        super().__init__(module, manager)

        # 1) Move params to CPU + pin memory for fast H2D
        _move_params_to_cpu_and_pin(self.module)

        # Cache static conv attributes from the module
        stride = (
            self.module.stride
            if isinstance(self.module.stride, tuple)
            else (self.module.stride, self.module.stride)
        )
        padding = (
            self.module.padding
            if isinstance(self.module.padding, tuple)
            else (self.module.padding, self.module.padding)
        )
        dilation = (
            self.module.dilation
            if isinstance(self.module.dilation, tuple)
            else (self.module.dilation, self.module.dilation)
        )
        groups = self.module.groups

        # 2) Hijack forward
        if hasattr(self.module, "ara_lora_ref"):
            # ARA, we need to replace the lora forward
            self._original_forward = getattr(self.module.ara_lora_ref(), "org_forward")
        else:
            self._original_forward = getattr(self.module, "forward")

        def _mm_forward(x, *args, **kwargs):
            # Support the typical Conv2d(x) call; if user passes uncommon extras, fallback.
            if args or kwargs:
                return self._original_forward(x, *args, **kwargs)

            weight_cpu = self.module.weight
            bias_cpu = getattr(self.module, "bias", None)
            device = self.manager.process_device

            return _BouncingConv2dFn.apply(
                x, weight_cpu, bias_cpu, device, stride, padding, dilation, groups, self
            )

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward
        
        self.module._memory_management_device = self.manager.process_device
