"""
This code was heavily inspired by the work of Lodestone-Rock, pretty much all credit goes
to them. The original code can be found here:
https://github.com/lodestone-rock/RamTorch/blob/main/ramtorch/modules/linear.py

I simply modified it to work with a memory management model and with AI Toolkit's models
"""

import os
import warnings
import weakref
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import TYPE_CHECKING, Optional, Tuple
from torch.overrides import has_torch_function_unary  # (ADD) torchao detection

if TYPE_CHECKING:
    from .manager import MemoryManager

# --- Per-device global state registry ---
_DEVICE_STATE = {}
_ACTIVE_ORDER = ContextVar("offload_execution_order", default=None)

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
        d = max(2, PIPELINE_DEPTH)
        with torch.cuda.device(device):
            _DEVICE_STATE[device] = {
                "depth": d,
                # streams
                "transfer_stream": torch.cuda.Stream(device=device),
                "transfer_grad_stream": torch.cuda.Stream(device=device),
                # forward weight ring: slot_ready = H2D done, slot_free = compute
                # that consumed the slot done (so it can be overwritten).
                "w_buffers": [None] * d,
                "b_buffers": [None] * d,
                "fwd_slot_ready": [torch.cuda.Event() for _ in range(d)],
                "fwd_slot_free": [torch.cuda.Event() for _ in range(d)],
                "forward_clk": 0,
                # backward weight ring (re-fetch for grad-input).
                "w_bwd_buffers": [None] * d,
                "bwd_slot_ready": [torch.cuda.Event() for _ in range(d)],
                "bwd_slot_free": [torch.cuda.Event() for _ in range(d)],
                "backward_clk": 0,
                # backward grad-staging ring (device-side grads -> CPU).
                "w_grad_buffers": [None] * d,
                "b_grad_buffers": [None] * d,
                "grad_compute_done": [torch.cuda.Event() for _ in range(d)],
                "grad_xfer_done": [torch.cuda.Event() for _ in range(d)],
            }
    return _DEVICE_STATE[device]


# ---- ring-buffer staging helpers -----------------------------------------
#
# The original on-demand path waits on each slot independently. Lookahead
# has its own two slots and uses the same transfer stream.

def _stage_forward_weight(state, device, materialize, weight_cpu, bias_cpu):
    """H2D the next forward weight (+bias) into its ring slot; return (idx, w, b).
    Caller runs compute, then calls _release_forward_slot(state, idx)."""
    d = state["depth"]
    idx = state["forward_clk"]
    state["forward_clk"] = (idx + 1) % d
    ts = state["transfer_stream"]
    with torch.cuda.stream(ts):
        ts.wait_event(state["fwd_slot_free"][idx])
        state["w_buffers"][idx] = materialize(weight_cpu, device)
        state["b_buffers"][idx] = (
            bias_cpu.to(device, non_blocking=True) if bias_cpu is not None else None
        )
        state["fwd_slot_ready"][idx].record()
    torch.cuda.current_stream().wait_event(state["fwd_slot_ready"][idx])
    return idx, state["w_buffers"][idx], state["b_buffers"][idx]


def _release_forward_slot(state, idx):
    # Slot is reusable once the compute stream finishes the op that read it.
    state["fwd_slot_free"][idx].record()


def _stage_backward_weight(state, device, materialize, weight_cpu):
    """H2D the next backward weight into its ring slot; return (idx, w).
    Caller runs grad-input compute, then _release_backward_weight_slot."""
    d = state["depth"]
    idx = state["backward_clk"]
    state["backward_clk"] = (idx + 1) % d
    ts = state["transfer_stream"]
    with torch.cuda.stream(ts):
        ts.wait_event(state["bwd_slot_free"][idx])
        state["w_bwd_buffers"][idx] = materialize(weight_cpu)
        state["bwd_slot_ready"][idx].record()
    torch.cuda.current_stream().wait_event(state["bwd_slot_ready"][idx])
    return idx, state["w_bwd_buffers"][idx]


def _release_backward_weight_slot(state, idx):
    state["bwd_slot_free"][idx].record()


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


def _source_revision(t):
    if t is None:
        return None
    # Check physical storage as well as version: dtype moves and merges may
    # replace .data, including the inner leaves of packed torchao wrappers.
    if hasattr(t, "__tensor_flatten__"):
        names, _ = t.__tensor_flatten__()
        storage = tuple(_source_revision(getattr(t, name)) for name in names)
    else:
        storage = t.data_ptr()
    return (storage, t.shape, t.stride(), t.dtype,
            object() if torch.is_inference(t) else t._version)



class _PrefetchRing:
    """One outstanding prediction per device. Both directions share the same two slots."""

    def __init__(self, stream):
        self.stream = stream
        self.lock = RLock()
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.free = [torch.cuda.Event(), torch.cuda.Event()]
        self.payload = [None, None]
        self.next_slot = 0
        self.pending = None
        self.graph_task = None

    def cancel(self):
        if self.pending is not None:
            _, _, slot, sources = self.pending
            if any(t is not None and t.requires_grad for t in sources):
                # A discarded read has no downstream compute dependency. A CPU
                # optimizer may write its master as soon as this scope exits.
                self.ready[slot].synchronize()
            self.payload[slot] = None  # unused copy; allocated and freed on its own stream
            self.pending = None

    def reset(self):
        # Order allocator reuse on the allocating stream before dropping the
        # last ring reference. Neither root teardown nor OOM needs a host fence.
        with self.lock, torch.cuda.stream(self.stream):
            self.cancel()
            for idx, tensors in enumerate(self.payload):
                if tensors is not None:
                    self.stream.wait_event(self.free[idx])
                    self.payload[idx] = None

    def end_backward(self, task):
        if self.graph_task == task:
            self.reset()
            self.graph_task = None

    def track_backward(self):
        task = torch._C._current_graph_task_id()
        if task < 0 or self.graph_task == task:
            return
        self.graph_task = task

        def done():
            cleanup()

        # The engine drops callbacks without running them if a different node
        # raises. Release this graph's speculation on both exit paths.
        cleanup = weakref.finalize(done, self.end_backward, task)
        cleanup.atexit = False
        torch.autograd.Variable._execution_engine.queue_callback(done)

    def enqueue(self, layer, backward, sources, dtype, stream):
        idx = self.next_slot
        self.next_slot = 1 - idx
        with torch.cuda.stream(stream), torch.no_grad():
            stream.wait_event(self.free[idx])
            self.payload[idx] = None
            self.payload[idx] = layer.materialize(sources, dtype, backward)
            self.ready[idx].record()
        return idx

    @contextmanager
    def use(self, layer, backward, sources, dtype, following, state):
        self.track_backward()
        stream = state["transfer_stream"]
        request = (layer, backward, dtype)
        pending = self.pending
        if (pending is not None and pending[0] == request and
                pending[1] == tuple(_source_revision(t) for t in sources)):
            idx = pending[2]
            self.pending = None
        else:
            self.cancel()
            idx = self.enqueue(layer, backward, sources, dtype, stream)
        compute = torch.cuda.current_stream()
        compute.wait_event(self.ready[idx])
        try:
            if following is not None and (not backward or following[0].backward_transfer):
                other, other_dtype = following
                upcoming = other.sources(backward)
                try:
                    if not any(t is not None and (torch.is_inference(t) or _reads_grad_on_return(t))
                               for t in upcoming):
                        key = tuple(_source_revision(t) for t in upcoming)
                        slot = self.enqueue(other, backward, upcoming, other_dtype, stream)
                        self.pending = ((other, backward, other_dtype), key, slot, upcoming)
                except torch.OutOfMemoryError:
                    # Lookahead is optional. The real operation can stage on demand.
                    self.cancel()
            yield idx, self.payload[idx]
        except BaseException:
            self.cancel()
            raise
        finally:
            self.free[idx].record()


class _ExecutionOrder:
    """Only completed root calls teach the plan. Each autograd node owns its predecessor."""

    def __init__(self, module):
        self.device = module._memory_manager.process_device
        self.plans = {}
        self.successors = {}
        self.replay = {}
        self.hooks = (module.register_forward_pre_hook(self.begin, prepend=True),
                      module.register_forward_hook(self.end, always_call=True))

    def cancel(self):
        ring = _DEVICE_STATE.get(self.device, {}).get("prefetch")
        if ring is not None:
            ring.reset()

    def begin(self, module, args):
        self.cancel()
        if torch._C._current_graph_task_id() == -1:
            mode = (module.training, torch.is_grad_enabled(), torch.is_inference_mode_enabled())
            frame = SimpleNamespace(owner=self, mode=mode, plan=self.plans.get(mode, ()), trace=[], previous=None)
            frame.token = _ACTIVE_ORDER.set(frame)

    def end(self, module, args, output):
        self.cancel()
        frame = _ACTIVE_ORDER.get()
        if frame is None or frame.owner is not self or torch._C._current_graph_task_id() >= 0:
            return
        _ACTIVE_ORDER.reset(frame.token)
        if output is None:
            # A failed pass (including OOM in an unmanaged block) gets a cold
            # forward on retry, without replaying the prediction that just failed.
            self.plans.pop(frame.mode, None)
            self.successors.pop(frame.mode, None)
            self.replay = {}
            return
        if frame.trace != frame.plan:
            self.plans[frame.mode] = frame.trace
            # Replay may start at any checkpoint. Ambiguous repeated layers
            # miss; a truncated replay never teaches a new sequence.
            successors = {}
            for i, entry in enumerate(frame.trace):
                nxt = frame.trace[i + 1] if i + 1 < len(frame.trace) else None
                if successors.setdefault(entry, nxt) != nxt:
                    successors[entry] = None
            self.successors[frame.mode] = successors
        self.replay = self.successors.get(frame.mode, {})

    def visit(self, layer, dtype):
        entry = (layer, dtype)
        if torch._C._current_graph_task_id() >= 0:
            return self.replay.get(entry), None
        frame = _ACTIVE_ORDER.get()
        if frame is None or frame.owner.device != self.device:
            return None, None
        # LoRA factors may be invoked directly, outside their adapter root;
        # they belong to the enclosing model's actual invocation.
        i = len(frame.trace)
        plan = frame.plan
        following = plan[i + 1] if i + 1 < len(plan) and plan[i] == entry else None
        frame.trace.append(entry)
        previous = frame.previous
        if layer.backward_transfer:
            frame.previous = entry
        return following, previous

    def close(self):
        self.cancel()
        for hook in self.hooks:
            hook.remove()
        self.plans.clear()
        self.successors.clear()
        self.replay = {}


@contextmanager
def _dense_slot(state, device, layer, dtype, weight, bias, backward, following):
    if layer is not None:
        sources = (weight,) if backward else (weight, bias)
        with layer.prefetched(state, backward, sources, dtype, following) as result:
            yield result
        return
    if backward:
        idx, w = _stage_backward_weight(state, device, lambda t: _linear_weight(t, device, dtype), weight)
        try:
            yield idx, (w,)
        finally:
            _release_backward_weight_slot(state, idx)
    else:
        idx, w, b = _stage_forward_weight(state, device, lambda t, d: _linear_weight(t, d, dtype), weight, bias)
        try:
            yield idx, (w, b)
        finally:
            _release_forward_slot(state, idx)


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


def _stage_grads_to_cpu(state, idx, grad_w_gpu, grad_b_gpu, weight_param, bias_param):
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
        grad_w_gpu = state["w_grad_buffers"][idx] = _match_param_layout(grad_w_gpu, weight_param)
    if grad_b_gpu is not None:
        grad_b_gpu = state["b_grad_buffers"][idx] = _match_param_layout(grad_b_gpu, bias_param)
    state["grad_compute_done"][idx].record()  # on the compute stream
    grad_w_cpu = grad_b_cpu = None
    with torch.cuda.stream(gs):
        gs.wait_event(state["grad_compute_done"][idx])
        if grad_w_gpu is not None:
            grad_w_cpu = grad_w_gpu.to("cpu", non_blocking=True)
        if grad_b_gpu is not None:
            grad_b_cpu = grad_b_gpu.to("cpu", non_blocking=True)
        state["grad_xfer_done"][idx].record()
    if (grad_w_cpu is not None and (weight_param.grad is not None or _reads_grad_on_return(weight_param))) or (
        grad_b_cpu is not None and (bias_param.grad is not None or _reads_grad_on_return(bias_param))
    ):
        state["grad_xfer_done"][idx].synchronize()
    return grad_w_cpu, grad_b_cpu


def sync_grad_transfers():
    """Host-join every device's grad D2H stream.

    Staged weight/bias grads of memory-managed layers are async copies into
    pinned CPU tensors; nothing else orders those copies against the host.
    Call this after backward and before anything on the CPU reads .grad of a
    memory-managed parameter (grad clipping, optimizer step). No-op when no
    offloading is active."""
    for state in _DEVICE_STATE.values():
        if "prefetch" in state:
            state["prefetch"].reset()
        stream = state.get("transfer_grad_stream")
        if stream is not None:
            stream.synchronize()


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
    def forward(ctx, x, weight_cpu, bias_cpu, device: torch.device, visit=None):
        # choose compute dtype to match activations
        target_dtype = _compute_dtype(x)
        layer, following, ctx.previous = visit or (None, None, None)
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

        state = _get_device_state(device)
        # the guard makes current_stream() (used by the staging helpers' event
        # waits/records) resolve to the process device; without it they hit
        # device 0's streams when training on another gpu and nothing orders
        # the H2D against the compute
        with torch.cuda.device(device):
            with _dense_slot(state, device, layer, target_dtype, weight_cpu, bias_cpu,
                             False, following) as (_, (w_gpu, b_gpu)):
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

        state = _get_device_state(device)

        with torch.cuda.device(device), _dense_slot(
            state, device, ctx.layer, target_dtype, weight_cpu, None, True, ctx.previous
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
            # ensure the prior grad D2H using this staging slot finished
            with torch.cuda.device(device):
                torch.cuda.current_stream().wait_event(state["grad_xfer_done"][idx])
                w_grad_gpu = b_grad_gpu = None
                if need_w:
                    w_grad_gpu = grad_out.flatten(0, -2).T @ x.flatten(0, -2).to(grad_out.dtype)
                    state["w_grad_buffers"][idx] = w_grad_gpu
                if need_b:
                    b_grad_gpu = grad_out.sum(dim=tuple(range(grad_out.ndim - 1)))
                    state["b_grad_buffers"][idx] = b_grad_gpu
                grad_weight, grad_bias = _stage_grads_to_cpu(
                    state, idx, w_grad_gpu, b_grad_gpu, *ctx.params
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
        visit=None,
    ):
        target_dtype = _compute_dtype(x)
        layer, following, ctx.previous = visit or (None, None, None)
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

        state = _get_device_state(device)
        # device guard: see _BouncingLinearFn.forward
        with torch.cuda.device(device):
            with _dense_slot(state, device, layer, target_dtype, weight_cpu, bias_cpu,
                             False, following) as (_, (w_gpu, b_gpu)):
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

        state = _get_device_state(device)

        with torch.cuda.device(device), _dense_slot(
            state, device, ctx.layer, target_dtype, weight_cpu, None, True, ctx.previous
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
            with torch.cuda.device(device):
                torch.cuda.current_stream().wait_event(state["grad_xfer_done"][idx])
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
                    state["w_grad_buffers"][idx] = w_grad_gpu
                if need_b:
                    b_grad_gpu = grad_out.sum(dim=(0, 2, 3))
                    state["b_grad_buffers"][idx] = b_grad_gpu
                grad_weight, grad_bias = _stage_grads_to_cpu(
                    state, idx, w_grad_gpu, b_grad_gpu, *ctx.params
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

    def visit(self, dtype):
        order = self.manager.order
        if order is not None:
            return (self, *order.visit(self, dtype))
        return None

    def sources(self, backward):
        if backward:
            return (self.module.weight,)
        return self.module.weight, self.module.bias

    def materialize(self, sources, dtype, backward):
        source = sources[0]
        if source.device.type == "cpu":
            source = _ensure_cpu_pinned(source)
        weight = _linear_weight(source, self.manager.process_device, dtype)
        if backward:
            return (weight,)
        bias = sources[1]
        if bias is not None and bias.device.type == "cpu":
            bias = _ensure_cpu_pinned(bias)
        return weight, bias.to(self.manager.process_device, non_blocking=True) if bias is not None else None

    @contextmanager
    def prefetched(self, state, backward, sources, dtype, following):
        if "prefetch" not in state:
            state["prefetch"] = _PrefetchRing(state["transfer_stream"])
        ring = state["prefetch"]
        with ring.lock, ring.use(self, backward, sources, dtype, following, state) as slot:
            yield slot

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
            return _BouncingLinearFn.apply(x, weight_cpu, bias_cpu, device, self.visit(_compute_dtype(x)))

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward
        
        self.module._memory_management_device = self.manager.process_device


class _BouncingFP8Fn(torch.autograd.Function):
    """Use the native dynamic-FP8 forward and VJP, staging its two saved CPU tensors together."""

    @staticmethod
    def forward(ctx, x, host_bias, staged_bias, weight, scale, host_weight, host_scale, layer, previous):
        from toolkit.util.dynamic_fp8_quant import _FrozenFP8Linear
        ctx.layer, ctx.previous, ctx.dtype = layer, previous, _compute_dtype(x)
        ctx.bias_device = host_bias.device if host_bias is not None else None
        return _FrozenFP8Linear.forward(ctx, x, weight, scale, staged_bias, host_weight, host_scale)

    @staticmethod
    def backward(ctx, grad):
        from toolkit.util.dynamic_fp8_quant import _FrozenFP8Linear
        dx = db = None
        if ctx.needs_input_grad[0]:
            layer = ctx.layer
            device = layer.manager.process_device
            state = _get_device_state(device)
            with torch.cuda.device(device), layer.prefetched(
                state, True, ctx.saved_tensors, ctx.dtype, ctx.previous
            ) as (_, staged):
                native = SimpleNamespace(saved_tensors=staged, needs_input_grad=(True, False, False, False))
                dx = _FrozenFP8Linear.backward(native, grad)[0]
        if ctx.needs_input_grad[1]:
            db = grad.sum_to_size(grad.shape[-1]).to(ctx.bias_device)
        return dx, db, None, None, None, None, None, None, None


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
        if module in manager.packable:
            self.pack()
        if self.packed is None:
            with torch.no_grad():
                for name, buf in module._buffers.items():
                    if buf is not None:
                        module._buffers[name] = _ensure_cpu_pinned(buf)
                bias = module._parameters.get("bias")
                if bias is not None:
                    bias.data = _ensure_cpu_pinned(bias.data).detach()

        # 2) Hijack forward
        if hasattr(self.module, "ara_lora_ref"):
            # ARA, we need to replace the lora forward
            self._original_forward = getattr(self.module.ara_lora_ref(), "org_forward")
        else:
            self._original_forward = getattr(self.module, "forward")

        from toolkit.util.ostris_quant import OstrisLinear
        self._native_forward = OstrisLinear.forward

        def _mm_forward(x, *args, **kwargs):
            # ensure we only use expected signature (Linear: x)
            if args or kwargs:
                return self._original_forward(x, *args, **kwargs)

            module = self.module
            device = self.manager.process_device
            if device.type != "cuda":
                return self._original_forward(x)

            cpu_bufs = {
                n: b
                for n, b in module._buffers.items()
                if b is not None and b.device.type == "cpu"
            }
            bias = module._parameters.get("bias", None)
            bias_cpu = (
                bias.data
                if bias is not None and bias.data.device.type == "cpu"
                else None
            )
            if not cpu_bufs and bias_cpu is None:
                # already resident on device
                return self._original_forward(x)

            if x.device != device:
                # cpu activations from a fully-offloaded pipeline: see
                # _BouncingLinearFn.forward
                x = x.to(device, non_blocking=True)

            state = _get_device_state(device)
            dtype = _compute_dtype(x)
            visit = self.visit(dtype)
            sources = (*cpu_bufs.values(), bias if bias_cpu is not None else None)
            with torch.cuda.device(device):
                if visit:
                    _, following, previous = visit
                    slot = self.prefetched(state, False, sources, dtype, following)
                else:
                    slot = self.on_demand(state, sources, dtype)
                with slot as (_, staged):
                    gpu_bufs = dict(zip(cpu_bufs, staged[:-1]))
                    gpu_bias = staged[-1]
                    if visit and self.backward_transfer:
                        # This VJP saves the host buffers. The two slot events cover
                        # the entire GPU lifetime; no module swap or record_stream.
                        return _BouncingFP8Fn.apply(
                            x, bias, gpu_bias, gpu_bufs["weight_fp8"], gpu_bufs["weight_scale"],
                            cpu_bufs["weight_fp8"], cpu_bufs["weight_scale"], self, previous,
                        )
                    compute_stream = torch.cuda.current_stream()
                    # These buffers are allocated on the transfer stream but consumed
                    # on the compute stream. ConvRot's training operators also save the
                    # quantized buffers for their custom autograd backward, which can
                    # outlive the forward-only fwd_slot_free event below. Register the
                    # consuming stream so the caching allocator cannot recycle their
                    # storage while either forward or backward kernels still use it.
                    for tensor in gpu_bufs.values():
                        tensor.record_stream(compute_stream)
                    if gpu_bias is not None:
                        gpu_bias.record_stream(compute_stream)

                    # swap the quantized state onto the device, run the quantizer's own
                    # forward, then swap the pinned CPU state back
                    for n, t in gpu_bufs.items():
                        module._buffers[n] = t
                    if gpu_bias is not None:
                        bias.data = gpu_bias
                    self.staged_cpu_buffers = cpu_bufs
                    try:
                        out = self._original_forward(x)
                    finally:
                        del self.staged_cpu_buffers
                        for n, t in cpu_bufs.items():
                            module._buffers[n] = t
                        if bias_cpu is not None:
                            bias.data = bias_cpu
            return out

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward

        self.module._memory_management_device = self.manager.process_device

    @property
    def backward_transfer(self):
        return (getattr(self.module.ostris_quantizer, "qtype", None) == "dynamic_fp8"
                and getattr(self._original_forward, "__func__", None) is self._native_forward)

    def sources(self, backward):
        if backward:
            return self.module.weight_fp8, self.module.weight_scale
        return (*(b for b in self.module._buffers.values() if b is not None and b.device.type == "cpu"),
                self.module.bias)

    def pack(self):
        """Re-home independent frozen contiguous buffers once, preserving their typed registrations."""
        live = [t for t in (*self.module._buffers.values(), self.module.bias) if t is not None]
        if len(live) < 2 or any(t.requires_grad or not t.is_contiguous() or
                                type(t) not in (torch.Tensor, nn.Parameter) for t in live):
            return
        offsets, end = [], 0
        for tensor in live:
            offset = (end + 255) // 256 * 256  # preserve CUDA allocator alignment for GEMM operands
            offsets.append(offset)
            end = offset + tensor.nbytes
        try:
            packed = torch.empty(end, dtype=torch.uint8, pin_memory=True)
        except RuntimeError as exc:
            warnings.warn(f"Could not pack offloaded buffers; using individual copies: {exc}", RuntimeWarning)
            return
        with torch.no_grad():
            for tensor, offset in zip(live, offsets):
                view = packed.narrow(0, offset, tensor.nbytes).view(tensor.dtype).view(tensor.shape)
                view.copy_(tensor)
                tensor.data = view
        self.packed = packed

    def materialize(self, sources, dtype, backward):
        device = self.manager.process_device
        packed = self.packed
        if packed is not None:
            storage_id = packed.untyped_storage()._cdata
            if all(t is None or (t.is_contiguous() and t.untyped_storage()._cdata == storage_id) for t in sources):
                slab = packed.to(device, non_blocking=True)
                return tuple(None if t is None else slab.narrow(0, t.storage_offset() * t.element_size(),
                             t.nbytes).view(t.dtype).view(t.shape) for t in sources)
            # A dtype move or requantization replaced storage. Read the live registrations.
            self.packed = None
        return tuple(_ensure_cpu_pinned(t).to(device, non_blocking=True) if t is not None else None
                     for t in sources)

    @contextmanager
    def on_demand(self, state, sources, dtype):
        idx = state["forward_clk"]
        state["forward_clk"] = (idx + 1) % state["depth"]
        ts = state["transfer_stream"]
        with torch.cuda.stream(ts), torch.no_grad():
            ts.wait_event(state["fwd_slot_free"][idx])
            values = self.materialize(sources, dtype, False)
            state["w_buffers"][idx], state["b_buffers"][idx] = values[:-1], values[-1]
            state["fwd_slot_ready"][idx].record()
        torch.cuda.current_stream().wait_event(state["fwd_slot_ready"][idx])
        try:
            yield idx, values
        finally:
            _release_forward_slot(state, idx)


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
                x, weight_cpu, bias_cpu, device, stride, padding, dilation, groups, self.visit(_compute_dtype(x))
            )

        if hasattr(self.module, "ara_lora_ref"):
            self.module.ara_lora_ref().org_forward = _mm_forward
        else:
            self.module.forward = _mm_forward
        
        self.module._memory_management_device = self.manager.process_device
