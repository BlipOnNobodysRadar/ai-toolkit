"""
Activation offloading for checkpointed block loops (model.activation_offloading).

Under gradient checkpointing each block keeps only its input for the backward recompute, but it keeps it on the
GPU: for a block loop that is one hidden-state tensor per block, all alive from the end of forward until that
block's backward. On long video sequences that is the largest single VRAM cost that scales with tokens (Wan 2.2 14B:
40 blocks x 5120 x bf16 = 0.39 MiB per token; MiniMax-H3: 50 blocks x 5376 x bf16 = 0.51 MiB per token).

Design (Dec 2026, after the Astra 6.2 re-audit): the checkpoint never saves the real block input. For every
checkpointed block the offloader allocates a *private* tensor of the input's shape (``ActivationOffloader.boundary``)
and that private tensor is what the checkpoint call receives and saves for its recompute; the block itself runs on
the real input in the forward (``Boundary.resolve`` swaps it in) and on the private copy in the replay. Once the
block's forward is done (``stash``) the real input is copied to CPU RAM straight from the live tensor, the private
tensor's storage is freed, and a hook on the block's output gradient refills it right before that block's backward
recompute. Gradients never pass through the CPU (musubi-tuner's ``create_cpu_offloading_wrapper`` instead returns
CPU outputs from the checkpointed function, so every boundary gradient round-trips through pageable host memory;
this design does one D2H in forward and one H2D in backward) and the math is bit-identical: the replay sees the same
values, shape, strides and dtype.

Why a private copy: the real block input is also the previous block's output, and *anyone* may hold a reference to
that object (a forward hook on the producing block, a pre-hook on a submodule of the consuming block that sees the
same object because ``x.float()`` is a no-op on fp32, a hook that removed itself after keeping the tensor, a detached
alias, the caller's own variable). No ownership check can establish that nobody does, so the offloader simply never
touches a storage it did not allocate itself. The private tensor is only ever handed to the checkpoint call and to
the replay, after it has been refilled, and its storage is never resized again, so nothing that observes it can be
left with an emptied tensor. The real input is released by ordinary reference counting as soon as the loop moves to
the next block (the checkpoint does not hold it; ``Boundary.live`` is cleared by ``stash``), so the VRAM saving is the
same as before and does not depend on the input being fresh, contiguous or resizable (CUDA Graph replay outputs,
views and aliases are all fine as inputs now).

The private tensor is produced by a differentiable identity (``_PrivateInput``): a non-reentrant checkpoint ignores
it for gradients (the forward ran on the real input, so the graph connects to that), while a reentrant checkpoint
(``use_reentrant=True``) differentiates its saved inputs and that gradient is routed to the real input through the
identity's backward. Both callback styles are therefore exact. The private tensor stays allocated (uninitialised)
while its block runs, so a checkpoint callback that touches ``hidden_states`` before calling the module (a clone, a
cast) keeps working; that is one block input of transient device memory, recycled by the caching allocator block
after block, against the N block inputs the offloading removes.

Streams (CUDA only; CPU runs everything synchronously and is what the unit tests exercise):
  - D2H: a dedicated side stream waits for the compute stream (the block's kernels that read the input are done),
    copies the live input into a pinned buffer, and the live input is ``record_stream``-ed to the side stream, so
    the caching allocator does not hand its bytes to a compute-stream allocation while the copy is still reading them
    once the loop drops the last reference. The next block's forward is not stalled by the copy.
  - H2D: the refill reallocates the private storage on the compute stream (the autograd engine runs the hook on the
    node's stream), ``record_stream``-s the destination to the side stream *before* any copy is queued (so an
    exception between the copy and its event can never expose half-written bytes to reuse), the side stream waits for
    the compute stream (earlier compute kernels that may have used those bytes are done), copies from the pinned
    buffer, records an event, and the compute stream waits on that event before the recompute reads the input.
  - The stream a stash uses is chosen at forward time and stored in the stash; backward never re-reads the
    environment, so flipping ``AITK_ACT_OFFLOAD_STREAM`` between the two passes cannot break the D2H -> H2D ordering
    (both copies run on the one stream the stash recorded).
  - Double buffering: when block ``i``'s hook fires it also issues the refill of block ``i-1`` (the next one backward
    will need), so that copy overlaps block ``i``'s recompute. At most two refilled inputs are alive from this side.
  Pinned host buffers come from torch's caching host allocator, which records the copy's stream event before reusing
  a buffer, so they are dropped right after the copy is queued. ``AITK_ACT_OFFLOAD_STREAM=0`` forces both copies onto
  the compute stream (the pre-Dec-2026 behaviour; no overlap, same math).

Frozen block ranges and inference are never offloaded (the block output does not require grad, so nothing will ever
replay: the private tensor is released and no host copy is made).

Refill safety: a stash is marked issued only after its storage is reallocated, the copy is queued and its event
recorded; on any failure the storage is released again, the host copy is kept and the stash stays retryable, so a
later hook either re-runs the refill cleanly or raises again instead of handing the recompute stale bytes. The refill
writes through an alias with its own version counter, so the saved tensor's version (checked when the checkpoint
unpacks it) is untouched.

Compile: compatible with regional ``block_compile`` (toolkit/regional_compile.py). ``boundary``/``stash`` run in the
eager loop between checkpoint calls, the compiled block's saved tensors go through the checkpoint pack hooks like any
other, and the refilled private input passes the same guards on recompute. The trainer still compiles offloaded
regions without CUDA Graph capture (``cudagraphs=False``), which keeps Inductor fusion and drops only the graph
capture. Whole-model ``torch.compile`` would trace the offloader itself and cannot; ModelConfig refuses that
combination.

Usage, for a sequential block loop::

    offloader = ActivationOffloader()
    for block in blocks:
        boundary = offloader.boundary(x)                       # x: this block's input
        out = checkpoint(boundary.wrap(block), boundary.saved, *rest, use_reentrant=False)
        offloader.stash(boundary, out)                         # D2H, free the private storage, hook the refill
        x = out
"""

import os
from typing import Dict, List

import torch

from toolkit.print import print_acc


# auto | 1 | 0: use a side CUDA stream for the copies (0 = everything on the compute stream)
_STREAM_ENV = "AITK_ACT_OFFLOAD_STREAM"


class _PrivateInput(torch.autograd.Function):
    """A fresh, uninitialised tensor shaped like ``x`` that the offloader owns outright; differentiable so a reentrant
    checkpoint's gradient for it reaches ``x``. Its bytes are never read before the refill writes them."""

    @staticmethod
    def forward(ctx, x):
        return torch.empty_like(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


class Boundary:
    """One checkpointed block input. ``saved`` is the private tensor the checkpoint call must receive (and will save
    for its recompute); ``live`` is the real input, present only during the block's forward. ``resolve`` returns the
    tensor the block should run on: the live input while it is set, the (refilled) private copy in a replay."""

    __slots__ = ("live", "saved")

    def __init__(self, block_input: torch.Tensor):
        self.live = block_input
        self.saved = _PrivateInput.apply(block_input)

    def resolve(self, hidden_states: torch.Tensor) -> torch.Tensor:
        live = self.live
        return hidden_states if live is None else live

    def wrap(self, fn):
        """``fn`` with its first argument routed through ``resolve`` (for loops that call torch.utils.checkpoint
        directly; models with their own per-call wrapper call ``resolve`` themselves)."""

        def run(hidden_states, *args, **kwargs):
            return fn(self.resolve(hidden_states), *args, **kwargs)

        return run


class _Stash:
    """One offloaded block input: what the refill needs, dropped as soon as the refill is done."""

    __slots__ = (
        "storage", "host", "pinned", "nbytes", "dtype", "device", "size", "stride", "stream", "event", "issued", "done",
    )

    def __init__(self, storage, host, pinned, nbytes, dtype, device, size, stride, stream):
        self.storage = storage
        self.host = host
        self.pinned = pinned
        self.nbytes = nbytes
        self.dtype = dtype
        self.device = device
        self.size = size
        self.stride = stride
        # the copy stream chosen at forward time; the H2D refill uses the same one so it is ordered after the D2H
        self.stream = stream
        self.event = None
        self.issued = False
        self.done = False


def _h2d_copy(alias: torch.Tensor, host: torch.Tensor, stream, pinned: bool):
    """Queue the host -> device copy into ``alias`` and return the event to wait on (None when it ran on the compute
    stream). Split out so tests can inject a failure at the copy."""
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream(alias.device))
        with torch.cuda.stream(stream):
            alias.copy_(host, non_blocking=True)
            return stream.record_event()
    alias.copy_(host, non_blocking=pinned)
    return None


class ActivationOffloader:
    """One instance per forward pass of a block loop. ``boundary(block_input)`` before each checkpointed block,
    ``stash(boundary, block_output)`` after it. Backward is expected to visit the blocks in reverse stash order (a
    sequential block loop); any other order is still correct, only the prefetch stops overlapping."""

    _logged = False
    _warned_pin = False
    _streams: Dict[torch.device, "torch.cuda.Stream"] = {}

    def __init__(self, prefetch: bool = True):
        self.num_offloaded = 0
        self.bytes_offloaded = 0
        self.prefetch = prefetch
        self._stashes: List[_Stash] = []

    # ------------------------------------------------------------------ streams
    @classmethod
    def _side_stream(cls, device: torch.device):
        if device.type != "cuda" or os.environ.get(_STREAM_ENV, "auto") == "0":
            return None
        stream = cls._streams.get(device)
        if stream is None:
            stream = cls._streams[device] = torch.cuda.Stream(device=device)
        return stream

    @staticmethod
    def side_stream_enabled(device: torch.device) -> bool:
        return device.type == "cuda" and os.environ.get(_STREAM_ENV, "auto") != "0"

    def _host_buffer(self, t: torch.Tensor):
        pin = t.is_cuda
        if pin:
            try:
                return torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=True), True
            except RuntimeError as e:
                if not ActivationOffloader._warned_pin:
                    ActivationOffloader._warned_pin = True
                    print_acc(
                        f"activation offloading: pinned host allocation failed ({e}); using pageable memory, "
                        "so each copy blocks the host"
                    )
        return torch.empty(t.shape, dtype=t.dtype, device="cpu"), False

    # ------------------------------------------------------------------ forward side
    def boundary(self, block_input: torch.Tensor) -> Boundary:
        """The private stand-in for ``block_input``; pass ``boundary.saved`` to the checkpoint call and run the block
        through ``boundary.resolve`` / ``boundary.wrap``."""
        if not isinstance(block_input, torch.Tensor):
            raise TypeError(f"activation offloading: block input must be a tensor, got {type(block_input).__name__}")
        return Boundary(block_input)

    def stash(self, boundary: Boundary, block_output: torch.Tensor) -> None:
        """Called right after the checkpointed block ran on ``boundary``. Copies the live input to host, frees the
        private tensor's storage and arranges the refill on the block output's gradient. When nothing will replay
        (the output does not require grad: frozen range or inference) the private tensor is just released."""
        if not isinstance(boundary, Boundary):
            raise TypeError("activation offloading: stash() takes the Boundary returned by boundary()")
        x = boundary.live
        boundary.live = None  # the checkpoint holds the boundary through its wrapper; the real input must not stay with it
        saved = boundary.saved
        storage = saved.untyped_storage()
        if not (
            torch.is_grad_enabled()
            and isinstance(block_output, torch.Tensor)
            and block_output.requires_grad
            and x is not None
        ):
            storage.resize_(0)
            return
        host, pinned = self._host_buffer(x)
        side = self._side_stream(x.device) if pinned else None
        if side is not None:
            side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):
                host.copy_(x.detach(), non_blocking=True)
            # the loop drops x next; keep the allocator from recycling its bytes under the copy
            x.record_stream(side)
        else:
            host.copy_(x.detach(), non_blocking=pinned)
        del x

        nbytes = storage.nbytes()
        storage.resize_(0)

        stash = _Stash(storage, host, pinned, nbytes, saved.dtype, saved.device, saved.size(), saved.stride(), side)
        index = len(self._stashes)
        self._stashes.append(stash)

        def on_output_grad(_grad, _self=self, _index=index):
            _self._on_output_grad(_index)
            return None

        block_output.register_hook(on_output_grad)
        self.num_offloaded += 1
        self.bytes_offloaded += nbytes

    # ------------------------------------------------------------------ backward side
    def _issue(self, stash: _Stash) -> None:
        """Queue the H2D refill (idempotent once it has succeeded). The storage is reallocated on the current stream;
        the copy runs on the stream the stash recorded at forward time. ``issued`` is set only after allocation,
        copy submission and event recording all succeeded; on failure the storage is released again and the host
        copy kept, so a retry starts from a clean state."""
        if stash.issued or stash.done:
            return
        storage = stash.storage
        with torch.no_grad():
            try:
                storage.resize_(stash.nbytes)
                # write through an alias with its own version counter, so the saved input's version (checked when
                # the checkpoint unpacks it) is untouched
                alias = torch.empty(0, dtype=stash.dtype, device=stash.device).set_(
                    storage, 0, stash.size, stash.stride
                )
                if stash.stream is not None:
                    # before any copy is queued: an aborted backward then cannot recycle the bytes under the DMA
                    alias.record_stream(stash.stream)
                event = _h2d_copy(alias, stash.host, stash.stream, stash.pinned)
            except BaseException:
                # record_stream (above) keeps the allocator off these bytes until the side stream is past them
                storage.resize_(0)
                raise
        stash.event = event
        stash.issued = True
        # the caching host allocator records the copy's event before reusing the pinned block
        stash.host = None

    def _refill(self, stash: _Stash) -> None:
        if stash.done:
            return
        self._issue(stash)
        if stash.event is not None:
            torch.cuda.current_stream(stash.device).wait_event(stash.event)
        stash.done = True
        # holding the storage past this point would keep the refilled input alive until the offloader dies (end of
        # backward) instead of until its own block's backward is done (the checkpoint frame releases it then)
        stash.storage = None
        stash.host = None
        stash.event = None

    def _on_output_grad(self, index: int) -> None:
        self._refill(self._stashes[index])
        if self.prefetch and index > 0:
            try:
                self._issue(self._stashes[index - 1])
            except torch.OutOfMemoryError:
                # the prefetch is only an overlap optimisation; the stash stays retryable and its own hook refills
                # it synchronously once the recompute of this block has released memory
                pass

    # ------------------------------------------------------------------ reporting
    @property
    def pending(self) -> int:
        """Stashes still holding a host buffer (not yet refilled)."""
        return sum(1 for s in self._stashes if not s.done)

    def log_once(self) -> None:
        if self.num_offloaded and not ActivationOffloader._logged:
            ActivationOffloader._logged = True
            path = (
                "side stream, double buffered" if self._stashes[0].stream is not None and self.prefetch
                else "side stream" if self._stashes[0].stream is not None
                else "compute stream"
            )
            print_acc(
                f"activation offloading: {self.num_offloaded} block inputs, "
                f"{self.bytes_offloaded / 2**30:.2f} GiB per forward kept in CPU RAM ({path})"
            )
