"""
Activation offloading for checkpointed block loops (model.activation_offloading).

Under gradient checkpointing each block keeps only its input for the backward recompute, but it keeps it on the
GPU: for a block loop that is one hidden-state tensor per block, all alive from the end of forward until that
block's backward. On long video sequences that is the largest single VRAM cost that scales with tokens (Wan 2.2 14B:
40 blocks x 5120 x bf16 = 0.39 MiB per token; MiniMax-H3: 50 blocks x 5376 x bf16 = 0.51 MiB per token).

ActivationOffloader moves each block input to CPU RAM once the block's forward is done and frees its GPU storage;
a hook on the block's output gradient refills it just before that block's backward recompute. The tensor object
itself never changes (same shape, strides, version counter), so torch.utils.checkpoint (non-reentrant) unpacks it
as if nothing happened and the math is bit-identical. Gradients never pass through the CPU (musubi-tuner's
``create_cpu_offloading_wrapper`` instead returns CPU outputs from the checkpointed function, so every boundary
gradient round-trips through pageable host memory; this design does one D2H in forward and one H2D in backward).

Streams (CUDA only; CPU runs everything synchronously and is what the unit tests exercise):
  - D2H: a dedicated side stream waits for the compute stream (the block's kernels that read the input are done),
    copies into a pinned buffer, and the input's storage is ``record_stream``-ed to the side stream before it is
    freed, so the caching allocator does not hand the bytes to a compute-stream allocation while the copy is still
    reading them. The next block's forward is not stalled by the copy.
  - H2D: the refill reallocates the storage on the compute stream (the autograd engine runs the hook on the node's
    stream), the side stream waits for the compute stream (earlier compute kernels that may have used those bytes
    are done), copies from the pinned buffer, records an event, and the compute stream waits on that event before
    the recompute reads the input. The alias used for the write is ``record_stream``-ed to the side stream so an
    aborted backward cannot recycle the bytes under an in-flight copy.
  - Double buffering: when block ``i``'s hook fires it also issues the refill of block ``i-1`` (the next one backward
    will need), so that copy overlaps block ``i``'s recompute. At most two refilled inputs are alive from this side.
  Pinned host buffers come from torch's caching host allocator, which records the copy's stream event before reusing
  a buffer, so they are dropped right after the copy is queued. ``AITK_ACT_OFFLOAD_STREAM=0`` forces both copies onto
  the compute stream (the pre-Dec-2026 behaviour; no overlap, same math).

Ownership: only inputs that are fresh tensors (no view base, contiguous, offset 0, storage sized exactly to the
tensor) and whose block output requires grad are offloaded; frozen block ranges, inference and aliases stay on the
device. When ``torch._C._storage_Use_Count`` exists it is used as an extra guard against full-size aliases
(``x.detach()``, ``x.view_as(x)``); without it the structural checks apply alone and the block loop's contract (stash
the fresh output of the previous block) carries the guarantee. Skipped inputs are counted and logged.

Compile: compatible with regional ``block_compile`` (toolkit/regional_compile.py). ``stash`` runs in the eager loop
between checkpoint calls, the compiled block's saved tensors go through the checkpoint pack hooks like any other,
Dynamo guards do not cover storage size, and the refilled input passes the same guards on recompute. Whole-model
``torch.compile`` would trace ``stash`` itself and cannot; ModelConfig refuses that combination.

Limits: relies on torch.utils.checkpoint (non-reentrant) keeping the saved input as the same tensor object (true in
torch 2.13; version-sensitive). With retain_graph=True the refilled inputs stay alive with the retained graph, so
the saving only holds until the first backward.
"""

import os
from typing import Dict, List, Optional

import torch

from toolkit.print import print_acc


_storage_use_count = getattr(torch._C, "_storage_Use_Count", None)

# auto | 1 | 0: use a side CUDA stream for the copies (0 = everything on the compute stream)
_STREAM_ENV = "AITK_ACT_OFFLOAD_STREAM"


def owns_whole_storage(t: torch.Tensor) -> bool:
    """True when ``t`` is a fresh tensor on a storage sized exactly to it, so freeing that storage frees ``t`` and
    nothing else, and refilling it restores ``t`` exactly. Views are rejected structurally; a full-size alias
    (``x.view_as(x)``, ``x.detach()``) can only be ruled out through the storage's reference count (``t``'s own
    reference plus the handle taken here), which is used when torch exposes it."""
    if not isinstance(t, torch.Tensor):
        return False
    if t.is_sparse or t._base is not None or not t.is_contiguous() or t.storage_offset() != 0:
        return False
    try:
        storage = t.untyped_storage()
    except (RuntimeError, NotImplementedError):
        return False
    nbytes = t.numel() * t.element_size()
    if nbytes == 0 or storage.nbytes() != nbytes:
        return False
    if _storage_use_count is not None:
        return _storage_use_count(storage._cdata) == 2
    return True


# kept for callers of the pre-Dec-2026 name
_owns_whole_storage = owns_whole_storage


def fresh_block_input(t: torch.Tensor) -> torch.Tensor:
    """``t`` when it can be offloaded as is, else a fresh contiguous copy. Block loops call this on the first block's
    input, which is usually a view (a Linear over a 3-D input returns a view of its matmul output; a patchify ends in
    a transpose); every later block input is the previous block's fresh output. Values are unchanged."""
    if owns_whole_storage(t):
        return t
    return t.clone(memory_format=torch.contiguous_format)


class _Stash:
    """One offloaded block input: what the refill needs, dropped as soon as the refill is done."""

    __slots__ = ("storage", "host", "pinned", "nbytes", "dtype", "device", "size", "stride", "event", "issued", "done")

    def __init__(self, storage, host, pinned, nbytes, dtype, device, size, stride):
        self.storage = storage
        self.host = host
        self.pinned = pinned
        self.nbytes = nbytes
        self.dtype = dtype
        self.device = device
        self.size = size
        self.stride = stride
        self.event = None
        self.issued = False
        self.done = False


class ActivationOffloader:
    """One instance per forward pass of a block loop. Call ``stash(block_input, block_output)`` after each
    checkpointed block; ``block_input`` must not be read again in that forward pass. Backward is expected to visit
    the blocks in reverse stash order (a sequential block loop); any other order is still correct, only the
    prefetch stops overlapping."""

    _logged = False
    _warned_pin = False
    _streams: Dict[torch.device, "torch.cuda.Stream"] = {}

    def __init__(self, prefetch: bool = True):
        self.num_offloaded = 0
        self.num_skipped = 0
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
    def stash(self, block_input: torch.Tensor, block_output: torch.Tensor) -> None:
        if not (
            torch.is_grad_enabled()
            and isinstance(block_output, torch.Tensor)
            and block_output.requires_grad
            and isinstance(block_input, torch.Tensor)
        ):
            return
        if not owns_whole_storage(block_input):
            self.num_skipped += 1
            return
        x = block_input
        host, pinned = self._host_buffer(x)
        side = self._side_stream(x.device) if pinned else None
        if side is not None:
            side.wait_stream(torch.cuda.current_stream(x.device))
            with torch.cuda.stream(side):
                host.copy_(x.detach(), non_blocking=True)
            # the storage is freed below; keep the allocator from recycling it under the copy
            x.record_stream(side)
        else:
            host.copy_(x.detach(), non_blocking=pinned)

        storage = x.untyped_storage()
        nbytes = storage.nbytes()
        storage.resize_(0)

        stash = _Stash(storage, host, pinned, nbytes, x.dtype, x.device, x.size(), x.stride())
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
        """Queue the H2D refill (idempotent). The storage is reallocated on the current stream; the copy runs on
        the side stream when there is one and records ``stash.event``."""
        if stash.issued or stash.done:
            return
        stash.issued = True
        with torch.no_grad():
            stash.storage.resize_(stash.nbytes)
            # write through an alias with its own version counter, so the saved input's version (checked when the
            # checkpoint unpacks it) is untouched
            alias = torch.empty(0, dtype=stash.dtype, device=stash.device).set_(
                stash.storage, 0, stash.size, stash.stride
            )
            side = self._side_stream(stash.device) if stash.pinned else None
            if side is not None:
                side.wait_stream(torch.cuda.current_stream(stash.device))
                with torch.cuda.stream(side):
                    alias.copy_(stash.host, non_blocking=True)
                    stash.event = side.record_event()
                alias.record_stream(side)
            else:
                alias.copy_(stash.host, non_blocking=stash.pinned)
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
            self._issue(self._stashes[index - 1])

    # ------------------------------------------------------------------ reporting
    @property
    def pending(self) -> int:
        """Stashes still holding a host buffer (not yet refilled)."""
        return sum(1 for s in self._stashes if not s.done)

    def log_once(self) -> None:
        if (self.num_offloaded or self.num_skipped) and not ActivationOffloader._logged:
            ActivationOffloader._logged = True
            device = self._stashes[0].device if self._stashes else torch.device("cpu")
            path = (
                "side stream, double buffered" if self.side_stream_enabled(device) and self.prefetch
                else "side stream" if self.side_stream_enabled(device)
                else "compute stream"
            )
            print_acc(
                f"activation offloading: {self.num_offloaded} block inputs, "
                f"{self.bytes_offloaded / 2**30:.2f} GiB per forward kept in CPU RAM ({path})"
                + (f"; {self.num_skipped} skipped (not sole owner of their storage)" if self.num_skipped else "")
            )
