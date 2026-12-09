"""RL-010 online microbatch gradient consensus: the continuous "soft AND-mask". Default off
(``train.grad_consensus_mode: soft_and`` turns it on; docs/LORA_GEOMETRY.md).

Over the K microbatches of one accumulation window, per trainable parameter and coordinate:

    S = sum_k g_k           autograd's accumulated gradient (p.grad, or the optimizer's hidden accumulator)
    A = sum_k |g_k|         one extra tensor per parameter, float32 (float64 for float64 parameters), filled by a
                            tensor pre-hook that sees every g_k before it is accumulated (so stochastic-accumulation
                            optimizers are covered too)
    c = |S| / A  in [0, 1]  in float32: exactly 1 when every microbatch agrees in sign (|S| and A then round
                            identically), exactly 0 when they cancel; a coordinate with A == 0 never moved and scores 0
                            (no division, no precision floor)
    m = floor + (1 - floor) * c ** power
    p.grad *= m             right before GradScaler.unscale_, gradient clipping and optimizer.step()

Votes are recorded only inside ``with consensus.capture():``, which the trainer wraps around the objective's
``backward`` call and nothing else: tensor hooks also fire for ``torch.autograd.grad`` diagnostics (GradNorm loss
weighting queries the base and auxiliary gradients without touching ``.grad``), and those must not count as
microbatches. A gradient that reaches ``apply`` without a recorded vote is refused (RuntimeError).

Scaled (AMP) gradients scale S and A alike, so c is scale-free; the mask is multiplicative, so applying it before
``unscale_`` equals applying it after, and an overflowed window (inf/nan) stays non-finite for the scaler to skip.
Half-precision gradients are summed in float32, so A cannot overflow where S stays finite and small agreeing
gradients are not attenuated by a half-precision floor.
Memory: A for every parameter the optimizer trains (LoRA: tens to a few hundred MB). The accumulators are zeroed
after each applied step and whenever the trainer discards a window (OOM), and travel with RAWR mid-window checkpoints
(rescaled together with the pending gradients when the resumed AMP scale differs).

Window shapes with more than one backward per microbatch (``single_item_batching``), no fixed microbatch count
(whole-epoch ``gradient_accumulation_steps: -1``) or several processes (the reduced S would meet each rank's local A)
are refused before training.
"""
import contextlib
import functools
import math
from typing import Dict, List, Optional

import torch

MODES = ("soft_and",)
EPS = 0.0  # the closed form is c = |S| / A with no bias term (kept for callers that spell the formula out)


def accumulation_dtype(dtype: torch.dtype) -> torch.dtype:
    """float64 parameters keep float64 sums; everything else (fp32, bf16, fp16) accumulates in float32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def normalize_mode(mode) -> Optional[str]:
    if mode is None or mode is False:
        return None
    if isinstance(mode, str) and mode.strip().lower() in ("", "off", "none", "false"):
        return None
    if isinstance(mode, str) and mode.strip().lower() in MODES:
        return mode.strip().lower()
    raise ValueError(f"grad_consensus_mode must be unset/off or one of {MODES}, got {mode!r}")


def validate_config(train_config) -> Optional[str]:
    """Config-time checks; returns the normalised mode (None when off). Also run again before training with the
    complete config (``check_optimizer_support``), since some fields are set after the config-time validators."""
    mode = normalize_mode(train_config.grad_consensus_mode)
    train_config.grad_consensus_mode = mode
    power, floor = train_config.grad_consensus_power, train_config.grad_consensus_floor
    if isinstance(power, bool) or not isinstance(power, (int, float)) or not math.isfinite(power) or power < 0:
        raise ValueError("grad_consensus_power must be a finite nonnegative number")
    if isinstance(floor, bool) or not isinstance(floor, (int, float)) or not (0.0 <= floor <= 1.0):
        raise ValueError("grad_consensus_floor must be in [0, 1]")
    if mode is None:
        return None
    gas, ga = train_config.gradient_accumulation_steps, train_config.gradient_accumulation
    if gas == -1:
        raise ValueError("grad_consensus_mode soft_and needs a fixed accumulation window: whole-epoch "
                         "gradient_accumulation_steps: -1 has no fixed microbatch count per update. Use a positive "
                         "gradient_accumulation_steps or gradient_accumulation.")
    if gas * max(ga, 1) < 2:
        raise ValueError("grad_consensus_mode soft_and needs at least two microbatches per optimizer step "
                         "(gradient_accumulation_steps >= 2 or gradient_accumulation >= 2); with one microbatch the "
                         "agreement is identically 1 and the mask a silent no-op")
    if getattr(train_config, "single_item_batching", False):
        raise ValueError("grad_consensus_mode soft_and cannot follow single_item_batching, which runs one backward per "
                         "item inside every microbatch: each item would cast its own vote while the window counts "
                         "microbatches. Turn single_item_batching off (use gradient_accumulation instead).")
    return mode


def _params(params_or_optimizer):
    groups = getattr(params_or_optimizer, "param_groups", None)
    if groups is not None:
        for group in groups:
            yield from group["params"]
        return
    for item in params_or_optimizer:
        if isinstance(item, dict):
            yield from item["params"]
        else:
            yield item


class GradConsensus:
    """Soft AND-mask over one accumulation window for the given parameters."""

    def __init__(self, params, power: float = 1.0, floor: float = 0.0):
        if not math.isfinite(power) or power < 0:
            raise ValueError("power must be finite and nonnegative")
        if not 0.0 <= floor <= 1.0:
            raise ValueError("floor must be in [0, 1]")
        self.power, self.floor = float(power), float(floor)
        seen = set()
        self.params: List[torch.Tensor] = []
        for p in _params(params):
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                self.params.append(p)
        if not self.params:
            raise ValueError("grad consensus needs at least one trainable parameter")
        self.abs_sum: Dict[int, Optional[torch.Tensor]] = {id(p): None for p in self.params}
        self.signed_sum: Dict[int, Optional[torch.Tensor]] = {id(p): None for p in self.params}
        self.votes: Dict[int, int] = {id(p): 0 for p in self.params}
        self.last_mean: Optional[torch.Tensor] = None
        self.last_votes: int = 0
        self._capture_depth = 0
        self._handles = [p.register_hook(functools.partial(self._observe, id(p))) for p in self.params]

    # ------------------------------------------------------------------ window bookkeeping

    @contextlib.contextmanager
    def capture(self):
        """Record one vote per gradient produced by the backward calls inside this block. Wrap exactly the
        objective's backward: hooks firing outside it (``torch.autograd.grad`` diagnostics, the RL-003 penalty
        gradient added after the mask) are not microbatches and are ignored."""
        self._capture_depth += 1
        try:
            yield self
        finally:
            self._capture_depth -= 1

    @property
    def capturing(self) -> bool:
        return self._capture_depth > 0

    def _observe(self, key: int, grad: torch.Tensor):
        if self._capture_depth == 0:
            return None  # not inside the objective's backward: no vote, no |g|
        acc_dtype = accumulation_dtype(grad.dtype)
        wide = grad.detach().to(acc_dtype)
        magnitude = wide.abs()  # a fresh tensor: safe to keep
        buffer = self.abs_sum[key]
        if buffer is None:
            self.abs_sum[key] = magnitude
        else:
            if buffer.device != magnitude.device:
                magnitude = magnitude.to(buffer.device)
            buffer.add_(magnitude)
        # Half-precision p.grad (bf16/fp16) rounds small agreeing votes (e.g. 256 + 1 -> 256 in bf16) while A grows
        # in fp32, which would falsely attenuate all-positive agreement. Track S in the same wide dtype for those params.
        if grad.dtype != acc_dtype:
            sbuf = self.signed_sum[key]
            if sbuf is None:
                self.signed_sum[key] = wide.clone()
            else:
                if sbuf.device != wide.device:
                    wide = wide.to(sbuf.device)
                sbuf.add_(wide)
        self.votes[key] += 1
        return None  # leave the gradient itself untouched

    def reset(self) -> None:
        """Start a fresh window (after an applied step, a skipped AMP step or an OOM discard)."""
        for key, buffer in self.abs_sum.items():
            if buffer is not None:
                buffer.zero_()
            sbuf = self.signed_sum.get(key)
            if sbuf is not None:
                sbuf.zero_()
            self.votes[key] = 0

    def rescale(self, ratio: float) -> None:
        """Multiply the window's |g_k| (and wide signed) sums by ``ratio``: a RAWR resume at a different AMP scale
        rescales the pending gradients the same way, so c = |S| / A is unchanged."""
        if not (math.isfinite(ratio) and ratio > 0):
            raise ValueError("grad consensus rescale ratio must be finite and positive")
        if ratio == 1.0:
            return
        for buffer in self.abs_sum.values():
            if buffer is not None:
                buffer.mul_(ratio)
        for sbuf in self.signed_sum.values():
            if sbuf is not None:
                sbuf.mul_(ratio)

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    def pending_votes(self) -> int:
        return max(self.votes.values()) if self.votes else 0

    # ------------------------------------------------------------------ the mask

    def apply(self) -> Optional[torch.Tensor]:
        """Scale every pending gradient by m and reset the window. Returns the numel-weighted mean agreement c (0-dim
        tensor on the first gradient's device) or None when no gradient was pending."""
        total_c = None
        count = 0
        for p in self.params:
            grad = p.grad
            if grad is None:
                continue
            buffer = self.abs_sum[id(p)]
            if buffer is None or self.votes[id(p)] == 0:
                raise RuntimeError("grad consensus: a parameter has a pending gradient without recorded microbatch "
                                   "votes (gradient restored or produced outside the captured backward)")
            if buffer.device != grad.device:
                buffer = buffer.to(grad.device)
            with torch.no_grad():
                wide = grad.to(buffer.dtype)  # float32 (float64 for float64 parameters): no half-precision floor
                sbuf = self.signed_sum.get(id(p))
                if sbuf is not None:
                    signed = sbuf.to(grad.device, dtype=buffer.dtype) if sbuf.device != grad.device else sbuf
                else:
                    signed = wide
                moved = buffer > 0
                c = (signed.abs() / torch.where(moved, buffer, torch.ones_like(buffer))).clamp_(0.0, 1.0)
                c.masked_fill_(~moved, 0.0)  # never moved: S is 0 too, the mask is the floor
                m = c if self.power == 1.0 else c.pow(self.power)
                if self.floor:
                    m = self.floor + (1.0 - self.floor) * m
                grad.copy_((wide * m).to(grad.dtype))
                partial = c.float().sum()
            total_c = partial if total_c is None else total_c + partial.to(total_c.device)
            count += c.numel()
        self.last_votes = self.pending_votes()
        self.reset()
        if total_c is None:
            self.last_mean = None
            return None
        self.last_mean = (total_c / count).detach()
        return self.last_mean

    # ------------------------------------------------------------------ RAWR mid-window state

    def state_dict(self, optimizer) -> dict:
        """Accumulators laid out like RAWR's pending gradients: per optimizer group, per parameter (CPU)."""
        sums, signed_sums, votes = [], [], []
        for group in optimizer.param_groups:
            sums.append([None if self.abs_sum.get(id(p)) is None or self.votes.get(id(p), 0) == 0
                         else self.abs_sum[id(p)].detach().cpu().clone() for p in group["params"]])
            signed_sums.append([None if self.signed_sum.get(id(p)) is None or self.votes.get(id(p), 0) == 0
                                else self.signed_sum[id(p)].detach().cpu().clone() for p in group["params"]])
            votes.append([self.votes.get(id(p), 0) for p in group["params"]])
        return {"abs_grad_sum": sums, "signed_grad_sum": signed_sums, "votes": votes,
                "power": self.power, "floor": self.floor}

    def load_state_dict(self, state: dict, optimizer) -> None:
        """Restore accumulators for the given optimizer's parameters; validates before changing anything. Call after
        the pending gradients are restored: every tracked parameter must carry a pending gradient exactly when it has
        votes (a saved gradient with zero votes, or votes without a gradient, is a malformed partial window)."""
        from toolkit.optimizers import pending_grads
        sums, votes = state.get("abs_grad_sum"), state.get("votes")
        signed_sums = state.get("signed_grad_sum")
        groups = optimizer.param_groups
        if not isinstance(sums, list) or not isinstance(votes, list) or len(sums) != len(groups) or len(votes) != len(groups):
            raise ValueError("Invalid grad consensus checkpoint groups")
        if signed_sums is None:
            signed_sums = [[None] * len(g["params"]) for g in groups]
        elif not isinstance(signed_sums, list) or len(signed_sums) != len(groups):
            raise ValueError("Invalid grad consensus signed accumulator groups")
        for group, saved, s_saved, counts in zip(groups, sums, signed_sums, votes):
            if not isinstance(saved, list) or not isinstance(s_saved, list) or not isinstance(counts, list) \
                    or len(saved) != len(group["params"]) or len(s_saved) != len(group["params"]) \
                    or len(counts) != len(group["params"]):
                raise ValueError("Invalid grad consensus checkpoint parameter count")
            for p, buffer, sbuf, count in zip(group["params"], saved, s_saved, counts):
                if type(count) is not int or count < 0:
                    raise ValueError("Invalid grad consensus vote count")
                if buffer is not None and (not torch.is_tensor(buffer) or buffer.shape != p.shape
                                           or not buffer.is_floating_point()):
                    raise ValueError("Invalid grad consensus accumulator shape")
                if sbuf is not None and (not torch.is_tensor(sbuf) or sbuf.shape != p.shape
                                         or not sbuf.is_floating_point()):
                    raise ValueError("Invalid grad consensus signed accumulator shape")
                if (buffer is None) != (count == 0):
                    raise ValueError("Grad consensus accumulator and vote count disagree")
                if sbuf is not None and count == 0:
                    raise ValueError("Grad consensus signed accumulator and vote count disagree")
                if id(p) not in self.abs_sum:
                    if buffer is not None or sbuf is not None:
                        raise ValueError("Grad consensus checkpoint holds a parameter this consensus does not track")
                    continue
                pending, _ = pending_grads.capture(p)
                if (pending is not None) != (count > 0):
                    raise ValueError("Grad consensus votes and the restored pending gradient disagree for a parameter "
                                     "(a pending gradient without votes, or votes without a gradient)")
                if count > 0 and p.dtype != accumulation_dtype(p.dtype) and sbuf is None:
                    raise ValueError("Grad consensus checkpoint for half-precision parameter is missing "
                                     "signed_grad_sum and cannot reconstruct an exact wide agreement mask")
        for group, saved, s_saved, counts in zip(groups, sums, signed_sums, votes):
            for p, buffer, sbuf, count in zip(group["params"], saved, s_saved, counts):
                if id(p) not in self.abs_sum:
                    continue
                acc_dtype = accumulation_dtype(p.dtype)
                self.abs_sum[id(p)] = None if buffer is None else \
                    buffer.to(device=p.device, dtype=acc_dtype).clone()
                self.signed_sum[id(p)] = None if sbuf is None else \
                    sbuf.to(device=p.device, dtype=acc_dtype).clone()
                self.votes[id(p)] = count


def capture_scope(consensus: Optional[GradConsensus]):
    """``consensus.capture()`` or a no-op context when consensus is off: wrap exactly the objective's backward."""
    return contextlib.nullcontext() if consensus is None else consensus.capture()


def check_optimizer_support(train_config, optimizer, steps_in_backward, num_processes: int = 1,
                            do_guided_loss: bool = False) -> None:
    """Startup refusals for ``soft_and``: fused backward-stepping optimizers, parameter swapping, several processes,
    guided/internal-backward losses, and the window shapes ``validate_config`` rejects."""
    if normalize_mode(getattr(train_config, "grad_consensus_mode", None)) is None:
        return
    validate_config(train_config)
    if steps_in_backward:
        raise ValueError(f"grad_consensus_mode soft_and needs the whole window's gradient before the update, but "
                         f"optimizer '{train_config.optimizer}' updates parameters inside backward (fused). Use an "
                         f"unfused optimizer (e.g. optimizer_params fused: false).")
    if getattr(train_config, "do_paramiter_swapping", False):
        raise ValueError("grad_consensus_mode soft_and cannot follow do_paramiter_swapping, which reselects the "
                         "trained parameters every step")
    if do_guided_loss:
        raise ValueError("grad_consensus_mode soft_and does not support guided loss paths, which run their own "
                         "internal backward calls outside the standard microbatch objective.")
    if num_processes is not None and num_processes > 1:
        raise ValueError(f"grad_consensus_mode soft_and is single-process: with {num_processes} processes the reduced "
                         f"gradient S would be divided by each rank's local A, so the replicas would take different "
                         f"updates. Launch with one process.")


def attach_from_config(train_config, optimizer) -> Optional[GradConsensus]:
    """Build and hook the consensus for the optimizer's parameters, or None when off."""
    if validate_config(train_config) is None:
        return None
    return GradConsensus(optimizer, power=train_config.grad_consensus_power, floor=train_config.grad_consensus_floor)
