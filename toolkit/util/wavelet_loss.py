"""Multi-level weighted orthonormal Haar wavelet loss, pure PyTorch (RL-008).

Why this exists: the legacy ``loss_type: wavelet`` (``toolkit/util/losses.py``) runs a one-level ``pytorch_wavelets``
Haar DWT on the residual with equal weights on the four subbands. An orthonormal transform preserves energy
(Parseval), so equal weights give *exactly* the plain MSE: the "wavelet" arm never weighted frequency at all. It also
assumed flow-matching velocity (``noise - model_pred``), halved the spatial size (so subject masks had to be
area-downsampled onto 2x2 Haar blocks, leaking background pixels into foreground gradient) and could not take 5D video.

This module keeps the orthonormal transform and makes the weighting real:

* exact orthonormal 2D Haar analysis/synthesis for any ``(H, W)``, odd sizes included (the trailing row/column is
  passed through into the low band, which is an orthogonal map, so ``IDWT(DWT(x)) == x`` and ``||DWT(x)||^2 == ||x||^2``
  hold for every shape, not only even ones), any number of levels, 4D ``(B, C, H, W)`` and 5D ``(B, C, T, H, W)``;
* an optional one-level orthonormal Haar along ``T`` for video, so temporal flicker gets its own weight;
* the loss acts on the residual ``pred - target`` and therefore works the same for velocity, epsilon and v-prediction;
* subject masks go in *before* the transform as ``sqrt(mask)``, so a ``bg=0`` mask contributes exactly zero energy and
  zero gradient from masked-out pixels, in every subband;
* the elementwise loss comes back in the input shape as ``IDWT(sqrt(w) * DWT(e))^2``, so everything downstream
  (timestep weights, loss multipliers, mean reductions) keeps working unchanged; its sum is the weighted subband energy;
* with all weights ``1.0`` the result is the plain (masked) elementwise MSE, by construction and bit-for-bit through
  the neutral fast path.

Everything here is plain tensor arithmetic (``narrow``/``reshape``/``stack``), float32 or float64, CPU or CUDA, and
safe under ``torch.compile``. No external wavelet package.

Band naming: ``LH`` = low-pass along H, high-pass along W (vertical edges); ``HL`` = high-pass along H, low-pass along W
(horizontal edges); ``HH`` = high-pass along both (corners, fine texture). Level 1 is the finest.
"""
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

_INV_SQRT2 = 0.7071067811865476


# --------------------------------------------------------------------------------------------------------------------
# 1D orthonormal Haar step along one axis, odd lengths pass the last element through into the low band
# --------------------------------------------------------------------------------------------------------------------

def haar1d_split(x: torch.Tensor, dim: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """One orthonormal Haar analysis step along ``dim``.

    Returns ``(low, high)``: ``low`` has ``ceil(n/2)`` entries along ``dim``, ``high`` has ``floor(n/2)``. For odd ``n``
    the trailing element is copied into ``low`` unchanged (an orthogonal passthrough), so the map is orthonormal for
    every length.
    """
    dim = dim % x.dim()
    n = x.shape[dim]
    m = n // 2
    xm = x.movedim(dim, -1)
    pairs = xm.narrow(-1, 0, 2 * m).reshape(*xm.shape[:-1], m, 2)
    a, b = pairs[..., 0], pairs[..., 1]
    low = (a + b) * _INV_SQRT2
    high = (a - b) * _INV_SQRT2
    if n % 2:
        low = torch.cat([low, xm.narrow(-1, 2 * m, 1)], dim=-1)
    return low.movedim(-1, dim), high.movedim(-1, dim)


def haar1d_merge(low: torch.Tensor, high: torch.Tensor, dim: int) -> torch.Tensor:
    """Inverse of :func:`haar1d_split`; the original length is ``low.shape[dim] + high.shape[dim]``."""
    dim = dim % low.dim()
    lm, hm = low.movedim(dim, -1), high.movedim(dim, -1)
    m = hm.shape[-1]
    lo = lm.narrow(-1, 0, m)
    a = (lo + hm) * _INV_SQRT2
    b = (lo - hm) * _INV_SQRT2
    out = torch.stack([a, b], dim=-1).reshape(*lm.shape[:-1], 2 * m)
    if lm.shape[-1] > m:
        out = torch.cat([out, lm.narrow(-1, m, lm.shape[-1] - m)], dim=-1)
    return out.movedim(-1, dim)


# --------------------------------------------------------------------------------------------------------------------
# 2D multi-level analysis / synthesis on the last two axes of any tensor (4D or 5D)
# --------------------------------------------------------------------------------------------------------------------

class HaarCoeffs(NamedTuple):
    """Multi-level 2D Haar coefficients: ``ll`` is the coarsest low band, ``details[j] = (lh, hl, hh)`` for level
    ``j + 1`` (finest first). The shapes are all the inverse needs; ``levels`` is kept for convenience."""
    ll: torch.Tensor
    details: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]

    @property
    def levels(self) -> int:
        return len(self.details)

    def energy(self) -> torch.Tensor:
        total = self.ll.pow(2).sum()
        for lh, hl, hh in self.details:
            total = total + lh.pow(2).sum() + hl.pow(2).sum() + hh.pow(2).sum()
        return total


def haar2d_forward(x: torch.Tensor, levels: int = 1) -> HaarCoeffs:
    """Orthonormal multi-level 2D Haar DWT over the last two axes of ``x`` (any leading dims, so 4D and 5D both work).

    The transform is exactly orthonormal for every ``(H, W)``, odd sizes included. Each level splits the current low
    band into ``LL`` ``(ceil(h/2), ceil(w/2))``, ``LH`` ``(ceil(h/2), floor(w/2))``, ``HL`` ``(floor(h/2), ceil(w/2))``
    and ``HH`` ``(floor(h/2), floor(w/2))``. A level whose low band is already ``1 x 1`` stops early (nothing left to
    split): ``coeffs.levels`` reports how many levels were actually taken.
    """
    if levels < 1:
        raise ValueError(f"levels must be >= 1, got {levels}")
    if x.dim() < 2:
        raise ValueError("haar2d_forward needs at least two trailing spatial axes")
    details = []
    ll = x
    for _ in range(levels):
        if ll.shape[-1] < 2 and ll.shape[-2] < 2:
            break
        low_w, high_w = haar1d_split(ll, -1)
        ll, hl = haar1d_split(low_w, -2)
        lh, hh = haar1d_split(high_w, -2)
        details.append((lh, hl, hh))
    return HaarCoeffs(ll, details)


def haar2d_inverse(coeffs: HaarCoeffs) -> torch.Tensor:
    """Exact inverse of :func:`haar2d_forward`."""
    ll = coeffs.ll
    for lh, hl, hh in reversed(coeffs.details):
        low_w = haar1d_merge(ll, hl, -2)
        high_w = haar1d_merge(lh, hh, -2)
        ll = haar1d_merge(low_w, high_w, -1)
    return ll


# --------------------------------------------------------------------------------------------------------------------
# Subband weights
# --------------------------------------------------------------------------------------------------------------------

def _as_batch_vector(value: Union[float, torch.Tensor], batch: int, ref: torch.Tensor) -> torch.Tensor:
    """A per-sample ``(B,)`` tensor from a Python number, a 0D tensor or a ``(B,)``/``(B, 1, ...)`` tensor."""
    if torch.is_tensor(value):
        v = value.to(device=ref.device, dtype=ref.dtype).reshape(-1)
        if v.numel() == 1:
            v = v.expand(batch)
        elif v.numel() != batch:
            raise ValueError(f"per-sample value has {v.numel()} entries for a batch of {batch}")
        return v
    return torch.full((batch,), float(value), device=ref.device, dtype=ref.dtype)


def hf_gate_from_sigma(sigma: torch.Tensor, power: float = 1.0) -> torch.Tensor:
    """Smooth gate ``g(sigma) = (1 - sigma)^power`` on ``sigma in [0, 1]``: 1 at zero noise (full high-frequency boost),
    0 at pure noise (high-frequency weights fall back to 1.0, i.e. plain MSE). ``power`` shapes the ramp; 1 is linear,
    larger values release the boost earlier (at lower sigma)."""
    s = sigma.clamp(0.0, 1.0)
    return (1.0 - s).pow(power)


def sigma_from_timesteps(timesteps: torch.Tensor, is_flow_matching: bool, scheduler=None,
                         num_train_timesteps: Optional[int] = None) -> torch.Tensor:
    """Return the per-sample noise level in [0, 1] for the HF gate.

    Flow uses the declared timestep scale (1000 by default, 1 for normalized timesteps). DDPM uses
    sqrt(1 - alpha_bar[t]). EDM-style schedules use their sigma table, clamped to the gate's range.
    """
    ts = timesteps.reshape(-1).float()
    if not is_flow_matching:
        alphas = getattr(scheduler, "alphas_cumprod", None)
        if alphas is not None:
            ac = torch.as_tensor(alphas, device=ts.device, dtype=ts.dtype)
            idx = ts.long().clamp(0, ac.shape[0] - 1)
            return (1.0 - ac[idx]).clamp_min(0.0).sqrt()
        sigmas = getattr(scheduler, "sigmas", None)
        if sigmas is not None:
            sigmas = torch.as_tensor(sigmas, device=ts.device, dtype=ts.dtype)
            schedule = getattr(scheduler, "timesteps", None)
            if schedule is None:
                idx = ts.long().clamp(0, sigmas.numel() - 1)
            else:
                # EDM timesteps can be fractional log-sigmas. The extra terminal sigma has no timestep.
                schedule = torch.as_tensor(schedule, device=ts.device, dtype=ts.dtype)
                if sigmas.numel() not in (schedule.numel(), schedule.numel() + 1):
                    raise ValueError("scheduler timesteps and sigmas are misaligned")
                idx = (ts[:, None] - schedule).abs().argmin(dim=1)
            return sigmas[idx].clamp(0.0, 1.0)

    if num_train_timesteps is None:
        config = getattr(scheduler, "config", None)
        num_train_timesteps = getattr(config, "num_train_timesteps", 1000)
    return (ts / float(num_train_timesteps)).clamp(0.0, 1.0)


def band_weights(
    *,
    batch: int,
    levels: int,
    ref: torch.Tensor,
    ll_weight: float = 1.0,
    lh_weight: float = 1.5,
    hl_weight: float = 1.5,
    hh_weight: float = 2.0,
    level_decay: float = 1.0,
    temporal_weight: Optional[float] = None,
    gate: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Per-sample subband weights as ``(B,)`` tensors.

    * ``'ll'``: the coarsest low band.
    * ``'lh', 'hl', 'hh'``: a list per level (finest first). The *boost* above 1.0 decays geometrically with the level,
      ``w_j = 1 + (w - 1) * level_decay^(j - 1)``, so ``level_decay=1`` weights every level alike and ``level_decay=0``
      boosts only the finest level (coarser detail bands stay neutral at 1.0).
    * ``'temporal'``: the extra factor on temporally high-pass coefficients (video only), or ``None``.

    ``gate`` (``(B,)`` in ``[0, 1]``) interpolates every high-frequency boost toward neutral: ``w = 1 + (w - 1) * g``.
    The ``LL`` weight is never gated: at high noise the low band is the one thing still recoverable.
    """
    for name, w in (("ll_weight", ll_weight), ("lh_weight", lh_weight), ("hl_weight", hl_weight),
                    ("hh_weight", hh_weight)):
        if not (float(w) >= 0.0):
            raise ValueError(f"{name} must be a finite number >= 0, got {w}")
    if not (0.0 <= float(level_decay) <= 1.0):
        raise ValueError(f"level_decay must be in [0, 1], got {level_decay}")
    if temporal_weight is not None and not (float(temporal_weight) >= 0.0):
        raise ValueError(f"temporal_weight must be a finite number >= 0, got {temporal_weight}")

    g = torch.ones(batch, device=ref.device, dtype=ref.dtype) if gate is None else _as_batch_vector(gate, batch, ref)

    def gated(w: float, j: int) -> torch.Tensor:
        boost = (float(w) - 1.0) * (float(level_decay) ** j)
        return 1.0 + boost * g

    out: Dict[str, object] = {
        "ll": torch.full((batch,), float(ll_weight), device=ref.device, dtype=ref.dtype),
        "lh": [gated(lh_weight, j) for j in range(levels)],
        "hl": [gated(hl_weight, j) for j in range(levels)],
        "hh": [gated(hh_weight, j) for j in range(levels)],
        "temporal": None if temporal_weight is None else gated(temporal_weight, 0),
    }
    return out


def wavelet_weights_are_neutral(ll_weight, lh_weight, hl_weight, hh_weight, temporal_weight) -> bool:
    ws = [ll_weight, lh_weight, hl_weight, hh_weight] + ([] if temporal_weight is None else [temporal_weight])
    return all(float(w) == 1.0 for w in ws)


# --------------------------------------------------------------------------------------------------------------------
# The loss
# --------------------------------------------------------------------------------------------------------------------

def align_wavelet_mask(mask: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcast a mask to the residual's shape. Accepts ``(B, 1|C, H, W)`` for 4D residuals and ``(B, 1|C, [1|T,] H, W)``
    for 5D ones (a 4D mask on video is shared across frames)."""
    dtype = torch.float64 if like.dtype == torch.float64 else torch.float32
    m = mask.to(device=like.device, dtype=dtype)
    if like.dim() == 5 and m.dim() == 4:
        m = m.unsqueeze(2)
    if m.dim() != like.dim():
        raise ValueError(f"mask has {m.dim()} dims for a {like.dim()}D residual")
    if m.shape[-2:] != like.shape[-2:]:
        leading_shape = m.shape[:-2]
        m = F.interpolate(m.reshape(-1, 1, *m.shape[-2:]), size=like.shape[-2:], mode="area")
        m = m.reshape(*leading_shape, *like.shape[-2:])
    if any(mask_size != 1 and mask_size != size for mask_size, size in zip(m.shape, like.shape)):
        raise ValueError(f"mask shape {tuple(m.shape)} cannot broadcast to residual shape {tuple(like.shape)}")
    return m.clamp_min(0.0)


def _scale(t: torch.Tensor, per_sample: torch.Tensor) -> torch.Tensor:
    return t * per_sample.reshape(-1, *([1] * (t.dim() - 1)))


def _count(t: torch.Tensor) -> int:
    n = 1
    for s in t.shape[1:]:
        n *= int(s)
    return n


def _weighted_coeffs(coeffs: HaarCoeffs, w: Dict[str, torch.Tensor], extra: Optional[torch.Tensor]
                     ) -> Tuple[HaarCoeffs, torch.Tensor]:
    """Scale every band by ``sqrt(weight)`` (times ``sqrt(extra)`` when given) and return the per-sample sum of
    ``weight * count`` used by the energy normalisation."""
    def s(wv: torch.Tensor) -> torch.Tensor:
        return wv if extra is None else wv * extra

    w_ll = s(w["ll"])
    ll = _scale(coeffs.ll, w_ll.sqrt())
    total = w_ll * _count(coeffs.ll)
    details = []
    for j, (lh, hl, hh) in enumerate(coeffs.details):
        w_lh, w_hl, w_hh = s(w["lh"][j]), s(w["hl"][j]), s(w["hh"][j])
        details.append((_scale(lh, w_lh.sqrt()), _scale(hl, w_hl.sqrt()), _scale(hh, w_hh.sqrt())))
        total = total + w_lh * _count(lh) + w_hl * _count(hl) + w_hh * _count(hh)
    return HaarCoeffs(ll, details), total


def _band_rms(coeffs: HaarCoeffs) -> Tuple[torch.Tensor, torch.Tensor]:
    """RMS of the LL coefficients and of all detail coefficients (diagnostics, no grad)."""
    ll_sq = coeffs.ll.detach().pow(2)
    ll_rms = (ll_sq.sum() / max(ll_sq.numel(), 1)).sqrt()
    hf_sum = ll_sq.new_zeros(())
    hf_n = 0
    for lh, hl, hh in coeffs.details:
        for b in (lh, hl, hh):
            hf_sum = hf_sum + b.detach().pow(2).sum()
            hf_n += b.numel()
    hf_rms = (hf_sum / max(hf_n, 1)).sqrt()
    return ll_rms, hf_rms


def weighted_wavelet_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    levels: int = 2,
    ll_weight: float = 1.0,
    lh_weight: float = 1.5,
    hl_weight: float = 1.5,
    hh_weight: float = 2.0,
    level_decay: float = 1.0,
    temporal_weight: Optional[float] = None,
    mask: Optional[torch.Tensor] = None,
    mask_pre_dwt: bool = True,
    sigma: Optional[torch.Tensor] = None,
    hf_sigma_gate: Union[None, float, Callable[[torch.Tensor], torch.Tensor]] = None,
    normalize_energy: bool = True,
    reduction: str = "none",
    fast_neutral: bool = True,
    return_stats: bool = False,
):
    """Weighted multi-level Haar subband loss on the residual ``e = pred - target``.

    Returns the elementwise loss ``IDWT(sqrt(w) * DWT(e_m))^2`` in the input shape (``reduction='none'``), or its mean
    / sum. ``e_m = e * sqrt(clamp(mask, 0))`` when ``mask`` is given and ``mask_pre_dwt`` is true; with
    ``mask_pre_dwt=False`` the mask is multiplied onto the elementwise result after the transform (the legacy behaviour,
    which lets energy from masked-out pixels leak into the weighted result when weights differ from 1).

    * With every weight ``1.0`` this equals ``F.mse_loss(pred, target, reduction='none') * mask`` element for element
      (``fast_neutral`` returns exactly that without transforming; set it false to force the transform, which then
      agrees to float roundoff).
    * ``sigma`` (``(B,)`` noise level in ``[0, 1]``) with ``hf_sigma_gate`` (a power ``p`` for ``(1 - sigma)^p`` or a
      callable ``g(sigma)``) interpolates every high-frequency boost toward 1.0 at high noise.
    * ``temporal_weight`` on a 5D ``(B, C, T, H, W)`` residual adds a one-level orthonormal Haar along ``T``; the
      temporally high-pass half is additionally weighted by it (ignored for 4D input).
    * ``normalize_energy`` rescales so that an isotropic white-noise residual has the same expected loss as MSE
      (the sum of ``weight * coefficient count`` per sample is brought back to the element count), so boosting a band
      never silently scales the learning rate.
    * ``return_stats`` also returns ``{'ll_rms', 'hf_rms'}`` of the unweighted (masked) residual coefficients.
    """
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"reduction must be none|mean|sum, got {reduction}")
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ in shape")
    if pred.dim() not in (4, 5):
        raise ValueError(f"weighted_wavelet_loss expects a 4D or 5D tensor, got {pred.dim()}D")
    work_dtype = torch.float64 if pred.dtype == torch.float64 or target.dtype == torch.float64 else torch.float32
    e = pred.to(work_dtype) - target.to(work_dtype)
    batch = e.shape[0]
    is_video = e.dim() == 5
    temporal = temporal_weight if (is_video and temporal_weight is not None) else None

    m = None
    if mask is not None and torch.is_tensor(mask):
        m = align_wavelet_mask(mask, e)
    elif mask is not None:
        m = e.new_full((), float(mask)).clamp_min(0.0)

    gate = None
    if sigma is not None and hf_sigma_gate is not None:
        s = _as_batch_vector(sigma, batch, e)
        gate = hf_sigma_gate(s) if callable(hf_sigma_gate) else hf_gate_from_sigma(s, float(hf_sigma_gate))
        gate = _as_batch_vector(gate, batch, e)

    neutral = wavelet_weights_are_neutral(ll_weight, lh_weight, hl_weight, hh_weight, temporal)
    stats: Dict[str, torch.Tensor] = {}
    if neutral and fast_neutral:
        # all weights 1: the transform is the identity on the energy, so this *is* the masked MSE. Multiplying the
        # mask after squaring (rather than sqrt before) keeps it bit-identical to mse_loss(...) * mask.
        out = e.pow(2)
        if m is not None:
            out = out * m
        if return_stats:
            with torch.no_grad():
                em = e if m is None else e * m.sqrt()
                if temporal is not None:
                    t_low, t_high = haar1d_split(em, 2)
                    ll_lo, hf_lo = _band_rms(haar2d_forward(t_low, levels))
                    ll_hi, hf_hi = _band_rms(haar2d_forward(t_high, levels))
                    n_lo, n_hi = t_low.numel(), t_high.numel()
                    stats = {
                        "ll_rms": ((ll_lo.pow(2) * n_lo + ll_hi.pow(2) * n_hi) / max(n_lo + n_hi, 1)).sqrt(),
                        "hf_rms": ((hf_lo.pow(2) * n_lo + hf_hi.pow(2) * n_hi) / max(n_lo + n_hi, 1)).sqrt(),
                        "temporal_hf_rms": (t_high.pow(2).sum() / max(n_hi, 1)).sqrt(),
                    }
                else:
                    ll_rms, hf_rms = _band_rms(haar2d_forward(em, levels))
                    stats = {"ll_rms": ll_rms, "hf_rms": hf_rms}
        m = None
    else:
        if m is not None and mask_pre_dwt:
            e = e * m.sqrt()
        w = band_weights(batch=batch, levels=levels, ref=e, ll_weight=ll_weight, lh_weight=lh_weight,
                         hl_weight=hl_weight, hh_weight=hh_weight, level_decay=level_decay,
                         temporal_weight=temporal, gate=gate)
        if temporal is not None:
            t_low, t_high = haar1d_split(e, 2)
            c_low = haar2d_forward(t_low, levels)
            c_high = haar2d_forward(t_high, levels)
            if return_stats:
                ll_lo, hf_lo = _band_rms(c_low)
                ll_hi, hf_hi = _band_rms(c_high)
                n_lo, n_hi = t_low.numel(), t_high.numel()
                stats = {
                    "ll_rms": ((ll_lo.pow(2) * n_lo + ll_hi.pow(2) * n_hi) / max(n_lo + n_hi, 1)).sqrt(),
                    "hf_rms": ((hf_lo.pow(2) * n_lo + hf_hi.pow(2) * n_hi) / max(n_lo + n_hi, 1)).sqrt(),
                    "temporal_hf_rms": (t_high.detach().pow(2).sum() / max(n_hi, 1)).sqrt(),
                }
            wc_low, total_low = _weighted_coeffs(c_low, w, None)
            wc_high, total_high = _weighted_coeffs(c_high, w, w["temporal"])
            total = total_low + total_high
            out = haar1d_merge(haar2d_inverse(wc_low), haar2d_inverse(wc_high), 2)
        else:
            c = haar2d_forward(e, levels)
            if return_stats:
                ll_rms, hf_rms = _band_rms(c)
                stats = {"ll_rms": ll_rms, "hf_rms": hf_rms}
            wc, total = _weighted_coeffs(c, w, None)
            out = haar2d_inverse(wc)
        out = out.pow(2)
        # A positive LL weight guarantees nonzero total for the built-in gates. Only inspect the
        # dynamic total when LL can go away or a caller supplies its own gate.
        if ll_weight < torch.finfo(e.dtype).tiny or callable(hf_sigma_gate):
            message = f"effective wavelet band weight sum is zero for input shape {tuple(e.shape)}"
            positive_total = (total > 0).all()
            if torch.compiler.is_compiling():
                torch._assert_async(positive_total, message)
            elif not positive_total:
                raise ValueError(message)
        if normalize_energy:
            n_per_sample = e[0].numel()
            out = _scale(out, n_per_sample / total)

    if m is not None and not mask_pre_dwt:
        out = out * m

    if reduction == "mean":
        out = out.mean()
    elif reduction == "sum":
        out = out.sum()
    if return_stats:
        return out, stats
    return out


def weighted_wavelet_loss_from_config(pred: torch.Tensor, target: torch.Tensor, train_config, *,
                                      mask: Optional[torch.Tensor] = None, sigma: Optional[torch.Tensor] = None,
                                      mask_pre_dwt: Optional[bool] = None, return_stats: bool = False):
    """:func:`weighted_wavelet_loss` driven by the ``wavelet_*`` fields of a ``TrainConfig``."""
    gate_power = getattr(train_config, "wavelet_hf_sigma_gate_power", None)
    return weighted_wavelet_loss(
        pred, target,
        levels=int(getattr(train_config, "wavelet_levels", 2)),
        ll_weight=float(getattr(train_config, "wavelet_ll_weight", 1.0)),
        lh_weight=float(getattr(train_config, "wavelet_lh_weight", 1.5)),
        hl_weight=float(getattr(train_config, "wavelet_hl_weight", 1.5)),
        hh_weight=float(getattr(train_config, "wavelet_hh_weight", 2.0)),
        level_decay=float(getattr(train_config, "wavelet_level_decay", 1.0)),
        temporal_weight=getattr(train_config, "wavelet_temporal_weight", None),
        mask=mask,
        mask_pre_dwt=bool(getattr(train_config, "wavelet_mask_pre_dwt", True)) if mask_pre_dwt is None else mask_pre_dwt,
        sigma=sigma if gate_power is not None else None,
        hf_sigma_gate=None if gate_power is None else float(gate_power),
        normalize_energy=bool(getattr(train_config, "wavelet_normalize_energy", True)),
        return_stats=return_stats,
    )
