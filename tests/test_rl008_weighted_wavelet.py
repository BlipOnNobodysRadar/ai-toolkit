"""RL-008: multi-level weighted orthonormal Haar wavelet loss (toolkit/util/wavelet_loss.py) and its trainer wiring.

Everything here runs on the CPU. The identities checked:
  * IDWT(DWT(x)) == x and ||DWT(x)||^2 == ||x||^2 for even and odd sizes, 4D and 5D, levels 1..3, float32/float64;
  * all weights 1.0 -> the elementwise masked MSE (bit-identical through the neutral fast path, roundoff through the
    transform);
  * gradcheck in float64 across 4D / 5D-temporal / masked / sigma-gated modes;
  * a bg=0 subject mask applied before the transform contributes zero loss and zero gradient from masked-out pixels
    (1e4 spikes included), where a post-transform mask leaks;
  * the energy normalisation keeps an isotropic Gaussian residual at the MSE scale;
  * TrainConfig keys are typed, validated and known to the strict config check;
  * SDTrainer.calculate_loss dispatch: loss_type mse unchanged bit-for-bit, weighted_wavelet neutral == mse, boosted
    differs, 5D with a 4D mask works, per-band diagnostics are logged.
"""
import itertools
import json
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import yaml

from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
from toolkit import config_modules as cm
from toolkit.config_key_check import check_sections, known_keys
from toolkit.config_modules import TrainConfig
from toolkit.util import wavelet_loss as wl
from toolkit.util.wavelet_loss import (HaarCoeffs, band_weights, haar1d_merge, haar1d_split, haar2d_forward,
                                       haar2d_inverse, hf_gate_from_sigma, sigma_from_timesteps,
                                       weighted_wavelet_loss, weighted_wavelet_loss_from_config)

SHAPES_4D = [(2, 3, 8, 8), (1, 4, 7, 9), (2, 2, 5, 6), (1, 1, 1, 5), (1, 2, 2, 2)]
SHAPES_5D = [(1, 2, 3, 6, 7), (2, 3, 4, 8, 8), (1, 1, 5, 3, 4)]
TOL = {torch.float32: 1e-6, torch.float64: 1e-13}

WAVELET_KEYS = {"wavelet_levels", "wavelet_ll_weight", "wavelet_lh_weight", "wavelet_hl_weight", "wavelet_hh_weight",
                "wavelet_level_decay", "wavelet_temporal_weight", "wavelet_normalize_energy", "wavelet_mask_pre_dwt",
                "wavelet_hf_sigma_gate_power"}


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-30)).item()


# --------------------------------------------------------------------------------------------------------------------
# transform
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", SHAPES_4D + SHAPES_5D)
@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_roundtrip_and_parseval_every_shape(shape, levels, dtype):
    torch.manual_seed(len(shape) * 10 + levels)
    x = torch.randn(*shape, dtype=dtype)
    c = haar2d_forward(x, levels)
    assert isinstance(c, HaarCoeffs)
    assert 1 <= c.levels <= levels
    total = c.ll.numel() + sum(t.numel() for d in c.details for t in d)
    assert total == x.numel()  # a bijection: no coefficient added or dropped by the odd-size passthrough
    back = haar2d_inverse(c)
    assert back.shape == x.shape
    assert (back - x).abs().max().item() < TOL[dtype] * x.abs().max().item()
    assert abs(c.energy().item() / x.pow(2).sum().item() - 1.0) < TOL[dtype]


def test_odd_band_shapes_and_passthrough():
    x = torch.arange(7 * 9, dtype=torch.float64).reshape(1, 1, 7, 9)
    c = haar2d_forward(x, 1)
    lh, hl, hh = c.details[0]
    assert c.ll.shape[-2:] == (4, 5) and lh.shape[-2:] == (4, 4) and hl.shape[-2:] == (3, 5) and hh.shape[-2:] == (3, 4)
    # the trailing column and row survive untouched into the low band (orthogonal passthrough)
    low, high = haar1d_split(x, -1)
    assert torch.equal(low[..., -1], x[..., -1]) and high.shape[-1] == 4
    assert torch.allclose(haar1d_merge(low, high, -1), x, atol=1e-12)


def test_haar_is_orthonormal_on_a_basis():
    # the Jacobian of the flattened transform is orthogonal: J^T J = I (float64)
    x = torch.zeros(1, 1, 5, 6, dtype=torch.float64)
    n = x.numel()
    rows = []
    for i in range(n):
        e = torch.zeros(n, dtype=torch.float64)
        e[i] = 1.0
        c = haar2d_forward(e.reshape_as(x), 2)
        rows.append(torch.cat([c.ll.flatten()] + [t.flatten() for d in c.details for t in d]))
    J = torch.stack(rows)  # (n inputs, n coefficients)
    assert torch.allclose(J @ J.T, torch.eye(n, dtype=torch.float64), atol=1e-12)


def test_levels_stop_when_nothing_is_left_to_split():
    x = torch.randn(1, 1, 2, 2)
    assert haar2d_forward(x, 5).levels == 1
    with pytest.raises(ValueError):
        haar2d_forward(x, 0)


# --------------------------------------------------------------------------------------------------------------------
# neutral weights == masked MSE, elementwise
# --------------------------------------------------------------------------------------------------------------------

def _ref_masked_mse(p, t, mask):
    ref = F.mse_loss(p, t, reduction="none")
    if mask is None:
        return ref
    m = mask.to(ref.dtype)
    if p.dim() == 5:
        m = m.unsqueeze(2)
    return ref * m


@pytest.mark.parametrize("shape", SHAPES_4D[:3] + SHAPES_5D[:2])
@pytest.mark.parametrize("levels", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("masked", [False, True])
def test_unit_weights_equal_mse_elementwise(shape, levels, dtype, masked):
    torch.manual_seed(7)
    p, t = torch.randn(*shape, dtype=dtype), torch.randn(*shape, dtype=dtype)
    mask = (torch.rand(shape[0], 1, *shape[-2:]) * 1.5).to(dtype) if masked else None  # fractional, not just 0/1
    ref = _ref_masked_mse(p, t, mask)
    neutral = dict(levels=levels, ll_weight=1.0, lh_weight=1.0, hl_weight=1.0, hh_weight=1.0, mask=mask,
                   temporal_weight=1.0 if len(shape) == 5 else None)
    fast = weighted_wavelet_loss(p, t, **neutral)
    assert fast.shape == shape and fast.dtype == dtype
    assert torch.equal(fast, ref)  # the neutral fast path is bit-identical to mse_loss(...) * mask
    through = weighted_wavelet_loss(p, t, fast_neutral=False, **neutral)
    assert through.shape == shape
    # through the transform: relative error at float roundoff (float32 ~2e-7, float64 ~1e-15)
    assert _rel(through, ref) < TOL[dtype]
    if dtype is torch.float64:
        assert (through - ref).abs().max().item() < 1e-13
    # ... and the same for a post-transform mask, since the transform is the identity on energy
    through_post = weighted_wavelet_loss(p, t, fast_neutral=False, mask_pre_dwt=False, **neutral)
    assert _rel(through_post, ref) < TOL[dtype]


def test_residual_only_so_prediction_type_does_not_matter():
    torch.manual_seed(1)
    p, t = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    shift = torch.randn(2, 4, 8, 8)
    a = weighted_wavelet_loss(p, t)
    b = weighted_wavelet_loss(p + shift, t + shift)  # epsilon vs velocity vs v-pred differ by what is added to both
    assert torch.allclose(a, b, rtol=1e-5, atol=1e-5)
    assert a.sum().item() > 0


def test_weighted_sum_is_the_weighted_band_energy():
    torch.manual_seed(2)
    p, t = torch.randn(1, 2, 6, 10, dtype=torch.float64), torch.randn(1, 2, 6, 10, dtype=torch.float64)
    w = dict(ll_weight=0.7, lh_weight=1.3, hl_weight=1.9, hh_weight=2.6)
    loss = weighted_wavelet_loss(p, t, levels=2, normalize_energy=False, **w)
    c = haar2d_forward(p - t, 2)
    expected = w["ll_weight"] * c.ll.pow(2).sum()
    for lh, hl, hh in c.details:
        expected = expected + w["lh_weight"] * lh.pow(2).sum() + w["hl_weight"] * hl.pow(2).sum() \
            + w["hh_weight"] * hh.pow(2).sum()
    assert abs(loss.sum().item() / expected.item() - 1.0) < 1e-13


# --------------------------------------------------------------------------------------------------------------------
# gradients
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("case", ["plain4d", "odd4d", "video_temporal", "masked", "sigma_gated", "post_mask"])
def test_gradcheck_float64(case):
    torch.manual_seed(3)
    kw = dict(levels=2, reduction="sum")
    shape = (1, 2, 6, 6)
    if case == "odd4d":
        shape = (1, 2, 5, 7)
        kw["levels"] = 3
    elif case == "video_temporal":
        shape = (1, 1, 3, 4, 4)
        kw["temporal_weight"] = 1.5
    elif case == "masked":
        shape = (1, 2, 5, 7)
        kw["mask"] = (torch.rand(1, 1, 5, 7) > 0.4).double()
    elif case == "post_mask":
        kw["mask"] = torch.rand(1, 1, 6, 6, dtype=torch.float64)
        kw["mask_pre_dwt"] = False
    elif case == "sigma_gated":
        shape = (2, 1, 4, 4)
        kw["sigma"] = torch.tensor([0.2, 0.9], dtype=torch.float64)
        kw["hf_sigma_gate"] = 2.0
    p = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    t = torch.randn(*shape, dtype=torch.float64)
    assert torch.autograd.gradcheck(lambda x: weighted_wavelet_loss(x, t, **kw), (p,), eps=1e-6, atol=1e-7)


def test_dynamo_traces_one_graph():
    torch._dynamo.reset()
    for kw, shape in [({}, (2, 2, 6, 6)), ({"temporal_weight": 1.5}, (2, 1, 3, 6, 6)),
                      ({"mask": torch.rand(2, 1, 6, 6)}, (2, 2, 6, 6)),
                      ({"sigma": torch.tensor([0.2, 0.9]), "hf_sigma_gate": 2.0}, (2, 2, 6, 6))]:
        a, b = torch.randn(*shape), torch.randn(*shape)
        f = torch.compile(lambda x, y: weighted_wavelet_loss(x, y, levels=2, **kw), backend="aot_eager", fullgraph=True)
        assert torch.allclose(f(a, b), weighted_wavelet_loss(a, b, levels=2, **kw))
    torch._dynamo.reset()


# --------------------------------------------------------------------------------------------------------------------
# background leakage
# --------------------------------------------------------------------------------------------------------------------

def _leak_fixture(spike=1e4, boundary=3):
    # subject = columns [0, boundary), background = the rest, boundary deliberately off the dyadic grid
    B, C, H, W = 1, 2, 8, 8
    mask = torch.zeros(B, 1, H, W)
    mask[..., :, :boundary] = 1.0
    target = torch.zeros(B, C, H, W)
    target[..., :, boundary:] = spike  # huge error only where the mask is zero
    target[..., 1::3, :boundary] = 0.5  # a modest, legitimate foreground error too
    return mask, target, boundary


def test_pre_dwt_mask_has_zero_background_leakage():
    mask, target, b = _leak_fixture()
    pred = torch.zeros_like(target, requires_grad=True)
    loss = weighted_wavelet_loss(pred, target, levels=2, mask=mask, mask_pre_dwt=True)
    loss.sum().backward()
    # zero gradient from every masked-out pixel, 1e4 spikes notwithstanding
    assert pred.grad[..., :, b:].abs().max().item() == 0.0
    # and the foreground sees exactly what it would with the background error absent
    pred2 = torch.zeros_like(target, requires_grad=True)
    clean = target.clone()
    clean[..., :, b:] = 0.0
    weighted_wavelet_loss(pred2, clean, levels=2, mask=mask, mask_pre_dwt=True).sum().backward()
    assert torch.allclose(pred.grad, pred2.grad, rtol=1e-5, atol=1e-6)
    # the loss sum is finite and small (only the 0.5 foreground error, boosted)
    assert loss.sum().item() < 1e3


def test_post_dwt_mask_leaks_background_energy_and_gradient():
    mask, target, b = _leak_fixture()
    pred = torch.zeros_like(target, requires_grad=True)
    loss = weighted_wavelet_loss(pred, target, levels=2, mask=mask, mask_pre_dwt=False)
    loss.sum().backward()
    assert loss.sum().item() > 1e5  # background spikes spread by the HF weighting into the kept columns
    assert pred.grad[..., :, b:].abs().max().item() > 1.0  # masked-out pixels receive gradient
    # the legacy half-resolution loss with an area-downsampled mask (what SDTrainer had to do for loss_type wavelet)
    c = haar2d_forward(target - pred.detach(), 1)
    half = torch.cat([c.ll, *c.details[0]], 1).pow(2)
    mm = F.interpolate(mask, size=half.shape[-2:], mode="area")
    assert (half * mm).sum().item() > 1e7


def test_fractional_mask_is_sqrt_before_squaring():
    torch.manual_seed(4)
    p, t = torch.randn(2, 3, 6, 6), torch.randn(2, 3, 6, 6)
    mask = torch.rand(2, 1, 6, 6) * 2
    # with neutral weights, pre and post masking coincide (energy identity), so sqrt-before == multiply-after
    pre = weighted_wavelet_loss(p, t, ll_weight=1, lh_weight=1, hl_weight=1, hh_weight=1, mask=mask, fast_neutral=False)
    post = weighted_wavelet_loss(p, t, ll_weight=1, lh_weight=1, hl_weight=1, hh_weight=1, mask=mask,
                                 mask_pre_dwt=False, fast_neutral=False)
    assert torch.allclose(pre, post, rtol=1e-5, atol=1e-6)
    # negative mask values are clamped (sqrt of a negative would be nan)
    assert torch.isfinite(weighted_wavelet_loss(p, t, mask=mask - 1.0)).all()


# --------------------------------------------------------------------------------------------------------------------
# weights, normalisation, gate, temporal
# --------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(64, 4, 32, 32), (48, 4, 31, 29), (16, 2, 6, 24, 24)])
@pytest.mark.parametrize("weights", [(1.0, 1.5, 1.5, 2.0), (1.0, 3.0, 3.0, 6.0), (0.5, 1.0, 1.0, 1.0)])
def test_energy_normalisation_keeps_white_noise_at_mse_scale(shape, weights):
    torch.manual_seed(5)
    e = torch.randn(*shape) * 0.7
    zero = torch.zeros_like(e)
    ll, lh, hl, hh = weights
    kw = dict(levels=2, ll_weight=ll, lh_weight=lh, hl_weight=hl, hh_weight=hh,
              temporal_weight=1.5 if len(shape) == 5 else None)
    mse = e.pow(2).mean().item()
    normalised = weighted_wavelet_loss(e, zero, normalize_energy=True, **kw).mean().item()
    raw = weighted_wavelet_loss(e, zero, normalize_energy=False, **kw).mean().item()
    assert abs(normalised / mse - 1.0) < 0.02  # sampling noise only
    # without it the scale is sum(w_k n_k) / N (test_energy_normalisation_is_exact_in_expectation has the exact
    # value): a silent LR change whenever the weights are not all 1 (3 % for ll 0.5 at two levels, 60 % for the default boost)
    assert abs(raw / mse - 1.0) > 0.02


def test_energy_normalisation_is_exact_in_expectation():
    # E[white-noise loss] = sum_k w_k n_k / N exactly; the normaliser divides that out
    shape = (1, 1, 7, 9)
    w = band_weights(batch=1, levels=2, ref=torch.zeros(1), ll_weight=1.0, lh_weight=1.5, hl_weight=1.5, hh_weight=2.0)
    c = haar2d_forward(torch.zeros(*shape), 2)
    expected = w["ll"].item() * c.ll.numel()
    for j, (lh, hl, hh) in enumerate(c.details):
        expected += w["lh"][j].item() * lh.numel() + w["hl"][j].item() * hl.numel() + w["hh"][j].item() * hh.numel()
    # identity basis: the trace of the weighted quadratic form equals that sum
    n = 63
    tot_raw = tot_norm = 0.0
    for i in range(n):
        e = torch.zeros(n, dtype=torch.float64)
        e[i] = 1.0
        e = e.reshape(*shape)
        z = torch.zeros_like(e)
        tot_raw += weighted_wavelet_loss(e, z, levels=2, normalize_energy=False).sum().item()
        tot_norm += weighted_wavelet_loss(e, z, levels=2, normalize_energy=True).sum().item()
    assert abs(tot_raw - expected) < 1e-9
    assert abs(tot_norm - n) < 1e-9


def test_level_decay_semantics():
    ref = torch.zeros(1)
    w = band_weights(batch=1, levels=3, ref=ref, hh_weight=3.0, level_decay=0.5)
    assert [round(v.item(), 6) for v in w["hh"]] == [3.0, 2.0, 1.5]  # boost 2.0 -> 1.0 -> 0.5 above neutral
    w0 = band_weights(batch=1, levels=3, ref=ref, hh_weight=3.0, level_decay=0.0)
    assert [v.item() for v in w0["hh"]] == [3.0, 1.0, 1.0]  # only the finest level is boosted
    w1 = band_weights(batch=1, levels=3, ref=ref, hh_weight=3.0, level_decay=1.0)
    assert [v.item() for v in w1["hh"]] == [3.0, 3.0, 3.0]
    with pytest.raises(ValueError):
        band_weights(batch=1, levels=1, ref=ref, level_decay=1.5)
    with pytest.raises(ValueError):
        band_weights(batch=1, levels=1, ref=ref, hh_weight=-1.0)


def test_sigma_gate_interpolates_hf_boost_toward_mse():
    torch.manual_seed(6)
    p, t = torch.randn(4, 2, 8, 8), torch.randn(4, 2, 8, 8)
    sigma = torch.tensor([0.0, 0.3, 0.7, 1.0])
    gated = weighted_wavelet_loss(p, t, levels=2, sigma=sigma, hf_sigma_gate=1.0, normalize_energy=False)
    full = weighted_wavelet_loss(p, t, levels=2, normalize_energy=False)
    mse = F.mse_loss(p, t, reduction="none")
    per = lambda x: x.sum([1, 2, 3])
    assert torch.allclose(per(gated)[0], per(full)[0], rtol=1e-5)  # sigma 0: the whole boost
    assert torch.allclose(per(gated)[3], per(mse)[3], rtol=1e-5)  # sigma 1: plain MSE
    ratio = per(gated) / per(mse)
    assert ratio[0] > ratio[1] > ratio[2] > ratio[3] > 0.999  # monotone in between
    # the LL weight is never gated
    low_only = weighted_wavelet_loss(p, t, levels=2, ll_weight=0.5, lh_weight=1, hl_weight=1, hh_weight=1,
                                     sigma=torch.ones(4), hf_sigma_gate=1.0, normalize_energy=False, fast_neutral=False)
    low_ref = weighted_wavelet_loss(p, t, levels=2, ll_weight=0.5, lh_weight=1, hl_weight=1, hh_weight=1,
                                    normalize_energy=False, fast_neutral=False)
    assert torch.allclose(low_only, low_ref, rtol=1e-5, atol=1e-6)
    # a callable gate works too, and power shapes the ramp
    g1, g3 = hf_gate_from_sigma(torch.tensor([0.5]), 1.0).item(), hf_gate_from_sigma(torch.tensor([0.5]), 3.0).item()
    assert g1 == pytest.approx(0.5) and g3 == pytest.approx(0.125)
    custom = weighted_wavelet_loss(p, t, levels=2, sigma=sigma, hf_sigma_gate=lambda s: torch.zeros_like(s),
                                   normalize_energy=False)
    assert torch.allclose(custom, mse, rtol=1e-5, atol=1e-6)


def test_sigma_from_timesteps_flow_and_ddpm():
    ts = torch.tensor([0.0, 250.0, 999.0])
    assert torch.allclose(sigma_from_timesteps(ts, True), torch.tensor([0.0, 0.25, 0.999]))
    betas = torch.linspace(0.00085, 0.012, 1000)
    sched = SimpleNamespace(alphas_cumprod=torch.cumprod(1.0 - betas, 0))
    s = sigma_from_timesteps(ts, False, sched)
    assert torch.allclose(s, (1 - sched.alphas_cumprod[ts.long()]).sqrt())
    assert s[0] < s[1] < s[2] and s[2] > 0.99


def test_sigma_from_timesteps_normalized_flow_and_edm():
    ts = torch.tensor([[0.25], [1.0]])
    assert torch.equal(sigma_from_timesteps(ts, True, num_train_timesteps=1), ts.flatten())
    normalized = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1))
    assert torch.equal(sigma_from_timesteps(ts, True, normalized), ts.flatten())
    standard = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    assert torch.equal(sigma_from_timesteps(ts, True, standard), ts.flatten() / 1000)

    edm = SimpleNamespace(timesteps=torch.tensor([0.75, -0.5, -1.25]),
                          sigmas=torch.tensor([4.0, 0.25, 0.05, 0.0]))
    assert torch.equal(sigma_from_timesteps(edm.timesteps[[2, 0, 1]], False, edm),
                       torch.tensor([0.05, 1.0, 0.25]))
    indexed = SimpleNamespace(sigmas=[0.625, 0.25, 0.125])
    assert torch.equal(sigma_from_timesteps(torch.tensor([2, 0]), False, indexed), torch.tensor([0.125, 0.625]))


def test_normalized_energy_sigma_gradient_matches_finite_difference():
    pred = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    sigma = torch.tensor([0.5], dtype=torch.float64, requires_grad=True)

    def loss(noise_level):
        return weighted_wavelet_loss(pred, torch.zeros_like(pred), sigma=noise_level,
                                     hf_sigma_gate=1.0, reduction="mean")

    grad, = torch.autograd.grad(loss(sigma), sigma)
    assert grad.item() == pytest.approx(0.32)
    assert torch.autograd.gradcheck(loss, (sigma,))


@pytest.mark.parametrize("normalize_energy", [True, False])
@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (1, 1, 2, 1, 1), (1, 1, 4, 1)])
def test_zero_effective_wavelet_weight_raises(shape, normalize_energy):
    pred = torch.ones(shape)
    with pytest.raises(ValueError, match="effective wavelet band weight sum is zero for input shape"):
        weighted_wavelet_loss(pred, torch.zeros_like(pred), ll_weight=0, lh_weight=2, hl_weight=0, hh_weight=0,
                              temporal_weight=4.0, normalize_energy=normalize_energy)


@pytest.mark.parametrize("neutral", [True, False])
@pytest.mark.parametrize("pre_dwt", [True, False])
def test_wavelet_clamps_negative_mask(neutral, pre_dwt):
    weights = dict(lh_weight=1, hl_weight=1, hh_weight=1) if neutral else {}
    pred = torch.ones(1, 1, 2, 2, requires_grad=True)
    for mask in (-1.0, -torch.ones_like(pred)):
        loss = weighted_wavelet_loss(pred, torch.zeros_like(pred), mask=mask, mask_pre_dwt=pre_dwt,
                                     reduction="sum", **weights)
        assert loss.item() == 0.0
        grad, = torch.autograd.grad(loss, pred)
        assert torch.count_nonzero(grad).item() == 0


@pytest.mark.parametrize("fast_neutral", [True, False])
def test_wavelet_single_frame_stats(fast_neutral):
    pred = torch.tensor([[[[[1.0, 2.0], [3.0, 4.0]]]]])
    weights = dict(lh_weight=1, hl_weight=1, hh_weight=1)
    loss, stats = weighted_wavelet_loss(pred, torch.zeros_like(pred), temporal_weight=1.0,
                                        fast_neutral=fast_neutral, return_stats=True, **weights)
    assert torch.isfinite(loss).all()
    assert stats["ll_rms"].item() == pytest.approx(5.0)
    assert stats["temporal_hf_rms"].item() == 0.0


def test_temporal_weight_targets_flicker_only():
    e = torch.zeros(1, 2, 4, 4, 4)
    e[:, :, 0::2] = 1.0
    e[:, :, 1::2] = -1.0  # frame-to-frame flicker, spatially flat
    zero = torch.zeros_like(e)
    neutral = dict(ll_weight=1.0, lh_weight=1.0, hl_weight=1.0, hh_weight=1.0, normalize_energy=False, levels=1)
    flick = weighted_wavelet_loss(e, zero, temporal_weight=3.0, **neutral)
    assert flick.shape == e.shape
    assert flick.sum().item() == pytest.approx(3.0 * e.pow(2).sum().item(), rel=1e-5)
    static = torch.ones(1, 2, 4, 4, 4) * torch.randn(1, 2, 1, 4, 4)  # constant over time: no temporal HF
    s = weighted_wavelet_loss(static, torch.zeros_like(static), temporal_weight=3.0, **neutral)
    assert s.sum().item() == pytest.approx(static.pow(2).sum().item(), rel=1e-5)
    # 4D input ignores the temporal weight
    p4 = torch.randn(1, 2, 4, 4)
    assert torch.equal(weighted_wavelet_loss(p4, torch.zeros_like(p4), temporal_weight=3.0, **neutral),
                       weighted_wavelet_loss(p4, torch.zeros_like(p4), **neutral))
    # odd frame count passes the last frame through
    e5 = torch.randn(1, 1, 5, 4, 4, dtype=torch.float64)
    l5 = weighted_wavelet_loss(e5, torch.zeros_like(e5), temporal_weight=1.0, fast_neutral=False, **neutral)
    assert (l5 - e5.pow(2)).abs().max().item() < 1e-13


def test_return_stats_and_reductions():
    torch.manual_seed(8)
    p, t = torch.randn(2, 2, 8, 8), torch.randn(2, 2, 8, 8)
    loss, stats = weighted_wavelet_loss(p, t, return_stats=True)
    assert set(stats) == {"ll_rms", "hf_rms"} and all(v.ndim == 0 and not v.requires_grad for v in stats.values())
    c = haar2d_forward(p - t, 2)
    assert stats["ll_rms"].item() == pytest.approx(c.ll.pow(2).mean().sqrt().item(), rel=1e-5)
    assert weighted_wavelet_loss(p, t, reduction="mean").item() == pytest.approx(loss.mean().item(), rel=1e-6)
    assert weighted_wavelet_loss(p, t, reduction="sum").item() == pytest.approx(loss.sum().item(), rel=1e-6)
    v, vs = weighted_wavelet_loss(torch.randn(1, 1, 4, 4, 4), torch.zeros(1, 1, 4, 4, 4), temporal_weight=1.5,
                                  return_stats=True)
    assert "temporal_hf_rms" in vs
    with pytest.raises(ValueError):
        weighted_wavelet_loss(p, t, reduction="bogus")
    with pytest.raises(ValueError):
        weighted_wavelet_loss(torch.randn(3, 4), torch.randn(3, 4))
    with pytest.raises(ValueError):
        weighted_wavelet_loss(p, t[:1])


def test_half_precision_inputs_accumulate_in_float32():
    p, t = torch.randn(1, 2, 8, 8).to(torch.bfloat16), torch.randn(1, 2, 8, 8).to(torch.bfloat16)
    out = weighted_wavelet_loss(p, t)
    assert out.dtype == torch.float32
    assert torch.allclose(out.sum(), weighted_wavelet_loss(p.float(), t.float()).sum())


# --------------------------------------------------------------------------------------------------------------------
# config
# --------------------------------------------------------------------------------------------------------------------

def test_train_config_defaults_and_known_keys():
    cfg = TrainConfig()
    assert cfg.loss_type == "mse"
    assert (cfg.wavelet_levels, cfg.wavelet_ll_weight, cfg.wavelet_lh_weight, cfg.wavelet_hl_weight,
            cfg.wavelet_hh_weight, cfg.wavelet_level_decay) == (2, 1.0, 1.5, 1.5, 2.0, 1.0)
    assert cfg.wavelet_temporal_weight is None and cfg.wavelet_hf_sigma_gate_power is None
    assert cfg.wavelet_normalize_energy is True and cfg.wavelet_mask_pre_dwt is True
    assert WAVELET_KEYS <= known_keys(cm.TrainConfig)


def test_strict_config_check_accepts_every_wavelet_key(monkeypatch):
    monkeypatch.setenv("AITK_STRICT_CONFIG", "1")
    train = {"loss_type": "weighted_wavelet", "wavelet_levels": 3, "wavelet_ll_weight": 1.0, "wavelet_lh_weight": 1.5,
             "wavelet_hl_weight": 1.5, "wavelet_hh_weight": 2.0, "wavelet_level_decay": 0.5,
             "wavelet_temporal_weight": 1.5, "wavelet_normalize_energy": True, "wavelet_mask_pre_dwt": True,
             "wavelet_hf_sigma_gate_power": 2.0, "steps": 10, "lr": 1e-4}
    assert check_sections([("train", train, cm.TrainConfig)], log=lambda *_: None) == []
    cfg = TrainConfig(**train)
    assert cfg.wavelet_levels == 3 and cfg.wavelet_hf_sigma_gate_power == 2.0
    with pytest.raises(ValueError):
        check_sections([("train", {**train, "wavelet_lh_wieght": 1.5}, cm.TrainConfig)], log=lambda *_: None)


@pytest.mark.parametrize("bad", [
    {"wavelet_levels": 0}, {"wavelet_levels": 1.5}, {"wavelet_levels": True}, {"wavelet_hh_weight": -0.1},
    {"wavelet_ll_weight": float("nan")}, {"wavelet_level_decay": 1.5}, {"wavelet_level_decay": -0.1},
    {"wavelet_temporal_weight": -1.0}, {"wavelet_hf_sigma_gate_power": 0.0}, {"wavelet_hf_sigma_gate_power": -2.0},
    {"wavelet_normalize_energy": "yes"}, {"wavelet_mask_pre_dwt": 1},
])
def test_train_config_rejects_bad_wavelet_values(bad):
    with pytest.raises(ValueError):
        TrainConfig(loss_type="weighted_wavelet", **bad)
    TrainConfig(loss_type="mse", **bad)  # other losses never read them, so they are not policed


@pytest.mark.parametrize(("options", "message"), [
    (dict(wavelet_ll_weight=0, wavelet_lh_weight=0, wavelet_hl_weight=0, wavelet_hh_weight=0), "positive sum"),
    (dict(loss_target="source"), "loss_target='source'"),
    (dict(loss_target="unaugmented"), "loss_target='unaugmented'"),
    (dict(training_extras={}), "training_extras loss override"),
])
def test_train_config_rejects_incompatible_wavelet_options(options, message):
    with pytest.raises(ValueError, match=message):
        TrainConfig(loss_type="weighted_wavelet", **options)
    TrainConfig(loss_type="mse", **options)


# --------------------------------------------------------------------------------------------------------------------
# trainer dispatch
# --------------------------------------------------------------------------------------------------------------------

def _make_trainer(loss_type="mse", flow=True, scheduler=None, **train_kwargs):
    trainer = SDTrainer.__new__(SDTrainer)
    trainer.train_config = TrainConfig(loss_type=loss_type, dtype="fp32", **train_kwargs)
    trainer.device_torch = torch.device("cpu")
    trainer.dfe = None
    trainer.additional_logs = {}
    trainer.network = None
    trainer.adapter = None
    trainer.training_extras = None
    trainer.sd = SimpleNamespace(
        is_flow_matching=flow,
        prediction_type="flow" if flow else "epsilon",
        x0_pred=False,
        scale_loss=lambda loss: loss,
        noise_scheduler=scheduler if scheduler is not None else SimpleNamespace(),
    )
    return trainer


def _make_batch(latents, multipliers=None):
    return SimpleNamespace(
        latents=latents,
        mask_tensor=None,
        loss_multiplier_list=list(multipliers) if multipliers is not None else [1.0] * latents.shape[0],
        get_is_reg_list=lambda: [False] * latents.shape[0],
        sigmas=None,
    )


NEUTRAL_WEIGHTS = dict(wavelet_lh_weight=1.0, wavelet_hl_weight=1.0, wavelet_hh_weight=1.0)


def _calculate_loss(trainer, pred, mask=1.0, prior=None):
    zero = torch.zeros_like(pred)
    return trainer.calculate_loss(noise_pred=pred, noise=zero, noisy_latents=zero, timesteps=torch.tensor([500.0]),
                                  batch=_make_batch(zero), mask_multiplier=mask, prior_pred=prior)


@pytest.mark.parametrize("bypass", ["source", "unaugmented", "training_extras"])
def test_weighted_wavelet_rejects_runtime_loss_bypasses(bypass):
    trainer = _make_trainer("weighted_wavelet")
    if bypass == "training_extras":
        trainer.training_extras = SimpleNamespace(bridge=SimpleNamespace(element_loss=lambda *_: 7))
    else:
        trainer.train_config.loss_target = bypass
    with pytest.raises(ValueError, match=f"weighted_wavelet is incompatible with .*{bypass}"):
        _calculate_loss(trainer, torch.ones(1, 1, 2, 2))


def test_weighted_wavelet_mask_area_resize_matches_mse():
    pred = torch.ones(1, 1, 2, 2)
    checker = torch.tensor([[0.0, 1.0], [1.0, 0.0]]).repeat(2, 2).view(1, 1, 4, 4)
    mse = _calculate_loss(_make_trainer("mse"), pred, checker)
    neutral = _make_trainer("weighted_wavelet", **NEUTRAL_WEIGHTS)
    assert mse.item() == 0.5
    assert torch.equal(_calculate_loss(neutral, pred, checker), mse)


@pytest.mark.parametrize("pre_dwt", [True, False])
@pytest.mark.parametrize("resize", [False, True])
def test_weighted_wavelet_native_video_mask(pre_dwt, resize, capsys):
    pred = torch.tensor([1.0, 5.0, 2.0]).view(1, 1, 3, 1, 1).repeat(1, 2, 1, 1, 1).requires_grad_()
    mask = torch.tensor([1.0, 0.0, 0.0]).view(1, 1, 3, 1, 1)
    if resize:
        mask = mask * torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    trainer = _make_trainer("weighted_wavelet", wavelet_mask_pre_dwt=pre_dwt, **NEUTRAL_WEIGHTS)
    loss = _calculate_loss(trainer, pred, mask)
    assert loss.item() == pytest.approx((0.5 if resize else 1.0) / 3)
    assert "Could not apply mask" not in capsys.readouterr().out
    loss.backward()
    assert torch.count_nonzero(pred.grad[:, :, 1:]).item() == 0


@pytest.mark.parametrize("prior_divergence", [True, False])
@pytest.mark.parametrize("foreground", [0.0, 1.0])
def test_neutral_wavelet_masks_auxiliary_loss_like_mse(prior_divergence, foreground):
    pred = torch.tensor([[[[foreground, 2.0]]]], requires_grad=True)
    mask = torch.tensor([[[[1.0, 0.0]]]])
    prior = torch.zeros_like(pred)
    mse = _make_trainer("mse", do_prior_divergence=prior_divergence)
    neutral = _make_trainer("weighted_wavelet", do_prior_divergence=prior_divergence, **NEUTRAL_WEIGHTS)
    for trainer in (mse, neutral):
        trainer.sd.dopsd_self_ref = not prior_divergence
    reference = _calculate_loss(mse, pred, mask, prior)
    loss = _calculate_loss(neutral, pred, mask, prior)
    assert torch.equal(loss, reference)
    assert loss.item() == (0.0 if prior_divergence else foreground ** 2)
    grad, = torch.autograd.grad(loss, pred)
    reference_grad, = torch.autograd.grad(reference, pred)
    assert torch.equal(grad, reference_grad)
    assert grad[..., 1].item() == 0.0


def test_boosted_wavelet_masks_dopsd_bleed_with_nonzero_primary_loss():
    pred = torch.tensor([[[[1.0, 2.0], [0.0, 0.0]]]], requires_grad=True)
    mask = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]])
    trainer = _make_trainer("weighted_wavelet")
    trainer.sd.dopsd_self_ref = True
    loss = _calculate_loss(trainer, pred, mask, torch.zeros_like(pred))
    loss.backward()
    assert loss.item() > 0 and pred.grad[..., 0, 0].item() > 0
    assert torch.count_nonzero(pred.grad[mask == 0]).item() == 0

    # Excluded pixel spike (0 -> 10000) must not perturb bleed_scale or foreground gradient
    p0 = torch.tensor([[[[1.0, 0.0], [0.0, 0.0]]]], requires_grad=True)
    p1 = torch.tensor([[[[1.0, 10000.0], [0.0, 0.0]]]], requires_grad=True)
    g0, = torch.autograd.grad(_calculate_loss(trainer, p0, mask, torch.zeros_like(p0)), p0)
    g1, = torch.autograd.grad(_calculate_loss(trainer, p1, mask, torch.zeros_like(p1)), p1)
    assert g0[..., 0, 0].item() == pytest.approx(g1[..., 0, 0].item(), rel=1e-6, abs=1e-6)
    assert g1[..., 0, 1].item() == 0.0


@pytest.mark.parametrize("model_name", ["wan", "ltx"])
def test_weighted_wavelet_combines_subject_and_model_masks_before_temporal_haar(model_name):
    if model_name == "wan":
        from extensions_built_in.diffusion_models.wan22.wan22_5b_model import Wan225bModel as model
    else:
        from extensions_built_in.diffusion_models.ltx2.ltx2 import LTX2Model as model

    trainer = _make_trainer("weighted_wavelet", wavelet_temporal_weight=4.0)
    trainer.sd.take_loss_mask = model.take_loss_mask.__get__(trainer.sd)
    trainer.sd.scale_loss = model.scale_loss.__get__(trainer.sd)
    model_mask = torch.tensor([0.0, 1.0]).view(1, 1, 2, 1, 1)
    for residual, subject_mask in [([1.0, 0.0], 1.0), ([1.0, 10.0], torch.zeros(1, 1, 1, 1))]:
        trainer.sd._i2v_loss_mask = model_mask
        pred = torch.tensor(residual).view_as(model_mask).requires_grad_()
        loss = _calculate_loss(trainer, pred, subject_mask)
        assert loss.item() == 0.0
        loss.backward()
        assert torch.count_nonzero(pred.grad).item() == 0
        assert trainer.sd._i2v_loss_mask is None

    # Inverted mask prior must also respect the consumed model mask on conditioned frames
    trainer_prior = _make_trainer("weighted_wavelet", wavelet_temporal_weight=4.0, inverted_mask_prior=True)
    trainer_prior.sd.take_loss_mask = model.take_loss_mask.__get__(trainer_prior.sd)
    trainer_prior.sd.scale_loss = model.scale_loss.__get__(trainer_prior.sd)
    trainer_prior.sd._i2v_loss_mask = model_mask
    pred_prior = torch.tensor([1.0, 0.0]).view_as(model_mask).requires_grad_()
    zero_prior = torch.zeros_like(model_mask)
    loss_prior = trainer_prior.calculate_loss(
        noise_pred=pred_prior, noise=zero_prior, noisy_latents=zero_prior, timesteps=torch.tensor([500.0]),
        batch=_make_batch(zero_prior), mask_multiplier=zero_prior,
        prior_pred=zero_prior, prior_mask_multiplier=torch.ones_like(model_mask),
    )
    assert loss_prior.item() == 0.0
    loss_prior.backward()
    assert torch.count_nonzero(pred_prior.grad).item() == 0

    trainer.sd._i2v_loss_mask = model_mask
    pred = torch.tensor([0.0, 1.0]).view_as(model_mask)
    # Normalized so a retained unit residual in one of two frames has unit loss.
    assert _calculate_loss(trainer, pred).item() == pytest.approx(1.0)


@pytest.mark.parametrize("latent_channels", [4, 16])
def test_weighted_wavelet_turbo_masks_before_spatial_haar(latent_channels):
    trainer = _make_trainer("weighted_wavelet", train_turbo=True)
    trainer.process_output_for_turbo = lambda pred, *_: (pred[:, :3], torch.zeros_like(pred[:, :3]))
    pred = torch.tensor([0.0, 2.0]).view(1, 1, 1, 2).repeat(1, latent_channels, 1, 1).requires_grad_()
    latent_mask = torch.zeros_like(pred)
    latent_mask[:, 3:, :, 0] = 1.0
    loss = _calculate_loss(trainer, pred, latent_mask)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.count_nonzero(pred.grad).item() == 0
    assert _calculate_loss(trainer, pred, torch.ones(1, 1, 1, 1)).item() > 0.0


def _inputs(shape, seed=11):
    g = torch.Generator().manual_seed(seed)
    noise_pred = torch.randn(*shape, generator=g)
    noise = torch.randn(*shape, generator=g)
    latents = torch.randn(*shape, generator=g)
    mask = (torch.rand(shape[0], 1, *shape[-2:], generator=g) > 0.35).float().expand(shape[0], shape[1], *shape[-2:])
    mask = mask / mask.mean([1, 2, 3], keepdim=True)  # normalised like latent_mask_multiplier
    timesteps = torch.tensor([400.0, 850.0][: shape[0]])
    return noise_pred, noise, latents, mask.contiguous(), timesteps


def _reference_mse_loss(noise_pred, noise, latents, mask, multipliers):
    # the 725d735d mse path for this fixture (flow matching): target = noise - latents, elementwise mse * mask,
    # per-sample mean, * loss multiplier, batch mean
    loss = F.mse_loss(noise_pred.float(), (noise - latents).float(), reduction="none")
    if mask.ndim == 4 and noise_pred.ndim == 5:
        mask = mask.unsqueeze(2).repeat(1, 1, noise_pred.shape[2], 1, 1)
    loss = loss * mask
    loss = loss.mean([1, 2, 3, 4] if loss.ndim == 5 else [1, 2, 3])
    loss = loss * torch.tensor(multipliers, dtype=torch.float32)
    return loss.mean()


@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 4, 3, 8, 8)])
def test_mse_dispatch_is_unchanged(shape, capsys):
    noise_pred, noise, latents, mask, timesteps = _inputs(shape)
    multipliers = [1.0, 0.5]
    trainer = _make_trainer("mse")
    loss = trainer.calculate_loss(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise),
                                  timesteps=timesteps, batch=_make_batch(latents, multipliers), mask_multiplier=mask)
    assert "Could not apply mask" not in capsys.readouterr().out
    assert torch.equal(loss, _reference_mse_loss(noise_pred, noise, latents, mask, multipliers))
    assert "loss/wavelet_ll" not in trainer.additional_logs


@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 4, 3, 8, 8)])
def test_weighted_wavelet_neutral_dispatch_equals_mse_bit_for_bit(shape, capsys):
    noise_pred, noise, latents, mask, timesteps = _inputs(shape)
    multipliers = [1.0, 0.5]
    kw = dict(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise), timesteps=timesteps,
              batch=_make_batch(latents, multipliers), mask_multiplier=mask)
    mse = _make_trainer("mse").calculate_loss(**kw)
    neutral = _make_trainer("weighted_wavelet", wavelet_ll_weight=1.0, wavelet_lh_weight=1.0, wavelet_hl_weight=1.0,
                            wavelet_hh_weight=1.0)
    ww = neutral.calculate_loss(**kw)
    assert "Could not apply mask" not in capsys.readouterr().out
    assert torch.equal(ww, mse)
    # the parity-locked control arm: same with a scalar (no) mask
    kw["mask_multiplier"] = 1.0
    assert torch.equal(neutral.calculate_loss(**kw), _make_trainer("mse").calculate_loss(**kw))
    # the neutral arm still logs the band diagnostics
    assert {"loss/wavelet_ll", "loss/wavelet_hf"} <= set(neutral.additional_logs)


@pytest.mark.parametrize("shape", [(2, 4, 8, 8), (2, 4, 3, 8, 8)])
def test_weighted_wavelet_boosted_dispatch(shape, capsys):
    noise_pred, noise, latents, mask, timesteps = _inputs(shape)
    kw = dict(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise), timesteps=timesteps,
              batch=_make_batch(latents), mask_multiplier=mask)
    mse = _make_trainer("mse").calculate_loss(**kw)
    trainer = _make_trainer("weighted_wavelet", wavelet_temporal_weight=1.5)
    loss = trainer.calculate_loss(**kw)
    assert "Could not apply mask" not in capsys.readouterr().out
    assert loss.ndim == 0 and torch.isfinite(loss) and not torch.equal(loss, mse)
    logs = trainer.additional_logs
    assert logs["loss/wavelet_ll"] > 0 and logs["loss/wavelet_hf"] > 0
    assert ("loss/wavelet_temporal_hf" in logs) == (len(shape) == 5)
    # mask folded in once: hand-computed loss with the same mask through the module agrees
    target = noise - latents  # flow matching target in this fixture
    direct = weighted_wavelet_loss_from_config(noise_pred, target, trainer.train_config, mask=mask)
    direct = direct.mean([1, 2, 3, 4] if direct.ndim == 5 else [1, 2, 3]).mean()
    assert torch.allclose(loss, direct, rtol=1e-6, atol=1e-7)
    # the loss is energy-normalised: a white-noise residual stays at the MSE scale even with the mask
    assert 0.5 < (loss / mse).item() < 2.0


def test_weighted_wavelet_dispatch_zero_background_gradient():
    shape = (1, 4, 8, 8)
    noise_pred = torch.zeros(*shape, requires_grad=True)
    noise = torch.zeros(*shape)
    noise[..., :, 3:] = 1e4  # error only in the masked-out background
    mask = torch.zeros(1, 4, 8, 8)
    mask[..., :, :3] = 1.0
    trainer = _make_trainer("weighted_wavelet")
    loss = trainer.calculate_loss(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise),
                                  timesteps=torch.tensor([500.0]), batch=_make_batch(torch.zeros(*shape)),
                                  mask_multiplier=mask)
    assert loss.item() == 0.0
    loss.backward()
    assert noise_pred.grad.abs().max().item() == 0.0
    # with the pre-transform mask switched off, the same inputs leak
    trainer_post = _make_trainer("weighted_wavelet", wavelet_mask_pre_dwt=False)
    leaked = trainer_post.calculate_loss(noise_pred=noise_pred.detach(), noise=noise, noisy_latents=torch.zeros_like(noise),
                                         timesteps=torch.tensor([500.0]), batch=_make_batch(torch.zeros(*shape)),
                                         mask_multiplier=mask)
    assert leaked.item() > 1.0


def test_weighted_wavelet_dispatch_sigma_gate_uses_scheduler_noise_level():
    shape = (2, 4, 8, 8)
    noise_pred, noise, latents, mask, _ = _inputs(shape)
    batch = _make_batch(latents)
    kw = dict(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise), batch=batch, mask_multiplier=1.0)
    mse = _make_trainer("mse").calculate_loss(timesteps=torch.tensor([999.0, 999.0]), **kw)
    gated = _make_trainer("weighted_wavelet", wavelet_hf_sigma_gate_power=1.0, wavelet_normalize_energy=False)
    at_noise = gated.calculate_loss(timesteps=torch.tensor([999.0, 999.0]), **kw)
    at_clean = gated.calculate_loss(timesteps=torch.tensor([1.0, 1.0]), **kw)
    assert torch.allclose(at_noise, mse, rtol=1e-3)  # flow matching: t/1000 ~ 1 -> plain MSE
    assert at_clean.item() > at_noise.item() * 1.2  # near t = 0 the HF boost is on
    betas = torch.linspace(0.00085, 0.012, 1000)
    sched = SimpleNamespace(alphas_cumprod=torch.cumprod(1.0 - betas, 0))
    ddpm = _make_trainer("weighted_wavelet", flow=False, scheduler=sched, wavelet_hf_sigma_gate_power=1.0,
                         wavelet_normalize_energy=False)
    ddpm_noise = ddpm.calculate_loss(timesteps=torch.tensor([999, 999]), **kw)
    ddpm_clean = ddpm.calculate_loss(timesteps=torch.tensor([0, 0]), **kw)
    mse_ddpm = _make_trainer("mse", flow=False, scheduler=sched).calculate_loss(timesteps=torch.tensor([999, 999]), **kw)
    assert torch.allclose(ddpm_noise, mse_ddpm, rtol=2e-2)  # sqrt(1 - alpha_bar_999) ~ 0.998: the boost is all but gone
    assert ddpm_clean.item() > ddpm_noise.item() * 1.2


def test_legacy_wavelet_dispatch_still_dispatches_to_losses_py(monkeypatch):
    # loss_type wavelet keeps calling the pytorch_wavelets implementation (unchanged); nothing of RL-008 runs there
    import extensions_built_in.sd_trainer.SDTrainer as mod
    called = {}

    def fake_wavelet_loss(pred, latents, noise):
        called["yes"] = True
        return F.mse_loss(pred.float(), noise.float(), reduction="none")

    monkeypatch.setattr(mod, "wavelet_loss", fake_wavelet_loss)
    shape = (1, 4, 8, 8)
    noise_pred, noise, latents, mask, timesteps = _inputs(shape)
    trainer = _make_trainer("wavelet")
    trainer.calculate_loss(noise_pred=noise_pred, noise=noise, noisy_latents=torch.zeros_like(noise),
                           timesteps=timesteps[:1], batch=_make_batch(latents), mask_multiplier=mask)
    assert called == {"yes": True}
    assert "loss/wavelet_ll" not in trainer.additional_logs


def test_no_local_paths_in_rl008_files():
    import glob
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = ["toolkit/util/wavelet_loss.py", "tests/test_rl008_weighted_wavelet.py", "docs/RL008_WEIGHTED_WAVELET.md",
             "scripts/rl008_wavelet_cpu_bench.py", "scripts/generate_rl008_wavelet_configs.py",
             "toolkit/config_modules.py", "extensions_built_in/sd_trainer/SDTrainer.py",
             "extensions_built_in/diffusion_models/wan22/wan22_5b_model.py",
             "extensions_built_in/diffusion_models/ltx2/ltx2.py"]
    files += glob.glob(os.path.join(repo, "config", "examples", "rl008_wavelet_shootout", "*"))
    files += glob.glob(os.path.join(repo, "docs", "rl008", "*"))
    # assembled so this file does not contain them itself
    bad = ("C:" + chr(92) + "Users", "/" + "Users" + "/", "E:" + chr(92), "E:" + "/", "som" + "eb", "Antigravity" + "Central")
    for rel in files:
        path = rel if os.path.isabs(rel) else os.path.join(repo, rel)
        if not os.path.exists(path):
            continue
        text = open(path, encoding="utf-8").read()
        for needle in bad:
            assert needle not in text, f"{os.path.relpath(path, repo)} contains {needle!r}"


# --------------------------------------------------------------------------------------------------------------------
# scripts
# --------------------------------------------------------------------------------------------------------------------

def test_generate_configs_pack_verifies(tmp_path):
    from scripts.generate_rl008_wavelet_configs import main as gen_main
    out = tmp_path / "pack"
    assert gen_main(["--out", str(out), "--steps", "30"]) == 0
    files = sorted(p.name for p in out.glob("*.yaml"))
    assert len(files) == 8 and files[0].startswith("moss_base_1024_arm0") and files[-1].startswith("sdxl_1024_arm3")
    for filename in files:
        cfg = yaml.safe_load((out / filename).read_text(encoding="utf-8"))
        for dataset in cfg["config"]["process"][0]["datasets"]:
            assert dataset["mask_path"] == dataset["folder_path"] + "_masks"
            assert dataset["num_workers"] == 0
            assert dataset["batch_load_threads"] == 1
    manifest = json.loads((out / "rl008_shootout_manifest.json").read_text(encoding="utf-8"))
    assert manifest["all_passed"] and len(manifest["results"]) == 8 and not manifest["parity_lock_problems"]
    assert gen_main(["--verify-only", "--out", str(out)]) == 0
    # a drifted arm breaks the parity lock
    bad = out / "sdxl_1024_arm2_wavelet_hf_boost.yaml"
    bad.write_text(bad.read_text(encoding="utf-8").replace("lr: 0.0001", "lr: 0.0002"), encoding="utf-8")
    assert gen_main(["--verify-only", "--out", str(out)]) == 1


@pytest.mark.parametrize("mask_dir", ["images", "images/masks", ".", "masks/../images/masks"])
def test_pack_refuses_overlapping_mask_roots_in_generation_and_verification(tmp_path, mask_dir):
    from scripts.generate_rl008_wavelet_configs import main as gen_main, verify

    out = tmp_path / "pack"
    images = tmp_path / "images"
    masks = tmp_path / mask_dir
    args = ["--out", str(out), "--dataset-root", str(images), "--families", "moss", "--mask-root"]
    assert gen_main([*args, str(masks)]) == 1
    assert not out.exists()
    assert gen_main([*args, str(tmp_path / "masks")]) == 0
    arm = out / "moss_base_1024_arm0_mse.yaml"
    config = yaml.safe_load(arm.read_text(encoding="utf-8"))
    dataset = config["config"]["process"][0]["datasets"][0]
    assert dataset["mask_path"] == (tmp_path / "masks").as_posix()
    dataset["mask_path"] = masks.as_posix()
    arm.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="folder_path and mask_path overlap"):
        verify(str(arm))
    assert gen_main(["--verify-only", "--out", str(out)]) == 1


@pytest.mark.parametrize(("key", "bad"), [("num_workers", 2), ("batch_load_threads", 4)])
def test_pack_refuses_loader_drift_even_when_arms_match(tmp_path, capsys, key, bad):
    from scripts.generate_rl008_wavelet_configs import main as gen_main

    assert gen_main(["--out", str(tmp_path)]) == 0
    for path in tmp_path.glob("*.yaml"):
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        cfg["config"]["process"][0]["datasets"][0][key] = bad
        path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert gen_main(["--verify-only", "--out", str(tmp_path)]) == 1
    assert f"datasets[0].{key} must be" in capsys.readouterr().out


@pytest.mark.parametrize("exists", [True, False])
def test_pack_verification_fails_without_yamls(tmp_path, capsys, exists):
    from scripts.generate_rl008_wavelet_configs import main as gen_main

    out = tmp_path if exists else tmp_path / "missing"
    assert gen_main(["--verify-only", "--out", str(out)]) == 1
    result = capsys.readouterr().out
    assert "no shootout YAML files found" in result
    assert "ALL CHECKS PASSED" not in result


@pytest.mark.parametrize("shape", [(1, 5), (5, 3), (4, 4)])
def test_hf_support_count_matches_impulse_basis_on_odd_and_flat_masks(shape):
    from scripts.rl008_wavelet_cpu_bench import haar_support_counts

    mask = torch.ones(1, 1, *shape)
    if shape != (4, 4):
        mask[..., ::2, ::2] = 0.0
    impulses = torch.eye(mask.numel()).reshape(mask.numel(), 1, *shape)
    basis = haar2d_forward(impulses * mask, 2)
    expected_hf = sum(band.ne(0).any(dim=0).sum() for bands in basis.details for band in bands)
    low, hf = haar_support_counts(mask, 2)
    assert low == basis.ll.ne(0).any(dim=0).sum()
    assert hf == expected_hf
    if shape == (4, 4):
        assert hf.item() == 15


def test_hf_psnr_uses_full_foreground_coefficient_count(monkeypatch):
    from scripts import rl008_wavelet_cpu_bench as bench

    x0 = torch.zeros(1, 1, 4, 4)
    x0[..., 0, 0] = 1.0
    error = torch.zeros_like(x0)
    error[..., 1, 1] = 1.0
    monkeypatch.setattr(bench, "noise_batch", lambda x0, gen, sigma: (x0 + error, sigma, None))
    mask = torch.ones_like(x0)
    result = bench.evaluate(lambda x_t, sigma: torch.zeros_like(x_t), x0, mask, mask, eval_gen_seed=0)
    # One unit impulse contributes 15/16 of its energy to the 15 detail coefficients.
    assert result["mean"]["high"] == pytest.approx(10.0 * math.log10(16.0))


def test_cpu_bench_quick_mode_writes_report(tmp_path):
    from scripts.rl008_wavelet_cpu_bench import main as bench_main
    out = tmp_path / "bench"
    assert bench_main(["--quick", "--out", str(out)]) == 0
    res = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert all(r["neutral_fast_bit_identical"] for r in res["transform"])
    assert max(r["parseval_rel"] for r in res["transform"]) < 1e-6
    assert res["leakage"]["pre_dwt_sqrt_mask"]["bg_grad_share"] == 0.0
    assert res["leakage"]["legacy_halfres_area_mask"]["bg_grad_share"] > 0.5
    ctrl = res["restoration"]["summary"]["wavelet_parseval_control"]["mean"]
    assert all(abs(ctrl[b]["delta_mean"]) < 1e-3 for b in ("low", "high", "edge", "all"))  # same objective as mse
    html_text = (out / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html_text and "Shootout YAML pack" in html_text and "PASS" in html_text
