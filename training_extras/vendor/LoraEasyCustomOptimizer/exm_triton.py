"""CUDA epilogue for ExM. Input G is private FP32 gradient scratch.

For a small tensor one CTA owns both tensor-wide reductions. For long rows
the first sweep reduces the EMA mask. The moment sweep computes the cautious
count while writing moments, then the weight sweep consumes the saved
numerator and denominator. No atomics or cross-CTA spinning.
"""
import torch
import triton
import triton.language as tl


BLOCK = 1024


@triton.jit
def _store_value(target, offsets, value, valid, noise):
    if target.dtype.element_ty == tl.bfloat16:
        # Same PyTorch random words and bit truncation as copy_stochastic_.
        bits = value.to(tl.int32, bitcast=True) + tl.load(noise + offsets, valid, other=0)
        value = (bits & -65536).to(tl.float32, bitcast=True)
    tl.store(target + offsets, value, valid)


@triton.jit
def _gradient(G, SCALE, i, valid, MODE: tl.constexpr):
    g = tl.load(G + i, valid, other=0.)
    if MODE == 1:
        g *= tl.load(SCALE)  # Newton-Schulz projection
    elif MODE == 2:
        g = tl.div_rn(g, tl.load(SCALE))  # RMS normalization
    return g


@triton.jit
def _agreement_counts(G, M, PART, SCALE, n, MODE: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    g = _gradient(G, SCALE, i, i < n, MODE)
    m = tl.load(M + i, i < n, other=0.).to(tl.float32)
    tl.store(PART + tile, tl.sum(((i < n) & (g * m > 0.)).to(tl.int32), 0))


@triton.jit
def _weight(P, i, valid, update, denom, inv_bias1, clip, decay, lr, noise):
    weight = tl.load(P + i, valid, other=0.).to(tl.float32)
    update = tl.div_rn(update, denom) * inv_bias1
    update = tl.clamp(update, -clip, clip, propagate_nan=tl.PropagateNan.ALL)
    _store_value(P, i, tl.fma(-lr, update, weight * decay), valid, noise)


@triton.jit
def _moments(G, P, M, V, EPS, AGREEMENTS, PART, DENOM, RP, RM, RV, SCALE,
             n, beta1, one_b1, beta2, one_b2, var_decay, alpha,
             inv_bias1, inv_bias2_sqrt, clip, decay, lr,
             FIRST: tl.constexpr, BELIEF: tl.constexpr, CAUTIOUS: tl.constexpr,
             LOCAL: tl.constexpr, EPS_PTR: tl.constexpr, MODE: tl.constexpr, B: tl.constexpr):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    valid = i < n
    g = _gradient(G, SCALE, i, valid, MODE)
    m = tl.load(M + i, valid, other=0.).to(tl.float32)
    v = tl.load(V + i, valid, other=0.).to(tl.float32)
    agree = g * m > 0.
    mask = tl.maximum(agree.to(tl.float32), beta1)
    if LOCAL:
        total = tl.sum((valid & agree).to(tl.int32), 0)
    else:
        total = tl.load(AGREEMENTS)
    # The mask has just two possible values. Count integers exactly instead
    # of repeatedly summing beta1 in FP32 (enough error to flip BF16 rounding).
    low = tl.maximum(0., beta1)
    fraction = tl.div_rn(total.to(tl.float32), tl.cast(n, tl.float32))
    mean = tl.fma(tl.maximum(1., beta1) - low, fraction, low)
    scale = tl.div_rn(mask, tl.maximum(mean, 1.e-3))
    m = tl.fma(one_b1, g, (m * scale) * beta1)
    residual = g - m if FIRST or BELIEF else g
    if FIRST:
        new_v = tl.fma(residual, residual, v)
    else:
        new_v = tl.maximum(v * var_decay, tl.fma(one_b2 * residual, residual, v * beta2),
                           propagate_nan=tl.PropagateNan.ALL)
        eps = tl.load(EPS) if EPS_PTR else EPS
        denom = tl.sqrt_rn(v) * inv_bias2_sqrt + eps
        update = alpha * g + m
        if CAUTIOUS:
            keep = (update * g > 0.).to(tl.float32)
            count = tl.sum(tl.where(valid, keep, 0.).to(tl.int32), 0)
            if LOCAL:
                fraction = tl.div_rn(count.to(tl.float32), tl.cast(n, tl.float32))
                update *= tl.div_rn(keep, tl.maximum(fraction, 1.e-3))
            else:
                tl.store(PART + tile, count)
                tl.store(G + i, update * keep, valid)
                tl.store(DENOM + i, denom, valid)
        if LOCAL or not CAUTIOUS:
            _weight(P, i, valid, update, denom, inv_bias1, clip, decay, lr, RP)
    _store_value(M, i, m, valid, RM)
    _store_value(V, i, new_v, valid, RV)


@triton.jit
def _finish(G, DENOM, P, COUNT, RP, n, inv_bias1, clip, decay, lr, B: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * B + tl.arange(0, B)
    valid = i < n
    numerator = tl.load(G + i, valid, other=0.)
    denom = tl.load(DENOM + i, valid, other=1.)
    fraction = tl.div_rn(tl.load(COUNT).to(tl.float32), tl.cast(n, tl.float32))
    scale = tl.div_rn(1., tl.maximum(fraction, 1.e-3))
    _weight(P, i, valid, numerator * scale, denom, inv_bias1, clip, decay, lr, RP)


def _rounding_words(target, row):
    # Match generator consumption per tensor, including the unchanged BF16
    # weight on step one. An unused pointer specializes away for FP32.
    if target.dtype == torch.bfloat16:
        return torch.randint_like(row, low=0, high=1 << 16, dtype=torch.int32)
    return row


def update(p, state, row, eps, group, beta1, beta2, scale=None):
    """Update one contiguous tensor; host moments travel at storage precision."""
    row = row.contiguous()
    avg, var = (state[key].to(p.device, non_blocking=True) for key in ('exp_avg', 'exp_avg_sq'))
    n = row.numel()
    block = min(BLOCK, triton.next_power_of_2(n))
    tiles = triton.cdiv(n, block)
    step = group['step']
    cautious = group['update_strategy'] == 'cautious' and group['update_strategy_scale'] == 1.
    split_weight = tiles > 1 and cautious and step > 1
    # These three calls must stay in scalar writeback order for RAWR replay.
    rp, rm, rv = (_rounding_words(t, row) for t in (p, avg, var))
    part = torch.empty(tiles, device=p.device, dtype=torch.int32) if tiles > 1 else row
    agreements = row
    if scale is None:
        mode, scale = 0, row
    else:
        mode = 1 if group['use_newton_schulz'] and p.ndim else 2
    grid = (tiles,)
    if tiles > 1:
        _agreement_counts[grid](row, avg, part, scale, n, mode, block, enable_fp_fusion=False)
        agreements = part.sum()
    denom = torch.empty_like(row) if split_weight else row
    lr = float(group['lr'])
    decay = 1. - lr * group['weight_decay']
    var_decay = max(min(beta2, group['amsgrad_max_decay_rate']), group['amsgrad_min_decay_rate'])
    bias1 = 1. - beta1 ** step
    inv_bias1 = 1. / bias1 if bias1 else float('inf')
    inv_bias2_sqrt = 1. / (1. - beta2 ** step) ** .5
    clip = (step - 1) ** .25
    _moments[grid](row, p, avg, var, eps, agreements, part, denom, rp, rm, rv, scale,
                   n, beta1, 1. - beta1, beta2, 1. - beta2, var_decay,
                   float(group['alpha']), inv_bias1, inv_bias2_sqrt, clip, decay, lr,
                   step == 1, group['use_adabelief'], cautious, tiles == 1,
                   torch.is_tensor(eps), mode, block, enable_fp_fusion=False)
    if split_weight:
        _finish[grid](row, denom, p, part.sum(), rp, n, inv_bias1, clip, decay,
                      lr, block, enable_fp_fusion=False)
    if step > 1:
        torch.autograd.graph.increment_version(p)
    for key, result in (('exp_avg', avg), ('exp_avg_sq', var)):
        target = state[key]
        if target is result:
            torch.autograd.graph.increment_version(target)
        else:
            target.copy_(result, non_blocking=target.device.type != 'cpu' or target.is_pinned())
