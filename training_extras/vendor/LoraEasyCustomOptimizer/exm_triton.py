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
def _spam_max(G, PART, n, tiles, B: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    g = tl.load(G + row.to(tl.int64) * n + i, i < n, other=0.).to(tl.float32)
    # Nonnegative IEEE words sort in magnitude order, with NaNs above +inf.
    bits = tl.abs(g).to(tl.int32, bitcast=True)
    maximum = tl.max(bits, 0).to(tl.float32, bitcast=True)
    tl.store(PART + row.to(tl.int64) * tiles + tile, maximum)


@triton.jit
def _spam_clip(G, OUT, MAX, OLD, NEW, n, bc3, B: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    offset = row.to(tl.int64) * n + i
    g = tl.load(G + offset, i < n, other=0.).to(tl.float32)
    maximum = tl.load(MAX + row)
    ema = .999 * tl.load(OLD + row) + .001 * maximum
    threshold = tl.div_rn(ema, bc3)
    clipped = tl.where(tl.abs(g) > threshold, tl.div_rn(g, maximum) * threshold, g)
    tl.store(OUT + offset, clipped, i < n)
    if tile == 0:
        tl.store(NEW + row, ema)


@triton.jit
def _spam_normalize(G, NORM, OLD_M, OLD_V, NEW_M, NEW_V, n, bc1, bc2, eps, B: tl.constexpr):
    tile, row = tl.program_id(0), tl.program_id(1)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    offset = row.to(tl.int64) * n + i
    norm = tl.load(NORM + row)
    m = .85 * tl.load(OLD_M + row) + .15 * norm
    v = .99999 * tl.load(OLD_V + row) + .00001 * (norm * norm)
    scale = tl.div_rn(tl.div_rn(m, bc1), tl.sqrt_rn(tl.div_rn(v, bc2)) + eps)
    g = tl.load(G + offset, i < n, other=0.)
    tl.store(G + offset, tl.where(norm > 0., tl.div_rn(g, norm) * scale, g), i < n)
    if tile == 0:
        tl.store(NEW_M + row, m)
        tl.store(NEW_V + row, v)


def stable_spam(rows, history, step, eps):
    """Read private or borrowed storage-precision rows, write private FP32 rows."""
    count, n = rows.shape
    block = min(BLOCK, triton.next_power_of_2(n))
    tiles = triton.cdiv(n, block)
    grid = (tiles, count)
    part = torch.empty((count, tiles), dtype=torch.float32, device=rows.device)
    out = torch.empty_like(rows, dtype=torch.float32)
    m_max, m_norm, v_norm = (torch.empty_like(v) for v in history)
    _spam_max[grid](rows, part, n, tiles, block)
    maxima = part.view(-1) if tiles == 1 else part.amax(1)
    _spam_clip[grid](rows, out, maxima, history[0], m_max, n, 1. - .999 ** step,
                     block, enable_fp_fusion=False)
    # Reuse PyTorch's FP32 L2 reduction order. A small difference here can
    # change a cautious sign after six Newton-Schulz iterations.
    norms = torch.linalg.vector_norm(out, dim=1)
    _spam_normalize[grid](out, norms, history[1], history[2], m_norm, v_norm, n,
                          1. - .85 ** step, 1. - .99999 ** step, eps, block,
                          enable_fp_fusion=False)
    return out, m_max, m_norm, v_norm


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
def _store_quantized(target, scales, tile, offsets, valid, value, LIMIT: tl.constexpr):
    bits = tl.where(valid, tl.abs(value), 0.).to(tl.uint32, bitcast=True)
    peak = tl.max(bits, 0).to(tl.float32, bitcast=True)
    units = tl.sqrt_rn(tl.div_rn(tl.abs(value), tl.where(peak == 0., 1., peak))) * LIMIT
    # Binary32 spacing at 1.5 * 2**23 is one. Rounds ties to even on
    # the CPU interpreter as well as SM89.
    magnitude = (units + 12582912.) - 12582912.
    tl.store(target + offsets, tl.where(value < 0., -magnitude, magnitude), valid)
    tl.store(scales + tile, peak)


@triton.jit
def _moments(G, P, M, V, EPS, AGREEMENTS, PART, DENOM, RP, RM, RV, SCALE,
             n, beta1, one_b1, beta2, one_b2, var_decay, alpha,
             inv_bias1, inv_bias2_sqrt, clip, decay, lr,
             FIRST: tl.constexpr, BELIEF: tl.constexpr, CAUTIOUS: tl.constexpr,
             LOCAL: tl.constexpr, EPS_PTR: tl.constexpr, MODE: tl.constexpr, B: tl.constexpr,
             MS=None, VS=None):
    tile = tl.program_id(0)
    i = tile.to(tl.int64) * B + tl.arange(0, B)
    valid = i < n
    g = _gradient(G, SCALE, i, valid, MODE)
    m = tl.load(M + i, valid, other=0.).to(tl.float32)
    v = tl.load(V + i, valid, other=0.).to(tl.float32)
    if M.dtype.element_ty == tl.int8:
        m = tl.div_rn(m, 127.)
        m = (m * tl.abs(m)) * tl.load(MS + tile)
        v = tl.div_rn(v, 255.)
        rms = (v * v) * tl.load(VS + tile)
        v = rms * rms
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
    if M.dtype.element_ty == tl.int8:
        _store_quantized(M, MS, tile, i, valid, m, 127.)
        _store_quantized(V, VS, tile, i, valid, tl.sqrt_rn(new_v), 255.)
    else:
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
    block = 256 if avg.dtype == torch.int8 else min(BLOCK, triton.next_power_of_2(n))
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
                   torch.is_tensor(eps), mode, block, state.get('exp_avg_scale', row),
                   state.get('exp_avg_sq_scale', row), enable_fp_fusion=False)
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
