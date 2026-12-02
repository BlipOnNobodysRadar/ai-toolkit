"""Neon's GPU-lease entry point: python testing/verify_exm_triton_cuda.py

Default fixture: 246 pairs of rank-512 factors, ten independent gradients,
both parameter dtypes, BF16 pinned-host moments. Timing runs one optimizer at
a time and excludes gradient generation, correctness checks and JIT warmup.
"""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training_extras.optim import create_optimizer


MOSS = dict(alpha=1., beta1_warmup=900, min_beta1=.95, betas=(.99, .997),
            amsgrad_min_decay_rate=.96, amsgrad_max_decay_rate=.96,
            use_adabelief=True, update_strategy='cautious', torch_compile=False)


def check_yield():
    signal = os.getenv('RES_YIELD_FILE')
    if signal and Path(signal).exists():
        raise SystemExit(75)


def params(args, dtype):
    rng = torch.Generator(device='cuda').manual_seed(4090)
    return [torch.nn.Parameter(torch.randn((args.rank, args.width) if i % 2 == 0 else
                                           (args.width, args.rank), generator=rng, device='cuda',
                                           dtype=dtype).mul_(.02)) for i in range(args.count)]


def optimizer(ps, arm):
    if arm == 'adamw':
        return torch.optim.AdamW(ps, lr=5e-5, weight_decay=.01, fused=True)
    return create_optimizer(ps, 'easy:SimplifiedAdEMAMixExM', 5e-5, dict(
        MOSS, weight_decay=.01, foreach=arm != 'scalar', use_triton=arm == 'triton'))


@contextmanager
def count_fused(opt, p):
    backend = opt._triton_backend(opt.param_groups[0], p)
    if backend is None:
        raise RuntimeError('This device or installation cannot run the ExM Triton path')
    original = backend.update
    counts = []

    def counted(*args):
        counts[-1] += 1
        return original(*args)

    with patch.object(backend, 'update', counted):
        yield counts


@torch.no_grad()
def parity(args, dtype):
    ps = params(args, dtype)
    qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
    fused, ref = optimizer(ps, 'triton'), optimizer(qs, 'scalar')
    grad_rng = torch.Generator(device='cuda').manual_seed(431)
    maxima = defaultdict(float)
    with count_fused(fused, ps[0]) as calls:
        for step in range(1, 11):
            check_yield()
            for p, q in zip(ps, qs):
                # Both implementations treat the input gradient as read-only.
                p.grad = q.grad = torch.randn(p.shape, generator=grad_rng, device=p.device,
                                              dtype=dtype).mul_(.002)
            rng = torch.cuda.get_rng_state()
            ref.step()
            end = torch.cuda.get_rng_state()
            torch.cuda.set_rng_state(rng)
            calls.append(0)
            fused.step()
            if calls[-1] != len(ps) or not torch.equal(torch.cuda.get_rng_state(), end):
                raise AssertionError(f'step {step}: fused {calls[-1]}/{len(ps)} or RNG mismatch')
            by_key = defaultdict(list)
            for p, q in zip(ps, qs):
                if fused.state[p].keys() != ref.state[q].keys():
                    raise AssertionError('checkpoint state keys changed')
                for key, actual, expected in [('weight', p, q), *[
                        (k, v, ref.state[q][k]) for k, v in fused.state[p].items()]]:
                    if actual.shape != expected.shape or actual.dtype != expected.dtype:
                        raise AssertionError(f'{key}: shape or dtype changed')
                    by_key[key, actual.dtype].append((actual.float() - expected.float()).abs().amax())
            for (key, dt), diffs in by_key.items():
                error = torch.stack(diffs).amax().item()
                limit = 1e-3 if dt == torch.bfloat16 else 1e-5
                maxima[key] = max(maxima[key], error)
                if not error < limit:
                    raise AssertionError(f'{dtype} step {step} {key}: max_abs_diff={error} >= {limit}')
            print(json.dumps(dict(step=step, dtype=str(dtype), max_abs_diff=dict(maxima),
                                  fused_tensors=calls[-1])), flush=True)


@torch.no_grad()
def benchmark(args, dtype, arm):
    check_yield()
    torch.cuda.manual_seed(4090)
    ps = params(args, dtype)
    opt = optimizer(ps, arm)
    gen = torch.Generator(device='cuda').manual_seed(431)
    for p in ps:
        p.grad = torch.randn(p.shape, generator=gen, device=p.device, dtype=dtype).mul_(.002)
    # Step one omits the weight update. Warm both code paths before the clock.
    for _ in range(2):
        check_yield()
        opt.step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall_ms, stream_ms = [], []
    for _ in range(args.repeats):
        check_yield()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        tic = time.perf_counter()
        start.record()
        opt.step()
        end.record()
        end.synchronize()
        wall_ms.append(1000 * (time.perf_counter() - tic))
        stream_ms.append(start.elapsed_time(end))
    print(json.dumps(dict(arm=arm, dtype=str(dtype), median_ms=statistics.median(wall_ms),
                          wall_ms=wall_ms, stream_ms=stream_ms,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                          peak_reserved_bytes=torch.cuda.max_memory_reserved())), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, default=512)
    parser.add_argument('--width', type=int, default=3072)
    parser.add_argument('--count', type=int, default=492)
    parser.add_argument('--repeats', type=int, default=10)
    args = parser.parse_args()
    if min(vars(args).values()) <= 0:
        parser.error('shape, count and repeats must be positive')
    if os.getenv('RES_RESOURCE') != 'gpu0' or not os.getenv('RES_TICKET_ID'):
        parser.error('run inside gpu run --yieldable --who exm2 -- <command>')
    check_yield()
    if not torch.cuda.is_available():
        parser.error('CUDA is unavailable')
    import triton
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                          triton=triton.__version__, **vars(args))), flush=True)
    torch.manual_seed(4090)
    for dtype in (torch.float32, torch.bfloat16):
        parity(args, dtype)
        for arm in ('scalar', 'foreach', 'triton', 'adamw'):
            gc.collect()
            torch.cuda.empty_cache()
            benchmark(args, dtype, arm)


if __name__ == '__main__':
    try:
        main()
    except (AssertionError, RuntimeError) as exc:
        print(json.dumps(dict(error=str(exc))), flush=True)
        raise
