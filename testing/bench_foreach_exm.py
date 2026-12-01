"""CPU ExM benchmark. Run from the checkout with python -m testing.bench_foreach_exm."""
import argparse
import gc
import json
import os
import statistics
import time

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from training_extras.optim import create_optimizer


class DispatchCount(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.foreach_calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        self.foreach_calls += func._schema.name.startswith('aten::_foreach')
        return func(*args, **(kwargs or {}))


def arm(rank, width, count, foreach, repeats, instrument):
    torch.manual_seed(4090)
    params = [torch.nn.Parameter(torch.randn((rank, width) if i % 2 == 0 else (width, rank),
                                             dtype=torch.bfloat16)) for i in range(count)]
    for p in params:
        p.grad = torch.randn_like(p)
    opt = create_optimizer(params, 'easy:SimplifiedAdEMAMixExM', 5e-5, dict(
        foreach=foreach, alpha=1, beta1_warmup=900, min_beta1=.95, betas=(.99, .997),
        amsgrad_min_decay_rate=.96, amsgrad_max_decay_rate=.96, use_adabelief=True,
        update_strategy='cautious', torch_compile=False))
    opt.step()  # step 1 initializes state and omits the weight update
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        opt.step()
        timings.append(time.perf_counter() - start)
    result = dict(rank=rank, width=width, count=count, foreach=foreach, seconds=timings,
                  median_s=statistics.median(timings))
    if instrument:
        with DispatchCount() as counter:
            opt.step()
        result.update(aten_calls=counter.calls, foreach_calls=counter.foreach_calls)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rank', type=int, default=512)
    parser.add_argument('--width', type=int, default=3072)
    parser.add_argument('--count', type=int, default=492)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--threads', type=int, default=torch.get_num_threads())
    parser.add_argument('--count-dispatch', action='store_true', help='instrument a separate untimed step')
    args = parser.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES') != '-1' or torch.cuda.is_available():
        parser.error('run in a CPU-only process with CUDA_VISIBLE_DEVICES=-1')
    torch.set_num_threads(args.threads)
    print(json.dumps(dict(torch=torch.__version__, threads=args.threads, pid=os.getpid())), flush=True)
    for enabled in (False, True):
        arm(args.rank, args.width, args.count, enabled, args.repeats, args.count_dispatch)
        gc.collect()
