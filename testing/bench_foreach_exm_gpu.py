"""Matched Mission 4 arms using the archived Wave 3 runner and recipes on this host."""
import json
import os
from collections import Counter
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
WAVE3 = Path(os.environ.get('AITK_WAVE3_BENCH', ROOT.parents[1] / 'runs/20261201-opt-sprint/bench'))
sys.path.insert(0, str(WAVE3))
import bench_aitk_4090 as bench


def config(arm, path, steps, seed, shared=None, control=False):
    doc = original_config(arm, path, steps, seed, shared, control)
    train = doc['config']['process'][0]['train']
    if arm == 'moss-exm-opt':
        train['optimizer_params']['foreach'] = not control
    elif not control:
        train['optimizer_params']['fused'] = True
    return doc


def run_worker(repo, yaml_path, arm, events, control):
    bench.require_lease()
    bench.checkout(repo)
    bench.validate(yaml_path, bench.ARMS[arm][0])
    import torch
    from torch.optim.optimizer import register_optimizer_step_pre_hook, register_optimizer_step_post_hook
    from training_extras.optim import resolve
    from toolkit.accelerator import get_accelerator

    exm = resolve('easy:SimplifiedAdEMAMixExM')
    original_chunk = exm._foreach_chunk
    chunks = []
    timings = []
    profile = None
    report = {}
    profile_step = int(os.environ['AITK_EXM_WARMUP']) + 1

    def chunk(self, group, params, *args):
        if len(timings) == 1:
            chunks.append(len(params))
        return original_chunk(self, group, params, *args)

    def pre(opt, args, kwargs):
        nonlocal profile
        if not timings:
            params = [p for g in opt.param_groups for p in g['params'] if p.grad is not None]
            report['active_params'] = dict(Counter(f'{p.device} {p.dtype}' for p in params))
            report['scaler_enabled'] = bool(get_accelerator().scaler and get_accelerator().scaler.is_enabled())
            if arm == 'moss-exm-opt':
                assert isinstance(opt, exm) and opt.foreach == (not control)
            else:
                assert isinstance(opt, torch.optim.AdamW)
                assert all(bool(g.get('fused')) == (not control) for g in opt.param_groups)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        timings.append((start, end))
        if len(timings) == profile_step and os.getenv('AITK_EXM_TRACE') == '1':
            profile = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA])
            profile.start()
        start.record()

    def post(opt, args, kwargs):
        nonlocal profile
        timings[-1][1].record()
        if profile is not None:
            profile.stop()
            profile.export_chrome_trace(str(events.with_name('optimizer-trace.json')))
            profile = None

    exm._foreach_chunk = chunk
    before = register_optimizer_step_pre_hook(pre)
    after = register_optimizer_step_post_hook(post)
    try:
        bench.worker(repo, yaml_path, arm, events, control)
    finally:
        before.remove()
        after.remove()
        exm._foreach_chunk = original_chunk
    assert timings, 'No optimizer steps observed'
    if arm == 'moss-exm-opt':
        assert bool(chunks) == (not control), 'ExM grouped dispatch did not match the selected arm'
    timings[-1][1].synchronize()
    report.update(first_update_chunk_sizes=chunks, optimizer_ms=[a.elapsed_time(b) for a, b in timings],
                  max_allocated_bytes=torch.cuda.max_memory_allocated(),
                  max_reserved_bytes=torch.cuda.max_memory_reserved())
    events.with_name('optimizer.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    # Wave 3 launches fresh schema/worker processes through its own __file__.
    # Keep those subprocesses on this entry point so both arms record telemetry.
    bench.__file__ = __file__
    original_config = bench.config
    bench.config = config
    bench.ARMS = {k: bench.ARMS[k] for k in ('moss-exm-opt', 'h3-offload0.5-fused', 'krea-offload0.5')}
    bench.PAIRED.update(v for _, v in bench.ARMS.values())
    if sys.argv[1:2] == ['_worker']:
        _, _, repo, path, arm, events, control = sys.argv
        run_worker(Path(repo), Path(path), arm, Path(events), bool(int(control)))
    elif sys.argv[1:2] == ['_schema']:
        bench.schema_batch(Path(sys.argv[2]), json.loads(sys.argv[3]))
    else:
        import argparse
        options = argparse.ArgumentParser(add_help=False)
        options.add_argument('--trace', action='store_true')
        options.add_argument('--warmup', type=int, default=5)
        args, rest = options.parse_known_args()
        sys.argv[1:] = [*rest, '--repo-dir', str(ROOT), '--control-repo', str(ROOT), '--warmup', str(args.warmup)]
        os.environ['AITK_EXM_WARMUP'] = str(args.warmup)
        os.environ['AITK_EXM_TRACE'] = str(int(args.trace))
        bench.main()
