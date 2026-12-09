#!/usr/bin/env python
"""CPU dry run of RL-016 curriculum configs: parse, rebuild the sampler, simulate every draw, check, visualize.

For each YAML (one ai-toolkit job each) this script
  1. parses ``train`` / ``datasets`` with the real config classes (``TrainConfig`` validates the curriculum block),
  2. resolves the schedule against the datasets exactly as ``BaseSDTrainProcess`` does and rebuilds the sampler the
     trainer would build (same ``StepPlan`` and the same seed derivation; no model, no images: when the dataset
     folders exist their image counts size the per-dataset cycles, otherwise synthetic counts are used, which does not
     change the sampling proportions),
  3. simulates the whole run (every main-loader batch of steps ``0 .. steps-1``), and checks: every step gets exactly
     the planned number of batches, no batch comes from a dataset with weight 0 at its step, the empirical dataset mix
     of each stage matches the schedule's mean weights within a max-deviation tolerance and a chi-square test, and a
     resume from a mid-run cursor replays the identical draw sequence,
  4. writes ``curriculum_schedule_preview.html`` (self-contained: weight curves per dataset over steps, replay share,
     per-window empirical dots, per-stage tables) and an optional JSON report.

    python scripts/verify_rl016_schedules.py --configs configs/rl016
    python scripts/verify_rl016_schedules.py --configs a.yaml b.yaml --out-html preview.html --out-json report.json

Exit code 1 when any check fails. Arms without a curriculum block are listed as flat controls (nothing to verify).
"""
from __future__ import annotations

import argparse
import glob
import html
import json
import math
import os
import sys
from typing import Dict, List, Optional

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from toolkit import curriculum_sampler as cs  # noqa: E402
from toolkit.config_modules import DatasetConfig, TrainConfig, preprocess_dataset_raw_config  # noqa: E402

IMAGE_EXTENSIONS = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--configs', nargs='+', required=True, help='YAML files or folders of YAML files')
    p.add_argument('--out-html', default=None, help='HTML preview path (default: curriculum_schedule_preview.html '
                                                     'next to the first config)')
    p.add_argument('--out-json', default=None, help='optional JSON report')
    p.add_argument('--max-dev', type=float, default=0.03,
                   help='floor of the allowed |empirical - target| per dataset and stage (widened to 4 sigma at small n)')
    p.add_argument('--min-p', type=float, default=1e-3, help='chi-square p-value below which a stage fails')
    p.add_argument('--windows', type=int, default=12, help='time windows for the empirical overlay')
    p.add_argument('--quiet', action='store_true')
    return p.parse_args(argv)


# ---------------------------------------------------------------------------------------------------------------------
# config loading
# ---------------------------------------------------------------------------------------------------------------------

def expand_configs(items: List[str]) -> List[str]:
    paths: List[str] = []
    for item in items:
        if os.path.isdir(item):
            paths.extend(sorted(glob.glob(os.path.join(item, '*.yaml')) + glob.glob(os.path.join(item, '*.yml'))))
        elif os.path.exists(item):
            paths.append(item)
        else:
            raise SystemExit(f'config not found: {item}')
    if not paths:
        raise SystemExit('no YAML configs found')
    return paths


def count_images(folder: Optional[str]) -> Optional[int]:
    if not folder or not os.path.isdir(folder):
        return None
    return sum(1 for name in os.listdir(folder) if name.lower().endswith(IMAGE_EXTENSIONS))


class Arm:
    def __init__(self, path: str):
        with open(path, 'r', encoding='utf-8') as f:
            doc = yaml.safe_load(f)
        process = doc['config']['process'][0]
        self.path = path
        self.name = str(doc['config'].get('name', os.path.basename(path)))
        self.train = TrainConfig(**process.get('train', {}))
        raw_datasets = preprocess_dataset_raw_config(process.get('datasets', []))
        self.datasets = [DatasetConfig(**d) for d in raw_datasets]
        self.main = [d for d in self.datasets if not d.is_reg]
        self.reg = [d for d in self.datasets if d.is_reg]
        save = process.get('save', {}) or {}
        sample = process.get('sample', {}) or {}
        self.save_every = save.get('save_every', 250) or None
        self.sample_every = None if self.train.disable_sampling else (sample.get('sample_every', 250) or None)
        self.sample_start_step = int(sample.get('sample_start_step', 0) or 0)
        self.training_seed = process.get('training_seed')
        self.image_counts = [count_images(d.folder_path) for d in self.main]
        self.names = cs.dataset_display_names(self.main)
        self.curriculum = self.train.curriculum
        self.schedule = self.curriculum.resolve(self.main) if self.curriculum is not None else None

    def plan(self) -> cs.StepPlan:
        return cs.StepPlan(
            batches_per_step=int(self.train.gradient_accumulation),
            window=int(self.train.gradient_accumulation_steps),
            reg_interleave=bool(self.reg),
            save_every=self.save_every,
            sample_every=self.sample_every,
            sample_start_step=self.sample_start_step,
        )

    def seed(self) -> int:
        if self.curriculum is not None and self.curriculum.seed is not None:
            return self.curriculum.seed
        derived = cs.default_sampler_seed(self.training_seed)
        return 0 if derived is None else derived

    def unit_counts(self) -> List[int]:
        batch_size = int(self.train.batch_size)
        counts = []
        for i, (cfg, images) in enumerate(zip(self.main, self.image_counts)):
            per_dataset_batch = cfg.batch_size or batch_size
            if images:
                counts.append(max(1, int(math.ceil(images * max(1, cfg.num_repeats) / float(per_dataset_batch)))))
            else:
                counts.append(11 + 2 * i)  # synthetic: cycle lengths do not affect the mix
        return counts

    @staticmethod
    def _bucketed_batch_count(cfg: DatasetConfig, images: int, default_bs: int) -> int:
        bs = int(cfg.batch_size or default_bs)
        reps = max(1, int(cfg.num_repeats))
        folder = getattr(cfg, 'folder_path', None)
        if folder and os.path.isdir(folder):
            try:
                from PIL import Image
                from toolkit.buckets import get_bucket_for_image_size
                res = cfg.resolution[0] if isinstance(cfg.resolution, list) else int(cfg.resolution)
                div = int(getattr(cfg, 'bucket_tolerance', 8) or 8)
                buckets: Dict[Tuple[int, int], int] = {}
                for name in os.listdir(folder):
                    if not name.lower().endswith(IMAGE_EXTENSIONS):
                        continue
                    with Image.open(os.path.join(folder, name)) as im:
                        w, h = im.size
                    b = get_bucket_for_image_size(w, h, resolution=res, divisibility=div)
                    key = (int(b['width']), int(b['height']))
                    buckets[key] = buckets.get(key, 0) + reps
                if buckets:
                    return sum(int(math.ceil(cnt / float(bs))) for cnt in buckets.values())
            except Exception:
                pass
        return max(1, int(math.ceil(images * reps / float(bs)))) if images > 0 else 0

    def flat_mix(self) -> Optional[List[float]]:
        """Expected dataset shares of the plain shuffled loader.

        Bucketed datasets sample per padded per-bucket batch (sum over buckets of ceil(bucket_items / batch_size));
        unbucketed datasets sample per item (images * num_repeats)."""
        if any(c is None for c in self.image_counts):
            return None
        batch_size = int(self.train.batch_size)
        if any(getattr(cfg, 'buckets', False) for cfg in self.main):
            weights = [
                Arm._bucketed_batch_count(cfg, images, batch_size)
                for cfg, images in zip(self.main, self.image_counts)
            ]
        else:
            weights = [images * max(1, cfg.num_repeats) for cfg, images in zip(self.main, self.image_counts)]
        total = float(sum(weights))
        return [w / total for w in weights] if total > 0 else None


# ---------------------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------------------

def chi_square_p_value(stat: float, df: int) -> float:
    """Upper-tail chi-square probability by the Wilson-Hilferty normal approximation (no SciPy dependency)."""
    if df <= 0:
        return 1.0
    if stat <= 0:
        return 1.0
    z = ((stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def stage_targets(schedule: cs.CurriculumSchedule, plan: cs.StepPlan, steps: int) -> List[dict]:
    """Per stage: the step span inside the run and the batch-weighted mean target vector."""
    out = []
    for k in range(schedule.num_stages):
        start = schedule.starts[k]
        end = min(schedule.ends[k], steps) if k < schedule.num_stages - 1 else steps
        if k == schedule.num_stages - 1:
            start = min(start, steps)
        total = [0.0] * schedule.num_datasets
        batches = 0
        for s in range(start, end):
            n = plan.main_batches(s)
            if n == 0:
                continue
            w = schedule.weights_at(plan.schedule_step(s))
            for d in range(schedule.num_datasets):
                total[d] += n * w[d]
            batches += n
        target = [t / batches for t in total] if batches else [0.0] * schedule.num_datasets
        out.append({'stage': k, 'label': schedule.stage_labels[k], 'start': start, 'end': end, 'batches': batches,
                    'target': target})
    return out


def verify_arm(arm: Arm, args) -> dict:
    report = {'name': arm.name, 'config': os.path.basename(arm.path), 'datasets': arm.names,
              'image_counts': arm.image_counts, 'steps': int(arm.train.steps), 'checks': [], 'passed': True}
    if arm.schedule is None:
        report['mode'] = 'flat'
        report['flat_mix'] = arm.flat_mix()
        report['note'] = 'no curriculum block: plain shuffled loader (control); nothing to verify'
        return report
    schedule, plan = arm.schedule, arm.plan()
    steps = int(arm.train.steps)
    counts = arm.unit_counts()
    seed = arm.seed()
    report.update({'mode': schedule.mode, 'transition': schedule.transition, 'seed': seed, 'unit_counts': counts,
                   'plan': {k: getattr(plan, k) for k in plan.__dataclass_fields__},
                   'stage_labels': schedule.stage_labels, 'stage_ends': schedule.ends})
    sampler = cs.CurriculumSampler(schedule, counts, plan, seed)
    total = plan.batches_before(steps)
    draws = sampler.simulate(total)
    checks = report['checks']

    def check(name, ok, detail):
        checks.append({'check': name, 'ok': bool(ok), 'detail': detail})
        if not ok:
            report['passed'] = False

    # 1. every loop step received exactly its planned number of batches, in order
    per_step: Dict[int, int] = {}
    for step, _ in draws:
        per_step[step] = per_step.get(step, 0) + 1
    expected = {s: plan.main_batches(s) for s in range(steps) if plan.main_batches(s) > 0}
    check('batches per step', per_step == expected,
          f'{len(draws)} batches over {len(expected)} consuming steps (gradient_accumulation {plan.batches_per_step}, '
          f'window {plan.window}, reg interleave {plan.reg_interleave})')
    # 2. nothing drawn from a zero-weight dataset at its step
    forbidden = 0
    for step, datasets in draws:
        w = schedule.weights_at(plan.schedule_step(step))
        forbidden += sum(1 for d in datasets if w[d] <= 0)
    check('zero-weight datasets never drawn', forbidden == 0, f'{forbidden} forbidden draws')
    # 3. per-stage empirical mix vs target
    stages = stage_targets(schedule, plan, steps)
    report['stages'] = []
    for st in stages:
        n_draws = 0
        hits = [0] * schedule.num_datasets
        for step, datasets in draws:
            if st['start'] <= step < st['end']:
                for d in datasets:
                    hits[d] += 1
                    n_draws += 1
        if n_draws == 0:
            report['stages'].append(dict(st, empirical=None, n=0, max_dev=None, chi2=None, p=None, ok=True))
            continue
        empirical = [h / n_draws for h in hits]
        max_dev = max(abs(e - t) for e, t in zip(empirical, st['target']))
        pmax = max(st['target'])
        tol = max(args.max_dev, 4.0 * math.sqrt(pmax * (1 - pmax) / n_draws)) if pmax < 1 else args.max_dev
        chi2 = sum((e - t) ** 2 / t for e, t in zip(empirical, st['target']) if t > 0) * n_draws
        df = sum(1 for t in st['target'] if t > 0) - 1
        p = chi_square_p_value(chi2, df)
        ok = max_dev <= tol and p >= args.min_p
        report['stages'].append(dict(st, empirical=empirical, n=n_draws, max_dev=max_dev, tolerance=tol, chi2=chi2,
                                     df=df, p=p, ok=ok))
        check(f"stage {st['stage']} ({st['label']}) mix", ok,
              f"n={n_draws} max|emp-target|={max_dev:.4f} (tol {tol:.4f}) chi2={chi2:.2f} df={df} p={p:.3g}")
    # 4. resume from a mid-run cursor replays the same draws
    half = max(1, total // 2)
    partial = cs.CurriculumSampler(schedule, counts, plan, seed)
    partial.simulate(half)
    state = partial.state_dict()
    resumed = cs.CurriculumSampler(schedule, counts, plan, seed)
    resumed.load_state_dict(state)
    tail = resumed.simulate(total - half)
    check('resume replays identical draws', tail == draws[half:], f'cursor at batch {half} of {total}')
    # 5. time-resolved overlay (not a check: for the chart)
    windows = max(1, int(args.windows))
    report['windows'] = []
    for w in range(windows):
        lo = steps * w // windows
        hi = steps * (w + 1) // windows
        hits = [0] * schedule.num_datasets
        n = 0
        replay = 0
        for step, datasets in draws:
            if lo <= step < hi:
                prior = schedule.prior_datasets_at(plan.schedule_step(step))
                for d in datasets:
                    hits[d] += 1
                    n += 1
                    if d in prior:
                        replay += 1
        report['windows'].append({'start': lo, 'end': hi, 'n': n,
                                  'empirical': [h / n for h in hits] if n else None,
                                  'replay_share': replay / n if n else None})
    sample_every = max(1, steps // 240)
    xs = list(range(0, steps, sample_every)) + [steps - 1]
    report['curve'] = {'steps': xs, 'weights': [schedule.weights_at(plan.schedule_step(s)) for s in xs],
                       'replay_share': [schedule.replay_share_at(plan.schedule_step(s)) for s in xs],
                       'stage_index': [schedule.stage_index_at(plan.schedule_step(s)) for s in xs]}
    return report


# ---------------------------------------------------------------------------------------------------------------------
# HTML preview
# ---------------------------------------------------------------------------------------------------------------------

_HTML_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>RL-016 curriculum schedule preview</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:light dark}
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--page:#f9f9f7;--text-primary:#0b0b0b;--text-secondary:#52514e;
 --grid:#e4e3df;--series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--series-4:#eda100;--series-5:#e87ba4;
 --series-6:#008300;--series-7:#6250d6;--series-8:#e34948;--good:#0ca30c;--critical:#d03b3b}
@media (prefers-color-scheme: dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#1a1a19;--page:#0d0d0d;--text-primary:#f0efec;--text-secondary:#c3c2b7;--grid:#343431;
 --series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;--series-5:#d55181;--series-6:#008300;
 --series-7:#9085e9;--series-8:#e66767}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--page:#0d0d0d;--text-primary:#f0efec;
 --text-secondary:#c3c2b7;--grid:#343431;--series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;
 --series-5:#d55181;--series-6:#008300;--series-7:#9085e9;--series-8:#e66767}
body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
.viz-root{background:var(--page);color:var(--text-primary);min-height:100vh;padding:24px}
h1{font-size:20px;margin:0 0 4px}h2{font-size:16px;margin:0 0 6px}.muted{color:var(--text-secondary)}
.bar{display:flex;gap:16px;align-items:center;margin-bottom:18px;flex-wrap:wrap}
button{font:inherit;padding:4px 10px;border:1px solid var(--grid);background:var(--surface-1);color:var(--text-primary);border-radius:6px;cursor:pointer}
.card{background:var(--surface-1);border:1px solid var(--grid);border-radius:10px;padding:16px 18px;margin-bottom:20px}
.row{display:flex;gap:24px;flex-wrap:wrap;align-items:flex-start}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin:6px 0 2px}.legend span{display:inline-flex;align-items:center;gap:6px}
.sw{width:14px;height:3px;border-radius:2px;display:inline-block}
svg text{fill:var(--text-secondary);font-size:11px}svg .axis{stroke:var(--grid)}svg .grid{stroke:var(--grid);stroke-dasharray:2 3}
svg .stage{stroke:var(--text-secondary);stroke-dasharray:4 3;opacity:.7}
svg .series{fill:none;stroke-width:2px}svg .dot{stroke:var(--surface-1);stroke-width:2px}
svg .hover{stroke:var(--text-secondary);stroke-width:1px;opacity:0}.tip{position:absolute;pointer-events:none;background:var(--surface-1);
 border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:12px;color:var(--text-primary);display:none;z-index:2}
table{border-collapse:collapse;font-size:12px;margin-top:8px}th,td{padding:3px 8px;border-bottom:1px solid var(--grid);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--text-secondary);font-weight:600}
.ok{color:var(--good)}.fail{color:var(--critical)}.wrap{position:relative;display:inline-block}
</style></head><body><div class="viz-root">
<div class="bar"><div><h1>RL-016 curriculum schedule preview</h1>
<div class="muted">Dataset sampling weights p(t) over loop steps, with the simulated empirical mix per window (dots). Replay share = probability mass on datasets outside the stage's active set.</div></div>
<button id="theme">Toggle dark / light</button></div>
<div id="arms"></div><div class="tip" id="tip"></div>
<script>
const REPORT = __REPORT__;
const SERIES = n => `var(--series-${(n % 8) + 1})`;
const W = 760, H = 250, M = {l: 44, r: 150, t: 22, b: 30};
const fmt = v => (Math.round(v * 1000) / 10).toFixed(1) + '%';
function svgEl(tag, attrs, parent) { const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; }
function chart(parent, arm, series, labels, title, overlay, stageEnds, stageLabels) {
  const steps = arm.steps, x = s => M.l + (W - M.l - M.r) * s / Math.max(1, steps - 1), y = v => M.t + (H - M.t - M.b) * (1 - v);
  const wrap = document.createElement('div'); wrap.className = 'wrap'; parent.appendChild(wrap);
  const h = document.createElement('div'); h.className = 'muted'; h.textContent = title; wrap.appendChild(h);
  const svg = svgEl('svg', {width: W, height: H, role: 'img', 'aria-label': title}, wrap);
  for (const v of [0, .25, .5, .75, 1]) { svgEl('line', {x1: M.l, x2: W - M.r, y1: y(v), y2: y(v), class: v ? 'grid' : 'axis'}, svg);
    const t = svgEl('text', {x: M.l - 6, y: y(v) + 4, 'text-anchor': 'end'}, svg); t.textContent = Math.round(v * 100) + '%'; }
  for (let i = 0; i < stageEnds.length - 1; i++) { const sx = x(Math.min(stageEnds[i], steps));
    svgEl('line', {x1: sx, x2: sx, y1: M.t, y2: H - M.b, class: 'stage'}, svg); }
  const starts = [0].concat(stageEnds.slice(0, -1));
  stageLabels.forEach((lab, i) => { const a = x(Math.min(starts[i], steps)), b = x(Math.min(stageEnds[i], steps));
    if (b - a > 30) { const t = svgEl('text', {x: (a + b) / 2, y: M.t - 8, 'text-anchor': 'middle'}, svg); t.textContent = lab; } });
  for (const s of [0, Math.round(steps / 4), Math.round(steps / 2), Math.round(3 * steps / 4), steps - 1]) {
    const t = svgEl('text', {x: x(s), y: H - M.b + 16, 'text-anchor': 'middle'}, svg); t.textContent = s; }
  const xs = arm.curve.steps;
  const ends = [];
  series.forEach((vals, i) => { const d = xs.map((s, k) => (k ? 'L' : 'M') + x(s).toFixed(1) + ' ' + y(vals[k]).toFixed(1)).join(' ');
    svgEl('path', {d, class: 'series', stroke: SERIES(i)}, svg); ends.push({i, v: vals[vals.length - 1]}); });
  if (overlay) overlay.forEach((pts, i) => pts.forEach(p => { if (p.v !== null) svgEl('circle', {cx: x(p.s), cy: y(p.v), r: 4, fill: SERIES(i), class: 'dot'}, svg); }));
  // direct labels at the line ends only where they do not collide; the legend always carries identity
  ends.sort((a, b) => b.v - a.v); let lastY = -99;
  for (const e of ends) { let ly = y(e.v); if (ly - lastY < 12) continue; lastY = ly;
    const t = svgEl('text', {x: W - M.r + 8, y: ly + 4}, svg); t.textContent = labels[e.i] + ' ' + fmt(e.v); }
  const hover = svgEl('line', {x1: 0, x2: 0, y1: M.t, y2: H - M.b, class: 'hover'}, svg);
  const hit = svgEl('rect', {x: M.l, y: M.t, width: W - M.l - M.r, height: H - M.t - M.b, fill: 'transparent'}, svg);
  const tip = document.getElementById('tip');
  hit.addEventListener('mousemove', ev => { const r = svg.getBoundingClientRect(); const px = ev.clientX - r.left;
    const s = Math.round((px - M.l) / (W - M.l - M.r) * (steps - 1)); let k = 0; for (let j = 0; j < xs.length; j++) if (Math.abs(xs[j] - s) < Math.abs(xs[k] - s)) k = j;
    hover.setAttribute('x1', x(xs[k])); hover.setAttribute('x2', x(xs[k])); hover.style.opacity = 1;
    tip.style.display = 'block'; tip.style.left = (ev.pageX + 14) + 'px'; tip.style.top = (ev.pageY - 10) + 'px';
    tip.innerHTML = `<b>step ${xs[k]}</b> · ${stageLabels[arm.curve.stage_index[k]]}<br>` + series.map((v, i) => `${labels[i]}: ${fmt(v[k])}`).join('<br>'); });
  hit.addEventListener('mouseleave', () => { hover.style.opacity = 0; tip.style.display = 'none'; });
}
function render() { const root = document.getElementById('arms');
  for (const arm of REPORT.arms) { const card = document.createElement('div'); card.className = 'card'; root.appendChild(card);
    const status = arm.mode === 'flat' ? '<span class="muted">flat control</span>' : (arm.passed ? '<span class="ok">✔ all checks passed</span>' : '<span class="fail">✘ checks failed</span>');
    card.innerHTML = `<h2>${arm.name} <span class="muted">(${arm.config})</span> — ${status}</h2>` +
      `<div class="muted">mode ${arm.mode}${arm.transition ? ', transition ' + arm.transition : ''}, ${arm.steps} steps, datasets: ${arm.datasets.join(', ')}${arm.seed !== undefined ? ', sampler seed ' + arm.seed : ''}</div>`;
    if (arm.mode === 'flat') { if (arm.flat_mix) { const t = document.createElement('table'); t.innerHTML = '<tr><th>dataset</th><th>images</th><th>expected share (images × repeats)</th></tr>' +
        arm.datasets.map((d, i) => `<tr><td>${d}</td><td>${arm.image_counts[i]}</td><td>${fmt(arm.flat_mix[i])}</td></tr>`).join(''); card.appendChild(t); }
      else { const p = document.createElement('div'); p.className = 'muted'; p.textContent = arm.note; card.appendChild(p); } continue; }
    const legend = document.createElement('div'); legend.className = 'legend';
    legend.innerHTML = arm.datasets.map((d, i) => `<span><i class="sw" style="background:${SERIES(i)}"></i>${d}</span>`).join(''); card.appendChild(legend);
    const row = document.createElement('div'); row.className = 'row'; card.appendChild(row);
    const series = arm.datasets.map((_, i) => arm.curve.weights.map(w => w[i]));
    const overlay = arm.datasets.map((_, i) => arm.windows.map(w => ({s: (w.start + w.end) / 2, v: w.empirical ? w.empirical[i] : null})));
    chart(row, arm, series, arm.datasets, 'Dataset sampling weight p(t); dots: empirical share per window', overlay, arm.stage_ends, arm.stage_labels);
    if (arm.mode === 'staged_replay') chart(row, arm, [arm.curve.replay_share], ['replay share'], 'Replay share (prior-stage datasets)',
      [arm.windows.map(w => ({s: (w.start + w.end) / 2, v: w.replay_share}))], arm.stage_ends, arm.stage_labels);
    const t = document.createElement('table');
    t.innerHTML = '<tr><th>stage</th><th>steps</th><th>batches</th>' + arm.datasets.map(d => `<th>${d} target / empirical</th>`).join('') + '<th>max dev</th><th>χ² p</th><th></th></tr>' +
      arm.stages.map(s => `<tr><td>${s.stage} ${s.label}</td><td>${s.start}–${s.end}</td><td>${s.n}</td>` +
        arm.datasets.map((_, i) => `<td>${fmt(s.target[i])} / ${s.empirical ? fmt(s.empirical[i]) : '–'}</td>`).join('') +
        `<td>${s.max_dev === null ? '–' : s.max_dev.toFixed(4)}</td><td>${s.p === null ? '–' : s.p.toPrecision(3)}</td><td class="${s.ok ? 'ok' : 'fail'}">${s.ok ? '✔' : '✘'}</td></tr>`).join('');
    card.appendChild(t);
    const checks = document.createElement('ul'); checks.className = 'muted';
    checks.innerHTML = arm.checks.map(c => `<li><span class="${c.ok ? 'ok' : 'fail'}">${c.ok ? '✔' : '✘'}</span> ${c.check}: ${c.detail}</li>`).join(''); card.appendChild(checks);
  } }
document.getElementById('theme').addEventListener('click', () => { const r = document.documentElement;
  const dark = r.dataset.theme === 'dark' || (!r.dataset.theme && matchMedia('(prefers-color-scheme: dark)').matches); r.dataset.theme = dark ? 'light' : 'dark'; });
render();
</script></div></body></html>
"""


def write_html(report: dict, path: str):
    payload = json.dumps(report).replace('</', '<\\/')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(_HTML_HEAD.replace('__REPORT__', payload))


# ---------------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    args = parse_args(argv)
    paths = expand_configs(args.configs)
    arms = []
    for path in paths:
        try:
            arms.append(Arm(path))
        except Exception as exc:  # a config that does not parse is itself a failed check
            arms.append(exc)
            print(f'FAIL  {os.path.basename(path)}: {exc}')
    report = {'arms': [], 'passed': True}
    for path, arm in zip(paths, arms):
        if isinstance(arm, Exception):
            report['arms'].append({'name': os.path.basename(path), 'config': os.path.basename(path), 'mode': 'error',
                                   'datasets': [], 'steps': 0, 'checks': [{'check': 'parse', 'ok': False,
                                                                           'detail': str(arm)}], 'passed': False,
                                   'note': str(arm), 'image_counts': []})
            report['passed'] = False
            continue
        result = verify_arm(arm, args)
        report['arms'].append(result)
        report['passed'] = report['passed'] and result['passed']
        if not args.quiet:
            if result['mode'] == 'flat':
                mix = result.get('flat_mix')
                print(f"flat  {result['config']}: control, no schedule; expected mix "
                      f"{[round(m, 3) for m in mix] if mix else 'unknown (dataset folders not found)'}")
            else:
                status = 'PASS ' if result['passed'] else 'FAIL '
                print(f"{status} {result['config']}: {result['mode']}/{result['transition']}, seed {result['seed']}, "
                      f"{len(result['stages'])} stages, {sum(s['n'] for s in result['stages'])} batches")
                for c in result['checks']:
                    print(f"        {'ok ' if c['ok'] else 'BAD'} {c['check']}: {c['detail']}")
    out_html = args.out_html or os.path.join(os.path.dirname(os.path.abspath(paths[0])), 'curriculum_schedule_preview.html')
    write_html(report, out_html)
    print(f'wrote {out_html}')
    if args.out_json:
        with open(args.out_json, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(report, f, indent=2)
        print(f'wrote {args.out_json}')
    print('ALL CHECKS PASSED' if report['passed'] else 'SOME CHECKS FAILED')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
