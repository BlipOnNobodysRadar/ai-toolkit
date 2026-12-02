"""Matched H3 E3 and Krea Raw slices using this host's archived Wave 3 recipes and timer."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = Path(os.environ.get("AITK_WAVE3_BENCH", ROOT.parents[1] / "runs/20261201-opt-sprint/bench"))
sys.path.insert(0, str(ARCHIVE))
import bench_aitk_4090 as wave

BASE = {"h3": "h3-offload0.5-fused", "krea": "krea-offload0.5"}
# (model, checkpoint schedule, offloaded fraction, regional compile)
ARMS = {
    "h3-base": ("h3", 1, .5, False),
    "h3-two-of-three": ("h3", "2/3", .5, False),
    "h3-every2": ("h3", 2, .5, False),
    "h3-every3": ("h3", 3, .5, False),
    "h3-compile": ("h3", 1, .5, True),
    "krea-base": ("krea", 1, .5, False),
    "krea-every2": ("krea", 2, .5, False),
    "krea-every3": ("krea", 3, .5, False),
    "krea-off65-every2": ("krea", 2, .65, False),
    "krea-compile": ("krea", 1, .5, True),
}


def write_config(arm, directory, steps, seed):
    family, interval, fraction, compile_blocks = ARMS[arm]
    doc = wave.config(BASE[family], directory, steps, seed)
    proc, = doc["config"]["process"]
    proc["train"]["optimizer_params"]["fused"] = True
    proc["train"]["checkpoint_every_n"] = interval
    proc["model"].update(layer_offloading_transformer_percent=fraction, compile=compile_blocks,
                         block_compile=compile_blocks, compile_dynamic=True, compile_fullgraph=True)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return path


def validate(arm, path):
    from toolkit.config import get_config
    from toolkit.config_modules import DatasetConfig, ModelConfig, NetworkConfig, SaveConfig, TrainConfig, validate_configs

    family, interval, fraction, compiled = ARMS[arm]
    proc, = get_config(str(path))["config"]["process"]
    train, model = TrainConfig(**proc["train"]), ModelConfig(**proc["model"])
    sets = [DatasetConfig(**d) for d in proc["datasets"]]
    validate_configs(train, model, SaveConfig(**proc["save"]), sets)
    net = NetworkConfig(**proc["network"])
    assert train.gradient_checkpointing and train.checkpoint_every_n == interval
    assert train.optimizer == "adamw" and train.optimizer_params["fused"]
    assert model.quantize and model.qtype == "convrot8" and model.layer_offloading
    assert model.layer_offloading_transformer_percent == fraction
    assert model.compile == model.block_compile == compiled and model.compile_dynamic and model.compile_fullgraph
    if family == "h3":
        assert model.arch == "minimax_h3" and net.linear == 64 and model.model_kwargs["fused_pointwise"]
        assert set(net.network_kwargs["only_if_contains"]) == {f"blocks.{i}." for i in range(6, 50)}
        assert {d.num_frames for d in sets} == {1, 90}
    else:
        assert model.arch == "krea2" and net.linear == 128
        assert all(d.resolution in (1024, [1024]) for d in sets)


def worker(arm, path):
    wave.require_lease()
    wave.checkout(ROOT)
    import torch
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess
    from toolkit import regional_compile

    family, interval, _, compiled = ARMS[arm]
    real_backend = regional_compile.regional_backend
    install = regional_compile.compile_block
    registered = []
    eager = []
    graphs = 0
    fallbacks = []

    def backend(mode):
        lower = real_backend(mode, fallbacks.append)

        def count(graph, inputs):
            nonlocal graphs
            graphs += 1
            return lower(graph, inputs)

        return count

    regional_compile.regional_backend = backend
    def register(block, name, **kwargs):
        wrapped = install(block, name, **kwargs)
        (registered if wrapped else eager).append(name)
        return wrapped

    regional_compile.compile_block = register
    original = BaseSDTrainProcess._run_train_step
    telemetry = []

    def step(self, index, batches, optimizer):
        if not telemetry:
            model = self.accelerator.unwrap_model(self.sd.unet)
            assert model.gradient_checkpointing and model.checkpoint_every_n == interval
            assert model._memory_manager.offloaded_bytes > 0
            assert any(getattr(m, "is_ostris_quantized", False) for m in model.blocks.modules())
            opt = getattr(optimizer, "optimizer", optimizer)
            assert isinstance(opt, torch.optim.AdamW) and all(g["fused"] for g in opt.param_groups)
            if family == "h3":
                assert all(b.fused_pointwise and b.mlp.fused_pointwise for b in model.blocks)
        frames = [b.num_frames for b in batches]
        # Compare the sample order across arms without recording dataset paths.
        batch_hash = hashlib.sha256(json.dumps([[f.path for f in b.file_items] for b in batches],
                                              default=str).encode()).hexdigest()
        torch.cuda.reset_peak_memory_stats()
        result = original(self, index, batches, optimizer)
        telemetry.append(dict(step=index + 1, graphs=graphs, frames=frames, batch_hash=batch_hash,
                              peak_allocated=torch.cuda.max_memory_allocated(),
                              peak_reserved=torch.cuda.max_memory_reserved()))
        return result

    BaseSDTrainProcess._run_train_step = step
    events = path.with_name("steps.jsonl")
    try:
        wave.worker(ROOT, path, BASE[family], events, False)
    finally:
        wave.write_json(path.with_name("telemetry.json"), dict(steps=telemetry, wrapped=registered,
                        eager=eager, fallbacks=list(map(str, fallbacks))))
    if compiled and (graphs == 0 or fallbacks):
        raise RuntimeError(f"Regional compile observed {graphs} graphs and {len(fallbacks)} eager fallbacks")


def run_arm(root, arm, args, baseline):
    path = root / arm
    env = dict(os.environ, SEED=str(args.seed), PYTHONHASHSEED=str(args.seed), PYTHONDONTWRITEBYTECODE="1")
    start = time.perf_counter()
    with (path / "train.log").open("x", encoding="utf8") as log, wave.Peak() as peak:
        subprocess.run([sys.executable, "-B", __file__, "_worker", arm, str(path / "config.yaml")],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    events = [json.loads(line) for line in (path / "steps.jsonl").read_text().splitlines()]
    row, begin, end = wave.summarize(events, args.steps, args.warmup)
    telemetry = json.loads((path / "telemetry.json").read_text())["steps"]
    frames = [s["frames"] for s in telemetry]
    batches = [s["batch_hash"] for s in telemetry]
    if baseline and (frames != baseline["frames"] or batches != baseline["batches"]):
        raise ValueError("Unmatched sample sequence versus baseline")
    reference = baseline or row
    row.update(arm=arm, baseline=ARMS[arm][0] + "-base", frames=frames, batches=batches,
               speedup=reference["seconds_per_step"] / row["seconds_per_step"],
               loss_mae=statistics.mean(abs(a-b) for a, b in zip(reference["losses"], row["losses"], strict=True)),
               startup_and_warmup_s=begin-start, slice_wall_s=time.perf_counter()-start,
               whole_slice_memory=peak.stats(), graphs_at_warmup=telemetry[args.warmup-1]["graphs"],
               graphs_final=telemetry[-1]["graphs"], **peak.stats(begin, end))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=4090)
    p.add_argument("--arms", default="*", help="comma-separated globs; family baselines included")
    p.add_argument("--out", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not 0 < args.warmup < args.steps or not 0 <= args.seed < 2**32:
        p.error("need 0 < warmup < steps and a 32-bit seed")
    chosen = set(wave.select(list(ARMS), args.arms))
    chosen.update(ARMS[arm][0] + "-base" for arm in tuple(chosen))
    if args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    else:
        wave.require_lease()
        if wave.shared_letter() != "E" or args.out is None:
            p.error("live run requires Shared at E: and --out")
        watts = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=power.limit",
                                         "--format=csv,noheader,nounits"], text=True).strip()
        if float(watts) != 350:
            p.error(f"GPU 0 power limit is {watts} W; this benchmark requires 350 W")
    root = (args.out or Path(tempfile.gettempdir())).absolute() / datetime.now().strftime("run-%Y%m%d-%H%M%S-%f")
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    for arm in ARMS:
        if arm in chosen:
            directory = root / arm
            directory.mkdir()
            write_config(arm, directory, args.steps, args.seed)
    # Validate all configs in one CPU-only subprocess, including before live training.
    subprocess.run([sys.executable, "-B", __file__, "_schema", str(root)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONDONTWRITEBYTECODE="1"))
    if args.dry_run:
        return
    complete = {}
    report = dict(seed=args.seed, power_limit_w=float(watts), rows=[])
    for arm in ARMS:
        if arm not in chosen:
            continue
        wave.check_yield()
        base = ARMS[arm][0] + "-base"
        try:
            if base != arm and base not in complete:
                raise ValueError("Family baseline failed")
            row = run_arm(root, arm, args, complete.get(base))
            complete[arm] = row
        except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
            row = dict(arm=arm, error=str(exc))
        report["rows"].append(row)
        wave.render(root, report)
        print(arm, row.get("error", "complete"), flush=True)
    if len(complete) != len(chosen):
        raise SystemExit("One or more arms failed; see comparison.md and per-arm train.log")


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(sys.argv[2], Path(sys.argv[3]))
    elif sys.argv[1:2] == ["_schema"]:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        wave.checkout(ROOT)
        configs = sorted(Path(sys.argv[2]).glob("*/config.yaml"))
        for config in configs:
            validate(config.parent.name, config)
        print(f"PASS {len(configs)} benchmark configs validated on CPU")
    else:
        main()
