"""Replay one original phase-2 case against a selected source tree, in a fresh output folder."""
import argparse
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import sys

import yaml


CASES = {
    "moss_dpo": ("moss_dpo_fp8", 5, {}),
    "moss_exm": ("moss_exm_fp8", 6, {}),
    "krea": ("krea_raw", 5, {"offload": .25, "bs": 1, "ga": 4, "steps": 6}),
    "h3": ("h3_e3", 6, {"offload": .50}),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path)
    parser.add_argument("phase2", type=Path, help="original phase2_profile_stacked.py")
    parser.add_argument("shared", type=Path, help="root of the volume labelled Shared")
    parser.add_argument("out", type=Path, help="new directory for this case")
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--prepared-config", type=Path,
                        help="reuse a phase-2 YAML with model and data paths resolved for this host")
    parser.add_argument("--prepare-only", action="store_true", help="write the YAML without loading torch")
    args = parser.parse_args()
    tree, phase2, shared, out = (p.resolve() for p in (args.tree, args.phase2, args.shared, args.out))
    if not (tree / "run.py").is_file():
        parser.error(f"missing {tree / 'run.py'}")
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("a7_phase2", phase2)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.AITK_STK = tree
    runner.OUT_ROOT = out
    runner.LATEST_BEST = Path(os.environ.get("AITK_BENCH_CONFIGS", str(shared / "ai_training" / "configs")))
    if os.environ.get("AITK_BENCH_DATASET"):
        runner.BEANS_DIR = Path(os.environ["AITK_BENCH_DATASET"])
    family, profile_step, options = CASES[args.case]
    cfg = out / "case.yaml"
    if args.prepared_config:
        doc = yaml.safe_load(args.prepared_config.read_text(encoding="utf-8-sig"))
        doc["config"]["process"][0]["training_folder"] = str(out / "train")
    else:
        runner.make_cfg(family, cfg, out / "train", options)
        doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    # Remap historical portable-volume paths if the target data volume moved.
    remap_prefix = os.environ.get("AITK_BENCH_REMAP_DRIVE", "")
    def shared_paths(value):
        if isinstance(value, dict):
            return {k: shared_paths(v) for k, v in value.items()}
        if isinstance(value, list):
            return [shared_paths(v) for v in value]
        if remap_prefix and isinstance(value, str) and value[:3].lower() in (f"{remap_prefix.lower()}:/", f"{remap_prefix.lower()}:\\"):
            return str(shared / value[3:].replace("\\", "/"))
        return value

    doc = shared_paths(doc)
    doc["config"]["process"][0]["training_seed"] = 20261201
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    if args.prepare_only:
        return

    os.environ["MODELS_PATH"] = str(shared / "ai_models" / "comfyUI" / "models")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(out / "inductor")
    os.environ["TRITON_CACHE_DIR"] = str(out / "triton")
    sys.path.insert(0, str(tree))
    os.chdir(tree)
    import torch
    from jobs.process.BaseSDTrainProcess import BaseSDTrainProcess

    def export(prof):
        prof.export_chrome_trace(str(out / "step.trace.json"))
        events = prof.key_averages()
        rows = [dict(name=e.key, count=e.count, cpu_us=e.self_cpu_time_total,
                     device_us=e.self_device_time_total) for e in events]
        (out / "events.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    torch.profiler.profile = partial(torch.profiler.profile, on_trace_ready=export)
    run_step = BaseSDTrainProcess._run_train_step

    def yield_between_steps(self, *args, **kwargs):
        request = os.getenv("RES_YIELD_FILE")
        if request and Path(request).exists():
            raise SystemExit("Yield requested before the next training step")
        return run_step(self, *args, **kwargs)

    BaseSDTrainProcess._run_train_step = yield_between_steps
    runner.run_worker(family, args.case, cfg, profile_step)


if __name__ == "__main__":
    main()
