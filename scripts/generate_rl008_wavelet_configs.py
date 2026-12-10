"""Generate and verify the RL-008 parity-locked shootout pack: MOSS-Image Base 1024 and SDXL 1024, four arms each.

Arms (everything else in a family is byte-identical: seed, data, optimizer, steps, saves, sampling):
  arm0_mse                      loss_type: mse                                  the baseline
  arm1_wavelet_parseval_control loss_type: weighted_wavelet, weights 1/1/1/1    equals mse bit-for-bit (Parseval);
                                                                                proves the code path adds nothing
  arm2_wavelet_hf_boost         weights 1 / 1.5 / 1.5 / 2.0, 2 levels           the frequency weighting under test
  arm3_wavelet_hf_sigma_gated   arm2 + hf boost * (1 - sigma)^1                 boost released at high noise

Paths default to relative placeholders so the pack can live in the repo; pass real roots to write a runnable pack
elsewhere. Every file written is read back through get_config, checked with AITK_STRICT_CONFIG=1 (no key that nothing
reads), built into TrainConfig / ModelConfig / SaveConfig / DatasetConfig and passed through validate_configs. A manifest
JSON records the arms and the verification result.

    python scripts/generate_rl008_wavelet_configs.py                      # placeholder pack into config/examples/
    python scripts/generate_rl008_wavelet_configs.py --out /runs/rl008 --dataset-root /data/subject_bg0 \
        --moss-model /models/MOSS-Image-Base --sdxl-model /models/sdxl.safetensors --training-folder /runs/rl008/out
    python scripts/generate_rl008_wavelet_configs.py --verify-only --out config/examples/rl008_wavelet_shootout
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

ARMS: List[Tuple[str, Dict[str, object]]] = [
    ("arm0_mse", {"loss_type": "mse"}),
    ("arm1_wavelet_parseval_control", {
        "loss_type": "weighted_wavelet", "wavelet_levels": 2,
        "wavelet_ll_weight": 1.0, "wavelet_lh_weight": 1.0, "wavelet_hl_weight": 1.0, "wavelet_hh_weight": 1.0,
        "wavelet_level_decay": 1.0, "wavelet_normalize_energy": True, "wavelet_mask_pre_dwt": True,
        "wavelet_hf_sigma_gate_power": None,
    }),
    ("arm2_wavelet_hf_boost", {
        "loss_type": "weighted_wavelet", "wavelet_levels": 2,
        "wavelet_ll_weight": 1.0, "wavelet_lh_weight": 1.5, "wavelet_hl_weight": 1.5, "wavelet_hh_weight": 2.0,
        "wavelet_level_decay": 1.0, "wavelet_normalize_energy": True, "wavelet_mask_pre_dwt": True,
        "wavelet_hf_sigma_gate_power": None,
    }),
    ("arm3_wavelet_hf_sigma_gated", {
        "loss_type": "weighted_wavelet", "wavelet_levels": 2,
        "wavelet_ll_weight": 1.0, "wavelet_lh_weight": 1.5, "wavelet_hl_weight": 1.5, "wavelet_hh_weight": 2.0,
        "wavelet_level_decay": 1.0, "wavelet_normalize_energy": True, "wavelet_mask_pre_dwt": True,
        "wavelet_hf_sigma_gate_power": 1.0,
    }),
]

PROMPTS = [
    "a studio portrait of the subject, sharp focus, fine fabric texture, soft key light",
    "the subject standing in a sunlit field, crisp edges, detailed foliage",
]


def _posix(path: str) -> str:
    return path.replace("\\", "/")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "config", "examples", "rl008_wavelet_shootout"))
    ap.add_argument("--dataset-root", default="../datasets/rl008_subject_bg0",
                    help="folder of training images and .txt captions")
    ap.add_argument("--mask-root", default=None, help="separate folder of bg=0 masks; default <dataset-root>_masks")
    ap.add_argument("--moss-model", default="../models/MOSS-Image-Base",
                    help="MOSS-Image Base checkpoint folder or hub id")
    ap.add_argument("--sdxl-model", default="../models/sdxl_base_1024.safetensors")
    ap.add_argument("--training-folder", default="../runs/rl008_wavelet_shootout")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--save-every", type=int, default=300)
    ap.add_argument("--families", default="moss,sdxl")
    ap.add_argument("--verify-only", action="store_true", help="only verify the YAMLs already in --out")
    return ap.parse_args(argv)


def check_dataset_roots(folder_path: str, mask_path: str) -> None:
    if not folder_path or not mask_path:
        raise ValueError("shootout datasets require folder_path and mask_path")
    images = Path(folder_path).resolve()
    masks = Path(mask_path).resolve()
    if images == masks or images in masks.parents or masks in images.parents:
        raise ValueError("folder_path and mask_path overlap; use separate image and mask directories")


def dataset_block(args) -> dict:
    mask_root = args.mask_root or (os.path.normpath(args.dataset_root) + "_masks")
    check_dataset_roots(args.dataset_root, mask_root)
    return {
        "folder_path": _posix(args.dataset_root),
        "mask_path": _posix(mask_root),
        "mask_min_value": 0.0,  # bg = 0: masked-out pixels carry no loss at all
        "caption_ext": "txt",
        "caption_dropout_rate": 0.05,
        "num_workers": 0,
        "batch_load_threads": 1,
        "shuffle_tokens": False,
        "cache_latents_to_disk": True,
        "resolution": [1024],
    }


def moss_process(args, name: str) -> dict:
    return {
        "type": "sd_trainer",
        "training_folder": _posix(args.training_folder),
        "training_seed": args.seed,
        "device": "cuda:0",
        "network": {"type": "lora", "linear": 64, "linear_alpha": 64, "compute_dtype": "bf16",
                    "layer_offloading": False},
        "save": {"dtype": "bf16", "save_every": args.save_every, "max_step_saves_to_keep": 4},
        "datasets": [dataset_block(args)],
        "train": {
            "batch_size": 2,
            "steps": args.steps,
            "gradient_accumulation": 1,
            "train_unet": True,
            "train_text_encoder": False,
            "cache_text_embeddings": True,
            "gradient_checkpointing": True,
            "noise_scheduler": "flowmatch",
            "timestep_type": "logit_normal",
            "logit_normal_mean": 1.09,
            "logit_normal_std": 0.95,
            "logit_normal_cutoff": 0.95,
            "logit_normal_uniform": 0.01,
            "optimizer": "adamw8bit",
            "lr": 5.0e-05,
            "lr_scheduler": "cosine",
            "max_grad_norm": 1.0,
            "dtype": "bf16",
            "reseed_per_step": True,
            "mask_resize_mode": "area",
            "disable_sampling": False,
            "skip_first_sample": True,
        },
        "model": {
            "name_or_path": _posix(args.moss_model),
            "arch": "moss_image",
            "quantize": True,
            "qtype": "convrot8",
            "quantize_te": True,
            "qtype_te": "convrot8",
            "low_vram": False,
        },
        "sample": {"sampler": "flowmatch", "sample_every": args.save_every, "width": 1024, "height": 1024,
                   "prompts": PROMPTS, "neg": "", "seed": 42, "walk_seed": False, "guidance_scale": 3.0,
                   "sample_steps": 30},
    }


def sdxl_process(args, name: str) -> dict:
    return {
        "type": "sd_trainer",
        "training_folder": _posix(args.training_folder),
        "training_seed": args.seed,
        "device": "cuda:0",
        "network": {"type": "lora", "linear": 32, "linear_alpha": 16, "dropout": None},
        "save": {"dtype": "float16", "save_every": args.save_every, "max_step_saves_to_keep": 4},
        "datasets": [dataset_block(args)],
        "train": {
            "batch_size": 4,
            "steps": args.steps,
            "gradient_accumulation": 1,
            "train_unet": True,
            "train_text_encoder": False,
            "cache_text_embeddings": True,
            "gradient_checkpointing": True,
            "noise_scheduler": "ddim",
            "min_snr_gamma": 5.0,
            "noise_offset": 0.03,
            "optimizer": "adamw8bit",
            "lr": 1.0e-04,
            "lr_scheduler": "cosine",
            "dtype": "bf16",
            "reseed_per_step": True,
            "mask_resize_mode": "area",
            "disable_sampling": False,
            "skip_first_sample": True,
        },
        "model": {"name_or_path": _posix(args.sdxl_model), "arch": "sdxl", "is_xl": True, "is_v_pred": False},
        "sample": {"sampler": "ddim", "sample_every": args.save_every, "width": 1024, "height": 1024,
                   "prompts": PROMPTS, "neg": "low quality, blurry, watermark", "seed": 42, "walk_seed": False,
                   "guidance_scale": 6.0, "sample_steps": 28},
    }


FAMILIES = {"moss": ("moss_base_1024", moss_process), "sdxl": ("sdxl_1024", sdxl_process)}

HEADER = """# RL-008 weighted Haar wavelet loss shootout: family {family}, {arm}.
# Parity-locked: the four arms of a family differ only in train.loss_type and train.wavelet_* (see
# docs/RL008_WEIGHTED_WAVELET.md). Placeholder paths are relative; regenerate with real roots via
# scripts/generate_rl008_wavelet_configs.py --out ... --dataset-root ... --moss-model ... --sdxl-model ...
# {note}
"""

NOTES = {
    "arm0_mse": "Baseline: plain elementwise MSE on the residual.",
    "arm1_wavelet_parseval_control": "Control: weighted_wavelet with every weight 1.0 is the MSE bit-for-bit (Parseval); "
                                     "any gap to arm0 would be noise in the harness, not the loss.",
    "arm2_wavelet_hf_boost": "Treatment: LH/HL x1.5, HH x2.0 over 2 levels, energy-normalised, sqrt(mask) before the DWT.",
    "arm3_wavelet_hf_sigma_gated": "Treatment: as arm2, with the HF boost multiplied by (1 - sigma) so pure-noise "
                                   "timesteps train on plain MSE.",
}


def build(args) -> List[Tuple[str, dict]]:
    out = []
    for fam in [f.strip() for f in args.families.split(",") if f.strip()]:
        fam_name, make = FAMILIES[fam]
        for arm, train_over in ARMS:
            name = f"rl008_{fam_name}_{arm}"
            process = make(args, name)
            process["train"] = {**process["train"], **copy.deepcopy(train_over)}
            cfg = {"job": "extension", "config": {"name": name, "process": [process]},
                   "meta": {"name": "[name]", "version": "1.0"}}
            out.append((f"{fam_name}_{arm}.yaml", cfg))
    return out


def write_pack(args) -> List[str]:
    configs = build(args)
    os.makedirs(args.out, exist_ok=True)
    paths = []
    for filename, cfg in configs:
        family, arm = filename[:-5].split("_arm", 1)
        arm = "arm" + arm
        path = os.path.join(args.out, filename)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(HEADER.format(family=family, arm=arm, note=NOTES[arm]))
            yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False, width=100)
        paths.append(path)
    return paths


class _Process:
    def __init__(self, config):
        self.config = config

    def get_conf(self, key, default=None):
        return self.config.get(key, default)


def verify(path: str) -> Dict[str, object]:
    """get_config -> strict unknown-key check -> typed config classes -> validate_configs. Raises on any problem."""
    from toolkit.config import get_config
    from toolkit.config_key_check import check_train_process
    from toolkit import config_modules as cm

    os.environ["AITK_STRICT_CONFIG"] = "1"
    raw = get_config(path)
    process = raw["config"]["process"][0]
    for dataset in process["datasets"]:
        check_dataset_roots(dataset.get("folder_path"), dataset.get("mask_path"))
    messages = check_train_process(_Process(process), log=lambda *_: None)
    train = cm.TrainConfig(**process["train"])
    model = cm.ModelConfig(**process["model"])
    save = cm.SaveConfig(**process["save"])
    datasets = [cm.DatasetConfig(**d) for d in process["datasets"]]
    cm.validate_configs(train, model, save, datasets, is_fine_tuning=False)
    cm.NetworkConfig(**process["network"])
    cm.SampleConfig(**process["sample"])
    wavelet = {k: getattr(train, k) for k in sorted(dir(train)) if k.startswith("wavelet_")}
    return {
        "file": os.path.basename(path),
        "name": raw["config"]["name"],
        "arch": model.arch,
        "loss_type": train.loss_type,
        "wavelet": wavelet if train.loss_type == "weighted_wavelet" else None,
        "unknown_keys": messages,
        "steps": train.steps,
        "seed": process.get("training_seed"),
        "strict_ok": not messages,
    }


def parity_lock_check(paths: List[str]) -> List[str]:
    """Require serial dataset loading and identical non-loss settings within each family."""
    if not paths:
        return ["no shootout YAML files found"]
    problems = []
    by_family: Dict[str, List[Tuple[str, dict]]] = {}
    for p in paths:
        fam = os.path.basename(p).split("_arm")[0]
        with open(p, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        by_family.setdefault(fam, []).append((p, cfg))
        for index, dataset in enumerate(cfg["config"]["process"][0]["datasets"]):
            for key, expected in (("num_workers", 0), ("batch_load_threads", 1)):
                actual = dataset.get(key)
                if type(actual) is not int or actual != expected:
                    problems.append(f"{os.path.basename(p)}: datasets[{index}].{key} must be {expected}")
    for fam, items in by_family.items():
        def strip(cfg):
            c = copy.deepcopy(cfg)
            c["config"]["name"] = "X"
            train = c["config"]["process"][0]["train"]
            for k in list(train):
                if k == "loss_type" or k.startswith("wavelet_"):
                    del train[k]
            return c
        base = strip(items[0][1])
        for p, cfg in items[1:]:
            if strip(cfg) != base:
                problems.append(f"{fam}: {os.path.basename(p)} differs from {os.path.basename(items[0][0])} outside the loss keys")
    return problems


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.verify_only:
        paths = sorted(str(p) for p in Path(args.out).glob("*.yaml") if p.is_file())
    else:
        try:
            paths = write_pack(args)
        except ValueError as exc:
            print(f"FAIL  {exc}")
            return 1
    if not paths:
        print(f"FAIL  no shootout YAML files found in {args.out}")
        return 1
    results = []
    failures = 0
    for p in paths:
        try:
            r = verify(p)
            results.append(r)
            print(f"PASS  {r['file']}: {r['arch']} {r['loss_type']}" + (f" {r['wavelet']}" if r['wavelet'] else ""))
        except Exception as exc:  # noqa: BLE001 - report every file, then fail
            failures += 1
            results.append({"file": os.path.basename(p), "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL  {os.path.basename(p)}: {type(exc).__name__}: {exc}")
    lock = parity_lock_check(paths)
    for msg in lock:
        print("FAIL  parity lock:", msg)
    manifest = {
        "pack": "rl008_wavelet_shootout",
        "arms": [a for a, _ in ARMS],
        "families": {k: v[0] for k, v in FAMILIES.items() if k in args.families},
        "steps": args.steps, "seed": args.seed,
        "verification": "get_config + AITK_STRICT_CONFIG=1 check_train_process + TrainConfig/ModelConfig/SaveConfig/"
                        "DatasetConfig/NetworkConfig/SampleConfig + validate_configs + disjoint dataset/mask roots"
                        " + serial loader parity lock",
        "results": results,
        "parity_lock_problems": lock,
        "all_passed": failures == 0 and not lock,
    }
    with open(os.path.join(args.out, "rl008_shootout_manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
    print("ALL CHECKS PASSED" if manifest["all_passed"] else f"{failures} file(s) failed, {len(lock)} lock problem(s)")
    return 0 if manifest["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
