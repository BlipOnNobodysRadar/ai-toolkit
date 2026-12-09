#!/usr/bin/env python
"""Generate the RL-016 curriculum / interleaved-replay shootout: 7 equal-step-budget SDXL 1024^2 LoRA configs.

Every arm trains the same six style subsets for the same number of steps with the same seeds; only the dataset
sampling schedule differs (docs/RL016_CURRICULUM_REPLAY.md). Nothing here is machine specific: the dataset root, base
model and output folder are arguments, so the tracked file carries no local paths.

    python scripts/generate_rl016_configs.py --dataset-root /data/multistyle-v1 --out configs/rl016 \
        --base-model /models/sdxl_base.safetensors --training-folder /runs/rl016

Dataset layout expected under --dataset-root (the RL-010 multistyle pack): ``<styles-subdir>/<style>/*.png`` with
``.txt`` captions and an optional ``manifest.json`` whose ``styles[<style>].recommended_num_repeats`` balances the
flat control. Styles default to the six RL-010 names; pass ``--styles`` for another pack.

Arms (``curriculum`` block per arm):
    0 flat_uniform        control, curriculum.enabled: false (plain shuffle over all batches)
    1 easy_to_hard        clean/canonical styles alone for the first 25 % of steps, then the full mix
    2 broad_to_hero       uniform mix for 50 %, cosine anneal into a hero-heavy mix over the next 40 %, hold 10 %
    3 staged_replay_00    wave 1 (3 styles) for 50 %, then wave 2 with 0 % wave-1 replay (forgetting control)
    4 staged_replay_10    ... 10 % interleaved replay
    5 staged_replay_25    ... 25 % interleaved replay (the v17 merge-loop R27 prior)
    6 staged_replay_50    ... 50 % interleaved replay
    (--include-uniform-sampler-arm adds 0b: curriculum on with one uniform stage, isolating the sampler itself)

Dry-run the pack without a GPU: ``python scripts/verify_rl016_schedules.py --configs <out dir>``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from typing import Dict, List, Optional

import yaml

DEFAULT_STYLES = ['rl10_animecel', 'rl10_inkcomic', 'rl10_isocut', 'rl10_miniature', 'rl10_oilpaint', 'rl10_watercolor']
DEFAULT_CLEAN = ['rl10_animecel', 'rl10_inkcomic']  # flat colour, hard outlines: the "canonical" end of the pack
DEFAULT_HERO = 'rl10_isocut'  # the smallest, most specific target (RL-010 also trains it alone)
DEFAULT_WAVE1 = ['rl10_animecel', 'rl10_inkcomic', 'rl10_oilpaint']
DEFAULT_WAVE2 = ['rl10_isocut', 'rl10_miniature', 'rl10_watercolor']

ARM_ORDER = ['flat_uniform', 'easy_to_hard', 'broad_to_hero', 'staged_replay_00', 'staged_replay_10',
             'staged_replay_25', 'staged_replay_50']


def _posix(path: str) -> str:
    return path.replace('\\', '/')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset-root', required=True, help='multistyle pack root (contains <styles-subdir>/<style>/)')
    p.add_argument('--out', required=True, help='folder for the generated YAML files and manifest')
    p.add_argument('--base-model', default='stabilityai/stable-diffusion-xl-base-1.0',
                   help='SDXL checkpoint path or HF id for model.name_or_path')
    p.add_argument('--training-folder', default='output/rl016', help='training_folder for every arm')
    p.add_argument('--styles-subdir', default='train_by_style')
    p.add_argument('--styles', default=','.join(DEFAULT_STYLES), help='comma list of style folder names (dataset order)')
    p.add_argument('--clean-styles', default=','.join(DEFAULT_CLEAN), help='arm 1 stage-0 styles')
    p.add_argument('--hero-style', default=DEFAULT_HERO, help='arm 2 target style')
    p.add_argument('--hero-weight', type=float, default=0.6, help='arm 2 final share for the hero style')
    p.add_argument('--wave1', default=','.join(DEFAULT_WAVE1), help='staged_replay stage-0 styles')
    p.add_argument('--wave2', default=','.join(DEFAULT_WAVE2), help='staged_replay stage-1 styles')
    p.add_argument('--steps', type=int, default=1200)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=16)
    p.add_argument('--seed', type=int, default=101, help='training_seed (noise, timesteps) and curriculum.seed')
    p.add_argument('--save-every', type=int, default=300)
    p.add_argument('--log-every', type=int, default=25, help='curriculum scalar logging interval')
    p.add_argument('--flat-repeats', default='manifest',
                   help="'manifest' (recommended_num_repeats from manifest.json), '1', or style=n,style=n")
    p.add_argument('--name-prefix', default='rl016')
    p.add_argument('--include-uniform-sampler-arm', action='store_true',
                   help='also write arm 0b: curriculum enabled with a single uniform stage')
    return p.parse_args(argv)


def _split(csv: str) -> List[str]:
    return [s.strip() for s in csv.split(',') if s.strip()]


def load_manifest_repeats(dataset_root: str, styles: List[str]) -> Dict[str, int]:
    path = os.path.join(dataset_root, 'manifest.json')
    repeats = {s: 1 for s in styles}
    if not os.path.exists(path):
        return repeats
    try:
        with open(path, 'r', encoding='utf-8') as f:
            manifest = json.load(f)
        for style in styles:
            value = manifest.get('styles', {}).get(style, {}).get('recommended_num_repeats')
            if isinstance(value, int) and value >= 1:
                repeats[style] = value
    except (OSError, ValueError) as exc:
        print(f'warning: could not read {path}: {exc}', file=sys.stderr)
    return repeats


def flat_repeats(spec: str, dataset_root: str, styles: List[str]) -> Dict[str, int]:
    if spec == 'manifest':
        return load_manifest_repeats(dataset_root, styles)
    if spec.strip().isdigit():
        return {s: int(spec) for s in styles}
    out = {s: 1 for s in styles}
    for item in _split(spec):
        style, _, n = item.partition('=')
        if style not in out or not n.isdigit():
            raise SystemExit(f'bad --flat-repeats entry {item!r}')
        out[style] = int(n)
    return out


def dataset_entries(args, styles: List[str], repeats: Dict[str, int]) -> List[dict]:
    root = _posix(os.path.join(args.dataset_root, args.styles_subdir))
    return [{
        'name': style,
        'folder_path': f'{root}/{style}',
        'num_repeats': repeats[style],
        'caption_ext': 'txt',
        'caption_dropout_rate': 0.05,
        'shuffle_tokens': False,
        'cache_latents_to_disk': True,
        'resolution': [1024],
    } for style in styles]


def base_config(args, name: str, datasets: List[dict], curriculum: Optional[dict]) -> dict:
    train = {
        'batch_size': args.batch_size,
        'gradient_accumulation': 1,
        'steps': args.steps,
        'lr': args.lr,
        'min_snr_gamma': 5.0,
        'noise_offset': 0.03,
        'lr_scheduler': 'cosine',
        'train_unet': True,
        'train_text_encoder': False,
        'cache_text_embeddings': True,
        'gradient_checkpointing': True,
        'noise_scheduler': 'ddim',
        'optimizer': 'adamw8bit',
        'dtype': 'bf16',
        'reseed_per_step': True,
        'skip_first_sample': True,
        'disable_sampling': True,
    }
    if curriculum is not None:
        train['curriculum'] = curriculum
    return {
        'job': 'extension',
        'config': {
            'name': name,
            'process': [{
                'type': 'sd_trainer',
                'training_folder': _posix(args.training_folder),
                'device': 'cuda:0',
                'training_seed': args.seed,
                'network': {'type': 'lora', 'linear': args.rank, 'linear_alpha': args.alpha, 'dropout': None},
                'model': {'name_or_path': _posix(args.base_model), 'arch': 'sdxl', 'is_xl': True, 'is_v_pred': False},
                'datasets': datasets,
                'train': train,
                'save': {'dtype': 'float16', 'save_every': args.save_every, 'max_step_saves_to_keep': 5},
                'sample': {'sampler': 'ddim', 'sample_every': args.steps, 'width': 1024, 'height': 1024,
                           'prompts': [f'{s}, a lone lighthouse on a rocky shore at dusk' for s in
                                       [datasets[0]['name']]],
                           'neg': 'low quality, blurry, watermark', 'seed': args.seed, 'walk_seed': False,
                           'guidance_scale': 6, 'sample_steps': 28},
            }],
        },
        'meta': {'name': '[name]', 'version': '1.0'},
    }


def curriculum_blocks(args, styles: List[str]) -> Dict[str, Optional[dict]]:
    clean = _split(args.clean_styles)
    wave1 = _split(args.wave1)
    wave2 = _split(args.wave2)
    for group, label in ((clean, '--clean-styles'), (wave1, '--wave1'), (wave2, '--wave2'), ([args.hero_style], '--hero-style')):
        unknown = [s for s in group if s not in styles]
        if unknown:
            raise SystemExit(f'{label}: {unknown} not in --styles {styles}')
    if set(wave1) & set(wave2):
        raise SystemExit('--wave1 and --wave2 must not overlap')
    uniform = {s: 1.0 for s in styles}
    others = [s for s in styles if s != args.hero_style]
    hero_mix = {s: (1.0 - args.hero_weight) / len(others) for s in others}
    hero_mix[args.hero_style] = args.hero_weight
    common = {'enabled': True, 'renormalize_weights': True, 'log_every': args.log_every, 'seed': args.seed}

    def staged(ratio: float) -> dict:
        return dict(common, mode='staged_replay', transition='step', stages=[
            {'label': 'wave1', 'until_fraction': 0.5, 'active_datasets': wave1},
            {'label': f'wave2_replay{int(round(ratio * 100)):02d}', 'until_fraction': 1.0,
             'active_datasets': wave2, 'replay_ratio': ratio},
        ])

    blocks: Dict[str, Optional[dict]] = {
        'flat_uniform': None,
        'easy_to_hard': dict(common, mode='step_weights', transition='step', stages=[
            {'label': 'clean_anchor', 'until_fraction': 0.25, 'weights': {s: 1.0 for s in clean}},
            {'label': 'full_mix', 'until_fraction': 1.0, 'weights': uniform},
        ]),
        'broad_to_hero': dict(common, mode='step_weights', transition='cosine', stages=[
            {'label': 'broad', 'until_fraction': 0.5, 'weights': uniform},
            {'label': 'anneal', 'until_fraction': 0.9, 'weights': uniform},
            {'label': 'hero_polish', 'until_fraction': 1.0, 'weights': hero_mix},
        ]),
        'staged_replay_00': staged(0.0),
        'staged_replay_10': staged(0.10),
        'staged_replay_25': staged(0.25),
        'staged_replay_50': staged(0.50),
    }
    if args.include_uniform_sampler_arm:
        blocks['flat_uniform_sampler'] = dict(common, mode='step_weights', transition='step', stages=[
            {'label': 'uniform', 'until_fraction': 1.0, 'weights': uniform}])
    return blocks


def main(argv=None) -> int:
    args = parse_args(argv)
    styles = _split(args.styles)
    if len(styles) < 2:
        raise SystemExit('need at least two styles')
    repeats = flat_repeats(args.flat_repeats, args.dataset_root, styles)
    os.makedirs(args.out, exist_ok=True)
    blocks = curriculum_blocks(args, styles)
    order = ARM_ORDER + ([k for k in blocks if k not in ARM_ORDER])
    manifest = {'steps': args.steps, 'batch_size': args.batch_size, 'seed': args.seed, 'styles': styles,
                'flat_num_repeats': repeats, 'arms': []}
    for index, arm in enumerate(order):
        curriculum = blocks[arm]
        # the flat control balances small subsets with num_repeats; curriculum arms sample by weight, so repeats
        # only lengthen a dataset's cycle and are left at 1 to keep the per-epoch bookkeeping simple
        arm_repeats = repeats if curriculum is None else {s: 1 for s in styles}
        datasets = dataset_entries(args, styles, arm_repeats)
        suffix = 'b' if arm == 'flat_uniform_sampler' else ''
        arm_index = 0 if arm == 'flat_uniform_sampler' else index
        name = f'{args.name_prefix}_arm{arm_index}{suffix}_{arm}'
        config = base_config(args, name, datasets, copy.deepcopy(curriculum))
        path = os.path.join(args.out, f'arm{arm_index}{suffix}_{arm}.yaml')
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            yaml.safe_dump(config, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
        manifest['arms'].append({'index': f'{arm_index}{suffix}', 'arm': arm, 'config': os.path.basename(path),
                                 'curriculum': curriculum})
        print(f'wrote {path}')
    with open(os.path.join(args.out, 'rl016_shootout_manifest.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=2)
    print(f'wrote {os.path.join(args.out, "rl016_shootout_manifest.json")} ({len(manifest["arms"])} arms)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
