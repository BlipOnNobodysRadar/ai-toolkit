"""RL-016 curriculum / staged interleaved replay: CPU acceptance.

Default-OFF parity against a hand-built plain loader, schedule math (step / linear / cosine, exclusive stage ends),
staged-replay expansion and empirical 0/10/25/50 % replay shares, resolution-bucket purity on a real bucketed loader,
accumulation-window step synchronization, reg-interleave ordinal mapping, checkpoint rewind / resume determinism,
invalid-config rejection, pickling, and the trainer glue (plan construction, per-step verification, logging, training
info). No GPU and no model are used anywhere.
"""
import collections
import importlib
import math
import pickle
import random
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler

from toolkit import curriculum_sampler as cs
from toolkit.config_modules import DatasetConfig, TrainConfig
from toolkit.data_loader import AiToolkitDataset, dto_collation, get_dataloader_from_datasets


# ---------------------------------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------------------------------

def _write_images(folder, sizes, prefix):
    folder.mkdir(parents=True, exist_ok=True)
    for i, (w, h) in enumerate(sizes):
        path = folder / f'{prefix}_{i:03d}.png'
        Image.new('RGB', (w, h), ((i * 37) % 255, 60, 120)).save(path)
        path.with_suffix('.txt').write_text(f'{prefix} caption {i}')
    return folder


def _dataset_config(folder, name=None, **overrides):
    options = dict(folder_path=str(folder), resolution=64, buckets=True, caption_ext='txt', num_workers=0, name=name)
    options.update(overrides)
    return DatasetConfig(**options)


@pytest.fixture
def three_folders(tmp_path):
    clean = _write_images(tmp_path / 'clean', [(96, 64)] * 6, 'clean')
    diverse = _write_images(tmp_path / 'diverse', [(96, 64)] * 4 + [(64, 96)] * 4, 'diverse')
    hero = _write_images(tmp_path / 'hero', [(64, 96)] * 5, 'hero')
    return clean, diverse, hero


def _configs(folders, **overrides):
    return [_dataset_config(folder, name=folder.name, **overrides) for folder in folders]


def _schedule(configs, curriculum, steps):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return cs.CurriculumConfig(curriculum, steps).resolve(configs)


def _runtime(schedule, seed=11, **plan):
    return cs.CurriculumRuntime(schedule=schedule, plan=cs.StepPlan(**plan), seed=seed)


def _names(configs):
    return [SimpleNamespace(name=c, folder_path=c) for c in configs]


TWO_STAGE = {'enabled': True, 'stages': [{'until_step': 100, 'weights': {'clean': 1.0}},
                                         {'weights': {'clean': 0.5, 'diverse': 0.5}}]}


# ---------------------------------------------------------------------------------------------------------------------
# config parsing and validation
# ---------------------------------------------------------------------------------------------------------------------

def test_train_config_default_off_constructs_nothing():
    assert TrainConfig().curriculum is None
    # a disabled block is ignored, even a malformed one: enabled: false means "not in use"
    assert TrainConfig(curriculum={'enabled': False, 'stages': 'garbage'}).curriculum is None
    assert TrainConfig(curriculum={'stages': [{'weights': [1]}]}).curriculum is None
    with pytest.raises(ValueError, match='mapping'):
        TrainConfig(curriculum='staged')
    assert DatasetConfig(folder_path='x').name is None
    assert DatasetConfig(folder_path='x', name='clean').name == 'clean'
    # Strict OFF compatibility: non-string name is accepted when curriculum is off (rejected only on resolve())
    assert DatasetConfig(folder_path='x', name=3).name == 3


def test_train_config_enabled_block_parses_and_refuses_incompatible_settings():
    cfg = TrainConfig(steps=1000, curriculum={
        'enabled': True, 'mode': 'staged_replay', 'transition': 'cosine', 'log_every': 10, 'seed': 3,
        'stages': [{'until_fraction': 0.25, 'active_datasets': ['a']},
                   {'active_datasets': ['b'], 'replay_ratio': 0.25}]})
    assert isinstance(cfg.curriculum, cs.CurriculumConfig)
    assert cfg.curriculum.enabled and cfg.curriculum.mode == 'staged_replay' and cfg.curriculum.transition == 'cosine'
    assert [s.until_step for s in cfg.curriculum.stages] == [250, 1000]
    assert cfg.curriculum.seed == 3 and cfg.curriculum.log_every == 10
    with pytest.raises(ValueError, match='gradient_accumulation_steps'):
        TrainConfig(steps=1000, gradient_accumulation_steps=-1, curriculum=TWO_STAGE)
    with pytest.raises(ValueError, match='pool_datasets'):
        TrainConfig(steps=1000, pool_datasets=True, curriculum=TWO_STAGE)


@pytest.mark.parametrize('block, match', [
    ({'enabled': True, 'stages': [{'weights': [1]}], 'bogus': 1}, 'unknown keys'),
    ({'enabled': True, 'mode': 'random', 'stages': [{'weights': [1]}]}, 'mode'),
    ({'enabled': True, 'transition': 'jump', 'stages': [{'weights': [1]}]}, 'transition'),
    ({'enabled': True, 'stages': []}, 'non-empty'),
    ({'enabled': True, 'stages': [{'weights': {'a': -0.1}}]}, '>= 0'),
    ({'enabled': True, 'stages': [{'weights': {'a': float('nan')}}]}, '>= 0'),
    ({'enabled': True, 'stages': [{'until_step': 10, 'until_fraction': 0.5, 'weights': [1]}, {'weights': [1]}]}, 'not both'),
    ({'enabled': True, 'stages': [{'until_step': 50, 'weights': [1]}, {'until_step': 50, 'weights': [1]}]}, 'greater than'),
    ({'enabled': True, 'stages': [{'until_step': 50, 'weights': [1]}, {'until_step': 20, 'weights': [1]}, {'weights': [1]}]}, 'greater than'),
    ({'enabled': True, 'stages': [{'weights': [1]}, {'weights': [1]}]}, 'required'),
    ({'enabled': True, 'stages': [{'until_fraction': 0.0, 'weights': [1]}, {'weights': [1]}]}, r'\(0, 1\]'),
    ({'enabled': True, 'stages': [{'until_step': 0, 'weights': [1]}, {'weights': [1]}]}, 'positive integer'),
    ({'enabled': True, 'mode': 'staged_replay', 'stages': [{'active_datasets': ['a'], 'replay_ratio': 1.5}]}, 'replay_ratio'),
    ({'enabled': True, 'mode': 'staged_replay', 'stages': [{'active_datasets': []}]}, 'active_datasets'),
    ({'enabled': True, 'mode': 'staged_replay', 'stages': [{'weights': [1]}]}, 'belongs to mode'),
    ({'enabled': True, 'stages': [{'active_datasets': ['a']}]}, 'belong to mode'),
    ({'enabled': True, 'stages': [{'weights': {}}]}, 'empty'),
    ({'enabled': True, 'stages': [{'weights': 'all'}]}, 'weights must be'),
    ({'enabled': True, 'stages': [{'weights': [1], 'extra': 2}]}, 'unknown keys'),
    ({'enabled': True, 'log_every': -1, 'stages': [{'weights': [1]}]}, 'log_every'),
    ({'enabled': True, 'seed': 1.5, 'stages': [{'weights': [1]}]}, 'seed'),
    ({'enabled': True, 'stages': 'later'}, 'non-empty list'),
])
def test_invalid_blocks_are_rejected_at_parse_time(block, match):
    with pytest.raises(ValueError, match=match):
        TrainConfig(steps=100, curriculum=block)


def test_schedule_end_mismatch_with_steps_warns():
    with pytest.warns(UserWarning, match='will not be completed'):
        cs.CurriculumConfig({'enabled': True, 'stages': [{'until_step': 500, 'weights': [1]}]}, 100)
    with pytest.warns(UserWarning, match='hold for the remaining'):
        cs.CurriculumConfig({'enabled': True, 'stages': [{'until_step': 50, 'weights': [1]}]}, 100)
    with pytest.warns(UserWarning, match='no earlier stage'):
        cs.CurriculumConfig({'enabled': True, 'mode': 'staged_replay',
                             'stages': [{'active_datasets': [0], 'replay_ratio': 0.5}]}, 100)


def test_resolve_rejects_bad_dataset_references_and_degenerate_weights():
    configs = _names(['clean', 'diverse', 'hero'])

    def resolve(stages, **extra):
        block = {'enabled': True, 'stages': stages}
        block.update(extra)
        return cs.CurriculumConfig(block, 100).resolve(configs)

    with pytest.raises(ValueError, match="unknown dataset 'nope'"):
        resolve([{'weights': {'nope': 1.0}}])
    with pytest.raises(ValueError, match='out of range 0..2'):
        resolve([{'weights': {3: 1.0}}])
    with pytest.raises(ValueError, match='out of range'):
        resolve([{'weights': {'7': 1.0}}])
    with pytest.raises(ValueError, match='entries'):
        resolve([{'weights': [1.0, 0.0]}])
    with pytest.raises(ValueError, match='total dataset weight is 0'):
        resolve([{'weights': {'clean': 0.0, 'hero': 0.0}}])
    with pytest.raises(ValueError, match='sum to'):
        resolve([{'weights': [1.0, 1.0, 0.0]}], renormalize_weights=False)
    with pytest.raises(ValueError, match='unknown dataset'):
        resolve([{'until_step': 50, 'active_datasets': ['clean']}, {'active_datasets': ['ghost']}], mode='staged_replay')
    with pytest.raises(ValueError, match='at least one'):
        cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': [1]}]}, 10).resolve([])
    # index references and digit strings resolve; list form must align with the dataset order
    schedule = resolve([{'weights': {0: 1, '2': 1}}])
    assert schedule.anchors == [[0.5, 0.0, 0.5]]
    assert resolve([{'weights': [2, 2, 0]}]).anchors == [[0.5, 0.5, 0.0]]
    assert resolve([{'weights': [0.5, 0.5, 0.0]}], renormalize_weights=False).anchors == [[0.5, 0.5, 0.0]]


def test_resolve_groups_shared_names_and_warns_about_unused_datasets():
    # one raw dataset split over two resolutions shares its name: a reference addresses the whole group
    configs = [SimpleNamespace(name='x', folder_path='x'), SimpleNamespace(name='x', folder_path='x'),
               SimpleNamespace(name=None, folder_path='C:/data/hero')]
    with pytest.warns(UserWarning, match='never be sampled'):
        schedule = cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': {'x': 1.0}}]}, 10).resolve(configs)
    assert schedule.anchors == [[0.5, 0.5, 0.0]]
    assert schedule.dataset_names == ['x_0', 'x_1', 'ds2_hero']
    assert cs.dataset_display_names([SimpleNamespace(name='a b/c', folder_path=None, dataset_path=None)]) == ['a_b_c']


# ---------------------------------------------------------------------------------------------------------------------
# schedule math
# ---------------------------------------------------------------------------------------------------------------------

def test_step_transition_is_piecewise_constant_with_exclusive_stage_ends():
    schedule = cs.CurriculumSchedule([[1, 0], [0, 1], [0.5, 0.5]], [100, 200, 300], 'step', ['a', 'b'])
    assert schedule.weights_at(0) == [1, 0]
    assert schedule.weights_at(99) == [1, 0]
    assert schedule.weights_at(100) == [0, 1]
    assert schedule.weights_at(199) == [0, 1]
    assert schedule.weights_at(200) == [0.5, 0.5]
    assert schedule.weights_at(10_000) == [0.5, 0.5]  # past the last end: hold
    assert [schedule.stage_index_at(s) for s in (0, 99, 100, 250, 299, 300, 999)] == [0, 0, 1, 2, 2, 2, 2]
    with pytest.raises(ValueError):
        schedule.weights_at(-1)


@pytest.mark.parametrize('transition', ['linear', 'cosine'])
def test_smooth_transitions_interpolate_from_each_anchor_to_the_next(transition):
    schedule = cs.CurriculumSchedule([[1, 0], [0, 1], [0.25, 0.75]], [100, 200, 300], transition, ['a', 'b'])
    # each anchor is realized exactly at its stage's first step
    assert schedule.weights_at(0) == [1, 0]
    assert schedule.weights_at(100) == pytest.approx([0, 1])
    assert schedule.weights_at(200) == pytest.approx([0.25, 0.75])
    # the midpoint of a stage sits halfway for both easings
    assert schedule.weights_at(50)[0] == pytest.approx(0.5)
    if transition == 'linear':
        assert schedule.weights_at(25)[0] == pytest.approx(0.75)
    else:
        assert schedule.weights_at(25)[0] == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.25)))
    # probability vectors throughout, monotone inside a stage, and the last stage holds
    previous = 2.0
    for step in range(0, 100):
        w = schedule.weights_at(step)
        assert sum(w) == pytest.approx(1.0) and min(w) >= 0
        assert w[0] <= previous + 1e-12
        previous = w[0]
    assert schedule.weights_at(250) == pytest.approx([0.25, 0.75])
    assert schedule.weights_at(900) == pytest.approx([0.25, 0.75])


def test_staged_replay_expansion_splits_replay_over_prior_stage_datasets():
    configs = _names(['a', 'b', 'c', 'd'])
    block = {'enabled': True, 'mode': 'staged_replay', 'stages': [
        {'until_step': 10, 'active_datasets': ['a']},
        {'until_step': 20, 'active_datasets': ['b'], 'replay_ratio': 0.25},
        {'until_step': 30, 'active_datasets': ['c', 'd'], 'replay_ratio': 0.5},
        {'active_datasets': ['a'], 'replay_ratio': 0.0},
    ]}
    schedule = cs.CurriculumConfig(block, 40).resolve(configs)
    assert schedule.anchors[0] == [1.0, 0.0, 0.0, 0.0]
    assert schedule.anchors[1] == pytest.approx([0.25, 0.75, 0.0, 0.0])
    assert schedule.anchors[2] == pytest.approx([0.25, 0.25, 0.25, 0.25])
    assert schedule.anchors[3] == [1.0, 0.0, 0.0, 0.0]  # replay 0: nothing from b, c, d
    assert schedule.active_sets == [[0], [1], [2, 3], [0]]
    assert schedule.replay_share_at(5) == 0.0
    assert schedule.replay_share_at(15) == pytest.approx(0.25)
    assert schedule.replay_share_at(25) == pytest.approx(0.5)
    assert schedule.replay_share_at(35) == 0.0
    # a dataset active again later is not replay in that stage
    again = cs.CurriculumConfig({'enabled': True, 'mode': 'staged_replay', 'stages': [
        {'until_step': 10, 'active_datasets': ['a', 'b']},
        {'active_datasets': ['b', 'c'], 'replay_ratio': 0.1}]}, 20).resolve(configs)
    assert again.anchors[1] == pytest.approx([0.1, 0.45, 0.45, 0.0])
    # schedule round trip for checkpoints and dry runs
    assert cs.CurriculumSchedule.from_dict(schedule.to_dict()).to_dict() == schedule.to_dict()


def test_step_plan_models_reg_interleave_and_accumulation_windows():
    plain = cs.StepPlan(batches_per_step=2, window=4)
    assert [plain.main_batches(s) for s in range(6)] == [2] * 6
    assert [plain.schedule_step(s) for s in range(9)] == [0, 0, 0, 0, 4, 4, 4, 4, 8]
    assert plain.batches_before(5) == 10
    reg = cs.StepPlan(batches_per_step=1, reg_interleave=True, save_every=10, sample_every=6, sample_start_step=5)
    # even steps go to the reg loader unless they save or sample (step 0 is a save step: 0 % 10 == 0)
    assert [reg.main_batches(s) for s in range(13)] == [1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1]
    assert reg.batches_before(13) == 10
    # without a reg loader the intervals play no part in the mapping and are dropped from the checkpoint contract
    assert cs.StepPlan(save_every=10, sample_every=6, sample_start_step=5) == cs.StepPlan()
    with pytest.raises(ValueError):
        cs.StepPlan(batches_per_step=0)


# ---------------------------------------------------------------------------------------------------------------------
# sampler draws
# ---------------------------------------------------------------------------------------------------------------------

WAVE_COUNTS = [5, 7, 9, 4, 6, 8]
WAVE_NAMES = ['w1a', 'w1b', 'w1c', 'w2a', 'w2b', 'w2c']


def _wave_schedule(replay_ratio, boundary=10_000, total=20_000, transition='step'):
    block = {'enabled': True, 'mode': 'staged_replay', 'transition': transition, 'stages': [
        {'until_step': boundary, 'active_datasets': ['w1a', 'w1b', 'w1c']},
        {'active_datasets': ['w2a', 'w2b', 'w2c'], 'replay_ratio': replay_ratio}]}
    return cs.CurriculumConfig(block, total).resolve(_names(WAVE_NAMES))


@pytest.mark.parametrize('replay_ratio', [0.0, 0.10, 0.25, 0.50])
def test_staged_replay_empirical_shares_match_0_10_25_50_percent(replay_ratio):
    schedule = _wave_schedule(replay_ratio)
    sampler = cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(), seed=2024)
    draws = sampler.simulate(20_000)
    assert [step for step, _ in draws] == list(range(20_000))  # one batch per step, no reg
    stage0 = collections.Counter(d[0] for step, d in draws if step < 10_000)
    stage1 = collections.Counter(d[0] for step, d in draws if step >= 10_000)
    assert set(stage0) <= {0, 1, 2}
    for d in (0, 1, 2):
        assert abs(stage0[d] / 10_000 - 1 / 3) < 0.02
    replay_draws = sum(stage1[d] for d in (0, 1, 2))
    if replay_ratio == 0.0:
        assert replay_draws == 0
    else:
        assert abs(replay_draws / 10_000 - replay_ratio) < 0.02  # ~4 sigma at n = 10k
        for d in (0, 1, 2):
            assert abs(stage1[d] / 10_000 - replay_ratio / 3) < 0.015
    for d in (3, 4, 5):
        assert abs(stage1[d] / 10_000 - (1 - replay_ratio) / 3) < 0.02


def test_each_dataset_cycles_through_its_entries_without_replacement():
    schedule = cs.CurriculumSchedule([[0.5, 0.5]], [1000], 'step', ['a', 'b'])
    sampler = cs.CurriculumSampler(schedule, [7, 11], cs.StepPlan(), seed=5)
    indices = []
    for _ in range(3):
        indices.extend(list(sampler))  # 18 per epoch
    per_dataset = {0: [], 1: []}
    for idx in indices:
        d = cs.dataset_index_of_concat_index([7, 11], idx)
        per_dataset[d].append(idx - (0 if d == 0 else 7))
    for d, n in ((0, 7), (1, 11)):
        seq = per_dataset[d]
        for start in range(0, len(seq) - n + 1, n):
            assert sorted(seq[start:start + n]) == list(range(n))
    # no dataset starved: both were drawn
    assert len(per_dataset[0]) > 10 and len(per_dataset[1]) > 10


def test_zero_weight_dataset_is_never_drawn_and_empty_weighted_dataset_is_refused():
    schedule = cs.CurriculumSchedule([[1.0, 0.0, 0.0]], [100], 'step', ['a', 'b', 'c'])
    sampler = cs.CurriculumSampler(schedule, [3, 4, 5], cs.StepPlan(), seed=1)
    assert all(d == [0] for _, d in sampler.simulate(500))
    with pytest.raises(ValueError, match='no batches but a positive weight'):
        cs.CurriculumSampler(schedule, [0, 4, 5], cs.StepPlan(), seed=1)
    cs.CurriculumSampler(schedule, [3, 0, 0], cs.StepPlan(), seed=1)  # zero-weight datasets may be empty
    with pytest.raises(ValueError, match='covers 3 datasets'):
        cs.CurriculumSampler(schedule, [3, 4], cs.StepPlan(), seed=1)


def test_weights_are_held_across_an_accumulation_window():
    # the stage boundary (6) is not window aligned: steps 4..7 all read the schedule at step 4 (stage 0)
    schedule = cs.CurriculumSchedule([[1, 0], [0, 1]], [6, 40], 'step', ['a', 'b'])
    plan = cs.StepPlan(batches_per_step=2, window=4)
    sampler = cs.CurriculumSampler(schedule, [5, 5], plan, seed=3)
    draws = sampler.simulate(2 * 16)
    by_step = collections.defaultdict(list)
    for step, datasets in draws:
        by_step[step].extend(datasets)
    assert sorted(by_step) == list(range(16))
    assert all(len(v) == 2 for v in by_step.values())  # gradient_accumulation microbatches per loop step
    for step in range(8):
        assert by_step[step] == [0, 0], step
    for step in range(8, 16):
        assert by_step[step] == [1, 1], step
    assert sampler.stage_index_at(6) == 0 and sampler.stage_index_at(8) == 1
    assert sampler.weights_at(7) == [1, 0] and sampler.weights_at(8) == [0, 1]


def test_reg_interleave_plan_maps_ordinals_to_main_steps_and_divergence_raises():
    schedule = cs.CurriculumSchedule([[1, 0], [0, 1]], [9, 40], 'step', ['a', 'b'])
    plan = cs.StepPlan(batches_per_step=1, reg_interleave=True, save_every=10)
    sampler = cs.CurriculumSampler(schedule, [4, 4], plan, seed=8)
    iterator = iter(sampler)
    consumed = 0
    for step in range(25):
        n = plan.main_batches(step)
        fetched = []
        for _ in range(n):
            try:
                fetched.append(next(iterator))
            except StopIteration:
                iterator = iter(sampler)
                fetched.append(next(iterator))
        sampler.verify_fetched(step, consumed, n)  # passes: the plan mirrors this loop
        consumed += n
        sampler.mark_consumed(consumed)
        if fetched:
            expected = 0 if step < 9 else 1
            assert [cs.dataset_index_of_concat_index([4, 4], i) for i in fetched] == [expected] * n
    # a loop that consumed the next batch at the wrong step is detected
    next(iterator)
    with pytest.raises(RuntimeError, match='diverged'):
        sampler.verify_fetched(26, consumed, 1)  # ordinal `consumed` was planned for step 25
    with pytest.raises(RuntimeError, match='no record'):
        sampler.verify_fetched(25, consumed + 5, 1)


# ---------------------------------------------------------------------------------------------------------------------
# checkpoint state and resume
# ---------------------------------------------------------------------------------------------------------------------

def _draw_sequence(sampler, n):
    out = []
    iterator = iter(sampler)
    while len(out) < n:
        try:
            out.append(next(iterator))
        except StopIteration:
            iterator = iter(sampler)
    return out


def test_state_dict_rewinds_to_the_consumed_batch_and_resume_continues_exactly():
    schedule = _wave_schedule(0.25, boundary=20, total=60)
    plan = cs.StepPlan(batches_per_step=2, window=3)
    reference = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=77)  # 39 batches per epoch
    sequence = _draw_sequence(reference, 120)
    # a loader with workers has drawn ahead: 50 drawn, the trainer consumed 37
    ahead = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=77)
    _draw_sequence(ahead, 50)
    ahead.mark_consumed(37)
    state = ahead.state_dict()
    assert state['ordinal'] == 37 and state['epoch'] == 0 and state['pos'] == 37
    assert ahead.position == (0, 37)
    resumed = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=77)
    resumed.load_state_dict(state)
    assert resumed.position == (0, 37)
    assert _draw_sequence(resumed, 83) == sequence[37:120]
    # resuming exactly on an epoch boundary reports the next epoch's start
    boundary = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=77)
    _draw_sequence(boundary, 39)
    boundary.mark_consumed(39)
    assert boundary.position == (1, 0)
    assert _draw_sequence(boundary, 10) == sequence[39:49]
    # the first epoch of a restored sampler has exactly the remaining batches
    partial = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=77)
    partial.load_state_dict(state)
    assert len(list(iter(partial))) == 39 - 37
    assert partial.position == (0, 37)  # position is as of the consumed batch until the trainer reports consumption
    partial.mark_consumed(partial.drawn)
    assert partial.position == (1, 0)


def test_fast_forward_without_a_cursor_matches_the_uninterrupted_run():
    schedule = _wave_schedule(0.1, boundary=30, total=100)
    plan = cs.StepPlan(batches_per_step=1, reg_interleave=True, save_every=25)
    reference = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=9)
    sequence = _draw_sequence(reference, 200)
    forwarded = cs.CurriculumSampler(schedule, WAVE_COUNTS, plan, seed=9)
    forwarded.fast_forward_to_step(50)
    skipped = plan.batches_before(50)
    assert forwarded.drawn == skipped == forwarded.consumed
    assert _draw_sequence(forwarded, 40) == sequence[skipped:skipped + 40]


def test_load_state_dict_rejects_a_different_run_or_a_corrupt_cursor():
    schedule = _wave_schedule(0.25, boundary=20, total=60)
    sampler = cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(), seed=1)
    state = cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(), seed=1).state_dict()
    sampler.load_state_dict(state)  # same run: fine
    other_seed = cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(), seed=2).state_dict()
    with pytest.raises(ValueError, match='does not match'):
        sampler.load_state_dict(other_seed)
    other_plan = cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(window=2), seed=1).state_dict()
    with pytest.raises(ValueError, match='does not match'):
        sampler.load_state_dict(other_plan)
    other_counts = cs.CurriculumSampler(schedule, [5, 7, 9, 4, 6, 9], cs.StepPlan(), seed=1).state_dict()
    with pytest.raises(ValueError, match='does not match'):
        sampler.load_state_dict(other_counts)
    corrupt = dict(state, counts=[1, 2, 3])
    with pytest.raises(ValueError, match='counts'):
        sampler.load_state_dict(corrupt)
    corrupt = dict(state, ordinal=-1)
    with pytest.raises(ValueError, match='ordinal'):
        sampler.load_state_dict(corrupt)
    with pytest.raises(ValueError, match='cannot decrease'):
        sampler.mark_consumed(-1)


def test_samplers_pickle_and_continue_identically():
    schedule = _wave_schedule(0.25, boundary=20, total=60)
    for sampler in (cs.CurriculumSampler(schedule, WAVE_COUNTS, cs.StepPlan(window=2), seed=4),
                    cs.CurriculumBatchSampler(schedule, WAVE_COUNTS, 3, cs.StepPlan(), seed=4)):
        _draw_sequence(sampler, 17)
        clone = pickle.loads(pickle.dumps(sampler))
        assert _draw_sequence(clone, 30) == _draw_sequence(sampler, 30)
        assert clone.state_dict() == sampler.state_dict()


# ---------------------------------------------------------------------------------------------------------------------
# real loaders
# ---------------------------------------------------------------------------------------------------------------------

def test_default_off_builds_the_plain_shuffled_loader_bit_for_bit(three_folders):
    def build(reference):
        random.seed(5)
        np.random.seed(5)
        torch.manual_seed(5)
        configs = _configs(three_folders, batch_size=2)
        if reference:  # what get_dataloader_from_datasets did before this feature existed (725d735d)
            datasets = [AiToolkitDataset(c, batch_size=2, sd=None) for c in configs]
            loader = DataLoader(ConcatDataset(datasets), batch_size=None, drop_last=False, shuffle=True,
                                collate_fn=dto_collation, num_workers=0)
        else:
            loader = get_dataloader_from_datasets(configs, 2, None)
        rng_after_build = (random.getstate(), np.random.get_state()[1].tolist(), torch.get_rng_state().tolist())
        torch.manual_seed(9)
        order = [[item.path for item in batch.file_items] for batch in loader]
        order += [[item.path for item in batch.file_items] for batch in loader]  # a second epoch reshuffles
        return loader, rng_after_build, order

    ref_loader, ref_rng, ref_order = build(True)
    new_loader, new_rng, new_order = build(False)
    assert type(new_loader.sampler) is RandomSampler and new_loader.batch_sampler is None
    assert cs.get_curriculum_sampler(new_loader) is None
    assert new_rng == ref_rng  # the same random numbers were drawn (none by any curriculum code)
    assert new_order == ref_order
    assert len(new_order) == 2 * len(new_loader) and len(new_loader) == len(ref_loader)


def test_bucketed_curriculum_batches_never_mix_resolutions_or_datasets(three_folders):
    configs = _configs(three_folders, batch_size=2)
    schedule = _schedule(configs, {'enabled': True, 'stages': [{'weights': {'clean': 2, 'diverse': 2, 'hero': 1}}]}, 500)
    loader = get_dataloader_from_datasets(configs, 2, None, curriculum=_runtime(schedule))
    sampler = cs.get_curriculum_sampler(loader)
    assert isinstance(sampler, cs.CurriculumSampler) and loader.batch_sampler is None
    counts = [len(ds) for ds in loader.dataset.datasets]
    assert len(loader) == sum(counts) == len(sampler)
    seen_folders = set()
    for epoch in range(3):
        batches = list(loader)
        assert len(batches) == len(loader)
        for batch in batches:
            items = batch.file_items
            assert len(items) == 2
            assert len({(item.crop_width, item.crop_height) for item in items}) == 1
            assert len({(item.scale_to_width, item.scale_to_height) for item in items}) == 1
            folders = {item.dataset_config.folder_path for item in items}
            assert len(folders) == 1
            seen_folders |= folders
            assert batch.tensor is not None and tuple(batch.tensor.shape[:1]) == (2,)
    assert len(seen_folders) == 3
    # the dataset mix follows the weights (indices only: no image decoding needed for the statistics)
    draws = collections.Counter(d[0] for _, d in sampler.simulate(6000))
    for d, expected in enumerate([0.4, 0.4, 0.2]):
        assert abs(draws[d] / 6000 - expected) < 0.02


def test_unbucketed_curriculum_uses_a_batch_sampler_and_mixes_per_slot(tmp_path):
    folders = [_write_images(tmp_path / name, [(64, 64)] * n, name) for name, n in (('a', 5), ('b', 7), ('c', 3))]
    configs = [_dataset_config(folder, name=folder.name, buckets=False) for folder in folders]
    schedule = _schedule(configs, {'enabled': True, 'stages': [{'weights': [0.6, 0.3, 0.1]}]}, 100)
    loader = get_dataloader_from_datasets(configs, 4, None, curriculum=_runtime(schedule))
    sampler = cs.get_curriculum_sampler(loader)
    assert isinstance(sampler, cs.CurriculumBatchSampler) and sampler.batch_size == 4
    assert len(loader) == math.ceil(15 / 4) == len(sampler)
    batch = next(iter(loader))
    assert len(batch.file_items) == 4 and batch.tensor.shape[0] == 4
    slots = collections.Counter(d for _, datasets in sampler.simulate(3000) for d in datasets)
    for d, expected in enumerate([0.6, 0.3, 0.1]):
        assert abs(slots[d] / 12000 - expected) < 0.02
    # the loader payload a spawned Windows worker receives pickles (the sampler never leaves the main process)
    pickle.dumps(loader.dataset)
    pickle.dumps(dto_collation)
    pickle.dumps(sampler)


def test_real_loader_resumes_mid_epoch_from_a_saved_cursor(three_folders):
    def build():
        random.seed(21)  # the datasets' bucket shuffles use the global RNG; both loaders must get the same batches
        configs = _configs(three_folders, batch_size=2)
        schedule = _schedule(configs, {'enabled': True, 'mode': 'staged_replay', 'stages': [
            {'until_step': 9, 'active_datasets': ['clean']},
            {'active_datasets': ['diverse', 'hero'], 'replay_ratio': 0.25}]}, 60)
        return get_dataloader_from_datasets(configs, 2, None, curriculum=_runtime(schedule, seed=3))

    first = build()
    paths = []
    iterator = iter(first)
    while len(paths) < 25:
        try:
            paths.append(tuple(item.path for item in next(iterator).file_items))
        except StopIteration:
            iterator = iter(first)
    sampler = cs.get_curriculum_sampler(first)
    sampler.mark_consumed(7)
    state = sampler.state_dict()
    second = build()
    cs.get_curriculum_sampler(second).load_state_dict(state)
    assert cs.get_curriculum_sampler(second).position == (0, 7)
    resumed = []
    iterator = iter(second)
    while len(resumed) < 18:
        try:
            resumed.append(tuple(item.path for item in next(iterator).file_items))
        except StopIteration:
            iterator = iter(second)
    assert resumed == paths[7:25]


# ---------------------------------------------------------------------------------------------------------------------
# trainer glue
# ---------------------------------------------------------------------------------------------------------------------

def _trainer_class():
    return importlib.import_module('jobs.process.BaseSDTrainProcess').BaseSDTrainProcess


def _stub_trainer(train_config, datasets, datasets_reg=None, training_seed=101):
    base = _trainer_class()
    stub = SimpleNamespace(
        train_config=train_config, datasets=datasets, datasets_reg=datasets_reg,
        accelerator=SimpleNamespace(num_processes=1),
        save_config=SimpleNamespace(save_every=100),
        sample_config=SimpleNamespace(sample_every=250, sample_start_step=0),
        training_seed=training_seed,
        _curriculum_schedule=None, _curriculum_sampler=None, _curriculum_saved=None,
        _curriculum_fetch_base=0, _curriculum_last_stage=None, _main_batches_fetched=0,
        additional_logs={}, step_num=0, epoch_num=0,
    )
    stub._rng_seed = lambda *parts: base._rng_seed(stub, *parts)
    return base, stub


def test_trainer_builds_the_plan_from_its_configs_and_refuses_feedback(three_folders):
    configs = _configs(three_folders, batch_size=2)
    train_config = TrainConfig(steps=400, gradient_accumulation_steps=3, curriculum={
        'enabled': True, 'log_every': 5, 'stages': [{'until_step': 20, 'weights': {'clean': 1}},
                                                      {'weights': {'clean': 1, 'diverse': 1, 'hero': 2}}]})
    base, stub = _stub_trainer(train_config, configs, datasets_reg=[configs[0]])
    runtime = base._curriculum_runtime(stub)
    assert runtime.plan == cs.StepPlan(batches_per_step=1, window=3, reg_interleave=True, save_every=100,
                                       sample_every=250, sample_start_step=0)
    microbatches = TrainConfig(steps=400, gradient_accumulation=2, curriculum=TWO_STAGE)
    assert base._curriculum_runtime(_stub_trainer(microbatches, configs)[1]).plan.batches_per_step == 2
    assert runtime.seed == cs.default_sampler_seed(101) == base._rng_seed(stub, 4, 0)
    assert runtime.schedule.dataset_names == ['clean', 'diverse', 'hero']
    assert runtime.log_every == 5
    train_config.disable_sampling = True
    assert base._curriculum_runtime(stub).plan.sample_every is None
    train_config.curriculum.seed = 12
    assert base._curriculum_runtime(stub).seed == 12
    stub.train_config.dpo_feedback = {'every': 10}
    with pytest.raises(ValueError, match='dpo_feedback'):
        base._curriculum_runtime(stub)
    stub.train_config.dpo_feedback = None
    stub.accelerator.num_processes = 2
    with pytest.raises(ValueError, match='single-process'):
        base._curriculum_runtime(stub)
    # default-OFF: the trainer hands the loader factory nothing
    off, off_stub = _stub_trainer(TrainConfig(steps=400), configs)
    assert off._curriculum_runtime(off_stub) is None


def test_trainer_after_fetch_verifies_consumption_logs_scalars_and_checkpoints_the_cursor(three_folders):
    configs = _configs(three_folders, batch_size=2)
    train_config = TrainConfig(steps=60, gradient_accumulation=2, disable_sampling=True, curriculum={
        'enabled': True, 'mode': 'staged_replay', 'log_every': 4, 'stages': [
            {'until_step': 12, 'active_datasets': ['clean']},
            {'active_datasets': ['diverse', 'hero'], 'replay_ratio': 0.25}]})
    base, stub = _stub_trainer(train_config, configs)
    runtime = base._curriculum_runtime(stub)
    loader = get_dataloader_from_datasets(configs, 2, None, curriculum=runtime)
    stub._curriculum_sampler = cs.get_curriculum_sampler(loader)
    iterator = iter(loader)
    consumed_paths = []
    stage_log = []
    for step in range(20):
        stub.step_num = step
        stub.additional_logs = {}
        for _ in range(runtime.plan.main_batches(step)):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            stub._main_batches_fetched += 1
            consumed_paths.append(tuple(item.path for item in batch.file_items))
            assert len({item.dataset_config.folder_path for item in batch.file_items}) == 1
            if step < 12:
                assert batch.file_items[0].dataset_config.name == 'clean'
        base._curriculum_after_fetch(stub, step)
        stage_log.append(stub._curriculum_last_stage)
        if step % 4 == 0:
            assert stub.additional_logs['curriculum/stage_idx'] == (0.0 if step < 12 else 1.0)
            weights = [stub.additional_logs[f'curriculum/weight_{n}'] for n in ('clean', 'diverse', 'hero')]
            assert weights == pytest.approx([1, 0, 0] if step < 12 else [0.25, 0.375, 0.375])
            assert stub.additional_logs['curriculum/replay_share'] == pytest.approx(0.0 if step < 12 else 0.25)
        else:
            assert 'curriculum/stage_idx' not in stub.additional_logs
    assert stage_log[:12] == [0] * 12 and stage_log[12:] == [1] * 8
    info = base.get_training_info(stub)
    assert info['step'] == 19 and info['curriculum']['ordinal'] == 40 == stub._curriculum_sampler.consumed
    # resume from the checkpointed cursor: a fresh loader continues with the same batches
    random.seed(0)
    resumed_loader = get_dataloader_from_datasets(_configs(three_folders, batch_size=2), 2, None, curriculum=runtime)
    # same folders and sizes, but the per-dataset batch composition depends on the global shuffle at build time; use
    # the index stream instead, which is what the cursor governs
    cs.get_curriculum_sampler(resumed_loader).load_state_dict(info['curriculum'])
    continued = _draw_sequence(cs.get_curriculum_sampler(resumed_loader), 10)
    original = _draw_sequence(stub._curriculum_sampler, 10)
    assert continued == original
    # the next fetch at the wrong loop step is caught
    stub._main_batches_fetched += 1
    with pytest.raises(RuntimeError, match='diverged'):
        base._curriculum_after_fetch(stub, 40)


def test_training_info_has_no_curriculum_entry_when_off():
    base = _trainer_class()
    stub = SimpleNamespace(step_num=3, epoch_num=1)
    assert 'curriculum' not in base.get_training_info(stub)


# ---------------------------------------------------------------------------------------------------------------------
# Astra 6.2 audit regressions
# ---------------------------------------------------------------------------------------------------------------------

def test_astra_resume_syncs_fetched_count_for_cursor_and_fast_forward(three_folders):
    configs = _configs(three_folders, batch_size=2)
    train_config = TrainConfig(steps=40, disable_sampling=True, curriculum={
        'enabled': True, 'seed': 13, 'stages': [
            {'until_step': 10, 'weights': {'clean': 1.0}},
            {'weights': {'clean': 0.5, 'diverse': 0.5}}]})
    base, stub = _stub_trainer(train_config, configs)
    runtime = base._curriculum_runtime(stub)
    loader = get_dataloader_from_datasets(configs, 2, None, curriculum=runtime)
    stub._curriculum_sampler = cs.get_curriculum_sampler(loader)
    it = iter(loader)
    for step in range(7):
        stub.step_num = step
        try:
            next(it)
        except StopIteration:
            it = iter(loader)
            next(it)
        base._note_main_batch_fetched(stub)
        base._curriculum_after_fetch(stub, step)
    saved = base.get_training_info(stub)['curriculum']
    assert saved['ordinal'] == 7
    # Simulate resume with saved cursor AND cursorless fast_forward_to_step(7): next step (7) must NOT raise
    for saved_cursor in (saved, None):
        r_base, r_stub = _stub_trainer(train_config, configs)
        r_stub.step_num = 7
        r_stub._curriculum_saved = saved_cursor
        r_runtime = r_base._curriculum_runtime(r_stub)
        r_loader = get_dataloader_from_datasets(_configs(three_folders, batch_size=2), 2, None, curriculum=r_runtime)
        sampler = cs.get_curriculum_sampler(r_loader)
        r_stub._curriculum_sampler = sampler
        if saved_cursor is not None:
            sampler.load_state_dict(saved_cursor)
        else:
            sampler.fast_forward_to_step(7)
        r_stub._main_batches_fetched = sampler.consumed
        r_stub._curriculum_fetch_base = 0
        r_it = iter(r_loader)
        next(r_it)
        r_base._note_main_batch_fetched(r_stub)
        r_base._curriculum_after_fetch(r_stub, 7)
        assert sampler.consumed == 8


def test_astra_default_off_preserves_legacy_rawr_dataset_identity_and_non_string_name(three_folders):
    from training_extras.rawr_stochastic import dataset_identity
    clean_dir = three_folders[0]
    # Non-string DatasetConfig.name is accepted when curriculum is OFF, rejected when curriculum resolves it
    cfg_num = DatasetConfig(folder_path=str(clean_dir), name=3, resolution=64)
    assert cfg_num.name == 3
    cc = cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': [1.0]}]}, 10)
    with pytest.raises(ValueError, match='must be a string'):
        cc.resolve([cfg_num])
    # Dataset identity strips default name=None so legacy RAWR / clean-share hashes are bit-identical
    cfg_plain = DatasetConfig(folder_path=str(clean_dir), resolution=64)
    loader = get_dataloader_from_datasets([cfg_plain], 2, None)
    ds = loader.dataset.datasets[0]
    h_with_none = dataset_identity(ds)
    # Remove attribute completely (simulating pre-RL-016 DatasetConfig) and confirm identical hash
    del ds.source_configs[0].name
    h_legacy = dataset_identity(ds)
    assert h_with_none == h_legacy


def test_astra_oom_partial_window_discard_refused_for_multi_step_curriculum():
    base = _trainer_class()
    p = torch.nn.Parameter(torch.zeros(2))
    opt = torch.optim.SGD([p], lr=0.1)
    stub = SimpleNamespace(
        optimizer=opt,
        train_config=SimpleNamespace(gradient_accumulation_steps=4),
        _curriculum_sampler=object(),
        grad_accumulation_step=2,
        additional_logs={},
        _dpo_metric_totals=None,
    )
    with pytest.raises(RuntimeError, match='partial gradient-accumulation window'):
        base._discard_accumulation_window(stub, opt)


def test_astra_seedless_resume_reuses_saved_seed_and_deterministic_buckets_across_python_seeds(three_folders):
    configs = _configs(three_folders, batch_size=2)
    # Neither training_seed nor curriculum.seed configured
    tc = TrainConfig(steps=40, disable_sampling=True, curriculum={
        'enabled': True, 'stages': [{'weights': {'clean': 0.5, 'diverse': 0.5}}]})
    base1, stub1 = _stub_trainer(tc, configs)
    stub1.training_seed = None
    stub1._rng_seed = lambda *a, **kw: None
    rt1 = base1._curriculum_runtime(stub1)
    random.seed(1)
    l1 = get_dataloader_from_datasets(_configs(three_folders, batch_size=2), 2, None, curriculum=rt1)
    s1 = cs.get_curriculum_sampler(l1)
    saved = s1.state_dict()
    # Second construction with different global random seed reuses saved seed and builds IDENTICAL buckets
    base2, stub2 = _stub_trainer(tc, configs)
    stub2.training_seed = None
    stub2._rng_seed = lambda *a, **kw: None
    stub2._curriculum_saved = saved
    rt2 = base2._curriculum_runtime(stub2)
    assert rt2.seed == rt1.seed
    random.seed(2)
    l2 = get_dataloader_from_datasets(_configs(three_folders, batch_size=2), 2, None, curriculum=rt2)
    s2 = cs.get_curriculum_sampler(l2)
    s2.load_state_dict(saved)
    paths1 = [tuple(it.path for it in b.file_items) for _, b in zip(range(6), iter(l1))]
    paths2 = [tuple(it.path for it in b.file_items) for _, b in zip(range(6), iter(l2))]
    assert paths1 == paths2


def test_astra_validation_edge_cases_and_replay_and_overflow_and_cursor_invariants(three_folders):
    # 1. Quoted string booleans rejected
    with pytest.raises(ValueError, match='boolean'):
        TrainConfig(steps=20, curriculum={'enabled': 'false', 'stages': [{'weights': [1.0]}]})
    with pytest.raises(ValueError, match='boolean'):
        cs.CurriculumConfig({'enabled': True, 'renormalize_weights': 'false', 'stages': [{'weights': [1.0]}]}, 20)
    # 2. Float gradient_accumulation_steps and single_item_batching rejected
    with pytest.raises(ValueError, match='integer gradient_accumulation_steps'):
        TrainConfig(steps=20, gradient_accumulation_steps=2.5, curriculum={'enabled': True, 'stages': [{'weights': [1.0]}]})
    with pytest.raises(ValueError, match='single_item_batching'):
        TrainConfig(steps=20, single_item_batching=True, curriculum={'enabled': True, 'stages': [{'weights': [1.0]}]})
    # 3. Legacy SimpleNamespace without .curriculum returns None cleanly
    base = _trainer_class()
    assert base._curriculum_runtime(SimpleNamespace(train_config=SimpleNamespace())) is None
    # 4. 1e308 overflow weights rejected instead of NaN
    cfgs = [SimpleNamespace(name='A', folder_path='a'), SimpleNamespace(name='B', folder_path='b')]
    cc_ovf = cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': {0: 1e308, 'A': 1e308, 1: 1e308}}]}, 10)
    with pytest.raises(ValueError, match='overflowed'):
        cc_ovf.resolve(cfgs)
    # 5. Linear A->B stage 0 replay_share is 0.0 (never counts future stage B mass)
    cc_lin = cs.CurriculumConfig({
        'enabled': True, 'mode': 'staged_replay', 'transition': 'linear',
        'stages': [{'until_step': 4, 'active_datasets': ['A']},
                   {'until_step': 8, 'active_datasets': ['B'], 'replay_ratio': 0.25}],
    }, 8)
    sched_lin = cc_lin.resolve(cfgs)
    assert sched_lin.replay_share_at(2) == pytest.approx(0.0)
    assert sched_lin.replay_share_at(4) == pytest.approx(0.25)
    # 6. Tampered cursor counts rejected
    sched1 = cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': [1.0]}]}, 10).resolve([cfgs[0]])
    samp = cs.CurriculumSampler(sched1, [10], cs.StepPlan(), seed=7)
    next(iter(samp))
    samp.mark_consumed(1)
    bad = samp.state_dict()
    bad['counts'] = [0]
    with pytest.raises(ValueError, match='inconsistent curriculum checkpoint counts'):
        samp.load_state_dict(bad)
    # 7. Unbucketed multi-resolution datasets refused when curriculum is active
    c64 = DatasetConfig(folder_path=str(three_folders[0]), name='a', resolution=64, buckets=False)
    c128 = DatasetConfig(folder_path=str(three_folders[1]), name='b', resolution=128, buckets=False)
    rt = cs.CurriculumRuntime(
        schedule=cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': {'a': 0.5, 'b': 0.5}}]}, 10).resolve([c64, c128]),
        plan=cs.StepPlan(), seed=13,
    )
    with pytest.raises(ValueError, match='share the same resolution'):
        get_dataloader_from_datasets([c64, c128], 2, None, curriculum=rt)
    # 8. Bucketed flat_mix predicts padded 50/50 for 1 vs 4 images at batch_size=4
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        'verify_rl016_schedules',
        os.path.join(os.path.dirname(__file__), '..', 'scripts', 'verify_rl016_schedules.py'),
    )
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)
    arm_stub = SimpleNamespace(
        train=SimpleNamespace(batch_size=4),
        main=[SimpleNamespace(buckets=True, num_repeats=1, batch_size=None),
              SimpleNamespace(buckets=True, num_repeats=1, batch_size=None)],
        image_counts=[1, 4],
    )
    assert vmod.Arm.flat_mix(arm_stub) == pytest.approx([0.5, 0.5])


def test_astra_reaudit_non_rawr_mid_window_and_named_legacy_hash_and_per_dataset_counts_and_buckets(three_folders):
    from training_extras.rawr_stochastic import dataset_identity
    base = _trainer_class()
    # 1. Non-RAWR mid-window resume (step 2, gas 4, grad_accumulation_step=1) refused; RAWR (3) & boundary (4, 1) ok
    stub_mid_bad = SimpleNamespace(_curriculum_sampler=object(), step_num=2, grad_accumulation_step=1,
                                   train_config=SimpleNamespace(gradient_accumulation_steps=4))
    with pytest.raises(ValueError, match='mid-accumulation-window'):
        base._check_curriculum_resume_window(stub_mid_bad)
    stub_mid_rawr = SimpleNamespace(_curriculum_sampler=object(), step_num=2, grad_accumulation_step=3,
                                    train_config=SimpleNamespace(gradient_accumulation_steps=4))
    base._check_curriculum_resume_window(stub_mid_rawr)
    stub_boundary = SimpleNamespace(_curriculum_sampler=object(), step_num=4, grad_accumulation_step=1,
                                    train_config=SimpleNamespace(gradient_accumulation_steps=4))
    base._check_curriculum_resume_window(stub_boundary)
    # 2. Legacy named DatasetConfig(name='A') produces IDENTICAL RAWR identity as pre-RL-016 (no name attribute)
    cfg_named = DatasetConfig(folder_path=str(three_folders[0]), name='A', resolution=64)
    ds = get_dataloader_from_datasets([cfg_named], 2, None).dataset.datasets[0]
    h_named = dataset_identity(ds)
    del ds.source_configs[0].name
    assert h_named == dataset_identity(ds)
    # 3. Impossible per-dataset counts [0, 1] on a [1, 0] schedule rejected even though sum(counts) == 1
    cfgs2 = [SimpleNamespace(name='A', folder_path='a'), SimpleNamespace(name='B', folder_path='b')]
    sched = cs.CurriculumConfig({'enabled': True, 'stages': [{'weights': [1.0, 0.0]}]}, 10).resolve(cfgs2)
    samp = cs.CurriculumSampler(sched, [10, 10], cs.StepPlan(), seed=7)
    next(iter(samp))
    samp.mark_consumed(1)
    bad = samp.state_dict()
    assert bad['counts'] == [1, 0]
    bad['counts'] = [0, 1]
    with pytest.raises(ValueError, match='inconsistent curriculum checkpoint counts'):
        samp.load_state_dict(bad)
    # 4. Per-bucket flat_mix matches 1 batch (clean: 6 landscape) vs 2 batches (diverse: 4 landscape + 4 portrait) at bs=8
    import importlib.util
    import os
    spec = importlib.util.spec_from_file_location(
        'verify_rl016_schedules',
        os.path.join(os.path.dirname(__file__), '..', 'scripts', 'verify_rl016_schedules.py'),
    )
    vmod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vmod)
    arm_buckets = SimpleNamespace(
        train=SimpleNamespace(batch_size=8),
        main=[
            DatasetConfig(folder_path=str(three_folders[0]), resolution=64, buckets=True, bucket_tolerance=8),
            DatasetConfig(folder_path=str(three_folders[1]), resolution=64, buckets=True, bucket_tolerance=8),
        ],
        image_counts=[6, 8],
    )
    assert vmod.Arm.flat_mix(arm_buckets) == pytest.approx([1.0 / 3.0, 2.0 / 3.0])
