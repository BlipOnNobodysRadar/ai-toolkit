"""RL-016: step-scheduled dataset weights and staged interleaved replay for multi-dataset training.

Everything in this module is opt-in through ``train.curriculum`` (``docs/RL016_CURRICULUM_REPLAY.md``). When the
block is absent or ``enabled: false`` nothing here is imported by the trainer, the dataloader keeps its plain
``shuffle=True`` sampler and no random number is drawn, so default-OFF runs are bit-identical to the untouched code.

Why a sampler and not ``num_repeats``: the fork's ``v17``-``v20`` merge loop showed that training dataset splits one
after another overwrites the earlier split unless the earlier data keeps a replay share, and ``RL-010`` showed that a
LoRA's weight-space direction is mostly fixed by a quarter of the run. A schedule over *which dataset each batch comes
from* lets the first quarter be anchored on one subset and the rest refine another without forgetting, at the same
step budget as a flat run.

Layout
    CurriculumConfig    the validated ``train.curriculum`` block (parsed with TrainConfig, before any model loads)
    CurriculumSchedule  the resolved per-dataset probability vector p(t) for any loop step t
    StepPlan            how many main-loader batches each loop step consumes; maps batch ordinals to loop steps
    CurriculumSampler   bucketed loaders (one pre-built, resolution-coherent batch per dataset entry)
    CurriculumBatchSampler  unbucketed loaders (one list of ``batch_size`` item indices per batch)

Step semantics
    ``until_step`` and ``until_fraction`` count loop steps (what ``train.steps`` and the progress bar count). Stage i
    covers ``[end_{i-1}, end_i)``. With ``gradient_accumulation_steps > 1`` the schedule is read at the first loop step
    of each accumulation window and held for the window, so a stage can only change between optimizer updates.

Draw determinism
    Every draw is a pure function of ``(seed, batch ordinal, slot)`` and each dataset's k-th draw takes position k of
    a seeded permutation cycle, so the sampler's whole state is a handful of integers. That keeps ``state_dict`` small
    and lets a checkpoint record the state *as of the batch the trainer last consumed*, even when DataLoader workers
    have already pulled indices ahead of the training loop (see ``mark_consumed``).
"""
from __future__ import annotations

import bisect
import copy
import math
import os
import random
import re
import warnings
from dataclasses import asdict, dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

from torch.utils.data import Sampler

MODES = ('step_weights', 'staged_replay')
TRANSITIONS = ('step', 'linear', 'cosine')
STATE_VERSION = 1
# planned-but-unconsumed draws kept for rewinding a checkpoint; far beyond any DataLoader prefetch depth
_LOOKAHEAD_CAP = 1 << 16
_CONFIG_KEYS = {'enabled', 'mode', 'transition', 'stages', 'renormalize_weights', 'log_every', 'seed'}
_STAGE_KEYS = {'until_step', 'until_fraction', 'weights', 'active_datasets', 'replay_ratio', 'label'}
_WEIGHT_TOL = 1e-6

DatasetRef = Union[int, str]


def _mix64(*parts: int) -> int:
    """SplitMix64 finalizer over a sequence of integers: a cheap, platform-independent hash to 64 bits."""
    h = 0x9E3779B97F4A7C15
    for part in parts:
        h = (h + (int(part) & 0xFFFFFFFFFFFFFFFF) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 30
        h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 27
        h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        h ^= h >> 31
    return h


def _unit_float(*parts: int) -> float:
    """A float in [0, 1) derived from the hash of ``parts``."""
    return (_mix64(*parts) >> 11) * (1.0 / (1 << 53))


def sanitize_name(name: str) -> str:
    """A dataset name usable as a logger key suffix."""
    return re.sub(r'[^A-Za-z0-9_.\-]+', '_', str(name)).strip('_') or 'dataset'


# --------------------------------------------------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------------------------------------------------

class StageSpec:
    """One validated stage of ``train.curriculum.stages`` (dataset references still unresolved)."""

    def __init__(self, index: int, raw: dict, mode: str, total_steps: int, is_last: bool):
        if not isinstance(raw, dict):
            raise ValueError(f'curriculum stage {index} must be a mapping, got {type(raw).__name__}')
        unknown = set(raw) - _STAGE_KEYS
        if unknown:
            raise ValueError(f'curriculum stage {index} has unknown keys {sorted(unknown)}; allowed: {sorted(_STAGE_KEYS)}')
        self.index = index
        self.label = str(raw.get('label', f'stage{index}'))
        has_step = raw.get('until_step') is not None
        has_fraction = raw.get('until_fraction') is not None
        if has_step and has_fraction:
            raise ValueError(f'curriculum stage {index}: give until_step or until_fraction, not both')
        if has_step:
            end = raw['until_step']
            if isinstance(end, bool) or not isinstance(end, int) or end < 1:
                raise ValueError(f'curriculum stage {index}: until_step must be a positive integer, got {end!r}')
            self.until_step = int(end)
        elif has_fraction:
            frac = raw['until_fraction']
            if isinstance(frac, bool) or not isinstance(frac, (int, float)) or not math.isfinite(frac) or not 0 < frac <= 1:
                raise ValueError(f'curriculum stage {index}: until_fraction must be in (0, 1], got {frac!r}')
            self.until_step = max(1, int(round(float(frac) * total_steps)))
        elif is_last:
            self.until_step = int(total_steps)  # the last stage may run to the end of training
        else:
            raise ValueError(f'curriculum stage {index}: until_step or until_fraction is required (only the last stage may omit it)')

        self.weights: Optional[Union[dict, list]] = None
        self.active_datasets: Optional[List[DatasetRef]] = None
        self.replay_ratio: float = 0.0
        if mode == 'step_weights':
            if 'active_datasets' in raw or 'replay_ratio' in raw:
                raise ValueError(f'curriculum stage {index}: active_datasets/replay_ratio belong to mode staged_replay')
            weights = raw.get('weights')
            if isinstance(weights, dict):
                if not weights:
                    raise ValueError(f'curriculum stage {index}: weights is empty')
                for key, value in weights.items():
                    _check_weight(index, key, value)
                self.weights = dict(weights)
            elif isinstance(weights, (list, tuple)):
                if not weights:
                    raise ValueError(f'curriculum stage {index}: weights is empty')
                for pos, value in enumerate(weights):
                    _check_weight(index, pos, value)
                self.weights = list(weights)
            else:
                raise ValueError(f'curriculum stage {index}: weights must be a mapping (name/index -> weight) or a list aligned to the training datasets')
        else:
            if 'weights' in raw:
                raise ValueError(f'curriculum stage {index}: weights belongs to mode step_weights')
            active = raw.get('active_datasets')
            if isinstance(active, (str, int)) and not isinstance(active, bool):
                active = [active]
            if not isinstance(active, (list, tuple)) or not active:
                raise ValueError(f'curriculum stage {index}: active_datasets must be a non-empty list of dataset names or indices')
            for ref in active:
                if isinstance(ref, bool) or not isinstance(ref, (int, str)):
                    raise ValueError(f'curriculum stage {index}: dataset reference {ref!r} must be a name or an index')
            self.active_datasets = list(active)
            ratio = raw.get('replay_ratio', 0.0)
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
                raise ValueError(f'curriculum stage {index}: replay_ratio must be in [0, 1], got {ratio!r}')
            self.replay_ratio = float(ratio)

    def to_dict(self) -> dict:
        out = {'label': self.label, 'until_step': self.until_step}
        if self.weights is not None:
            out['weights'] = copy.deepcopy(self.weights)
        if self.active_datasets is not None:
            out['active_datasets'] = list(self.active_datasets)
            out['replay_ratio'] = self.replay_ratio
        return out


def _check_weight(stage_index: int, key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'curriculum stage {stage_index}: weight for {key!r} must be a finite number >= 0, got {value!r}')


class CurriculumConfig:
    """The ``train.curriculum`` block, validated at config-parse time.

    Dataset references (names or indices) are checked later by :meth:`resolve`, once the training datasets are known;
    everything else (stage order, weight signs, ratios, modes) fails here, before a model is loaded.
    """

    def __init__(self, raw: dict, total_steps: int):
        if not isinstance(raw, dict):
            raise ValueError(f'train.curriculum must be a mapping, got {type(raw).__name__}')
        unknown = set(raw) - _CONFIG_KEYS
        if unknown:
            raise ValueError(f'train.curriculum has unknown keys {sorted(unknown)}; allowed: {sorted(_CONFIG_KEYS)}')
        if isinstance(total_steps, bool) or not isinstance(total_steps, int) or total_steps < 1:
            raise ValueError(f'train.curriculum needs a positive integer train.steps, got {total_steps!r}')
        self.total_steps = int(total_steps)
        enabled_val = raw.get('enabled', False)
        if not isinstance(enabled_val, bool):
            raise ValueError(f'train.curriculum.enabled must be a boolean, got {enabled_val!r}')
        self.enabled = enabled_val
        self.mode = str(raw.get('mode', 'step_weights'))
        if self.mode not in MODES:
            raise ValueError(f'train.curriculum.mode must be one of {MODES}, got {self.mode!r}')
        self.transition = str(raw.get('transition', 'step'))
        if self.transition not in TRANSITIONS:
            raise ValueError(f'train.curriculum.transition must be one of {TRANSITIONS}, got {self.transition!r}')
        renorm_val = raw.get('renormalize_weights', True)
        if not isinstance(renorm_val, bool):
            raise ValueError(f'train.curriculum.renormalize_weights must be a boolean, got {renorm_val!r}')
        self.renormalize_weights = renorm_val
        log_every = raw.get('log_every', 50)
        if log_every is None:
            log_every = 0
        if isinstance(log_every, bool) or not isinstance(log_every, int) or log_every < 0:
            raise ValueError(f'train.curriculum.log_every must be an integer >= 0 (0 disables), got {log_every!r}')
        self.log_every = int(log_every)
        seed = raw.get('seed')
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f'train.curriculum.seed must be an integer or null, got {seed!r}')
        self.seed: Optional[int] = None if seed is None else int(seed)

        stages = raw.get('stages')
        if not isinstance(stages, (list, tuple)) or not stages:
            raise ValueError('train.curriculum.stages must be a non-empty list')
        self.stages: List[StageSpec] = [
            StageSpec(i, stage, self.mode, self.total_steps, is_last=(i == len(stages) - 1))
            for i, stage in enumerate(stages)
        ]
        previous_end = 0
        for stage in self.stages:
            if stage.until_step <= previous_end:
                raise ValueError(
                    f'curriculum stage {stage.index}: until_step {stage.until_step} must be greater than the previous '
                    f'stage end {previous_end} (stages must be in increasing order and non-empty)')
            previous_end = stage.until_step
        if previous_end > self.total_steps:
            warnings.warn(
                f'train.curriculum: the last stage ends at step {previous_end} but train.steps is {self.total_steps}; '
                f'the schedule will not be completed', stacklevel=2)
        elif previous_end < self.total_steps:
            # the last anchors simply hold until the run ends; say so once
            warnings.warn(
                f'train.curriculum: the last stage ends at step {previous_end} before train.steps {self.total_steps}; '
                f'its weights hold for the remaining steps', stacklevel=2)
        if self.mode == 'staged_replay' and self.stages[0].replay_ratio > 0:
            warnings.warn('train.curriculum: stage 0 has replay_ratio > 0 but no earlier stage to replay; '
                          'all of its weight goes to its active datasets', stacklevel=2)

    def to_dict(self) -> dict:
        return {
            'enabled': self.enabled, 'mode': self.mode, 'transition': self.transition,
            'renormalize_weights': self.renormalize_weights, 'log_every': self.log_every, 'seed': self.seed,
            'total_steps': self.total_steps, 'stages': [s.to_dict() for s in self.stages],
        }

    # ---------------------------------------------------------------------------------------------------------------
    def resolve(self, dataset_configs: Sequence) -> 'CurriculumSchedule':
        """Bind the stages to the training datasets (in loader order) and return the schedule.

        ``dataset_configs`` are the non-regularization ``DatasetConfig`` objects in the order the loader concatenates
        them. A reference is an index into that list or a ``name``; a name shared by several entries (one raw dataset
        split over several resolutions) addresses the whole group and its weight is split evenly inside it.
        """
        for i, cfg in enumerate(dataset_configs):
            name = getattr(cfg, 'name', None)
            if name is not None and not isinstance(name, str):
                raise ValueError(f'dataset[{i}].name must be a string when train.curriculum is enabled, got {name!r}')
        names = dataset_display_names(dataset_configs)
        if not names:
            raise ValueError('train.curriculum needs at least one (non-reg) training dataset')
        groups: Dict[str, List[int]] = {}
        for i, cfg in enumerate(dataset_configs):
            name = getattr(cfg, 'name', None)
            if name is not None:
                groups.setdefault(name, []).append(i)
        count = len(names)

        def resolve_ref(stage_index: int, ref) -> List[int]:
            if isinstance(ref, bool):
                raise ValueError(f'curriculum stage {stage_index}: dataset reference {ref!r} is not a name or index')
            if isinstance(ref, int):
                if not 0 <= ref < count:
                    raise ValueError(f'curriculum stage {stage_index}: dataset index {ref} is out of range 0..{count - 1}')
                return [ref]
            if isinstance(ref, str):
                if ref in groups:
                    return list(groups[ref])
                if ref.strip().isdigit():
                    return resolve_ref(stage_index, int(ref.strip()))
                available = sorted(groups) or ['<no dataset has a name; set datasets[].name or use indices>']
                raise ValueError(f'curriculum stage {stage_index}: unknown dataset {ref!r}; known names: {available}')
            raise ValueError(f'curriculum stage {stage_index}: dataset reference {ref!r} is not a name or index')

        anchors: List[List[float]] = []
        active_sets: List[List[int]] = []
        seen_active: List[int] = []  # datasets active in any earlier stage, in first-seen order
        for stage in self.stages:
            vector = [0.0] * count
            if self.mode == 'step_weights':
                if isinstance(stage.weights, list):
                    if len(stage.weights) != count:
                        raise ValueError(
                            f'curriculum stage {stage.index}: weights list has {len(stage.weights)} entries but there '
                            f'are {count} training datasets')
                    vector = [float(w) for w in stage.weights]
                else:
                    for ref, weight in stage.weights.items():
                        members = resolve_ref(stage.index, ref)
                        for member in members:
                            vector[member] += float(weight) / len(members)
                active = [i for i, w in enumerate(vector) if w > 0]
            else:
                active_members: List[int] = []
                for ref in stage.active_datasets:
                    for member in resolve_ref(stage.index, ref):
                        if member not in active_members:
                            active_members.append(member)
                prior = [i for i in seen_active if i not in active_members]
                replay = stage.replay_ratio if prior else 0.0
                for member in active_members:
                    vector[member] += (1.0 - replay) / len(active_members)
                for member in prior:
                    vector[member] += replay / len(prior)
                active = active_members
                for member in active_members:
                    if member not in seen_active:
                        seen_active.append(member)
            if any(not math.isfinite(w) for w in vector):
                raise ValueError(f'curriculum stage {stage.index}: accumulated dataset weights overflowed to non-finite')
            total = sum(vector)
            if not math.isfinite(total):
                raise ValueError(f'curriculum stage {stage.index}: total dataset weight overflowed to non-finite')
            if total <= 0:
                raise ValueError(f'curriculum stage {stage.index}: total dataset weight is 0')
            if self.renormalize_weights:
                vector = [w / total for w in vector]
            elif abs(total - 1.0) > _WEIGHT_TOL:
                raise ValueError(
                    f'curriculum stage {stage.index}: weights sum to {total:.6f}, not 1 (set renormalize_weights: true '
                    f'to normalize automatically)')
            if any(not math.isfinite(w) or w < 0 for w in vector):
                raise ValueError(f'curriculum stage {stage.index}: normalized weights are non-finite or negative')
            anchors.append(vector)
            active_sets.append(active)
        never_used = [names[i] for i in range(count) if all(a[i] == 0 for a in anchors)]
        if never_used:
            warnings.warn(f'train.curriculum: datasets {never_used} have weight 0 in every stage and will never be sampled',
                          stacklevel=2)
        return CurriculumSchedule(
            anchors=anchors, ends=[s.until_step for s in self.stages], transition=self.transition,
            dataset_names=names, mode=self.mode, stage_labels=[s.label for s in self.stages],
            active_sets=active_sets, total_steps=self.total_steps,
        )


def dataset_display_names(dataset_configs: Sequence) -> List[str]:
    """``name`` when set, else ``ds<i>_<folder basename>``; always unique per entry (an index suffix breaks ties)."""
    names: List[str] = []
    for i, cfg in enumerate(dataset_configs):
        name = getattr(cfg, 'name', None)
        if name is None:
            path = getattr(cfg, 'folder_path', None) or getattr(cfg, 'dataset_path', None) or ''
            base = os.path.basename(os.path.normpath(str(path))) if path else ''
            name = f'ds{i}_{base}' if base else f'ds{i}'
        names.append(sanitize_name(name))
    counts: Dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    if any(c > 1 for c in counts.values()):
        names = [f'{n}_{i}' if counts[n] > 1 else n for i, n in enumerate(names)]
    return names


# --------------------------------------------------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------------------------------------------------

class CurriculumSchedule:
    """Per-dataset sampling probabilities p(t) for any loop step t.

    ``anchors[i]`` is the probability vector of stage i, ``ends[i]`` its exclusive end step. Stage i spans
    ``[ends[i-1], ends[i])``. ``transition='step'`` holds the anchor over the span; ``'linear'`` and ``'cosine'``
    interpolate from ``anchors[i]`` at the span start to ``anchors[i+1]`` at the span end, so each anchor is realized
    exactly at its stage's first step and the mix moves smoothly into the next stage. The last stage always holds its
    anchor, also for steps past its end.
    """

    def __init__(self, anchors: List[List[float]], ends: List[int], transition: str, dataset_names: List[str],
                 mode: str = 'step_weights', stage_labels: Optional[List[str]] = None,
                 active_sets: Optional[List[List[int]]] = None, total_steps: Optional[int] = None):
        if not anchors or len(anchors) != len(ends):
            raise ValueError('schedule needs one anchor per stage end')
        if transition not in TRANSITIONS:
            raise ValueError(f'transition must be one of {TRANSITIONS}')
        width = len(anchors[0])
        for vector in anchors:
            if (len(vector) != width
                    or any(not math.isfinite(w) or w < 0 for w in vector)
                    or not math.isfinite(sum(vector))
                    or abs(sum(vector) - 1.0) > 1e-6):
                raise ValueError('every anchor must be a finite probability vector over the same datasets')
        if list(ends) != sorted(set(ends)) or ends[0] < 1:
            raise ValueError('stage ends must be strictly increasing positive integers')
        if len(dataset_names) != width:
            raise ValueError('one dataset name per probability entry is required')
        self.anchors = [list(map(float, v)) for v in anchors]
        self.ends = [int(e) for e in ends]
        self.starts = [0] + self.ends[:-1]
        self.transition = transition
        self.dataset_names = list(dataset_names)
        self.mode = mode
        self.stage_labels = list(stage_labels) if stage_labels else [f'stage{i}' for i in range(len(anchors))]
        self.active_sets = [list(s) for s in active_sets] if active_sets is not None else [
            [i for i, w in enumerate(v) if w > 0] for v in self.anchors]
        self.total_steps = int(total_steps) if total_steps is not None else self.ends[-1]

    @property
    def num_datasets(self) -> int:
        return len(self.dataset_names)

    @property
    def num_stages(self) -> int:
        return len(self.anchors)

    def stage_index_at(self, step: int) -> int:
        if step < 0:
            raise ValueError('step must be >= 0')
        return min(bisect.bisect_right(self.ends, step), len(self.ends) - 1)

    def weights_at(self, step: int) -> List[float]:
        i = self.stage_index_at(step)
        if self.transition == 'step' or i == len(self.anchors) - 1:
            return list(self.anchors[i])
        start, end = self.starts[i], self.ends[i]
        u = (step - start) / float(end - start)
        u = min(max(u, 0.0), 1.0)
        f = u if self.transition == 'linear' else 0.5 * (1.0 - math.cos(math.pi * u))
        a, b = self.anchors[i], self.anchors[i + 1]
        return [(1.0 - f) * x + f * y for x, y in zip(a, b)]

    def prior_datasets_at(self, step: int) -> set:
        """Datasets that appeared in an earlier stage's active set and are not active in the current stage."""
        i = self.stage_index_at(step)
        active = set(self.active_sets[i])
        prior = set()
        for prev in range(i):
            prior.update(self.active_sets[prev])
        prior -= active
        return prior

    def replay_share_at(self, step: int) -> float:
        """Probability mass on prior-stage datasets outside the current stage's active set (never future stages)."""
        prior = self.prior_datasets_at(step)
        if not prior:
            return 0.0
        return sum(w for d, w in enumerate(self.weights_at(step)) if d in prior)

    def to_dict(self) -> dict:
        return {
            'anchors': copy.deepcopy(self.anchors), 'ends': list(self.ends), 'transition': self.transition,
            'dataset_names': list(self.dataset_names), 'mode': self.mode, 'stage_labels': list(self.stage_labels),
            'active_sets': copy.deepcopy(self.active_sets), 'total_steps': self.total_steps,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'CurriculumSchedule':
        return cls(**data)


# --------------------------------------------------------------------------------------------------------------------
# step plan: batch ordinal -> loop step
# --------------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StepPlan:
    """How many main-loader batches each loop step consumes, mirroring ``BaseSDTrainProcess._fetch_batch_list``.

    ``batches_per_step`` is ``train.gradient_accumulation`` (microbatches fetched per loop step) and ``window`` is
    ``train.gradient_accumulation_steps`` (loop steps per optimizer update). With a regularization loader the trainer
    takes reg batches instead of main batches on even steps that are neither save nor sample steps. The trainer checks
    the mapping against what it actually fetched (``CurriculumSampler.verify_fetched``), so a drift between this plan
    and the loop raises instead of silently shifting the schedule.
    """
    batches_per_step: int = 1
    window: int = 1
    reg_interleave: bool = False
    save_every: Optional[int] = None
    sample_every: Optional[int] = None
    sample_start_step: int = 0

    def __post_init__(self):
        if self.batches_per_step < 1 or self.window < 1:
            raise ValueError('StepPlan needs batches_per_step >= 1 and window >= 1')
        if not self.reg_interleave:
            # save/sample intervals only decide which steps take reg batches; without a reg loader they play no part
            # in the mapping, so drop them from the plan (and from the checkpoint contract a resume is checked against)
            object.__setattr__(self, 'save_every', None)
            object.__setattr__(self, 'sample_every', None)
            object.__setattr__(self, 'sample_start_step', 0)

    def is_save_step(self, step: int) -> bool:
        return bool(self.save_every) and step % self.save_every == 0

    def is_sample_step(self, step: int) -> bool:
        return bool(self.sample_every) and step >= self.sample_start_step and step % self.sample_every == 0

    def main_batches(self, step: int) -> int:
        if self.reg_interleave and step % 2 == 0 and not self.is_save_step(step) and not self.is_sample_step(step):
            return 0
        return self.batches_per_step

    def schedule_step(self, step: int) -> int:
        """The loop step whose weights the whole accumulation window of ``step`` uses."""
        return step - (step % self.window)

    def batches_before(self, step: int) -> int:
        """Main batches consumed by loop steps ``0 .. step-1``."""
        return sum(self.main_batches(s) for s in range(step))


@dataclass
class CurriculumRuntime:
    """What the dataloader factory needs to build a curriculum sampler for the main training loader."""
    schedule: CurriculumSchedule
    plan: StepPlan
    seed: int
    log_every: int = 50


# --------------------------------------------------------------------------------------------------------------------
# samplers
# --------------------------------------------------------------------------------------------------------------------

class _CurriculumDraws:
    """The deterministic draw engine shared by both samplers.

    A *unit* is one entry of one dataset (a pre-built batch for bucketed datasets, an item otherwise); the concat
    dataset index of unit u of dataset d is ``offsets[d] + u``. State: the next batch ordinal, the loop step that
    consumes it, how many of that step's batches were drawn, the position inside the current loader epoch and the
    per-dataset draw counts. Everything else is recomputed from ``seed``.
    """

    def __init__(self, schedule: CurriculumSchedule, unit_counts: Sequence[int], plan: StepPlan, seed: int,
                 units_per_batch: int, batches_per_epoch: int, layout_fingerprint: Optional[str] = None):
        if len(unit_counts) != schedule.num_datasets:
            raise ValueError(f'schedule covers {schedule.num_datasets} datasets but the loader has {len(unit_counts)}')
        for d, n in enumerate(unit_counts):
            if n <= 0 and any(a[d] > 0 for a in schedule.anchors):
                raise ValueError(f'curriculum dataset {schedule.dataset_names[d]!r} has no batches but a positive weight')
        if units_per_batch < 1 or batches_per_epoch < 1:
            raise ValueError('units_per_batch and batches_per_epoch must be >= 1')
        self.schedule = schedule
        self.unit_counts = [int(n) for n in unit_counts]
        self.offsets = [0]
        for n in self.unit_counts[:-1]:
            self.offsets.append(self.offsets[-1] + n)
        self.plan = plan
        self.seed = int(seed)
        self.units_per_batch = int(units_per_batch)
        self.batches_per_epoch = int(batches_per_epoch)
        self.layout_fingerprint = layout_fingerprint
        # mutable state
        self.ordinal = 0          # next batch ordinal to draw
        self.step = 0             # loop step that consumes the next batch
        self.drawn_in_step = 0    # batches of ``step`` already drawn
        self.pos = 0              # batches drawn in the current loader epoch
        self.epoch = 0            # loader epochs completed
        self.counts = [0] * len(self.unit_counts)
        self._perm_cache: Dict[int, Tuple[int, List[int]]] = {}
        # ordinal -> (loop step, state before the draw): the lookahead DataLoader workers may hold
        self._planned: Dict[int, Tuple[int, tuple]] = {}
        self.consumed = 0         # batches the trainer has taken, as reported by mark_consumed
        self.last_weights: Optional[List[float]] = None

    # ----- contract -------------------------------------------------------------------------------------------------
    def contract(self) -> dict:
        out = {
            'version': STATE_VERSION, 'schedule': self.schedule.to_dict(), 'unit_counts': list(self.unit_counts),
            'plan': asdict(self.plan), 'seed': self.seed, 'units_per_batch': self.units_per_batch,
            'batches_per_epoch': self.batches_per_epoch,
        }
        if self.layout_fingerprint is not None:
            out['layout_fingerprint'] = self.layout_fingerprint
        return out

    def _snapshot(self) -> tuple:
        return (self.ordinal, self.step, self.drawn_in_step, self.pos, self.epoch, tuple(self.counts))

    def _restore(self, snap: tuple):
        self.ordinal, self.step, self.drawn_in_step, self.pos, self.epoch, counts = snap
        self.counts = list(counts)

    # ----- draws ----------------------------------------------------------------------------------------------------
    def _advance_to_consuming_step(self):
        while True:
            need = self.plan.main_batches(self.step)
            if need > 0 and self.drawn_in_step < need:
                return
            self.step += 1
            self.drawn_in_step = 0

    def _pick_dataset_at(self, weights: List[float], ordinal: int, slot: int) -> int:
        u = _unit_float(self.seed, 0x5E1EC7, ordinal, slot)
        total = sum(weights)
        r = u * total
        acc = 0.0
        last_positive = -1
        for d, w in enumerate(weights):
            if w <= 0:
                continue
            acc += w
            last_positive = d
            if r < acc:
                return d
        return last_positive  # float rounding at the very top of the range

    def _pick_dataset(self, weights: List[float], slot: int) -> int:
        return self._pick_dataset_at(weights, self.ordinal, slot)

    def _expected_counts_at(self, target_ordinal: int) -> List[int]:
        """Exact deterministic per-dataset draw counts after ``target_ordinal`` batches."""
        counts = [0] * len(self.unit_counts)
        step = 0
        drawn_in_step = 0
        for ord_i in range(target_ordinal):
            while True:
                need = self.plan.main_batches(step)
                if need > 0 and drawn_in_step < need:
                    break
                step += 1
                drawn_in_step = 0
            weights = self.schedule.weights_at(self.plan.schedule_step(step))
            for slot in range(self.units_per_batch):
                counts[self._pick_dataset_at(weights, ord_i, slot)] += 1
            drawn_in_step += 1
        return counts

    def _permutation(self, d: int, cycle: int) -> List[int]:
        cached = self._perm_cache.get(d)
        if cached is not None and cached[0] == cycle:
            return cached[1]
        perm = list(range(self.unit_counts[d]))
        random.Random(_mix64(self.seed, 0x9E12, d, cycle)).shuffle(perm)
        self._perm_cache[d] = (cycle, perm)
        return perm

    def _take_unit(self, d: int) -> int:
        n = self.unit_counts[d]
        cycle, within = divmod(self.counts[d], n)
        self.counts[d] += 1
        return self.offsets[d] + self._permutation(d, cycle)[within]

    def draw_batch(self) -> Tuple[int, List[int], List[int]]:
        """Draw the next batch: returns ``(loop_step, concat_indices, dataset_indices)`` and advances the state."""
        self._advance_to_consuming_step()
        before = self._snapshot()
        weights = self.schedule.weights_at(self.plan.schedule_step(self.step))
        self.last_weights = weights
        indices, datasets = [], []
        for slot in range(self.units_per_batch):
            d = self._pick_dataset(weights, slot)
            indices.append(self._take_unit(d))
            datasets.append(d)
        step = self.step
        self._planned[self.ordinal] = (step, before)
        # Never evict unacknowledged draws (ordinal >= self.consumed): mark_consumed pops acknowledged entries.
        self.ordinal += 1
        self.drawn_in_step += 1
        self.pos += 1
        if self.pos >= self.batches_per_epoch:
            self.pos = 0
            self.epoch += 1
        return step, indices, datasets

    # ----- trainer bookkeeping --------------------------------------------------------------------------------------
    def planned_step(self, ordinal: int) -> Optional[int]:
        entry = self._planned.get(ordinal)
        return None if entry is None else entry[0]

    def mark_consumed(self, consumed: int):
        """The trainer has taken ``consumed`` batches since the sampler was created or restored."""
        if consumed < self.consumed:
            raise ValueError('consumed batch count cannot decrease')
        if consumed > self.ordinal:
            raise ValueError(f'trainer consumed {consumed} batches but only {self.ordinal} were drawn')
        for ordinal in range(self.consumed, consumed):
            self._planned.pop(ordinal, None)
        self.consumed = consumed

    def state_at_consumed(self) -> dict:
        """State as of the batch the trainer consumed last; the lookahead workers hold is not counted."""
        if self.consumed == self.ordinal:
            snap = self._snapshot()
        else:
            entry = self._planned.get(self.consumed)
            if entry is None:
                raise RuntimeError('curriculum sampler cannot rewind to the consumed batch; lookahead log is missing it')
            snap = entry[1]
        ordinal, step, drawn_in_step, pos, epoch, counts = snap
        return {
            'contract': self.contract(), 'ordinal': ordinal, 'step': step, 'drawn_in_step': drawn_in_step,
            'pos': pos, 'epoch': epoch, 'counts': list(counts),
        }

    def load_state(self, state: dict):
        if not isinstance(state, dict) or state.get('contract') != self.contract():
            raise ValueError('curriculum checkpoint does not match this run (schedule, datasets, step plan or seed '
                             'changed); start a new output folder or restore the previous settings')
        for key in ('ordinal', 'step', 'drawn_in_step', 'pos', 'epoch'):
            value = state.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f'invalid curriculum checkpoint field {key!r}')
        counts = state.get('counts')
        if not isinstance(counts, list) or len(counts) != len(self.unit_counts) or any(
                isinstance(c, bool) or not isinstance(c, int) or c < 0 for c in counts):
            raise ValueError('invalid curriculum checkpoint counts')
        ordinal, step, drawn_in_step, pos, epoch = (
            state['ordinal'], state['step'], state['drawn_in_step'], state['pos'], state['epoch']
        )
        if sum(counts) != ordinal * self.units_per_batch:
            raise ValueError(
                f'inconsistent curriculum checkpoint counts: sum(counts)={sum(counts)} != '
                f'ordinal*units_per_batch={ordinal * self.units_per_batch}')
        expected_epoch, expected_pos = divmod(ordinal, self.batches_per_epoch)
        if epoch != expected_epoch or pos != expected_pos:
            raise ValueError(
                f'inconsistent curriculum checkpoint position: (epoch={epoch}, pos={pos}) != '
                f'divmod(ordinal={ordinal}, batches_per_epoch={self.batches_per_epoch})=({expected_epoch}, {expected_pos})')
        step_need = self.plan.main_batches(step)
        if step_need == 0:
            if drawn_in_step != 0:
                raise ValueError(f'inconsistent curriculum checkpoint drawn_in_step={drawn_in_step} for non-consuming step {step}')
        elif drawn_in_step > step_need:
            raise ValueError(f'inconsistent curriculum checkpoint drawn_in_step={drawn_in_step} > main_batches({step})={step_need}')
        if self.plan.batches_before(step) + drawn_in_step != ordinal:
            raise ValueError(
                f'inconsistent curriculum checkpoint step/ordinal: batches_before({step}) + {drawn_in_step} != {ordinal}')
        expected_counts = self._expected_counts_at(ordinal)
        if counts != expected_counts:
            raise ValueError(
                f'inconsistent curriculum checkpoint counts: got {counts}, expected {expected_counts} for ordinal {ordinal}')
        self._restore((ordinal, step, drawn_in_step, pos, epoch, tuple(counts)))
        self._planned = {}
        self._perm_cache = {}
        self.consumed = self.ordinal

    def fast_forward_to_step(self, step: int):
        """Draw and discard what an uninterrupted run consumed before loop step ``step`` (resume without a cursor)."""
        target = self.plan.batches_before(step)
        while self.ordinal < target:
            self.draw_batch()
        self.mark_consumed(self.ordinal)

    @property
    def position(self) -> Tuple[int, int]:
        """``(epoch, batches already drawn in it)`` as of the consumed batch, normalized to an epoch start."""
        state = self.state_at_consumed()
        return state['epoch'], state['pos']


class _CurriculumSamplerBase(Sampler):
    """Shared Sampler plumbing: epoch iteration over a persistent draw engine, checkpoint state, verification."""

    def __init__(self, schedule: CurriculumSchedule, unit_counts: Sequence[int], plan: StepPlan, seed: int,
                 units_per_batch: int, batches_per_epoch: int, layout_fingerprint: Optional[str] = None):
        super().__init__()
        self._draws = _CurriculumDraws(schedule, unit_counts, plan, seed, units_per_batch, batches_per_epoch,
                                       layout_fingerprint=layout_fingerprint)

    # exposed read-only views
    @property
    def schedule(self) -> CurriculumSchedule:
        return self._draws.schedule

    @property
    def plan(self) -> StepPlan:
        return self._draws.plan

    @property
    def seed(self) -> int:
        return self._draws.seed

    @property
    def position(self) -> Tuple[int, int]:
        return self._draws.position

    @property
    def drawn(self) -> int:
        return self._draws.ordinal

    @property
    def consumed(self) -> int:
        return self._draws.consumed

    def __len__(self) -> int:
        return self._draws.batches_per_epoch

    def _iter_epoch(self) -> Iterator[Tuple[int, List[int], List[int]]]:
        draws = self._draws
        if draws.pos >= draws.batches_per_epoch:  # defensive; draw_batch keeps pos < batches_per_epoch
            draws.pos = 0
            draws.epoch += 1
        while draws.pos < draws.batches_per_epoch:
            yield draws.draw_batch()
            if draws.pos == 0:  # draw_batch rolled the epoch over on the last batch
                return

    def weights_at(self, step: int) -> List[float]:
        return self._draws.schedule.weights_at(self._draws.plan.schedule_step(step))

    def stage_index_at(self, step: int) -> int:
        return self._draws.schedule.stage_index_at(self._draws.plan.schedule_step(step))

    # ----- checkpointing --------------------------------------------------------------------------------------------
    def mark_consumed(self, consumed: int):
        self._draws.mark_consumed(consumed)

    def verify_fetched(self, step: int, first_ordinal: int, count: int):
        """Raise if any of the batches ``first_ordinal .. first_ordinal+count-1`` was not drawn for loop ``step``."""
        for ordinal in range(first_ordinal, first_ordinal + count):
            planned = self._draws.planned_step(ordinal)
            if planned is None:
                raise RuntimeError(f'curriculum sampler has no record of batch {ordinal} (consumed at step {step})')
            if planned != step:
                raise RuntimeError(
                    f'curriculum step plan diverged: batch {ordinal} was drawn for loop step {planned} but the trainer '
                    f'consumed it at step {step}. The sampler\'s StepPlan no longer matches the training loop.')

    def state_dict(self) -> dict:
        return self._draws.state_at_consumed()

    def load_state_dict(self, state: dict):
        self._draws.load_state(state)

    def fast_forward_to_step(self, step: int):
        self._draws.fast_forward_to_step(step)

    def simulate(self, num_batches: int) -> List[Tuple[int, List[int]]]:
        """Draw ``num_batches`` batches outside a DataLoader and return ``(loop step, dataset index per slot)`` for
        each; the draws count as consumed. For dry runs and tests (the state advances exactly as iteration would)."""
        out = []
        for _ in range(int(num_batches)):
            step, _indices, datasets = self._draws.draw_batch()
            out.append((step, datasets))
        self._draws.mark_consumed(self._draws.ordinal)
        return out


def default_sampler_seed(training_seed: Optional[int], stream: int = 4) -> Optional[int]:
    """The sampler seed a run without ``curriculum.seed`` derives from ``training_seed``: the trainer's per-stream
    derivation (``BaseSDTrainProcess._rng_seed(stream, 0)``) with stream 4, so dry runs can reproduce a run's draws."""
    if training_seed is None:
        return None
    seed = int(training_seed)
    for part in (stream, 0):
        seed = (seed * 1000003 + int(part) + 1) % (2 ** 61 - 1)
    return seed


class CurriculumSampler(_CurriculumSamplerBase):
    """Sampler for bucketed multi-dataset loaders (``DataLoader(batch_size=None, sampler=...)``).

    Each dataset entry is already a resolution-coherent batch built by ``BucketsMixin.build_batch_indices``, so picking
    a dataset by p(t) and then one of its entries never mixes resolutions inside a batch.
    """

    def __init__(self, schedule: CurriculumSchedule, batch_counts: Sequence[int], plan: StepPlan, seed: int,
                 batches_per_epoch: Optional[int] = None, layout_fingerprint: Optional[str] = None):
        total = sum(int(n) for n in batch_counts)
        if total < 1:
            raise ValueError('curriculum sampler needs at least one batch across the datasets')
        super().__init__(schedule, batch_counts, plan, seed, units_per_batch=1,
                         batches_per_epoch=total if batches_per_epoch is None else batches_per_epoch,
                         layout_fingerprint=layout_fingerprint)

    def __iter__(self) -> Iterator[int]:
        for _step, indices, _datasets in self._iter_epoch():
            yield indices[0]


class CurriculumBatchSampler(_CurriculumSamplerBase):
    """Batch sampler for unbucketed multi-dataset loaders (``DataLoader(batch_sampler=...)``).

    Every slot of a batch picks its dataset by p(t) independently, then takes that dataset's next permutation entry,
    so a batch's expected composition equals p(t) exactly and items inside a dataset cycle without replacement.
    """

    def __init__(self, schedule: CurriculumSchedule, item_counts: Sequence[int], batch_size: int, plan: StepPlan,
                 seed: int, batches_per_epoch: Optional[int] = None, layout_fingerprint: Optional[str] = None):
        if batch_size < 1:
            raise ValueError('batch_size must be >= 1')
        total_items = sum(int(n) for n in item_counts)
        if total_items < 1:
            raise ValueError('curriculum batch sampler needs at least one item across the datasets')
        per_epoch = int(math.ceil(total_items / float(batch_size))) if batches_per_epoch is None else batches_per_epoch
        super().__init__(schedule, item_counts, plan, seed, units_per_batch=batch_size, batches_per_epoch=per_epoch,
                         layout_fingerprint=layout_fingerprint)
        self.batch_size = int(batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        for _step, indices, _datasets in self._iter_epoch():
            yield list(indices)


def get_curriculum_sampler(dataloader) -> Optional[_CurriculumSamplerBase]:
    """The curriculum sampler driving ``dataloader``, or None for a plain loader."""
    if dataloader is None:
        return None
    for attr in ('batch_sampler', 'sampler'):
        candidate = getattr(dataloader, attr, None)
        if isinstance(candidate, _CurriculumSamplerBase):
            return candidate
    return None


def seed_curriculum_buckets(datasets: Sequence, seed: int) -> None:
    """Deterministically order and build bucket ``batch_indices`` from ``seed`` when ``train.curriculum`` is enabled.

    ``BucketsMixin.setup_buckets()`` shuffles each bucket with Python's global ``random`` module, which would make
    two runs with the same ``curriculum.seed`` build different batches under different global RNG states. Sorting
    each bucket's indices first and shuffling with a local seeded RNG makes bucket membership and batch ordering
    reproducible from ``seed`` alone without touching global RNG state."""
    for ds_idx, ds in enumerate(datasets):
        buckets = getattr(ds, 'buckets', None)
        build_fn = getattr(ds, 'build_batch_indices', None)
        if not isinstance(buckets, dict) or not callable(build_fn):
            continue
        for b_idx, key in enumerate(sorted(buckets.keys())):
            bucket = buckets[key]
            idxs = getattr(bucket, 'file_list_idx', None)
            if isinstance(idxs, list):
                idxs.sort()
                random.Random(_mix64(int(seed), 0xB0C4E7, ds_idx, b_idx)).shuffle(idxs)
        build_fn()


def compute_datasets_fingerprint(datasets: Sequence) -> str:
    """Deterministic SHA-256 fingerprint of ordered dataset membership and bucket batch layout.

    Bound into the curriculum checkpoint contract so a cursor can only resume against datasets whose
    item order and bucket batch membership match what the cursor was recorded against."""
    import hashlib
    import json
    payload = []
    for ds in datasets:
        records = getattr(ds, 'file_list', None)
        paths = []
        if records is not None:
            if hasattr(records, 'get_rid') and hasattr(records, 'path'):
                paths = [str(records.path(records.get_rid(i))) for i in range(len(records))]
            else:
                paths = [str(getattr(item, 'path', i)) for i, item in enumerate(records)]
        batches = getattr(ds, 'batch_indices', None)
        batch_lists = [list(b) for b in batches] if batches is not None else None
        payload.append({'len': len(ds), 'paths': paths, 'batches': batch_lists})
    return hashlib.sha256(json.dumps(payload, separators=(',', ':')).encode('utf-8')).hexdigest()


def dataset_index_of_concat_index(unit_counts: Sequence[int], concat_index: int) -> int:
    """Which dataset a ``ConcatDataset`` index belongs to (test and verifier helper)."""
    offsets = [0]
    for n in unit_counts[:-1]:
        offsets.append(offsets[-1] + n)
    return bisect.bisect_right(offsets, concat_index) - 1
