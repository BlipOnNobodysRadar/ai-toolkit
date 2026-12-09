# RL-016: curriculum and staged interleaved-replay dataset schedules

`train.curriculum` schedules **which dataset each training batch is drawn from** over the course of a run: a
canonical subset first and the full mix later, a broad mix that anneals into a hero subset, or dataset "waves" with a
controlled replay share of the earlier waves. It is off by default and changes nothing when off.

Why it exists (see `RESEARCH-LAB.md`, `RL-016`): the `v17`-`v20` merge loop found that training dataset splits one
after another overwrites the earlier split unless the earlier data keeps about a 25 % replay share (`R26` vs `R27`),
and `RL-010` found that a LoRA's weight-space direction is mostly set in the first quarter of a run (~0.83-0.85 cosine
to the final ensemble by 25 % of steps, ~0.94-0.97 by 50 %). What the first quarter sees anchors the geometry; a
scheduled mix with replay lets later stages refine fidelity without forgetting, at the same step budget.

Code: `toolkit/curriculum_sampler.py` (schedule, step plan, samplers), `toolkit/config_modules.py` (parsing),
`toolkit/data_loader.py` (loader construction), `jobs/process/BaseSDTrainProcess.py` (resume, checkpoint, logging,
per-step verification). Tests: `tests/test_rl016_curriculum_replay.py`.

## Configuration

```yaml
datasets:
  - folder_path: /data/pack/clean
    name: clean            # optional; stages can address datasets by name instead of index
  - folder_path: /data/pack/diverse
    name: diverse
  - folder_path: /data/pack/hero
    name: hero
train:
  steps: 2000
  curriculum:
    enabled: true              # default false: the block is ignored entirely
    mode: step_weights         # step_weights | staged_replay
    transition: step           # step | linear | cosine
    renormalize_weights: true  # false: every stage's weights must already sum to 1
    log_every: 50              # scalars curriculum/stage_idx, curriculum/weight_<name> (0 disables)
    seed: null                 # sampler seed; null derives one from training_seed
    stages:
      - until_fraction: 0.25   # or until_step: 500; the last stage may omit both (runs to train.steps)
        weights: {clean: 1.0}
      - until_fraction: 1.0
        weights: {clean: 1, diverse: 1, hero: 2}   # relative weights, renormalized; or a list in dataset order
```

### `step_weights`

Each stage gives per-dataset weights as a mapping (name or index -> weight) or a list aligned with the (non-reg)
dataset order. Missing datasets get 0. A name shared by several entries (one raw dataset split over a `resolution`
list) addresses the whole group and splits its weight evenly inside it.

### `staged_replay`

```yaml
train:
  curriculum:
    enabled: true
    mode: staged_replay
    stages:
      - until_fraction: 0.5
        active_datasets: [animecel, inkcomic, oilpaint]      # wave 1
      - active_datasets: [isocut, miniature, watercolor]     # wave 2
        replay_ratio: 0.25                                   # 25 % of batches replay wave 1
```

A stage's `active_datasets` share `1 - replay_ratio` evenly; every dataset that was active in an earlier stage and is
not active now shares `replay_ratio` evenly. Stage 0 has nothing to replay, so its `replay_ratio` is ignored with a
warning. `replay_ratio: 0` is the forgetting control.

### Step semantics

- `until_step` / `until_fraction` count **loop steps**, the unit of `train.steps` and the progress bar. Stage *i*
  covers `[end_{i-1}, end_i)`; the last stage's anchor holds to the end of training.
- `transition: step` holds each stage's weights over its span. `linear` and `cosine` interpolate from a stage's
  weights (realized exactly at its first step) to the next stage's weights by the stage's end, so a "hold then anneal"
  schedule is three stages: hold, hold, target (the middle stage ramps into the target).
- With `gradient_accumulation_steps > 1` the schedule is read at the **first loop step of each accumulation window**
  and held for the window: stages change only between optimizer updates, never inside one. Windows are aligned to
  multiples of `gradient_accumulation_steps` from step 0.
- `gradient_accumulation` (microbatches per loop step) draws every microbatch of a step with that step's weights.

### Sampling

- Bucketed datasets (the default): every dataset entry is already one resolution-coherent batch built per bucket. The
  sampler picks a dataset by p(t), then that dataset's next batch, so a batch never mixes resolutions or datasets.
- Unbucketed datasets: every slot of a batch picks its dataset by p(t) independently.
- Inside a dataset, batches cycle through a seeded permutation without replacement; a new permutation starts when the
  cycle is exhausted. `num_repeats` lengthens a dataset's cycle but no longer changes the mix: the schedule does.
- The sampler has its own seed (`curriculum.seed`, else a stream derived from `training_seed`, else a random seed that
  is printed). It never touches the global RNGs.
- Every draw is a pure function of the seed and the batch ordinal, so the sampler's whole state is a handful of
  integers and a resume restores the exact stage, weights, per-dataset cycle positions and in-epoch offset.

### Resume and checkpoints

The sampler cursor is saved in the checkpoint's `training_info.curriculum`, as of the batch the loop consumed last
(DataLoader workers may hold indices drawn ahead; those are not counted). A resume restores it and continues with the
same batches an uninterrupted run would draw. A checkpoint without a cursor (older save) replays the draws up to the
resume step instead. The cursor carries a contract (schedule, dataset batch counts, step plan, seed); a resume with a
different schedule, dataset set, accumulation setting or seed is refused rather than silently re-mixed. With a reg
dataset the save and sample intervals are part of the plan too (they decide which steps take reg batches), so changing
them on resume is refused as well; without one they are not.

### Logging

At every `log_every` loop step the trainer stages `curriculum/stage_idx`, `curriculum/weight_<dataset name>` and, for
`staged_replay`, `curriculum/replay_share` for the configured logger, and prints a line on every stage change.

### Compatibility

Refused with a clear error when `curriculum.enabled` is true: `gradient_accumulation_steps: -1` (whole-epoch
windows), `pool_datasets: true` (pooled datasets have no per-dataset identity), `dpo_feedback` (preference windows
consume no ordinary batches), multi-process training. Regularization datasets are supported: the main loader's
sampler knows which steps take reg batches (even steps that neither save nor sample) and maps batches to steps
accordingly. The trainer verifies at every step that the batches it fetched were drawn for that step and aborts with
`curriculum step plan diverged` if the loop and the plan ever disagree. Validation loaders are built elsewhere and are
never affected. The sampler lives in the main process; workers receive indices only (Windows spawn included).

Default-OFF guarantee: with the block absent or `enabled: false`, `TrainConfig.curriculum` is `None`, the loader is
built exactly as before (`shuffle=True`, `RandomSampler`), and no curriculum code draws a random number. The test
`test_default_off_builds_the_plain_shuffled_loader_bit_for_bit` compares batch order and RNG state against a hand-built
plain loader.

## The RL-016 shootout

`scripts/generate_rl016_configs.py` writes an equal-budget SDXL 1024² LoRA pack over the six RL-010 style subsets
(`<root>/train_by_style/<style>/`), one YAML per arm, same seeds and steps throughout:

| Arm | Name | Schedule |
|---|---|---|
| 0 | `flat_uniform` | control, `curriculum` off (plain shuffle; `num_repeats` from the pack's `manifest.json`) |
| 1 | `easy_to_hard` | clean styles only for 25 % of steps, then all six uniform |
| 2 | `broad_to_hero` | uniform 50 %, cosine anneal to a 60 % hero mix over the next 40 %, hold 10 % |
| 3 | `staged_replay_00` | wave 1 (3 styles) 50 %, wave 2 (other 3) with 0 % replay |
| 4 | `staged_replay_10` | same, 10 % interleaved wave-1 replay |
| 5 | `staged_replay_25` | same, 25 % (the `v17` R27 prior) |
| 6 | `staged_replay_50` | same, 50 % |
| 0b | `flat_uniform_sampler` | optional (`--include-uniform-sampler-arm`): curriculum on with one uniform stage, to separate the sampler from the schedule |

```
python scripts/generate_rl016_configs.py --dataset-root /data/multistyle-v1 --out configs/rl016 \
    --base-model /models/sdxl_base.safetensors --training-folder /runs/rl016
python scripts/verify_rl016_schedules.py --configs configs/rl016 --out-json configs/rl016/dry_run_report.json
```

The verifier is a CPU dry run: it parses every YAML with the real config classes, rebuilds the trainer's sampler
(same step plan, same seed derivation), simulates every batch of the run, and checks that every step gets its planned
batches, no zero-weight dataset is ever drawn, each stage's empirical mix matches the schedule (max deviation and a
chi-square test), and a mid-run cursor resumes to the identical draw sequence. It writes
`curriculum_schedule_preview.html`, a self-contained page with the weight curves, the replay share, the simulated mix
per window and per-stage tables. `config/examples/rl016_curriculum_shootout/` holds a pack generated with placeholder
paths plus its rendered preview.

Evaluate the arms with the RL-010 three-pillar benchmark (base retention, OOD, target fidelity); the flat control's mix
is proportional to images × `num_repeats`, so compare it against arm 0b as well when the sampler itself is in question.
Expect ~10-15 min per arm on an RTX 4090 at the default 1200 steps.
