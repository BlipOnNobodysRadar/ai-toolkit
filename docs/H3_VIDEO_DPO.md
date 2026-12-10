# Paired video DPO for MiniMax-H3

Reference-Anchored Diffusion-DPO (`loss_type: dpo`, see `docs/MOSS_DPO.md` for the image workflow) also trains
MiniMax-H3 (`minimax_h3`, fl2va) video LoRAs on chosen/rejected clip pairs: text-to-video and first-frame i2v
(`do_i2v: true`). The objective, `dpo_beta`, `dpo_anchor_weight` / `dpo_sft_weight`, the `dpo/*` training logs and
the held `val/dpo/*` validation are the same as for MOSS and Krea 2 Raw. What is new is how pairs are described and
how the four forwards of a pair are laid out so 90 to 124 frame clips fit in 24 GB.

## Pairs

Two ways to describe preference pairs:

1. **Paired folders** (`folder_path` + `rejected_path`): both trees hold clips with the same relative filename.
   The chosen clip's caption (`.txt` next to it) and, for i2v, its first frame are the conditioning for both arms.
2. **JSONL manifest** (`dpo_pairs_path`): one object per line, as written by `video_qa.dpo_bridge`:

   ```json
   {"prompt": "a glass refills itself", "chosen_video": "D:/clips/a4/held_1.mp4",
    "rejected_video": "D:/clips/a1/held_1.mp4", "control_path": "D:/ctrl/held_1.png", "weight": 1.0}
   ```

   `chosen`/`rejected` (or `chosen_video`/`rejected_video`, `chosen_image`/`rejected_image`) may be relative to
   the manifest, and the manifest may live on another volume than the clips. `control_path` (optional) is a shared
   conditioning image that enters the Qwen3-VL prompt presentation for both arms; it is encoded per pair wherever
   captions are encoded (the text-embedding cache, uncached training, held validation), and a control that cannot
   be decoded fails the pair instead of silently training on the plain prompt. A manifest `control_path` on a model
   that does not fold controls into its text embedding (MOSS-Image, Krea 2) is refused at config time and again
   when the dataset is scanned, so cached and uncached training enforce one conditioning contract (the cached path
   used to fall through to the plain prompt). `weight` (optional, default 1)
   multiplies the dataset `loss_multiplier` (a dataset weighted 0 stays 0; 0.5 x a row weight of 2 is 1).
   Everything else (`margin`, `cpu_metrics`, `pair_id`...) is metadata and does not touch the loss; the logged
   `dpo/margin` comes from the policy and reference errors. A row whose prompt is empty or marked
   `prompt_source: placeholder` falls back to the dataset `default_caption` and is refused without one, so a
   bridge export is never trained on `<prompt for ...>` stand-ins. Set either `rejected_path` or `dpo_pairs_path`.

Rules that keep the two arms comparable:

- Both clips must have the same frame size, frame count and frame rate (checked when the dataset is scanned; rates
  are compared at 1e-4, so 24000/1001 next to 24 fps and 30000/1001 next to 30 fps are refused while two
  representations of one rate pass). The frame indices are planned once per pair from the chosen clip's admitted
  frame count and rate, so both arms decode the same source frames; a clip whose metadata changed since admission
  is refused at load. Decoding is exact-index: when cv2's `grab()` falls short of a planned index (or its seek
  lands elsewhere) the arm is re-decoded with PyAV, which counts frames itself, and a frame that cannot be decoded
  on one arm fails the pair (no nearby-frame substitution and never another frame stored under the planned
  index). Frame selection must be deterministic (`shrink_video_to_frames: true`, the default, or
  `auto_frame_count` with `trim_auto_frame_count_tail`); random frame windows are refused.
- `do_audio` is refused: the video stream is the preference target; the model's silent audio rows ride along.
- Latents must be cached (`cache_latents_to_disk: true`) so the VAE never shares the GPU with the two DiT arms.
  Each arm has its own cache identity (`dpo_pair_signature` + `dpo_arm`): videos are identified by their full
  `file_generation()` record (canonical path, size, mtime, ctime, inode, device; never hashed, so an atomic
  replacement that keeps size and mtime still re-keys the pair), images by content digest. Only the chosen arm
  caches a keyframe, encoded one item per call with the
  model's own keyframe recipe (`encode_keyframe_latents`: seeded posterior sample, fp16 rounding before
  normalization, the same path the sampler uses); the recipe is part of the i2v cache key, so keyframes cached
  through the generic VAE path rebuild once.
- The chosen caption must be cached (`cache_text_embeddings: true`) like any H3 run with an unloaded text encoder.
  The control image's path, size and mtime are part of the text-embedding cache key, so a control replaced in
  place gets a fresh embedding.

## Sequential micro-passes

`train.dpo_sequential_video_passes` (omitted = automatic: on for video latents, off for images) runs the arms of a
pair as separate B-row forwards instead of one 2B batch:

| pass | network | grad | purpose |
|---|---|---|---|
| reference, chosen | off | no | `err_ref_w` |
| reference, rejected | off | no | `err_ref_l` |
| policy, rejected | on | no | `err_pol_l` probe: fixes the per-pair loss coefficients |
| policy, chosen | on | yes | forward + backward with coefficient `d loss / d err_pol_w` |
| policy, rejected | on | yes | forward + backward with coefficient `d loss / d err_pol_l` |

The loss `mean_i w_i [ -logsigmoid(0.5 beta (delta_l - delta_w)) + anchor relu(delta_w) + sft err_pol_w ]` couples
the two policy errors, so the coefficients are obtained by autograd on detached scalar copies of the errors and
applied as vector-Jacobian products; the result is the same loss and the same parameter gradients as the single
backward of the concatenated layout (`tests/test_h3_video_dpo.py` checks this to 1e-9 in float64 and about 5e-6 in
float32, where `dpo_beta = 100` amplifies BLAS rounding differences between B-row and 2B-row matmuls). Only one
policy graph is alive at any time, which roughly halves the retained activation memory of a step; the price is one
extra forward without grad. Gradient accumulation scaling applies to both backwards.

Both arms see the same noise `eps` and timestep `t` (drawn once per pair, `logit_normal` or whichever
`timestep_type` the run uses), the same caption embedding, the same first-frame keyframe and the same auxiliary
in-forward noise: the model draws its keyframe augmentation noise and silent-audio rows through a per-pair
`aux_noise` store shared by all five passes (and tiled over both halves of a concatenated pass), so the error
deltas measure only the LoRA.

Two guardrails follow from the probe-then-replay layout and are enforced at job start and again before the first
sequential forward:

- **Deterministic LoRA.** The rejected arm is measured without a graph and replayed for its backward, so a LoRA that
  draws a fresh random mask per forward would use different masks in the two passes and the gradient would not
  belong to the reported loss. `network.dropout` must be 0 / unset, and `rank_dropout` / `module_dropout` must not
  be set in `network_kwargs`, whenever the sequential layout can be active. The concatenated layout
  (`dpo_sequential_video_passes: false`) keeps dropout available.
- **Optimizers step after accumulation.** A fused optimizer that updates parameters inside backward
  (`steps_in_backward`, e.g. automagic3 fused or Adafactor fused) would step between the chosen and rejected
  backwards and the rejected pass would see an already-updated policy. Use `adamw`, `adamw8bit` or the unfused
  variant; PyTorch `AdamW(fused=True)` is fine, it steps in `step()`.
- **Offline pairs only.** Periodic ranked-sample feedback (`train.dpo_feedback`) archives still images and encodes
  each to one 4D latent; H3 renders video latents even for a single frame, so the trainer refuses the option at
  config time and at capture, and the editor keeps the switch disabled (with the reason) on every H3 preset.

Accumulation weights every pair equally: each microbatch's weighted mean loss is scaled by its share of the host
iteration's pairs (and logged with the same share), so a `gradient_accumulation` list with unequal microbatches (a
bucket's remainder batch next to full ones) gives exactly the gradient and logged loss of one batch holding all of
its pairs. Equal microbatches reduce to the historical `1 / n` scaling. Iterations of a `gradient_accumulation_steps`
window are weighted equally, as everywhere else in the trainer, so every iteration of a fixed window must carry the
same number of pairs: the first iteration of a window records its count, a later iteration with another count fails
closed (`ValueError: DPO accumulation window: expected N pairs per iteration, got M ...`) before any backward, the
optimizer step and the OOM window discard clear the count, and RAWR carries it with the pending gradients. Buckets pad
their remainder batch, so one dataset always yields `batch_size` pairs per iteration; preference datasets with
different `batch_size` values are refused at config time whenever `gradient_accumulation_steps > 1`. Whole-epoch
accumulation (`gradient_accumulation_steps: -1`) sums its iterations and is outside this check.

## Held validation

`validation_config.datasets[]` with `rejected_path` or `dpo_pairs_path` and video settings runs the same objective
on fixed sigmas with the arms as separate passes. Setup is staged for 24 GB: with only the VAE active, every held
pair is encoded one arm at a time (the chosen arm's raw frames are released before the rejected arm is encoded) and
the chosen clips' first frames go through the model's keyframe recipe one item per call, as the latent cacher does
(the recipe reseeds its posterior draw per call, so a B>1 call would give row 2 another latent than the one cached
for that clip in training); only after the VAE is parked does the text encoder come up to encode the captions, with
each pair's manifest or dataset `control_path` folded in exactly as in training. For i2v pairs the keyframe latent
conditions both arms. The held cache is rebuilt when either arm, its caption, the manifest or an effective control
changes, where controls are resolved per item through the same lookup the dataset uses (a manifest row's control,
else the `control_path` folder match by file stem); RAWR's `dataset_identity()` tracks the same effective per-item
controls, so a control image rewritten in a `control_path` folder refuses a stale resume as a rewritten clip does.
The per-sigma reference cache (`AITK_DPO_VAL_REF_CACHE`) is keyed on the latents, noise, embeddings, keyframes and
frame count, and is dropped when the frozen reference changes.

## Starter configuration

`config/examples/train_dpo_minimax_h3_video.yaml` shows a 124-frame i2v pair manifest run on top of the Arm 4
(Time-Reverse) settings: `blocks 0-49`, rank 128, `logit_normal(1.4, 0.95)`, `dpo_beta 100`,
`dpo_anchor_weight 8.0`, `cache_latents_to_disk`, `cache_text_embeddings`, sequential passes on. The frozen
reference is the pre-quantized transformer plus its training adapter (`assistant_lora_path`); a zero-initialised
LoRA makes the policy equal the reference at step 0, so the first logged loss is `log 2`.
