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
   the manifest. `control_path` (optional) is a shared conditioning image that enters the Qwen3-VL prompt
   presentation for both arms. `weight` (optional, default 1) is the pair's loss multiplier. Everything else
   (`margin`, `cpu_metrics`, `pair_id`...) is metadata and does not touch the loss. A row whose prompt is empty or
   marked `prompt_source: placeholder` falls back to the dataset `default_caption` and is refused without one, so a
   bridge export is never trained on `<prompt for ...>` stand-ins. Set either `rejected_path` or `dpo_pairs_path`.

Rules that keep the two arms comparable:

- Both clips must have the same frame size. Frame selection must be deterministic (`shrink_video_to_frames: true`,
  the default, or `auto_frame_count` with `trim_auto_frame_count_tail`); random frame windows are refused.
- `do_audio` is refused: the video stream is the preference target; the model's silent audio rows ride along.
- Latents must be cached (`cache_latents_to_disk: true`) so the VAE never shares the GPU with the two DiT arms.
  Each arm has its own cache identity (`dpo_pair_signature` + `dpo_arm`); only the chosen arm caches a keyframe.
- The chosen caption must be cached (`cache_text_embeddings: true`) like any H3 run with an unloaded text encoder.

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

## Held validation

`validation_config.datasets[]` with `rejected_path` or `dpo_pairs_path` and video settings runs the same objective
on fixed sigmas with the arms as separate passes. For i2v pairs the chosen clip's first-frame latent is cached at
setup and conditions both arms. The per-sigma reference cache (`AITK_DPO_VAL_REF_CACHE`) is keyed on the latents,
noise, embeddings, keyframes and frame count, and is dropped when the frozen reference changes.

## Starter configuration

`config/examples/train_dpo_minimax_h3_video.yaml` shows a 124-frame i2v pair manifest run on top of the Arm 4
(Time-Reverse) settings: `blocks 0-49`, rank 128, `logit_normal(1.4, 0.95)`, `dpo_beta 100`,
`dpo_anchor_weight 8.0`, `cache_latents_to_disk`, `cache_text_embeddings`, sequential passes on. The frozen
reference is the pre-quantized transformer plus its training adapter (`assistant_lora_path`); a zero-initialised
LoRA makes the policy equal the reference at step 0, so the first logged loss is `log 2`.
