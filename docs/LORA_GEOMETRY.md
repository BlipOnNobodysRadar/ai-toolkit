# LoRA geometry regularisers: orthogonal penalty (RL-003) and microbatch soft AND-mask (RL-010)

Two training-time options, both **off by default** and inert unless configured: no hooks, no extra tensors, no extra
terms in the objective (`tests/test_rl003_rl010_ortho_and_consensus.py` checks bit-for-bit parity with them off).
Code: `toolkit/lora_ortho.py`, `toolkit/grad_consensus.py`; config in `TrainConfig`; wiring in
`jobs/process/BaseSDTrainProcess.py`, `extensions_built_in/sd_trainer/SDTrainer.py`, `toolkit/diffusion_dpo.py`,
`training_extras/rawr_checkpoint.py`. The 6 Dec 2026 Codex Astra 6.2 review (eight P1 findings) shaped the current
contracts; each is pinned by a named regression test below.

```yaml
train:
  # RL-003
  ortho_self_weight: 0.0        # > 0 turns on L_self
  ortho_bank_paths: []          # frozen LoRAs (.safetensors; Kohya, Diffusers/PEFT, ComfyUI/Kohya-LDM or LyCORIS keys)
  ortho_bank_weight: 0.0        # > 0 turns on L_bank (needs ortho_bank_paths)
  ortho_bank_energy: 0.99       # spectral energy kept per bank module when building V_l
  ortho_bank_basis: delta       # delta (default): right-singular space of s_k B_k A_k; down: row space of the unit rows of A_k
  # RL-010
  grad_consensus_mode: null     # null/off or soft_and
  grad_consensus_power: 1.0     # p >= 0
  grad_consensus_floor: 0.0     # alpha_min in [0, 1]
  gradient_accumulation_steps: 4   # soft_and needs a fixed window of >= 2 microbatches (or gradient_accumulation >= 2)
```

## RL-003 · orthogonal LoRA regularisation

For every LoRA module `l` with `lora_down` weight `A_l` (Conv2d flattened to `(r, in·kh·kw)`), `Â_l = A_l / max(‖row‖,
eps)` with `eps = 1e-6`:

- `L_self = 1/|M| Σ_l 1/r_l ‖Â_l Â_lᵀ − I‖²_F` — rows of `A_l` are pushed to be mutually orthogonal (unit-norm rows, so
  the penalty is scale-free and bounded by `r − 1`).
- `L_bank = 1/|M_matched| Σ_l 1/r_l ‖Â_l V_lᵀ‖²_F` — the fraction of each row's energy inside the bank's input subspace
  `V_l` (orthonormal rows, `k_l × d_in`, float32, CPU until first use on the module's device). `V_l` is built once at
  startup from the bank files. With `delta` (default) it is the right-singular space of the stacked updates
  `s_k B_k A_k`, computed as the SVD of `C^{1/2} R` with `R = [A_1; …]`, `C = blockdiag(s_k² B_kᵀ B_k)` (identical
  right-singular vectors, no dense product); `s_k = alpha_k / r_k` (1 without alpha) times the saved LyCORIS `.scalar`
  when present, and a LyCORIS CP `lora_mid` kernel is folded into `A_k` first (`down_eff = mid ∘ down`, `(r, in·kh·kw)`).
  With `down` it is the row space of the stacked **row-normalised** `A_k`. Both are therefore invariant to the factor
  rescaling `(c A_k, B_k / c)` of any adapter (test `test_bank_bases_are_invariant_to_factor_rescaling_and_honour_scalar_and_lora_mid`).
  Directions below `1e-4 · s_max` are dropped and the smallest count reaching `ortho_bank_energy` of `Σ s²` is kept.
  A bank module whose update is identically zero (all-zero factors, `scalar = 0`, a soft-gated-off module) spans
  nothing: it is **not a match**, is counted in the startup warning, and an all-zero bank fails startup with
  `ValueError` (`test_all_zero_bank_is_refused_at_startup_and_partial_matches_warn`).

**Why `delta` is the default:** on two seeds of the same SDXL LoRA the `A` row spaces overlap at chance (`A` is
Kaiming-initialised and barely moves), while the `B` column spaces overlap 57–72 %
(`rl010-lora-soup/docs/STAGE2_PRUNING_AND_ORTHO.md`). A `down` basis of a vanilla bank is therefore mostly random
directions; `delta` weights them by how much the bank's update actually uses them.

**Where the penalty enters:** once per optimizer step, in `SDTrainer.hook_train_loop`, after the window's data backward
has finished, `sync_grad_transfers()` has joined the offloaded gradient copies, `pending_grads.materialize` has moved
hidden accumulators into `.grad` and the RL-010 mask (if on) has been applied; before `unscale_`, clipping and
`optimizer.step()`. `OrthoRegularizer.apply_gradient` takes `torch.autograd.grad` of `w_self·L_self + w_bank·L_bank`
and **adds it to each `lora_down`'s `.grad` directly**, multiplied by the active GradScaler scale under AMP. Consequences:

- the penalty never shares an autograd leaf accumulation with an in-flight device→host gradient copy of a
  layer-offloaded module (the first-backward race Astra reproduced: autograd summed the not-yet-landed pinned buffer
  with the penalty's contribution and lost the data gradient — `test_ortho_gradient_is_added_after_the_offloaded_data_gradient_has_landed`);
- it enters each step exactly once whatever the window shape: fixed `K`, `gradient_accumulation` lists, whole-epoch
  `-1`, and `single_item_batching` (one backward per item) — `test_ortho_penalty_enters_each_optimizer_step_exactly_once`,
  `test_whole_epoch_window_adds_the_penalty_once_at_the_epoch_update`, `test_ortho_gradient_is_scaled_like_the_data_gradient_under_amp`;
- it casts no RL-010 vote and is not attenuated by data disagreement (a deterministic regulariser has no microbatch
  variance); `backward_weighted_loss` and the DPO backward are bit-for-bit the plain data backward with it attached
  (`test_apply_gradient_adds_exactly_one_penalty_gradient_and_backward_weighted_loss_never_carries_it`).

The logged `loss` stays the data loss; `loss/ortho_self` and `loss/ortho_bank` are logged once per step beside it.

**Guardrails (config time unless noted):** negative or non-finite weights; `ortho_bank_weight > 0` without paths; paths
without a weight; a missing bank file; `ortho_bank_energy ∉ (0, 1]`; unknown basis. At startup: no LoRA network, no
LoRA modules, a bank module whose input width differs from the network's, zero matched modules (lists sample names
from both sides, counts all-zero name matches), and a fused backward-stepping optimizer (`pending_grads.steps_in_backward`:
the penalty is added after the backward such an optimizer has already consumed) all raise `ValueError`. A bank that
matches only part of the network, or whose modules the network lacks, emits a `RuntimeWarning` with counts and samples.
Near-zero rows: a row of norm `5e-9` used to produce a gradient of `1.5e8` (eps `1e-8`); with eps `1e-6` every row's
gradient is bounded by O(1/eps) and ordinary rows are unaffected (`test_near_zero_rows_keep_a_bounded_gradient`).

**Module names** are matched after canonicalisation to `component:flat_module` with UNet modules in the SDXL checkpoint
layout (`toolkit/lora_ortho.sdxl_ldm_unet`, ported from `rl010-lora-soup/src/lora_soup_lab._ldm_unet`): Kohya
`lora_unet_down_blocks_1_attentions_0_proj_in`, Diffusers/PEFT `unet.down_blocks.1.attentions.0.proj_in`, the live
PEFT-format `lora_name` `unet$$down_blocks$$1$$attentions$$0$$proj_in`, Kohya-LDM `lora_unet_input_blocks_4_1_proj_in`
and ComfyUI `model.diffusion_model.input_blocks.4.1.proj_in` are all `unet:input_blocks_4_1_proj_in`
(`test_canonical_names_agree_across_peft_dollar_kohya_diffusers_and_comfy_sdxl_spellings`; all 722 modules of the real
soft export in every spelling: `test_all_722_modules_of_the_real_soft_export_match_a_live_sdxl_network_in_every_spelling`).
Modules on the CPU (layer offloading) are handled: each term is computed on its weight's device and only the scalar moves.

**Cost:** one small matmul per module per optimizer step (batched per shape for `L_self`), plus `Σ_l k_l · d_in` floats
of bank bases (SDXL r32 × 10 banks ≈ a few hundred MB at `energy 1.0`, far less at 0.99).

## RL-010 · online microbatch soft AND-mask

Over the `K` microbatches of one accumulation window, per trainable parameter and coordinate:

```
S = Σ_k g_k                      autograd's accumulated gradient (p.grad, or the optimizer's hidden accumulator)
A = Σ_k |g_k|                    one extra tensor per parameter, float32 (float64 for float64 parameters)
c = |S| / A ∈ [0, 1]             in float32; 1 when every microbatch agrees in sign, 0 when they cancel; A = 0 → c = 0
m = floor + (1 − floor) · c^p
p.grad *= m                      before GradScaler.unscale_, gradient clipping and optimizer.step()
```

`A` is filled by a **tensor pre-hook** on every trainable parameter (`toolkit/grad_consensus.GradConsensus`): the hook
sees each backward's `g_k` before accumulation, so it does not matter whether the window's sum lives in `p.grad` or in a
stochastic-rounding buffer (`pending_grads`). **One captured backward = one vote:** the hook records only inside
`with consensus.capture():`, which `SDTrainer.backward_weighted_loss` (standard + LLM paths) and
`toolkit/diffusion_dpo.train_dpo_accumulation` wrap around exactly the objective's `accelerator.backward`. Tensor hooks
also fire for `torch.autograd.grad` diagnostics (GradNorm loss weighting queries the base and auxiliary gradients
without touching `.grad`); those used to count as microbatches (two agreeing microbatches → 6 votes, `A=6, S=2`,
update 0.667 instead of 2) and are now ignored (`test_autograd_grad_diagnostics_outside_the_capture_scope_cast_no_votes`,
`test_backward_weighted_loss_captures_only_its_own_backward_as_the_vote`). A gradient that reaches `apply` without a
recorded vote is refused (`RuntimeError`), so an uncaptured backward cannot be masked silently.

`|S|` and `A` round identically when all signs agree, so `c` is exactly 1 there and exactly 0 for a coordinate that
never moved (no division: `A = 0` is handled explicitly). `A` is summed in float32 for fp16/bf16 parameters, so it cannot
overflow where `S` stays finite (`+40000, −30000` in fp16: masked update `1428.57`, not 0) and small agreeing gradients
are not attenuated by a half-precision floor (two agreeing `2⁻²⁰`: mask 1, not 1/32) —
`test_half_precision_gradients_accumulate_in_float32_without_overflow_or_a_half_floor`. Under AMP both `S` and `A` are
scaled by the same factor, so `c` is scale-free; the mask is multiplicative, so applying it before `unscale_` equals
applying it after, and an overflowed window stays non-finite for the scaler to skip. `grad/consensus_mean`
(numel-weighted mean `c`) is logged every update.

**Lifecycle:** `BaseSDTrainProcess` attaches the hooks right after the optimizer is built; `SDTrainer.hook_train_loop`
applies the mask after `pending_grads.materialize` and before the RL-003 gradient, unscale/clip/step, and resets `A`;
`_discard_accumulation_window` (OOM) resets `A`; RAWR mid-window pairs carry `A`, the vote counts
(`training_state['grad_consensus']`) and the AMP scale the pending gradients were saved under
(`training_state['grad_scale']`). On resume `restore_training_state` multiplies the pending gradients by
`current_scale / saved_scale` and `restore_consensus_state` does the same to `A`, so a window saved at scale 8 and
resumed at 16 still cancels `+1, −1` to exactly 0 (`test_rawr_partial_window_saved_at_one_amp_scale_resumes_at_another_and_still_cancels`;
a pair predating the field is assumed to match, with a warning). `load_state_dict` refuses a payload in which a
parameter carries a pending gradient without votes, or votes without a gradient
(`test_restore_refuses_a_pending_gradient_with_zero_votes_and_votes_without_a_gradient`); a mid-window pair saved
**without** accumulators is refused when consensus is on; a boundary pair needs nothing.

**Guardrails:** refused at config time: `soft_and` with fewer than two microbatches per step
(`gradient_accumulation_steps·gradient_accumulation < 2`), whole-epoch `gradient_accumulation_steps: -1` (no fixed
window), `single_item_batching` (one backward per item would cast one vote per item), unknown modes, `power < 0`,
`floor ∉ [0, 1]`. Refused before training (`check_optimizer_support`, with the complete config): fused
backward-stepping optimizers (`pending_grads.steps_in_backward`), `do_paramiter_swapping`, and multi-process launches
(`accelerator.num_processes > 1`: DDP reduces `S` across ranks while `A` stays rank-local, so replicas would take
different updates) — `test_soft_and_refuses_single_item_batching_whole_epoch_windows_and_multi_process_launches`.
Objectives that run their own backward outside `backward_weighted_loss` (the guided-loss slider path, LoRM) cast no
vote and are refused by `apply` at the first update.

**Memory:** one float32 tensor the size of every trainable parameter (LoRA: tens to a few hundred MB), zeroed (not
freed) between windows.

## Tests

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_rl003_rl010_ortho_and_consensus.py tests/test_accumulation_window.py tests/test_rawr_stochastic_pair.py
```

45 tests in the RL suite (159 with the window and RAWR suites): formula checks (Linear + Conv2d, zero and near-zero
rows), strict decrease of `L_self` over 10 Adam steps, bank overlap driven towards 0 with Kohya + PEFT banks and the
zero-match / wrong-width / all-zero refusals and partial-match warnings, `delta` basis, scale invariance + `.scalar` +
`lora_mid`, name canonicalisation across five spellings and the real 722-module soft export, the delayed-copy offload
race, once-per-step penalty for `GA=1/4`, per-item backwards, whole-epoch and AMP, bit-for-bit `backward_weighted_loss`
parity, fused-optimizer refusal, config validation; soft AND-mask exact `c=1` / `c=0` / closed form for `(p, floor)`
grids, scale invariance, the capture scope against `torch.autograd.grad` probes, fp16/bf16 accumulation, refusals
(fused, swapping, `single_item_batching`, `-1`, multi-process), the real `SDTrainer.hook_train_loop` (masked update
equals the closed form with and without GradNorm-style probes, logging, default-off bit-for-bit parity, OOM discard
reset, hidden-buffer optimizers), RAWR mid-window save → exact resume, the AMP-scale resume, malformed payload
refusals, boundary pairs, state-dict validation and rescaling.
