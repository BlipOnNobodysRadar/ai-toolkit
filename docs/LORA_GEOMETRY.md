# LoRA geometry regularisers: orthogonal penalty (RL-003) and microbatch soft AND-mask (RL-010)

Two training-time options, both **off by default** and inert unless configured: no hooks, no extra tensors, no extra
terms in the objective (`tests/test_rl003_rl010_ortho_and_consensus.py` checks bit-for-bit parity with them off).
Code: `toolkit/lora_ortho.py`, `toolkit/grad_consensus.py`; config in `TrainConfig`; wiring in
`jobs/process/BaseSDTrainProcess.py`, `extensions_built_in/sd_trainer/SDTrainer.py`, `toolkit/diffusion_dpo.py`,
`training_extras/rawr_checkpoint.py`.

```yaml
train:
  # RL-003
  ortho_self_weight: 0.0        # > 0 turns on L_self
  ortho_bank_paths: []          # frozen LoRAs (.safetensors; Kohya, Diffusers/PEFT or ComfyUI keys)
  ortho_bank_weight: 0.0        # > 0 turns on L_bank (needs ortho_bank_paths)
  ortho_bank_energy: 0.99       # spectral energy kept per bank module when building V_l
  ortho_bank_basis: down        # down: row space of the bank A_k; delta: right-singular space of B_k A_k
  # RL-010
  grad_consensus_mode: null     # null/off or soft_and
  grad_consensus_power: 1.0     # p >= 0
  grad_consensus_floor: 0.0     # alpha_min in [0, 1]
  gradient_accumulation_steps: 4   # soft_and needs >= 2 microbatches per step (or gradient_accumulation >= 2)
```

## RL-003 · orthogonal LoRA regularisation

For every LoRA module `l` with `lora_down` weight `A_l` (Conv2d flattened to `(r, in·kh·kw)`), `Â_l = normalize(A_l,
dim=-1, eps=1e-8)`:

- `L_self = 1/|M| Σ_l 1/r_l ‖Â_l Â_lᵀ − I‖²_F` — rows of `A_l` are pushed to be mutually orthogonal (unit-norm rows, so
  the penalty is scale-free and bounded by `r − 1`).
- `L_bank = 1/|M_matched| Σ_l 1/r_l ‖Â_l V_lᵀ‖²_F` — the fraction of each row's energy inside the bank's input subspace
  `V_l` (orthonormal rows, `k_l × d_in`, float32, CPU until first use on the module's device). `V_l` is built once at
  startup from the bank files: stacked bank `A_k` rows (`down`) or, with `delta`, the right-singular vectors of the
  stacked updates `s_k B_k A_k` computed as the SVD of `C^{1/2} R` with `R = [A_1; …]`, `C = blockdiag(s_k² B_kᵀ B_k)`
  (identical right-singular vectors, no dense product). Directions below `1e-4 · s_max` are dropped and the smallest
  count reaching `ortho_bank_energy` of `Σ s²` is kept.

**Why `delta` exists:** on two seeds of the same SDXL LoRA the `A` row spaces overlap at chance (`A` is Kaiming-initialised
and barely moves), while the `B` column spaces overlap 57–72 % (`rl010-lora-soup/docs/STAGE2_PRUNING_AND_ORTHO.md`).
A `down` basis of a vanilla bank is therefore mostly random directions; `delta` weights them by how much the bank's
update actually uses them.

**Where the penalty enters:** `SDTrainer.backward_weighted_loss` (standard + LLM paths) and
`toolkit/diffusion_dpo.train_dpo_accumulation` add `w_self·L_self + w_bank·L_bank` to the objective of **every
microbatch**. The trainer scales each microbatch's backward by `accum_scale = 1/K`, so the penalty's gradient enters each
optimizer step exactly once whatever `K` is (test: `GA=1` vs `GA=4` give identical accumulated gradients). The logged
`loss` stays the data loss; `loss/ortho_self` and `loss/ortho_bank` are logged beside it.

**Guardrails (config time unless noted):** negative or non-finite weights; `ortho_bank_weight > 0` without paths; paths
without a weight; a missing bank file; `ortho_bank_energy ∉ (0, 1]`; unknown basis. At startup: no LoRA network, no
LoRA modules, a bank module whose input width differs from the network's, and **zero matched modules** (lists sample
names from both sides) all raise `ValueError`. Module names are matched after canonicalisation (`lora_unet_a_b` ≡
`unet.a.b` ≡ ai-toolkit `lora_name`). Modules on the CPU (layer offloading) are handled: each term is computed on its
weight's device and only the scalar moves.

**Cost:** one small matmul per module per microbatch (batched per shape for `L_self`), plus `Σ_l k_l · d_in` floats of
bank bases (SDXL r32 × 10 banks ≈ a few hundred MB at `energy 1.0`, far less at 0.99).

## RL-010 · online microbatch soft AND-mask

Over the `K` microbatches of one accumulation window, per trainable parameter and coordinate:

```
S = Σ_k g_k                      autograd's accumulated gradient (p.grad, or the optimizer's hidden accumulator)
A = Σ_k |g_k|                    one extra tensor per parameter
c = |S| / max(A, tiny) ∈ [0, 1]  1 when every microbatch agrees in sign, 0 when they cancel (or never moved)
m = floor + (1 − floor) · c^p
p.grad *= m                      before GradScaler.unscale_, gradient clipping and optimizer.step()
```

`A` is filled by a **tensor pre-hook** on every trainable parameter (`toolkit/grad_consensus.GradConsensus`): the hook
sees each backward's `g_k` before accumulation, so it does not matter whether the window's sum lives in `p.grad` or in a
stochastic-rounding buffer (`pending_grads`); one backward = one vote. `|S|` and `A` round identically when all signs
agree, so `c` is exactly 1 there and exactly 0 for a coordinate that never moved. Under AMP both are scaled by the same
factor, so `c` is scale-free; the mask is multiplicative, so applying it before `unscale_` equals applying it after, and
an overflowed window stays non-finite for the scaler to skip. `grad/consensus_mean` (numel-weighted mean `c`) is logged
every update.

**Lifecycle:** `BaseSDTrainProcess` attaches the hooks right after the optimizer is built; `SDTrainer.hook_train_loop`
applies the mask after `pending_grads.materialize` and before unscale/clip/step and resets `A`;
`_discard_accumulation_window` (OOM) resets `A`; RAWR mid-window pairs carry `A` and the vote counts
(`training_state['grad_consensus']`), and `restore_consensus_state` puts them back next to the restored pending gradients
(a mid-window pair saved **without** them is refused when consensus is on; a boundary pair needs nothing).

**Guardrails:** `soft_and` with fewer than two microbatches per step (`gradient_accumulation_steps·gradient_accumulation
< 2`, except whole-epoch `-1`) is refused at config time (c ≡ 1 would be a silent no-op); fused backward-stepping
optimizers (`pending_grads.steps_in_backward`) and `do_paramiter_swapping` are refused before training; unknown modes,
`power < 0`, `floor ∉ [0, 1]` are refused at config time.

**Memory:** one tensor the size of every trainable parameter (LoRA: tens to a few hundred MB), zeroed (not freed) between
windows.

## Tests

```powershell
$env:CUDA_VISIBLE_DEVICES='-1'
.\.venv\Scripts\python.exe -m pytest -q tests/test_rl003_rl010_ortho_and_consensus.py tests/test_accumulation_window.py
```

26 tests: formula checks (Linear + Conv2d, zero rows), strict decrease of `L_self` over 10 Adam steps, bank overlap driven
towards 0 with Kohya + Diffusers banks and the zero-match / wrong-width refusals, `delta` basis, `GA=1` vs `GA=4` parity,
`backward_weighted_loss` bit-for-bit parity when off, real `ms_02` bank parse, config validation; soft AND-mask exact
`c=1` / `c=0` / closed form for `(p, floor)` grids, scale invariance, refusals, the real `SDTrainer.hook_train_loop`
(masked update equals the closed form, logging, default-off bit-for-bit parity, OOM discard reset, hidden-buffer
optimizers), RAWR mid-window save → exact resume and the refused/accepted pair cases, state-dict validation.
