# RL-008: native multi-level weighted Haar wavelet loss (2D images, 2D+1D video)

`train.loss_type: weighted_wavelet` weights the frequency subbands of the prediction residual. It is off unless
selected, adds no dependency, and with every weight at `1.0` it is the plain masked MSE bit for bit.

Code: `toolkit/util/wavelet_loss.py` (transform and loss), `toolkit/config_modules.py` (`wavelet_*` keys),
`extensions_built_in/sd_trainer/SDTrainer.py` (`_weighted_wavelet_loss`, the dispatch branch and the mask hand-off).
Tests: `tests/test_rl008_weighted_wavelet.py`. Bench and report: `scripts/rl008_wavelet_cpu_bench.py`. Shootout pack:
`scripts/generate_rl008_wavelet_configs.py` and `config/examples/rl008_wavelet_shootout/`.

## Why

The legacy `loss_type: wavelet` (still present, unchanged) runs a one-level `pytorch_wavelets` Haar DWT on both sides
and takes the MSE of the coefficients with equal weights. An orthonormal transform preserves energy (Parseval), so that
is *exactly* the MSE of the pixels: the arm never weighted frequency at all (`RESEARCH-LAB.md`, `RL-008`). It also
assumed flow-matching velocity (`model_pred = noise - model_pred`), halved the spatial size so the trainer had to
area-downsample subject masks onto 2x2 Haar blocks (background pixels then leak into foreground gradient), and could not
take 5D video latents.

## What it computes

With `e = pred.float() - target.float()` (so velocity, epsilon and v-prediction all work, the target is whatever the
trainer already built) and a subject mask `m` (the `mask_multiplier` the trainer hands every loss, mean 1 per sample):

```
e_m   = e * sqrt(clamp(m, 0))                       # mask before the transform (wavelet_mask_pre_dwt: true)
C     = DWT_J(e_m)                                  # orthonormal J-level 2D Haar, per channel (and per frame)
C'    = sqrt(w_band(level, sigma)) * C              # per-subband weights, see below
loss  = norm * IDWT_J(C')^2                         # elementwise, in the input shape
```

* `sum(loss) == sum_k w_k * ||C_k||^2`: the weighted subband energy, by orthonormality. The elementwise map is what the
  rest of `calculate_loss` expects (timestep weights, loss multipliers, mean reductions all keep working).
* Every weight `1.0` gives `loss == e^2 * m` element for element. The code returns exactly that (no transform) when the
  configured weights are all `1.0`, so a "wavelet control" arm is bit-identical to `mse`, and the transform path agrees
  to float roundoff (~2e-7 relative in float32, ~1e-15 in float64; both tested).
* **Mask before the transform.** `sqrt(m)` on the residual means masked-out pixels (bg = 0) contribute zero energy to
  *every* subband and zero gradient flows back to them, however large their error (the tests put `1e4` spikes there).
  A mask multiplied after the transform (`wavelet_mask_pre_dwt: false`, or the legacy half-resolution loss with an
  area-downsampled mask) leaks background energy through every 2x2 / 4x4 Haar block that straddles the mask edge.
  The trainer combines the subject and model masks before the DWT, including I2V conditioned-frame masks in Wan and
  LTX-2. For `train_turbo`, the trainer prepares the subject mask at decoded image size before the transform.
  Prior divergence and D-OPSD bleed also honor the mask. Neutral D-OPSD applies the mask after calibrating the
  bleed term, matching MSE's reduction order.
* **Odd sizes.** Each 1D Haar step pairs elements `(2i, 2i+1)`; an odd trailing element is passed through unchanged into
  the low band. That is an orthogonal map, so `IDWT(DWT(x)) == x` and `||DWT(x)||^2 == ||x||^2` hold for every `(H, W)`
  (and every `T`), not only powers of two. The passthrough element sits in the low band although it is a raw sample; at
  the border of an odd-sized latent the weighting is therefore slightly approximate, the identities are not.
* **Band names.** `LH` = low-pass along H, high-pass along W (vertical edges). `HL` = high-pass along H, low-pass along W
  (horizontal edges). `HH` = both (corners, fine texture). Level 1 is the finest. At level `j` the boost above `1.0`
  decays as `w_j = 1 + (w - 1) * wavelet_level_decay^(j-1)`; `1.0` weights all levels alike, `0.0` boosts only the
  finest level. The coarsest `LL` gets `wavelet_ll_weight`.
* **Energy normalisation** (`wavelet_normalize_energy: true`). For an unmasked isotropic white-noise residual every coefficient
  has the same variance, so the expected loss is `sum_k w_k n_k / N` times the MSE (`n_k` coefficients in band `k`, `N`
  elements). The loss is divided by that factor (per sample, exact for the actual shape, odd sizes included), so boosting
  a band changes *where* the gradient goes, not the effective learning rate. The default boost `1 / 1.5 / 1.5 / 2.0` at
  two levels would otherwise scale the loss by about 1.6x.
* **Sigma gate** (`wavelet_hf_sigma_gate_power: p`). Every high-frequency boost is multiplied by `(1 - sigma)^p`, so at
  pure noise (`sigma -> 1`) the high-frequency weights return to 1.0. At low noise the full boost applies. The `LL`
  weight stays fixed. `sigma`
  is the per-sample noise level in `[0, 1]`. Flow matching divides by the declared timestep scale, typically 1000 in
  ai-toolkit or 1 for a normalized flow scheduler. DDPM-style schedulers (SDXL) use `sqrt(1 - alpha_bar_t)`. EDM-style
  schedulers use the corresponding entry in their `sigmas` table, clamped to the gate range. `null` disables the gate.
* **Video** (`wavelet_temporal_weight`). On a 5D `(B, C, T, H, W)` residual a one-level orthonormal Haar along `T`
  splits temporally low- and high-pass halves (odd `T` passes the last frame through); both get the spatial weighting and
  the high-pass half is additionally multiplied by `wavelet_temporal_weight` (gated like the other HF boosts). Flicker,
  i.e. frame-to-frame residual that is spatially flat, lands entirely in that half. Ignored for 4D input; `null` means
  frames are treated independently.
* Pure tensor arithmetic (`narrow` / `reshape` / `stack`), float32 accumulation (float64 if the inputs are), CPU or CUDA,
  traced by `torch.compile` as one graph (tested with the `aot_eager` backend, `fullgraph=True`).

## Configuration

```yaml
train:
  loss_type: weighted_wavelet
  wavelet_levels: 2                 # J >= 1; a 1x1 low band stops the recursion early
  wavelet_ll_weight: 1.0            # coarsest low band
  wavelet_lh_weight: 1.5            # low along H, high along W (vertical edges)
  wavelet_hl_weight: 1.5            # high along H, low along W (horizontal edges)
  wavelet_hh_weight: 2.0            # diagonal / texture
  wavelet_level_decay: 1.0          # boost above 1.0 decays by this factor per coarser level, in [0, 1]
  wavelet_temporal_weight: null     # video only: extra weight on the temporally high-pass half
  wavelet_normalize_energy: true    # keep a white-noise residual at the MSE scale
  wavelet_mask_pre_dwt: true        # sqrt(mask) before the transform (zero background leakage)
  wavelet_hf_sigma_gate_power: null # p in (1 - sigma)^p on the HF boosts; null = no gate
```

All ten keys are read on every `TrainConfig`, so `AITK_STRICT_CONFIG=1` accepts them. Weighted wavelet requires a
positive sum of spatial band weights, and the loss also checks that the bands present for the input shape have
positive total weight. The `source` and `unaugmented` loss targets and `training_extras` are incompatible because
they override the selected loss. Logged scalars while training:
`loss/wavelet_ll` and `loss/wavelet_hf` report the LL and detail RMS of the residual entering the transform.
`loss/wavelet_temporal_hf` reports temporal detail RMS when temporal weighting is enabled.

CPU parity checks against `725d735d` reproduced bit-identical losses and prediction gradients for `mse`, `mae`,
`pseudo_huber`, `band`, and legacy `wavelet`.

## Shootout pack

`scripts/generate_rl008_wavelet_configs.py` writes two families (MOSS-Image Base 1024, SDXL 1024) of four arms each,
parity-locked: the arms differ only in `train.loss_type` and `train.wavelet_*`.

| arm | setting | role |
|---|---|---|
| `arm0_mse` | `loss_type: mse` | baseline |
| `arm1_wavelet_parseval_control` | weights `1/1/1/1` | the same objective as `arm0`, bit for bit; any gap is harness noise |
| `arm2_wavelet_hf_boost` | `1 / 1.5 / 1.5 / 2.0`, 2 levels, energy-normalised, sqrt-mask pre-DWT | the frequency weighting under test |
| `arm3_wavelet_hf_sigma_gated` | `arm2` + `wavelet_hf_sigma_gate_power: 1.0` | boost released at high noise |

The tracked copy in `config/examples/rl008_wavelet_shootout/` uses relative placeholder paths. Regenerate with real roots:

```
python scripts/generate_rl008_wavelet_configs.py --out <run dir> --dataset-root <images+captions> --mask-root <masks> \
    --moss-model <MOSS-Image Base> --sdxl-model <sdxl.safetensors> --training-folder <out>
```

If `--mask-root` is omitted, masks default to the sibling `<dataset-root>_masks` directory. The image and mask roots
must be disjoint because the loader searches the image root recursively. Each dataset pins `num_workers: 0` and
`batch_load_threads: 1` so caption dropout and mask blur draw from the same RNG stream in every arm.

Every file written is read back through `get_config`, checked with `AITK_STRICT_CONFIG=1`, built into the typed config
classes, passed through `validate_configs`, and the family's parity lock is verified (`rl008_shootout_manifest.json`).
Judge the GPU runs on held-out reconstruction split by band (the bench's PSNR-by-band recipe) plus the usual samples;
the control arm bounds what the comparison can resolve.

## CPU bench and report

`python scripts/rl008_wavelet_cpu_bench.py` (CPU only; refuses a visible CUDA device without `--allow-gpu`) writes
`results.json` and a self-contained `report.html` with four parts: the transform identities over even/odd 4D/5D shapes,
a synthetic restoration bench (a conv base pretrained on smooth images, frozen, then LoRA adapters trained with each
loss on images carrying sharp edges and fine textures inside a bg = 0 subject mask, as a flow-matching velocity task;
held-out PSNR per band and noise level, several seeds, reported as the change against the MSE arm trained on the identical
data/noise stream), the background-leakage comparison (sqrt-mask pre-DWT vs post-DWT vs legacy half-res with an
area-downsampled mask), the sigma-gate curve, and the pack verification table. HF PSNR divides detail energy by the
number of detail coefficients whose Haar support intersects the subject, including coefficients over flat interiors.

Results of the committed run are summarised at the end of this file. It is a CPU toy to check the machinery; effect
sizes on real latents are what the shootout pack is for.

## Limits and notes

* The legacy `loss_type: wavelet` is left as it was (equal weights, half-res mask, flow-matching only) for parity. Use
  `weighted_wavelet` instead; with weights `1/1/1/1` it is what that arm was effectively training.
* The weighting is a fixed diagonal in the Haar basis. It does not know the clean-signal spectrum; `loss_type: band`
  (Laplacian bands weighted by the per-timestep SNR of the batch) remains the adaptive alternative, and the sigma gate
  here is the cheap, data-free version of the same idea.
* Haar is the only wavelet implemented (2-tap filters make odd-size passthrough exact and the transform cheap). Longer
  filters would need border handling that breaks exact Parseval on arbitrary sizes.
* The temporal transform is one level. Longer temporal structure (slow drift over many frames) stays in the low-pass half.
* Mask values above 1 are allowed (the trainer's normalised multipliers); negative values are clamped to 0 before the
  square root.

## CPU benchmark results (2026-12-07)

`docs/rl008/rl008_wavelet_cpu_report.html` (self-contained) and `docs/rl008/rl008_wavelet_cpu_results.json`.
3 seeds x 4 arms x 500 LoRA steps (rank 8), base pretrained 300 steps on smooth images, 64x64x4 images, batch 8,
32 held-out images, 283 s on a 20-thread desktop CPU, PyTorch 2.13, no CUDA device visible.

Held-out PSNR change against the MSE arm (dB, mean +- std of the per-seed difference), averaged over sigma 0.2 / 0.5 / 0.8:

| arm | low band (LL2) | detail bands (HF) | edge band | all pixels |
|---|---|---|---|---|
| Parseval control `1/1/1/1` | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 +- 0.00 | 0.00 +- 0.00 |
| HF boost `1/1.5/1.5/2.0` | -0.13 +- 0.03 | +0.21 +- 0.04 | +0.05 +- 0.06 | +0.12 +- 0.04 |
| HF boost, sigma-gated `p = 1` | -0.10 +- 0.03 | +0.12 +- 0.06 | +0.03 +- 0.02 | +0.07 +- 0.05 |

Per noise level, HF boost: sigma 0.2 detail +0.31 +- 0.13 / low -0.20 +- 0.15; sigma 0.5 detail +0.27 +- 0.10, edge
+0.21 +- 0.14, low -0.00 +- 0.03; sigma 0.8 detail +0.04 +- 0.01, all -0.06 +- 0.03. The gated arm at sigma 0.8 sits at
-0.01 +- 0.03 overall: the gate removes most of the high-noise cost and, in this toy, most of the gain with it.
Absolute PSNR of the MSE arm is 22.76 dB low, 29.91 dB detail, 26.37 dB edge, and 28.21 dB overall. The frozen base
without an adapter reaches 18.76, 26.84, 22.10, and 24.68 dB, respectively.

* The control arm matched the MSE arm to the last digit in every seed and band: the objective is bit-identical, so on
  an identical data stream the whole optimisation trajectory is too. That is the parity the shootout relies on.
* The boost trades about 0.1 dB in the low band for about 0.2 dB in the detail bands, consistently across the three
  seeds (std 0.03-0.06 dB). Small, synthetic, and no statement about real latents; the pack is the real test.
* Transform verification: 36 shape/level/dtype cases; worst Parseval relative error 2.2e-7; roundtrip max abs error
  7.2e-7 (float32) / 1.8e-15 (float64); neutral weights through the transform vs MSE 3.8e-7 relative (float32) /
  1.7e-15 (float64); the neutral fast path bit-identical in all 36.
* Leakage with +-1e4 spikes on 10 % of background pixels: sqrt-mask before the DWT, background share of loss 0,
  of gradient norm 0, foreground gradient change 0. Mask after the DWT: background share of loss 1.0, of gradient norm
  8.4e-2, foreground gradient 270x off its clean value. Legacy half-res loss with an area-downsampled mask: background
  share of loss 1.0, of gradient norm 1.0, max |grad| on a background pixel 4.8e4.
