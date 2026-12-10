# RL-005 upstream audit: blissful-tuner / musubi-tuner Wan 2.2 and activation offloading vs `ai-toolkit` `bd7ffc08`

Claude Fable 5.1 (headless worker 2A), 5 Dec 2026, CPU only (`CUDA_VISIBLE_DEVICES=-1`, GPU 0 untouched).
Branch `fable/rl005-blissful-wan22` off `bd7ffc08`, in an isolated worktree.
Upstream read through `gh api` only, nothing cloned. The exact files read are saved under
`runs/20261205-fable-sprint/rl005_upstream_src/` (`blissful/` at `ebfef075`, pushed 2026-05-17, parent
`Sarania/blissful-tuner`; `musubi/` at `f8a1b037`, 2026-09-27). Line numbers below refer to those copies and to the
worktree at `bd7ffc08`. Tags: **[L]** checked in local code, **[O]** upstream author's code or docs, **[R]** the fork
maintainer's own report, **[E]** estimate (the Milestone 3 bench is how to check it).

## Bottom line

1. **`ai-toolkit` already has the RamTorch half and more**, and it is better than blissful's: 4-slot coalesced
   prefetch ring, int8/fp8 kernels, FP8 backward, regional `block_compile` with per-partition eager fallback, fused
   pointwise helpers and Triton epilogues, FA2-then-cuDNN attention policy, selective checkpointing, async saves
   (204 commits since the 26 Oct baseline `fe96911`). **None of the block-level wins reached Wan 2.2.** Wan runs
   diffusers' stock `WanTransformer3DModel.forward` and `WanTransformerBlock.forward` unchanged
   (`toolkit/models/v2/diffusion_models/wan.py:43` only adds loading, saving and a GEMM patchify).
2. **`block_compile` is a silent no-op on `wan22_14b` and `wan22_14b_i2v`.** The trained module is
   `DualWanTransformer3DModel`; `Wan21.get_transformer_block_names` returns `['blocks']` (`wan21.py:691`), the dual
   wrapper has no `blocks` attribute, so `compile_transformer_blocks` (`toolkit/regional_compile.py:109-117`) finds
   nothing and the trainer prints "No resident transformer blocks eligible for regional compilation" **[L]**.
3. **The old activation offloader never crashed on the GPU.** The 26 Oct smoke failed in the harness
   (`smoke_run.py`: `AttributeError: type object 'BaseSDTrainProcess' has no attribute 'BaseSDTrainProcess'`, in
   both the ON and OFF logs, `runs/act-offload/smoke-{on,off}.log:8`) before the model loaded. Its CUDA unit test ran
   once by accident and passed bit-identity with pinned buffers (`runs/act-offload/README.md`). What was wrong with it:
   a private-API ownership check that silently offloads nothing when the symbol is missing, both copies queued on the
   compute stream (no overlap), and a `ModelConfig` refusal of every `compile` setting although regional
   `block_compile` is compatible by construction (details in §3).
4. **"Comfy RoPE" and "compact/simple modulation" are already satisfied for Wan 2.2 14B** by diffusers' design:
   the rotary tables are real cos/sin float32 (`diffusers/models/embeddings.py:1172-1173`), and the 14B time
   embedding is `(B, 6, D)`, not per token (`transformer_wan.py`, `timestep_proj.unflatten(1, (6, -1))`). Blissful's
   Feb 2026 "wan 2.2 VRAM optimizations" commit (`528399f9`, "saves ~2.5GB+ of VRAM for 14B") fixes a per-token
   expansion that only musubi's own Wan implementation had **[O][L]**. Only the TI2V-5B per-token path still expands.
5. **What is actually worth porting for the local 24 GB Wan 2.2 recipe**, ranked in §4: a custom block loop with
   fused pointwise helpers (blissful's `--optimized_compile` mechanism, which gave the maintainer the "MAJOR" VRAM win on
   Linux **[R]**), the block-name fix so `block_compile` compiles Wan, activation offloading wired into that loop
   (−0.39 MiB/token on 14B: about −5.2 GiB at 49 f/512², −8.4 GiB at 81 f/512²), the FA2-then-cuDNN attention policy,
   and `checkpoint_every_n`. The 81-frame FPV clips are currently trained at 49 frames; the first three items are what
   makes 81 frames fit.

## 1. What `bd7ffc08` already has (do not duplicate)

| Win | Where | Reaches Wan 2.2? |
| --- | --- | --- |
| RamTorch-style layer offloading, 4-slot coalesced prefetch, pinned masters, Ostris int8/fp8 kernels, FP8 backward default (`97ff4c0b`) | `toolkit/memory_management/manager.py`, `manager_modules.py` | yes (`wan22_14b_model.py:341-348` attaches per transformer) |
| Regional `block_compile` with per-partition Inductor fallback to eager; blocks holding memory-managed Linears stay eager | `toolkit/regional_compile.py:72-128`; trainer `BaseSDTrainProcess.py:3493-3560` | **no**, see §2 G2 |
| Fused pointwise helpers (`torch.compile`d norm+modulate, gate+residual, SwiGLU, qk-norm+RoPE with `emulate_precision_casts`) and Triton epilogues | `krea2/src/mmdit.py:281-294`, `krea2/src/pointwise.py`, `minimax_h3/src/transformer.py:245-256`, `minimax_h3/src/fused_qk.py`, MOSS `src/transformer.py:102-120` | **no** |
| Attention policy: `flash_attn` 2.8.3 first, then cuDNN-first SDPA order, explicit `sdpa` | `krea2/src/mmdit.py:56-120` (`attention_policy`, `dense_attention`) | **no** (diffusers `dispatch_attention_fn`, torch default order) |
| Selective checkpointing `train.checkpoint_every_n` (`N` or `"K/N"`) | `toolkit/checkpoint_schedule.py`; H3 `transformer.py:~690`, Krea, MOSS | **no** (diffusers checkpoints every block; `hasattr(unet, 'checkpoint_every_n')` is false on the dual wrapper, `BaseSDTrainProcess.py:3025`) |
| Activation offloading prototype (H3 only, eager only) | `toolkit/memory_management/activation_offload.py`, `minimax_h3/src/transformer.py:~684-712`, `ModelConfig.activation_offloading` | **no** |
| Wan-specific: Conv3d patchify as a GEMM, fp32 modulation tables kept resident under offload, comfy single-file load/save, dual-DiT placement under the memory manager, ARA uint4 path | `wan.py:8-40,131-135`; `wan22_14b_model.py:139-166,303-348` | yes |
| H3 already complex-free RoPE, fp32 islands, VSA, token refiner checkpointing | `minimax_h3/src/transformer.py` | n/a |

## 2. Wan 2.2 gaps, code-anchored

**G1. No custom block loop.** `WanTransformer3DModel(DiffusersWanTransformer3DModel, OstrisModelMixin)` inherits
diffusers' forward (`.venv/.../transformer_wan.py`, class `WanTransformer3DModel.forward`): `rope` → patchify →
`condition_embedder` → `for block in self.blocks: self._gradient_checkpointing_func(block, ...)` → `norm_out` →
`proj_out`. Consequences: every block is checkpointed (no `checkpoint_every_n`), there is no place to stash block
inputs for activation offloading, and the block body is diffusers' eager chain **[L]**.

**G2. `block_compile` compiles nothing on `wan22_14b` / `wan22_14b_i2v`.** `self.sd.get_transformer_block_names()`
→ `Wan21.get_transformer_block_names` → `['blocks']` (`wan21.py:691`). `compile_transformer_blocks(inner_unet, ['blocks'])`
does `getattr(DualWanTransformer3DModel, 'blocks', None)` → `None` → skipped (`regional_compile.py:113-117`).
`quantize_()` has the same walk (`_mixin.py:960-970`) but runs per inner transformer, so quantization is unaffected.
Fix: the 14B wrapper returns `['transformer_1.blocks', 'transformer_2.blocks']` (dotted paths are already supported by
both walkers). The portfolio local configs (`E:\ai_training\portfolio-2026-12\configs\01c_*,03a_*`) use `quantize:
true, qtype: uint4|ARA, low_vram: true` and **no** `layer_offloading`, so no block carries `_layer_memory_manager` and
all 80 blocks are eligible once the names resolve **[L]**.

**G3. Eager block body: four full-width fp32 upcasts per block.** `WanTransformerBlock.forward`:
`norm1(hidden_states.float()) * (1 + scale_msa) + shift_msa).type_as(...)`, `(hidden_states.float() + attn_output *
gate_msa).type_as(...)`, `norm2(hidden_states.float()).type_as(...)`, `norm3(hidden_states.float()) * (1 + c_scale) +
c_shift`, `(hidden_states.float() + ff_output.float() * c_gate).type_as(...)`, with `FP32LayerNorm` upcasting again
inside. Each is 3 to 5 separate kernels with fp32 `(B, S, 5120)` temporaries, and under checkpoint recompute autograd
saves the fp32 LayerNorm input and the fp32 products. At 49 f/512² (13,312 tokens) one fp32 temporary is 273 MB, at
81 f/512² (21,504 tokens) 440 MB; several are alive at the backward peak **[L][E]**. This is exactly what blissful's
`--optimized_compile` fuses: `block._forward = torch.compile(block._forward, **compile_args)` with `get_modulation`
kept eager via `@torch.compiler.disable()` (`blissful/model.py:567-586,1044-1097`) **[O]**; the maintainer's Sep 2025 Linux
report of a "MAJOR improvement in VRAM management" from `--optimized_compile --rope_func comfy` **[R]** and Sarania's
"~10% faster, several GB less" **[O]** come from this. The fork's `fused_pointwise` machinery (`_pointwise` compiles
only the pointwise function, Linears stay eager, falls back to eager on CPU or inside a compiled region) is the
composable form: it works under layer offloading, where `block_compile` must leave managed blocks eager.

**G4. RoPE is already real-valued; the eager apply is still wasteful.** `WanRotaryPosEmbed` builds cos/sin via
`get_1d_rotary_pos_embed(use_real=True, repeat_interleave_real=True, freqs_dtype=float64)` and the result is cast
`.float()` (`embeddings.py:1172-1173`), so the complex64 `view_as_complex` graph breaks that `--rope_func comfy`
removes in musubi (`blissful/advanced_rope.py:19-24`) do not exist here. The eager `apply_rotary_emb` in
`WanAttnProcessor.__call__` allocates `torch.empty_like` and does two strided slice assignments (`out[..., 0::2] =`,
`out[..., 1::2] =`), i.e. 4 multiplies, 2 adds, 2 strided copies and CopySlices nodes per q and k per block. A fused
qk-norm+RoPE helper (as in H3 `_qk_norm_rope`) removes that; modest speed, small VRAM **[L]**.

**G5. Attention backend.** Diffusers' processor calls `dispatch_attention_fn(..., backend=None)` → native SDPA with
torch's default backend order. The fork's `attention_policy` prefers the installed `flash_attn` 2.8.3 and otherwise
puts cuDNN first; MOSS measured −9%/step from cuDNN-first (`da268871`) **[L]**. Self-attention is about 35% of block
FLOPs at 20k tokens (4·S²·d vs 2·S·params_per_block, both ~8 to 14 TFLOP) and runs three times per step **[E]**, so
the kernel choice matters more for Wan video than for images. Port: `AITK_WAN_ATTN_BACKEND` (auto|flash|cudnn|sdpa),
same helper, cross-attention (512 text keys) left on the stock path.

**G6. Compact / simple modulation: not applicable to 14B, applicable to 5B only.** For `timestep.ndim == 1` diffusers
computes `temb (B, D)` and `timestep_proj (B, 6, D)` once per sample and broadcasts in the block (`scale_shift_table +
temb.float()`, `(B, 6, D)`), which is what blissful's compact path produces (`[B, 1, 6, dim]`,
`blissful/model.py:1019-1041`). For the TI2V-5B path (`Wan225bModel._wan_expand_timesteps = True`,
`wan22_5b_model.py:86`) the per-token `(B, S)` timesteps run the time MLP on `B·S` rows and produce `(B, S, 6·3072)`
fp32: 1.5 GB at 20k tokens plus MLP temporaries **[L][E]**. Musubi's `--force_v2_1_time_embedding` and blissful's
`--simple_modulation` replace this with the 2.1 shape ("no effect on inference or training within the range that has
been confirmed", `musubi/wan.md:199`); blissful's compact path keeps exactness when timesteps are uniform. Deferred:
the portfolio trains 14B; noted as a 5B follow-up (compute per unique timestep, gather).

**G7. Dual-transformer switching.** `DualWanTransformer3DModel.forward` (`wan22_14b_model.py:131-166`) decides the
stage by `timestep.float().mean().item()` (one host sync per forward) and, under `low_vram` without layer offloading,
moves the whole inactive DiT to CPU and the active one back, then `torch.cuda.empty_cache()`. With
`switch_boundary_every: 10` that is one 7 to 8 GB uint4 round trip per 10 steps, well under 1% of step time; LoRA
weights are not swapped (the `todo` at line 150), which is fine (r32 LoRA is small and lives in the network). No
leak found by reading; under the memory manager both DiTs stream and no swap happens. Not a target **[L]**.

**G8. Not worth porting (unchanged from the 26 Oct report, re-checked against `ebfef075`):** per-layer RamTorch,
pinned block swap, `--fp8_scaled`/`--fp8_fast`/blockwise quant (the fork has FP8 backward and int8 forward already),
`--lower_precision_attention` (fp16 modulation; quality cost), `--split_attn` (batch>1 padding only), SageAttention
(no backward), NAG/CFG/previews, blissful's "Grokking"/extra loss types, `--mixed_precision_transformer`. Diffusers'
`fuse_qkv_projections` would save one GEMM launch per attention but breaks per-Linear LoRA targets and the layer
manager's per-Linear plan; skip.

**Blissful-only features that are already better here:** blissful disables compile around RamTorch streams
(`model.py:1050-1072`); the fork's `compile_block` refuses blocks with managed Linears up front
(`regional_compile.py:75-77`) and `_pointwise` compiles only the pointwise functions, so there is nothing to disable.

## 3. Activation offloading: root cause and the safe design

### 3.1 What the two upstream designs do

- **musubi / blissful `create_cpu_offloading_wrapper`** (`musubi/model_utils.py:226-248`, `blissful/model_utils.py:193-215`;
  wired in blissful `model.py:621-627`, musubi H3 `model.py:1050-1061`): the checkpointed function receives CPU
  inputs, `to_device` inside, returns `to_cpu(outputs)`. The non-reentrant checkpoint frame therefore holds CPU
  tensors. But the autograd graph now contains `.to("cpu")` / `.to(device)` nodes at every boundary, so **every
  boundary gradient `(B, S, D)` round-trips GPU → CPU → GPU in backward**, the host copies are pageable (`.to` with
  `non_blocking=True` to unpinned memory is synchronous), and the model output lands on CPU (musubi moves it back,
  `model.py:1064`). Three or more transfers per block, all stalling the compute stream and the weight prefetch ring.
- **ai-toolkit `ActivationOffloader` (da0c6b3e)**: after `checkpoint(block, x, ...)`, copy `x` to a pinned host buffer
  (`non_blocking`), `storage.resize_(0)` to free the GPU bytes, and `register_hook` on the block output; the hook
  `resize_(nbytes)` and refills through an alias with its own version counter right before that block's recompute.
  The tensor object the checkpoint frame holds never changes, so the math is bit-identical and **gradients never
  touch the CPU**: one D2H in forward, one H2D in backward, nothing else **[L]**.

### 3.2 Why the fork's design is right and what was wrong with the implementation

Why it works with `torch.utils.checkpoint(use_reentrant=False)`: the frame keeps the block's args in the
`recompute_fn` closure (same tensor object); the block's own saved tensors go through the checkpoint pack hook, which
stores only a holder and **does not retain the tensor**, so nothing else references `x`'s storage after the block's
forward; the tensor hook on the block output fires before `block_out.grad_fn` executes, and the recompute is
triggered inside that `grad_fn` when the first saved tensor is unpacked, so the refill is ordered before the first
read on the same stream **[L]** (torch 2.13.0+cu130 in the venv).

Defects in the shipped version:

1. **Ownership check on a private symbol.** `_owns_whole_storage` requires `torch._C._storage_Use_Count(storage) == 2`
   and returns `False` when the symbol is missing (`activation_offload.py:53-56`), so on a torch without it the flag
   silently does nothing. The symbol exists in 2.13 (checked), but the fallback must be structural (fresh tensor:
   `_base is None`, contiguous, offset 0, storage sized exactly, not sparse) with the use count as an extra guard
   when present, and the skipped count must be logged.
2. **No overlap.** Both copies are queued on the compute stream. The D2H serializes with the next block's kernels and
   the H2D serializes before the recompute: 2 × (S·D·2 B / ~25 GB/s) per block, about 0.65 s per step at 20k tokens on
   14B (~2 to 3%) **[E]**. A side stream with events (`side.wait_stream(compute)` before the copy, `x.record_stream(side)`
   before freeing, `compute.wait_event` before the recompute) overlaps the D2H with the next block's forward and the
   H2D with the previous block's recompute (double buffer: at most two refilled inputs alive).
3. **Arbitrary compile refusal.** `ModelConfig` raises for `activation_offloading` with any `compile`
   (`config_modules.py:883-886`). Regional `block_compile` is compatible by construction: `stash` runs in the eager
   loop between checkpoint calls, Dynamo guards do not include storage size, AOTAutograd's `CompiledFunction` saves its
   tensors through the same checkpoint pack hooks (the fork's `regional_compile.py:53-57` comment already relies on
   that contract), and the refilled input passes the same guards on recompute. Whole-model `compile` (no
   `block_compile`) is genuinely incompatible: Dynamo would trace `stash` and hit `untyped_storage().resize_`, a C
   function and a `register_hook` with mutable closure state. Keep the guard for that case only.
4. **Tests do not cover** a frozen prefix (blocks whose output does not require grad), an exception between forward
   and backward (host buffer lifetime), or a compiled block.

### 3.3 Sizes

| Model | Saved block input per token | 40/50 blocks | 49 f/512² (13,312 tok) | 81 f/512² (21,504 tok) | 124 f H3 512×288 (5,328 tok) | 240 f H3 (10,368 tok) |
| --- | --- | --- | --- | --- | --- | --- |
| Wan 2.2 14B (d=5120, bf16, 40 blocks) | 10 KiB × 40 = 0.39 MiB | 40 | **−5.2 GiB** | **−8.4 GiB** | | |
| MiniMax-H3 (d=5376, bf16, 50 blocks) | 0.51 MiB | 50 | | | −2.7 GiB | −5.2 GiB |

Token counts: Wan VAE 4× temporal, 8× spatial, patch (1, 2, 2): 49 f → 13 latent frames × 32 × 32; 81 f → 21 × 32 × 32;
at 832×480, 13 × 30 × 52 = 20,280. H3 from the 26 Oct report. Host RAM cost equals the saved VRAM (pinned).

## 4. Ranked candidates (real 24 GB RTX 4090 impact vs risk)

| # | Item | VRAM | s/step | Risk | Milestone 2 |
| --- | --- | --- | --- | --- | --- |
| P1 | Custom Wan block loop + block forward with `fused_pointwise` (norm+modulate, gate+residual, affine LN, qk-norm+RoPE), composable with layer offloading | −1 to −3 GiB transient peak at 13 to 21k tokens **[E]** | +5 to 10% **[E]** (Sarania ~10% **[O]**) | medium: compiled fp32 intermediates vs eager per-op rounding (same as H3/Krea/MOSS today; CUDA only, eager fallback bit-exact) | yes |
| P2 | Dotted block names for the dual 14B so `block_compile` compiles Wan | enables P1's compile | +15 to 30% without layer offloading (H3/Krea 1.17 to 1.34× precedent **[L]**) | low; first-step compile latency, recompiles per latent shape (bucketed video: few) | yes |
| P3 | Activation offloading upgraded (structural ownership, side-stream double buffer, compile-compatible) and wired into Wan and H3 | −0.39 MiB/token Wan, −0.51 H3: −5.2 GiB at 49 f, −8.4 GiB at 81 f | −1 to −3% (sync) to ~0 (async) **[E]** | medium: CUDA stream ordering (Astra review points in the brief) | yes, opt-in |
| P4 | Attention policy FA2 → cuDNN → SDPA for Wan self-attention | small | +5 to 15% at ≥13k tokens **[E]** | low to medium (FA2 determinism flag, Windows build) | yes, env-selectable, auto default like H3/Krea |
| P5 | `checkpoint_every_n` for Wan (comes with P1) | spend VRAM for speed when it fits | up to +15 to 25% at `"2/3"` **[L]** (H3 numbers) | low | yes |
| P6 | 5B compact time embedding (blissful `528399f9`) | −1.5 GiB on 5B only | +1 to 2% | low | defer (portfolio is 14B) |
| P7 | QKV projection fusion | 0 | +2 to 4% | medium (LoRA targets, layer manager) | no |
| P8 | Dual low_vram swap tuning, `.item()` sync removal | 0 | <1% | low | no |

Default policy: P1 pointwise fusion follows the H3/Krea/MOSS convention (`model_kwargs.fused_pointwise`, `None` =
on when CUDA and Triton are present, since it is not bit-exact by construction but has been the default for those
models since Nov); P2 and P5 are plain wiring; P3 and `block_compile` stay opt-in because they trade host RAM or
compile time for VRAM and speed.

## 5. Verification plan (CPU now, GPU in Milestone 3)

- CPU, strict `CUDA_VISIBLE_DEVICES=-1`: bit-identical forward and every gradient for the new Wan loop against
  `DiffusersWanTransformer3DModel.forward` on a tiny random Wan (T2V 16-ch and I2V 36-ch inputs, batch 1 and 2,
  `timestep.ndim` 1 and 2), with and without checkpointing, `checkpoint_every_n`, and activation offloading on/off;
  offloader identity on a generic block stack with a frozen prefix, gradient accumulation, `retain_graph`, an
  exception between forward and backward, and a regionally compiled block (real Dynamo/AOT with the existing
  `compile_fx_inner` stub, since Inductor's CPU backend needs `cl`, which is not on PATH here).
- GPU (Milestone 3 harness, 350 W, paired, deterministic): stock `bd7ffc08` vs this branch on
  `03_wan22_vfx_fpv_flythrough` T2V and I2V at 49 f and 81 f, and H3 124 f / 240 f, with `block_compile` and
  `activation_offloading` toggled: s/step, peak allocated/reserved, host RSS, step-1 loss and gradient norm parity.
