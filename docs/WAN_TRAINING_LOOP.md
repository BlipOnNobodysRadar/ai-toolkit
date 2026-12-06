# Wan 2.1 / 2.2 training block loop (RL-005, Dec 2026)

`toolkit/models/v2/diffusion_models/wan.py` runs its own block loop for training instead of diffusers' stock
`WanTransformer3DModel.forward`. Eager, it is the same sequence of ops (tests assert `torch.equal` on outputs and
every gradient against the stock forward), so nothing changes unless an option below is turned on. All Wan
architectures share it: `wan21`, `wan22_5b`, `wan22_14b`, `wan22_14b_i2v`.

| Option | Where | Default | What it does |
| --- | --- | --- | --- |
| `train.checkpoint_every_n` | train config | `1` | `N` checkpoints every Nth block, `"K/N"` K of every N (toolkit/checkpoint_schedule.py). Spend VRAM for speed when the clip fits. |
| `model.activation_offloading` | model config | `false` | Keep each checkpointed block's saved input in pinned CPU RAM between forward and backward (toolkit/memory_management/activation_offload.py). 14B: 0.39 MiB per token, about 5.2 GiB at 49 f/512², 8.4 GiB at 81 f/512². Costs the same amount of host RAM. Bit-exact. |
| `model.block_compile` (or `train.compile_blocks`) | model / train config | `false` | Regional `torch.compile` of each block body (toolkit/regional_compile.py). On `wan22_14b*` the dual wrapper now reports `transformer_1.blocks` / `transformer_2.blocks`, so the blocks are actually compiled (before Dec 2026 nothing was). Blocks that hold layer-offloaded Linears stay eager. Compatible with `activation_offloading`; whole-model `model.compile` without `block_compile` is refused with offloading. |
| `model.model_kwargs.fused_pointwise` | model config | `null` (on with CUDA + Triton) | The block's norm+modulate, gate+residual, affine cross-attention norm and qk-norm+RoPE chains run as compiled pointwise kernels (`emulate_precision_casts`), Linears and LoRA stay eager. Same convention and helper as Krea 2 / H3 / MOSS. Not bit-exact by construction (fp32 intermediates instead of per-op rounding); `false` restores the eager chains. Works under layer offloading and inside `block_compile`. |
| `AITK_WAN_ATTN_BACKEND` | environment | `auto` | Self-attention kernel: `auto`/`flash` = flash_attn 2 when installed and the GPU is Ampere+, else cuDNN-first SDPA; `cudnn`; `sdpa` (torch default order). Cross-attention (512 text keys) always uses diffusers' processor. |
| `AITK_ACT_OFFLOAD_STREAM` | environment | `auto` | `0` puts the offloader's copies on the compute stream (no overlap, same math). Default uses a side stream with events and double-buffered refills. |
| `AITK_WAN_STOCK_FORWARD` | environment | `0` | `1` routes the call to diffusers' stock forward (A/B runs, bisecting). |

Notes
- The first step with `fused_pointwise` or `block_compile` pays compile time; dynamic shapes are on, so bucketed
  video resolutions and frame counts recompile rarely.
- `activation_offloading` needs `train.gradient_checkpointing: true`; without checkpointing nothing is offloaded.
- The GPU acceptance harness for these options lives in
  `AntigravityCentral/runs/20261205-fable-sprint/bench_rl005_gpu.py`; the audit behind the design is
  `docs/RL005_UPSTREAM_AUDIT.md`.
