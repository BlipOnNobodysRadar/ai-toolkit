# Wan 2.1 / 2.2 training block loop (RL-005, Dec 2026)

`toolkit/models/v2/diffusion_models/wan.py` runs its own block loop for training instead of diffusers' stock
`WanTransformer3DModel.forward`. Eager, it is the same sequence of ops (tests assert `torch.equal` on outputs and
every gradient against an independent stock diffusers model loaded with the same weights), so nothing changes unless
an option below is turned on. All Wan architectures share it: `wan21`, `wan22_5b`, `wan22_14b`, `wan22_14b_i2v`.

| Option | Where | Default | What it does |
| --- | --- | --- | --- |
| `train.checkpoint_every_n` | train config | `1` | `N` checkpoints every Nth block, `"K/N"` K of every N (toolkit/checkpoint_schedule.py). Spend VRAM for speed when the clip fits. The selected blocks run through the function configured with `enable_gradient_checkpointing(fn)` (diffusers' default is non-reentrant `torch.utils.checkpoint`). |
| `model.activation_offloading` | model config | `false` | Keep each checkpointed block's saved input in pinned CPU RAM between forward and backward (toolkit/memory_management/activation_offload.py). 14B: 0.39 MiB per token, about 5.2 GiB at 49 f/512², 8.4 GiB at 81 f/512². Costs the same amount of host RAM. Bit-exact. The checkpoint callback, the block and every hook receive the real input; a saved-tensor pack hook scoped to the checkpoint call hands autograd a private tensor the offloader owns in place of its saved copy of that input, so nothing anyone can hold is ever uninitialised or resized: module hooks (on blocks, on submodules, one-shot, global), detached aliases, views, CUDA-Graph outputs and callbacks that keep `hidden_states` are all fine, and every checkpointed block is offloaded. Works with reentrant and non-reentrant checkpoint callbacks of diffusers' 5-argument shape (`checkpoint(module, ...)` or `checkpoint(module.forward, ...)`); a callback that checkpoints a clone or cast of the input stays exact but that block is not offloaded (the trainer log says how many); a callback that never replays is refused once, up front. |
| `model.block_compile` (or `train.compile_blocks`) | model / train config | `false` | Regional `torch.compile` of each block body (toolkit/regional_compile.py). On `wan22_14b*` the dual wrapper reports `transformer_1.blocks` / `transformer_2.blocks`, so the blocks are actually compiled (before Dec 2026 nothing was). Blocks that hold layer-offloaded Linears stay eager. Compatible with `activation_offloading`: the trainer then compiles without CUDA Graph capture (`triton.cudagraphs=False`, so `reduce-overhead` / `max-autotune` keep their fusion and autotuning but graph outputs stay on resizable storages); whole-model `model.compile` without `block_compile` is refused with offloading. |
| `model.model_kwargs.fused_pointwise` | model config | `null` (on with CUDA + Triton) | The block's norm+modulate, gate+residual, affine cross-attention norm and qk-norm+RoPE chains run as compiled pointwise kernels (`emulate_precision_casts`), Linears and LoRA stay eager. Same convention and helper as Krea 2 / H3 / MOSS. Not bit-exact by construction (fp32 intermediates instead of per-op rounding); `false` restores the eager chains. Works under layer offloading and inside `block_compile`. |
| `AITK_WAN_ATTN_BACKEND` | environment | `auto` | Self-attention kernel: `auto`/`flash` = flash_attn 2 when installed and the GPU is Ampere+, else cuDNN-first SDPA; `cudnn`; `sdpa` (torch default order). Lives in `WanTrainingAttnProcessor` on `attn1`; the block calls `attn1(...)` like the stock block, so forward hooks fire, and an explicitly installed processor, `set_attention_backend(...)` or a context-parallel plan routes through diffusers' own math. Cross-attention (512 text keys) always uses diffusers' processor. |
| `attention_kwargs={"scale": s}` | forward kwarg | `1.0` | PEFT adapter scale, diffusers' `@apply_lora_scale` semantics (applied once per forward, by keyword). Unlike the stock forward, the scale is re-applied to a block's adapters while gradient checkpointing replays it, so the recompute matches the forward. |
| `AITK_ACT_OFFLOAD_STREAM` | environment | `auto` | `0` puts the offloader's copies on the compute stream (no overlap, same math). Default uses a side stream with events and double-buffered refills. The stream is chosen at forward time and stored per stash; backward never re-reads the variable. |
| `AITK_WAN_STOCK_FORWARD` / `AITK_WAN_CUSTOM_LOOP` | environment | `0` / `1` | `AITK_WAN_STOCK_FORWARD=1` (or `AITK_WAN_CUSTOM_LOOP=0`) routes the call to diffusers' stock forward *and* the unpatched stock block body, including the backward replay of that forward (A/B runs, bisecting). Nothing is stashed on that route and nothing on the model is mutated (diffusers' forward runs on a view of the model whose checkpoint callback tags each block call with the route), so a hook may run another forward of the same model, on either route, in the middle of one. |

Notes
- Each block is a `WanTrainingTransformerBlock` (the diffusers block with its class swapped in place): same parameters,
  state dict keys and module tree; the training body is a class method, so `copy.deepcopy(model)` trains the copy's
  own blocks and regional compile wraps an ordinary bound method.
- LoRA discovery on `wan22_14b*`: the holder declares the dual wrapper's dotted block paths; `toolkit/lora_special.py`
  resolves them against the module the network is rooted at, so a single-stage run (`train_high_noise` or
  `train_low_noise` only) sees `blocks` and selects every block linear (before Dec 2026 it selected none).
- Fresh `qint8` / `qfloat8` loads of the two 14B DiTs pass the holder's `condition_embedder*` / `proj_out*`
  exclusions to each per-DiT load, so the modulation path and output projection stay in full precision.
- The first step with `fused_pointwise` or `block_compile` pays compile time; dynamic shapes are on, so bucketed
  video resolutions and frame counts recompile rarely.
- `activation_offloading` needs `train.gradient_checkpointing: true`; without checkpointing nothing is offloaded.
- The GPU acceptance harness for these options lives in
  `AntigravityCentral/runs/20261205-fable-sprint/bench_rl005_gpu.py`; the audit behind the design is
  `docs/RL005_UPSTREAM_AUDIT.md`; the Astra 6.2 findings these guards answer are in
  `AntigravityCentral/runs/20261205-fable-sprint/astra-rl005-review.md`.
