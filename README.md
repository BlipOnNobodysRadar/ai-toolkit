# AI Toolkit (Blip's Fork)

A performance-, reliability-, and preference-training-focused fork of [ostris/ai-toolkit](https://github.com/ostris/ai-toolkit), regularly synced with upstream.

It keeps full upstream model support, Web UI workflows, and YAML config compatibility while adding **default-ON consumer-GPU training speedups**, **offline & interactive GUI Diffusion-DPO**, a **102-optimizer / 17-loss `training_extras` suite** (ported from `LoRA_Easy_Training_Scripts`), **non-blocking async checkpoint saves**, **automatic ComfyUI `use_scalar` export**, and fixes for several nasty silent training and resume bugs.

---

## What's Different From Upstream

### Measured Speedups (Single 24 GB RTX 4090, 350 W Power Cap)

| Workload | Measured Speed | Gain | Highlights |
| --- | --- | --- | --- |
| **Krea 2 Raw `1024²`** (`offload=0.40, bs=2, ga=2`) | **`6.08 s/step`** (Win FA2) / **`6.34 s/step`** (Linux cuDNN) | **`1.50×`** / **`1.44×`** | ConvRot8 fused Hadamard + INT8 bwd, coalesced 4-slot prefetch, regional `block_compile`, zero `flash-attn` needed on Linux |
| **MOSS-Image `1024²` DPO FP8** (`bs=2`) | **`10.01 s/step`** (`14.2 GiB` VRAM) | **`1.40×`** | Triton fused FP8 fwd+bwd, 42-block fullgraph compile; **`4.30×`** faster warm held-out DPO validation (`44.7 s → 10.4 s`) |
| **MOSS-Image `1024²` ExM FP8** (`bs=4`, `fp32_packed`) | **`4.29 s/step`** (`17.8 GiB` VRAM) | **`1.27×`** | Fused Triton `SimplifiedAdEMAMixExM` + async CPU moment write-back; `dynamic_fp8` at `offload=0` saves `~4.4 GiB` VRAM & `~13 GiB` RAM |
| **MiniMax-H3 Video Arm E3** (`blocks 6–49`) | **`2.56–2.68 s/step`** | **`1.25–1.30×`** | FA2 → cuDNN auto, fused QK norm/RoPE, regional `block_compile`, skips dead `adaln_proj` LoRA keys |
| **Rank-512 Periodic Save (External USB SSD)** | **`286.9 s → 5.0 s`** GPU stall | **`57.4×`** | Atomic background async saver (`AITK_ASYNC_SAVE=1`) + auto-folded `*-comfy.safetensors` |

> *Benchmark note:* The `1.25×–1.50×` training ratios above were measured on paired runs against an earlier already-accelerated fork baseline (which already included fused Triton ExM, regional `block_compile`, `fused_pointwise`, TF32, and cuDNN-first SDPA). Cumulative speedups over uncompiled upstream are larger.

---

### 1. Consumer-GPU Speedups (24 GB-Friendly, Default-ON)
Most proven speedups are **enabled by default** with clean env-var opt-outs rather than buried behind flags:
- **Frozen `dynamic_fp8` Training with Triton Fused FP8 Fwd + Bwd:** Cuts VRAM and host RAM on Ada/Hopper (`model.qtype: dynamic_fp8`) with custom Triton FP8 input-gradient kernels (`AITK_DYNAMIC_FP8_BWD_MODE=fp8`, default ON).
- **ConvRot8 INT8 Backward + Fused Hadamard:** Vendor INT8 backward + fused forward rotation for quantized Krea 2 Raw and MiniMax-H3 training (default ON).
- **Shared Regional `torch.compile` & Selective Checkpointing:** Compile repeating transformer blocks once (`model.block_compile: true` / `train.compile_blocks: true`) across MOSS-Image (42-block fullgraph), MiniMax-H3, and Krea 2 Raw, plus `train.checkpoint_every_n` to trade spare VRAM directly for speed.
- **Coalesced Offloading + 4-Slot Prefetch:** Packed Ostris H2D transfers with automatic 4-slot lookahead prefetch on large weights (`>= 4 MiB`), fused LoRA residual `addmm` (including `bs >= 2`), deferred step metric syncs, and TF32 (`train.allow_tf32: true`) all default ON.
- **Model-Specific Fast Paths & Native Linux cuDNN Parity:** Automatic FA2 → cuDNN attention selection (fast on Linux without needing `flash-attn`), fused QK norm/RoPE and pointwise epilogues (MOSS / H3 / Krea 2 Raw), ~22% faster MOSS batched CFG previews (`batched_cfg: true`), MiniMax-H3 Arm E3 preset (skips bypassed `adaln_proj` LoRA keys), and opt-in `model.activation_offloading`.

### 2. Non-Blocking Checkpoints & ComfyUI-Ready `use_scalar` Export
- **Crash-Safe Atomic Async Saver (`AITK_ASYNC_SAVE=1`, default ON):** Snapshots LoRA + optimizer state into RAM (bounded by available system/cgroup memory) and writes to disk atomically on a background worker so periodic saves barely pause the GPU (`286.9 s → 5.0 s` on a Rank-512 external-SSD save).
- **Automatic ComfyUI Folding for `use_scalar` LoRAs (`AITK_AUTO_FOLD_SCALAR=1`, default ON):** LoRAs trained with `network_kwargs.use_scalar: true` keep raw `.scalar` keys in the training checkpoint for exact resume, whereas ComfyUI silently ignores `.scalar` keys (`lora key not loaded`) and renders LoRAs ~5x-10x over-strength. This fork automatically emits a ready-to-load `*-comfy.safetensors` sibling with every `.scalar` folded into `lora_B`/`lora_up` (including splitting MOSS's fused `.proj.qkv.scalar` across `q`/`k`/`v`). Also available standalone via `python -m toolkit.lora_scalar_export <in.safetensors>`.

### 3. Diffusion-DPO & Interactive UI Sample Voting (MOSS-Image & Krea 2 Raw)
Full documentation: **[`docs/MOSS_DPO.md`](docs/MOSS_DPO.md)** · Example config: **[`config/examples/train_dpo_moss_image.yaml`](config/examples/train_dpo_moss_image.yaml)**
- **Interactive Ranked Sample Feedback (Web UI):** Enable **Periodic ranked sample feedback** on an ordinary MOSS-Image or Krea 2 Raw LoRA run, vote `A / B / Skip` on generated gallery pairs while training continues, and let delayed votes steer the live LoRA without restarting.
- **Offline Paired-Folder DPO + One-Click Export:** Train directly from matched `chosen/` and `rejected/` folders (`train.loss_type: dpo`, `datasets[].rejected_path`), or click **Export DPO ZIP** in the UI gallery to turn interactive votes into a reusable offline dataset.
- **Reference-Anchored DPO & Drift Telemetry:** Opt-in `train.dpo_anchor_weight` (reference-hinged positive chosen-drift penalty) and `train.dpo_sft_weight` stop bilateral error displacement / overshoot, backed by per-arm telemetry (`dpo/margin`, `dpo/accuracy`, `dpo/chosen_delta`, `dpo/rejected_delta`, `dpo/chosen_pos_drift`, `dpo/gain_gap`).
- **Native Held-Out Validation (`train.validation_config`):** Evaluates separate held-out datasets at fixed sigmas (`validation.jsonl`) without disturbing training RNG, with **`4.30×`** warm reference caching for DPO validation.

### 4. `training_extras`: 102 Optimizers, Advanced Losses, EDM2 & Timestep Curricula
Full guide: **[`training_extras/README.md`](training_extras/README.md)** (opt-in; exposed directly in the Web UI job form)
- **102 Custom Optimizers + Fused Triton `SimplifiedAdEMAMixExM`:** Ported from `LoRA_Easy_Training_Scripts` (`easy:SimplifiedAdEMAMixExM`, `easy:WarpAINO`, `easy:SCORN`, `easy:BilatMuon`, `easy:CAME`, `easy:Compass`, `easy:SOAP`, `easy:Adopt`, `easy:RACS`, etc.) plus custom fused Triton CUDA kernels and coalesced async CPU moment write-back for `SimplifiedAdEMAMixExM`.
- **RAWR & CAWR Schedulers:** `easy:RAWR` (`RexAnnealingWarmRestarts`) and `easy:CAWR` (`CosineAnnealingWarmRestarts`) with full versioned resume continuity.
- **17 Losses + 5 Auxiliary Objectives + Dynamic Weighting:** `log_cosh`, `pseudo_huber`, `soft_welsch`, `mse_pyramid_2d` (with 5D video path), plus LWD wavelet element weighting, token mining, focal frequency, anchor, high-frequency token, and patch topology losses with DWA / GradNorm dynamic reweighting.
- **Weighted Haar Wavelet Loss (`train.loss_type: weighted_wavelet`):** pure-PyTorch orthonormal multi-level Haar subband weighting of the residual (any prediction type, odd sizes, 5D video with an optional temporal band, sqrt-mask before the transform for zero background leakage, energy normalisation, sigma-gated HF boost); weights `1/1/1/1` reproduce MSE bit for bit. See `docs/RL008_WEIGHTED_WAVELET.md`.
- **EDM2 Dynamic Loss Weighting:** Trains its own small MLP with an independent `easy:SCORN` optimizer, keeps raw vs weighted losses distinct in logs, exports `edm2-weighting.csv` per checkpoint, and includes a curve plotter (`python -m training_extras.plot_edm`).
- **LoRA & Augmentation Controls:** **LoRA+** (`network.lora_plus_ratio`, `lora_plus_text_encoder_ratio`), `network.compute_dtype` (`bf16`/`fp16`), `network.respect_alpha`, multi-resolution pyramid noise (`multires_noise_iterations`, `multires_noise_discount`), input-perturbation noise (`ip_noise_gamma`), and per-load `datasets[].random_crop_percent`.
- **Flow-Matching Timestep Upgrades:** `logit_normal` (`mean`, `std`, `uniform`, `cutoff`), `shift_once` (fixes double-shifted low sigmas in legacy `shift`), inclusive balanced-sampler upper bound fix, and opt-in **Fizgig-style clean-share epoch curriculum** (`train.logit_normal_clean_schedule`, see [`docs/clean_share_curriculum.md`](docs/clean_share_curriculum.md)).

### 5. Critical Silent-Bug Fixes & Crash-Safe Exact Resume
- **Offload + Gradient Accumulation + Gradient Checkpointing Corruption Fix:** Upstream `layer_offloading` could silently accumulate half-copied gradient buffers on micro-batches after the first (normal-looking loss, washed-out samples) and broke fused optimizers like Automagic 3/4. Fixed with proper gradient-sync and layout rules.
- **Per-Sample Mask Normalization Fix:** Normalizes `latent_mask_multiplier` and `inverted_mask_prior` **per sample** instead of across the whole batch, preventing high-coverage masks (`0.6–1.0`) from stealing `3×–20×` gradient share from smaller masked subjects in mixed batches; also adds FP32 mask multiplication, opt-in `train.mask_resize_mode: area`, and fixes `loss_type: wavelet` silently dropping masks.
- **Exact Resume Without Step Replay (`train.reseed_per_step: true`, default ON):** Stops seeded resumes from replaying their opening steps/batches and records explicit `completed_steps` metadata.
- **RAWR Committed Checkpoint Pairs & Hard-Linked `optimizer.pt`:** Atomic alternating `.rawr-checkpoints/{a,b}` slots with SHA-256 verification preserve exact RAWR cycle state, pending accumulation gradients, and learnable SNR state; `optimizer.pt` is hard-linked to the active slot on NTFS/ext4 (saving ~7 GB and several minutes of duplicate writes per save). Details: **[`docs/RAWR_RESUME.md`](docs/RAWR_RESUME.md)**.
- **Job-Start Config Typo Catcher:** Warns immediately on unknown YAML config keys so typos never fail silently (set `AITK_STRICT_CONFIG=1` to fail fast).

### 6. Faster Downloads, Hardened Web UI & Manager Quality-of-Life
- **16-Connection Resumable `aria2c` Hugging Face Downloader (Default ON):** Automatically accelerates and resumes huge model downloads, with Windows `MAX_PATH` fallback (disable with `AITK_HF_DOWNLOADER=hf`).
- **Hardened Web UI & Process Safety ([`docs/STATE_MACHINES.md`](docs/STATE_MACHINES.md)):** Literal checkpoint pruning (filenames containing `[brackets]` can't accidentally cross-prune other jobs), exact save-root writer leases, loopback-only default with strictly opt-in W&B / HF Hub publishing, historical job recovery, and interactive dirty-tree handling in the AI Toolkit Manager.

---

### Quick Reference: Key Environment Toggles & Fork Docs

| Env Var | Default | Purpose |
| --- | --- | --- |
| `AITK_ASYNC_SAVE` | `1` (ON) | Background atomic checkpoint writes (`0` for synchronous saves) |
| `AITK_AUTO_FOLD_SCALAR` | `1` (ON) | Auto-emit ComfyUI-ready `*-comfy.safetensors` for `use_scalar` LoRAs |
| `AITK_DYNAMIC_FP8_BWD_MODE` | `fp8` | Triton FP8 backward for `dynamic_fp8` (`auto`, `fp8`, or `bf16`) |
| `AITK_CONVROT_INT8_BWD` | `1` (ON) | Vendor INT8 backward for ConvRot8 models (`0` to disable) |
| `AITK_OFFLOAD_PREFETCH` | `auto` | 4-slot lookahead prefetch for offloaded `>= 4 MiB` weights (`auto`/`1`/`0`) |
| `AITK_COALESCED_OSTRIS_H2D` | `1` (ON) | Coalesced packed H2D transfers for offloaded quantized weights |
| `AITK_LORA_FUSED_ADDMM` | `1` (ON) | Fused LoRA residual `addmm` fast path (`0` to disable) |
| `AITK_HF_DOWNLOADER` | `aria2` | Resumable 16-connection HF downloads (`hf` to fall back to `huggingface_hub`) |
| `AITK_STRICT_CONFIG` | `0` (warn) | Set `1` to turn unknown YAML config key warnings into hard errors |

**Deep-dive fork guides:** [`docs/MOSS_DPO.md`](docs/MOSS_DPO.md) · [`docs/RAWR_RESUME.md`](docs/RAWR_RESUME.md) · [`docs/clean_share_curriculum.md`](docs/clean_share_curriculum.md) · [`training_extras/README.md`](training_extras/README.md) · [`docs/STATE_MACHINES.md`](docs/STATE_MACHINES.md) · [`docs/LORA_GEOMETRY.md`](docs/LORA_GEOMETRY.md) (RL-003 orthogonal LoRA penalty + RL-010 microbatch soft AND-mask, both default off)

---

# Ostris AI Toolkit (Upstream Overview & Setup)

AI Toolkit is an easy to use all in one training suite for diffusion models, originally created by [Ostris](https://github.com/ostris/ai-toolkit). It supports the latest image, video, and audio models on consumer grade hardware via Web UI or CLI. Free and open source.



## Supported Models

### Image
- [black-forest-labs/FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) (FLUX.1)
- [black-forest-labs/FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) (FLUX.2)
- [black-forest-labs/FLUX.2-klein-base-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (FLUX.2-klein-base-4B)
- [black-forest-labs/FLUX.2-klein-base-9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) (FLUX.2-klein-base-9B)
- [black-forest-labs/flux-3-image-klein-base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) (FLUX.3 Image Klein)
- [ostris/Flex.1-alpha](https://huggingface.co/ostris/Flex.1-alpha) (Flex.1)
- [ostris/Flex.2-preview](https://huggingface.co/ostris/Flex.2-preview) (Flex.2)
- [lodestones/Chroma1-Base](https://huggingface.co/lodestones/Chroma1-Base) (Chroma)
- [Alpha-VLLM/Lumina-Image-2.0](https://huggingface.co/Alpha-VLLM/Lumina-Image-2.0) (Lumina2)
- [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) (Qwen-Image)
- [Qwen/Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512) (Qwen-Image-2512)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1)
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo)
- [HiDream-ai/HiDream-I1-Full](https://huggingface.co/HiDream-ai/HiDream-I1-Full) (HiDream I1)
- [OmniGen2/OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) (OmniGen2)
- [Tongyi-MAI/Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) (Z-Image Turbo)
- [Tongyi-MAI/Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image) (Z-Image)
- [ostris/Z-Image-De-Turbo](https://huggingface.co/ostris/Z-Image-De-Turbo) (Z-Image De-Turbo)
- [zhen-nan/L2P](https://huggingface.co/zhen-nan/L2P) (Z-Image L2P)
- [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) (SDXL)
- [stable-diffusion-v1-5/stable-diffusion-v1-5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (SD 1.5)
- [baidu/ERNIE-Image](https://huggingface.co/baidu/ERNIE-Image) (ERNIE-Image)
- [NucleusAI/Nucleus-Image](https://huggingface.co/NucleusAI/Nucleus-Image) (Nucleus-Image)
- [Boogu/Boogu-Image-0.1-Base](https://huggingface.co/Boogu/Boogu-Image-0.1-Base) (Boogu Image 0.1)
- [HiDream-ai/HiDream-O1-Image](https://huggingface.co/HiDream-ai/HiDream-O1-Image) (HiDream O1)
- [ideogram-ai/ideogram-4-fp8](https://huggingface.co/ideogram-ai/ideogram-4-fp8) (Ideogram 4 FP8)
- [Photoroom/prxpixel-t2i](https://huggingface.co/Photoroom/prxpixel-t2i) (PRXPixel)
- [speridlabs/iris-3b](https://huggingface.co/speridlabs/iris-3b) (Iris-3B)
- [circlestone-labs/Anima-Base-v1.0-Diffusers](https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers) (Anima)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo)
- [inclusionAI/Ming-Image-0.1-Design](https://huggingface.co/inclusionAI/Ming-Image-0.1-Design) (Ming-Image 0.1 Design)
- [microsoft/Mage-Flow-Base](https://huggingface.co/microsoft/Mage-Flow-Base) (Mage-Flow)
- [OpenMOSS-Team/MOSS-Image-SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) (MOSS-Image SFT, including [LoRA preference tuning with DPO](docs/MOSS_DPO.md))
- [OpenMOSS-Team/MOSS-Image-Base](https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base) (MOSS-Image Base)
- [briaai/Fibo-2.0-dev](https://huggingface.co/briaai/Fibo-2.0-dev) (Fibo 2.0 Dev)

### Instruction / Edit
- [black-forest-labs/FLUX.1-Kontext-dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) (FLUX.1-Kontext-dev)
- [Qwen/Qwen-Image-Edit](https://huggingface.co/Qwen/Qwen-Image-Edit) (Qwen-Image-Edit)
- [Qwen/Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) (Qwen-Image-Edit-2509)
- [Qwen/Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) (Qwen-Image-Edit-2511)
- [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (Qwen-Image-2.1) - one model for both; it edits when your dataset has control images
- [Qwen/Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) (Qwen-Image-2.1 Turbo) - same, with the 8-step turbo weights
- [HiDream-ai/HiDream-E1-1](https://huggingface.co/HiDream-ai/HiDream-E1-1) (HiDream E1)
- [Boogu/Boogu-Image-0.1-Edit](https://huggingface.co/Boogu/Boogu-Image-0.1-Edit) (Boogu Image Edit)
- [krea/Krea-2-Raw](https://huggingface.co/krea/Krea-2-Raw) (Krea 2 Edit Training)
- [krea/Krea-2-Turbo](https://huggingface.co/krea/Krea-2-Turbo) (Krea 2 Turbo Edit Training)
- [microsoft/Mage-Flow-Edit-Base](https://huggingface.co/microsoft/Mage-Flow-Edit-Base) (Mage-Flow Edit)
- [PrunaAI/P-H3-Image](https://huggingface.co/PrunaAI/P-H3-Image) (P-H3-Image) - text-to-image and editing with up to 8 reference images; it edits when your dataset has control images
- [MiniMaxAI/MiniMax-H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) (MiniMax-H3-Image) - text-to-image and editing with reference images; it edits when your dataset has control images

### Video
- [Wan-AI/Wan2.1-T2V-1.3B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) (Wan 2.1 1.3B)
- [Wan-AI/Wan2.1-I2V-14B-480P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P-Diffusers) (Wan 2.1 I2V 14B-480P)
- [Wan-AI/Wan2.1-I2V-14B-720P-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers) (Wan 2.1 I2V 14B-720P)
- [Wan-AI/Wan2.1-T2V-14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers) (Wan 2.1 14B)
- [Wan-AI/Wan2.2-T2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) (Wan 2.2 14B)
- [Wan-AI/Wan2.2-I2V-A14B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers) (Wan 2.2 I2V 14B)
- [Wan-AI/Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) (Wan 2.2 TI2V 5B)
- [Lightricks/LTX-2](https://huggingface.co/Lightricks/LTX-2) (LTX-2)
- [Lightricks/LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) (LTX-2.3)
- [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (LTX-2.5)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMaxAI/MiniMax-H3)
- [MiniMaxAI/MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (MiniMax-H3 Ref2V) - reference image to video

### Audio
- [ACE-Step/Ace-Step1.5](https://huggingface.co/ACE-Step/Ace-Step1.5) (Ace Step 1.5)
- [ACE-Step/acestep-v15-xl-base](https://huggingface.co/ACE-Step/acestep-v15-xl-base) (Ace Step 1.5 XL)
- [m-a-p/YuE2-3B](https://huggingface.co/m-a-p/YuE2-3B) (YuE2) - the official audio-to-token encoder is unreleased; training uses the community tokenizer by Kytra ([@sin_ceriously](https://x.com/sin_ceriously)), [Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4](https://huggingface.co/Mothersuperior/yue2-mothersuperior-realaudio-tokenizer-v4).

### LLM
- [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) (Qwen2.5-Omni)

### Experimental
- [lodestones/Zeta-Chroma](https://huggingface.co/lodestones/Zeta-Chroma) (Zeta Chroma)

## Installation

### Install with the AI Toolkit Manager (experimental)

The recommended way to install and run AI Toolkit is with the **AI Toolkit
Manager**, built into this repo. The manager detects your hardware and sets up
the right PyTorch build, creates the python environment, and grabs local copies
of Node.js and FFmpeg — everything stays inside the ai-toolkit folder, nothing
is installed system-wide. On every launch the manager checks for updates and
applies them. If tracked local changes block an update, it lists them and
lets you keep them, attempt a normal pull, or back them up in a local Git stash
before updating. Unattended launches keep local changes by default. It then starts the UI at
`http://localhost:8675`.

The manager is still **experimental** — please let me know if you have any
issues with it. The manual instructions below still work if you prefer them
or run into problems.

The only requirement is **git** (on Windows the manager can even fetch a
portable git for updates, but you need one installed to clone the repo first).

```bash
git clone https://github.com/BlipOnNobodysRadar/ai-toolkit.git
cd ai-toolkit
```

Then start the manager with the script for your platform:

Linux (x86_64 and ARM64, including DGX Spark / DGX OS):
```bash
chmod +x run_linux.sh
./run_linux.sh
```

MacOS (Apple Silicon, experimental):
```bash
chmod +x run_mac.zsh
./run_mac.zsh
```

Windows: double-click `run_windows.bat` (or run it from a terminal).

You can also use the manager directly from a terminal (handy on headless
servers):

```bash
python3 -m manager install   # first-time setup
python3 -m manager update    # pull updates + sync dependencies
python3 -m manager launch    # start the UI
python3 -m manager doctor    # diagnose problems
```

### Manual installation

Requirements:
- python >=3.10 (3.12 recommended)
- Nvidia GPU with enough ram to do what you need
- python venv
- git


Linux:
```bash
git clone https://github.com/BlipOnNobodysRadar/ai-toolkit.git
cd ai-toolkit
python3 -m venv venv
source venv/bin/activate
# install torch first
pip3 install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip3 install -r requirements.txt
# Optional: extra optimizers & EDM2 plotting for training_extras (do not reinstall Torch)
pip3 install -r requirements-training-extras.txt
```

These steps also work on ARM64 Linux, including DGX Spark / DGX OS.


Windows:

If you are having issues with Windows. I recommend using the easy install script at [https://github.com/Tavris1/AI-Toolkit-Easy-Install](https://github.com/Tavris1/AI-Toolkit-Easy-Install)

```bash
git clone https://github.com/BlipOnNobodysRadar/ai-toolkit.git
cd ai-toolkit
python -m venv venv
.\venv\Scripts\activate
pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
# Optional: extra optimizers & EDM2 plotting for training_extras (do not reinstall Torch)
pip install -r requirements-training-extras.txt
```


# AI Toolkit UI

<img src="https://ostris.com/wp-content/uploads/2025/02/toolkit-ui.jpg" alt="AI Toolkit UI" width="100%">

The UI starts, stops, and monitors training jobs. By default, an installation without a UI password listens on loopback. To serve another machine, set `AI_TOOLKIT_AUTH` and use HTTPS or an SSH tunnel. `AI_TOOLKIT_HOST` explicitly selects a listen address.

Training keeps progress, checkpoints, and job settings on your machine. Model and dependency downloads contact their providers. Model publishing, remote experiment tracking, and the Gradio public share link each require an explicit choice. Review the job configuration before enabling an external integration.

| Setting | Data shared when enabled |
| --- | --- |
| `logging.use_wandb` | Training metrics go to the configured W&B project. Add `logging.wandb_log_samples: true` to include sample images and prompts. |
| `save.push_to_hub` | Final model artifacts and their generated model card go to Hugging Face. New repositories are private by default. Set `save.hf_private: false` for a public repository. |
| `save.hf_upload_samples` | Includes final sample images and their prompts in an explicitly requested Hub publication. |
| `logging.save_config` | Writes a local config snapshot with inline credential fields filtered. This is separate from the job settings the UI needs to launch and resume. |

## Running the UI

Requirements:
- Node.js > 20

The UI does not need to be kept running for the jobs to run. It is only needed to start/stop/monitor jobs. The commands below
will install / update the UI and it's dependencies and start the UI. 

```bash
cd ui
npm run build_and_start
```

You can now access the UI at `http://localhost:8675` or `http://<your-ip>:8675` if you are running it on a server.

## Securing the UI

If you are hosting the UI on a cloud provider or any network that is not secure, I highly recommend securing it with an auth token. 
You can do this by setting the environment variable `AI_TOOLKIT_AUTH` to super secure password. This token will be required to access
the UI. You can set this when starting the UI like so:

```bash
# Linux
AI_TOOLKIT_AUTH=super_secure_password npm run build_and_start

# Windows
set AI_TOOLKIT_AUTH=super_secure_password && npm run build_and_start

# Windows Powershell
$env:AI_TOOLKIT_AUTH="super_secure_password"; npm run build_and_start
```

### Training
1. Copy the example config file located at `config/examples/train_lora_flux_24gb.yaml` (`config/examples/train_lora_flux_schnell_24gb.yaml` for schnell) to the `config` folder and rename it to `whatever_you_want.yml`
2. Edit the file following the comments in the file
3. Run the file like so `python run.py config/whatever_you_want.yml`

A folder with the name and the training folder from the config file will be created when you start. It will have all 
checkpoints and images in it. You can stop the training at any time using ctrl+c and when you resume, it will pick back up
from the last checkpoint.

IMPORTANT. If you press crtl+c while it is saving, it will likely corrupt that checkpoint. So wait until it is done saving

### Need help? (Upstream vs Fork)

For fork-specific features (DPO, `training_extras`, async saves, `use_scalar` auto-fold, speedups), check the fork docs linked at the top of this README or open an issue on this fork.

For general upstream AI Toolkit questions, you can [Join Ostris's Discord](https://discord.gg/VXmU2f5WEU). Please refrain from PMing Ostris directly for general support.

## Support Upstream: Ostris Cloud & Sponsors

You can use many cloud providers to rent GPUs. If you want to help support this project in the largest way possible, please consider using [Ostris Cloud](https://cloud.ostris.com). Ostris Cloud is owned and operated by me, Ostris, and every dollar earned goes directly back into funding the development of this project.

<a href="https://cloud.ostris.com" target="_blank"><img src="https://cloud.ostris.com/api/og" alt="Ostris Cloud" style="max-width:100%;width:600px;height:auto;"></a>


## Training in RunPod
If you would like to use Runpod, but have not signed up yet, please consider using [my Runpod affiliate link](https://runpod.io?ref=h0y9jyr2) to help support this project.


I maintain an official Runpod Pod template here which can be accessed [here](https://console.runpod.io/deploy?template=0fqzfjy6f3&ref=h0y9jyr2).

I have also created a short video showing how to get started using AI Toolkit with Runpod [here](https://youtu.be/HBNeS-F6Zz8).

## Training in Modal

Install and authenticate the Modal CLI from this Git checkout.

```sh
python -m pip install modal
modal setup
```

Copy a training config from `config/examples/modal/` and edit it locally. Set `folder_path` to `/root/ai-toolkit/datasets/your-dataset` and `training_folder` to `/root/ai-toolkit/modal_output` so your checkpoints and samples persist. Create the input volumes in your Modal workspace, then upload the selected config and dataset.

```sh
modal volume create ai-toolkit-configs
modal volume create ai-toolkit-datasets
modal volume put ai-toolkit-configs ./my-training.yaml /my-training.yaml
modal volume put ai-toolkit-datasets ./your-dataset /your-dataset
modal run run_modal.py --config-file-list-str=/root/ai-toolkit/config/my-training.yaml
```

The launcher sends tracked toolkit runtime code and its dependency manifests. Modal stores the files you upload to the input volumes and runs the job on an A100 with a two-hour timeout. For a gated model, create a Modal Secret containing `HF_TOKEN` and set `AITK_MODAL_HF_SECRET` to that secret’s name before launching. The secret is supplied to the training container.

```sh
modal volume ls flux-lora-models
modal volume get flux-lora-models my_first_flux_lora_v1
```

---

## Dataset Preparation

Datasets generally need to be a folder containing images and associated text files. Currently, the only supported
formats are jpg, jpeg, and png. Webp currently has issues. The text files should be named the same as the images
but with a `.txt` extension. For example `image2.jpg` and `image2.txt`. The text file should contain only the caption.
You can add the word `[trigger]` in the caption file and if you have `trigger_word` in your config, it will be automatically
replaced. 

Images are never upscaled but they are downscaled and placed in buckets for batching. **You do not need to crop/resize your images**.
The loader will automatically resize them and can handle varying aspect ratios. 


## Training Specific Layers

To train specific layers with LoRA, you can use the `only_if_contains` network kwargs. For instance, if you want to train only the 2 layers
used by The Last Ben, [mentioned in this post](https://x.com/__TheBen/status/1829554120270987740), you can adjust your
network kwargs like so:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks.7.proj_out"
            - "transformer.single_transformer_blocks.20.proj_out"
```

The naming conventions of the layers are in diffusers format, so checking the state dict of a model will reveal 
the suffix of the name of the layers you want to train. You can also use this method to only train specific groups of weights.
For instance to only train the `single_transformer` for FLUX.1, you can use the following:

```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          only_if_contains:
            - "transformer.single_transformer_blocks."
```

You can also exclude layers by their names by using `ignore_if_contains` network kwarg. So to exclude all the single transformer blocks,


```yaml
      network:
        type: "lora"
        linear: 128
        linear_alpha: 128
        network_kwargs:
          ignore_if_contains:
            - "transformer.single_transformer_blocks."
```

`ignore_if_contains` takes priority over `only_if_contains`. So if a weight is covered by both,
if will be ignored.

## LoKr Training

To learn more about LoKr, read more about it at [KohakuBlueleaf/LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS/blob/main/docs/Guidelines.md). To train a LoKr model, you can adjust the network type in the config file like so:

```yaml
      network:
        type: "lokr"
        lokr_full_rank: true
        lokr_factor: 8
```

Everything else should work the same including layer targeting.


## Support My Work

If you enjoy my projects or use them commercially, please consider sponsoring me. Every bit helps! 💖

<a href="https://ostris.com/support" target="_blank"><img src="https://ostris.com/wp-content/uploads/2025/05/support-banner2.png" alt="Support my work" style="max-width:100%;height:auto;"></a>

### Current Sponsors

All of these people / organizations are the ones who selflessly make this project possible. Thank you!!

<a href="https://ostris.com/support"><img src="https://ostris.com/sponsors.svg" alt="Sponsors" style="width:100%;height:auto;"></a>
