# Conquer Wave 2 · ExM GPU candidate

The candidate adds Triton dispatch to `SimplifiedAdEMAMixExM.step()` on supported NVIDIA CUDA tensors. CPU verification is complete. RTX 4090 speed, full-size CUDA parity and the 15.5 GiB ceiling await Neon's run. The incremental [bundle](output/runs/conquer2-exm/exm-triton.bundle) carries branch `antigravity/exm-bmm-triton` on `befe720f`. Its commit and checksum are in the [run index](output/runs/conquer2-exm/STATUS.md).

## What consumed the old step

| Measurement | Result |
|---|---|
| Archived 350 W MOSS, first five updates excluded | Foreach ExM averaged 1,170.3 ms inside the optimizer over 10 steps, median 1,112.5 ms. Scalar ExM averaged 1,291.2 ms. Foreach whole-training-step time was 5.634 s. |
| Archived parameter inventory | 328 active FP32 CUDA parameters on the first step. Its 84 grouped calls covered 205 tensors. The previous harness counted chunks on step one. Whole-slice dedicated memory peaked at 15,156 MiB (14.80 GiB). |
| CPU profile of `befe720f`, four alternating BF16 512 × 3072 factors, four threads, step two | Gradient preparation took 212.7 ms, including 188.1 ms in the two Newton–Schulz batches. The moment and weight update took 90.4 ms, including 55.6 ms in writeback. Twelve stochastic random-buffer calls took 50.1 ms. These timings are inclusive. |

MOSS enables StableSPAM and all six Newton–Schulz iterations. Wave 1 already batches same-shape 2D factors with three `bmm` calls per iteration plus a final projection dot. The CPU profile recorded 38 BMM calls and ten foreach calls in this four-factor example. The two full moment tensors are `exp_avg` and `exp_avg_sq`. The latter also holds the decaying AMSGrad maximum. StableSPAM adds three scalar histories per active tensor. The scalar ExM algorithm has no slow EMA or Kahan state.

For the requested synthetic 492-factor workload, the six matrix iterations alone amount to about 10.30 TFLOP per step, counting a multiply-add as two operations. Moving the two default BF16 host moments to CUDA and back requires 5.77 GiB of payload per step. Fusion addresses moment casts, sign masks, elementwise passes and stochastic writeback. The archived 1.199 s gap to the 4.435 s AdamW training run is a whole-step comparison across different optimizers and schedules. A GPU timeline is needed to apportion the 1.170 s among GEMMs, transfers and pointwise work. [Archived optimizer evidence](output/runs/conquer2-exm/baseline-gpu.json) · [CPU profile](output/runs/conquer2-exm/baseline-cpu-profile.txt)

## Kernel and checkpoint behavior

Small tensors fit both tensor-wide means and the entire update in one Triton program. Long cautious tensors use three streaming kernels. The first counts gradient/EMA sign agreement. The second updates both moments and emits the cautious count, numerator and pre-update denominator. The third applies the normalized, clipped weight update. Across these stages the packed gradient and first moment are read twice, the variance and weight once. Two small reductions combine tile counts. Each weight and moment is written at most once by the optimizer kernels. StableSPAM, GEMMs, host transfers and PyTorch random-word generation are additional work.

The kernels consume the final Newton–Schulz projection factor or RMS divisor directly. BF16 stochastic writes use PyTorch's original random-word order, including step-one RNG advancement with stationary weights. Large factors formerly excluded by the foreach byte budget retain their scalar normalization and can now use the fused update. Scratch for the update is scoped to one parameter, including one FP32 denominator row on split cautious updates. Execution options stay outside the optimizer checkpoint. `use_triton=False` selects Wave 1, and `foreach=False` selects the scalar reference. [Dispatch and normalization](training_extras/vendor/LoraEasyCustomOptimizer/ademamix.py) · [Kernels](training_extras/vendor/LoraEasyCustomOptimizer/exm_triton.py)

## Verification and GPU handoff

**97 CPU tests passed.** The physical Ada integration test was skipped with CUDA hidden. This includes the original 92 passes across four files, offline SM89 PTX/CUBIN compilation for FP32 and BF16 weights and moments, CPU fallback, and execution of the Triton code in its interpreter. The ten-step elementwise fixture reached maximum absolute differences of 2.38e-7 on FP32 tensors and zero on BF16 tensors. Mixed-orientation and oversized factors passed their parity checks. RAWR resumed after step five with pending gradients and restored RNG state through the interpreted fused path. Both 15-step MOSS YAMLs passed the trainer schema and matched apart from their output directory and `use_triton` setting. [Tests](tests/test_exm_triton.py) · [Test log](output/runs/conquer2-exm/tests-final.log) · [A/B config comparison](output/runs/conquer2-exm/schema-equivalence.txt)

Run from this worktree. Each live invocation acquires a yieldable GPU lease and checks that GPU 0 is already at 350 W.

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File testing/run_exm_triton_350w.ps1 -VerifyOnly
powershell -NoProfile -ExecutionPolicy RemoteSigned -File testing/run_exm_triton_350w.ps1
```

The first command checks all weights and moment/history tensors at each of ten steps on 492 rank-512 factors for both parameter dtypes. It checks the number of fused calls and CUDA RNG state, and times scalar ExM, foreach ExM, Triton ExM and fused AdamW separately. The second runs matching MOSS controls and writes `comparison.md`, per-arm `optimizer.json`, training logs and losses under `E:\ai_training\exm2-350w` on the volume labelled Shared. It checks whole-slice sampled dedicated VRAM against 15.5 GiB. A separate `-Trace` run writes named profiler ranges and a Chrome trace under `exm2-350w-trace`. Use the unprofiled run for speed. [CUDA parity and benchmark](testing/verify_exm_triton_cuda.py) · [350 W launcher](testing/run_exm_triton_350w.ps1)

Packaging uses worktree-local Git metadata because the checkout's normal Git directory belongs to the protected live installation. The tested sources are present in the worktree. The shared journal and channel were outside the writable scope. GPU validation and merge approval remain open.
