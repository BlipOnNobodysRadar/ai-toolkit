# H3 E3 and Krea 2 Raw compile review

CPU acceptance passed on Windows with PyTorch 2.13.0+cu130 and CUDA hidden. The 350 W speedup and VRAM fit remain unmeasured.

| Tiny training fixture | Resident blocks compiled | Full graphs after short, long, short | Eager partition fallbacks |
|---|---:|---|---:|
| H3 pruned, fused pointwise, BF16 LoRA | 6 of 16 | 2, 2, 2 | 0 |
| Krea Raw, broadcast key mask, BF16 LoRA | 4 of 16 | 2, 2, 2 | 0 |

The trainer installs a shared Dynamo backend after adapter attachment and placement. Blocks containing a paged layer stay eager. LoRA power-of-two eligibility is calculated when its multiplier or scale changes. The partition fallback keeps the same AOT saved-tensor contract during checkpoint replay. The Ostris offloader now records its slot-release event when non-reentrant checkpointing stops inside a quantized layer.

`train.checkpoint_every_n` keeps its integer stride. `2` selects blocks 0, 2, 4 and `3` selects 0, 3, 6. A quoted `"2/3"` selects 0, 2, 3, 5 in the first six blocks. Krea already accepted the integer setting. Its reference K/V capture and reuse are now preserved with selective checkpointing. MOSS uses the same schedule parser because it consumes the same training option.

## Verification

- **107 passed, 3 hardware-only tests skipped** across the new suite, both Wave 2 suites, LoRA fast forwards, activation offload and MOSS SDPA. The final run used native CPU Inductor for the two model integration tests. Both checked outputs and input, parameter and adapter gradients against full eager checkpointing. The imported ConvRot8 STE ran separately with CPU integer matmul and AOT autograd. [Test log](release-tests.log)
- The offload regression uses real checkpoint early-stop with CPU storage and simulated CUDA events. Allocator lifetime, stream overlap, Triton kernels and peak device memory still require hardware. Uncheckpointed ConvRot STE calls can retain staged weight codes for backward as well as activations.
- **10 configs** passed the toolkit schemas on CPU. Each variant matched its family control outside the schedule, paging percentage, compile switches and output folder. [Dry run](schema-final.log) · [Config comparison](config-comparison.log)

## 350 W benchmark

Run the launcher from the worktree root on this host.

```powershell
powershell -NoProfile -ExecutionPolicy RemoteSigned -File .\output\runs\conquer2-compile\run-350w.ps1
```

Append `-DryRun` for CPU config validation. The live launcher takes a yieldable GPU lease, verifies the existing 350 W cap and uses a fresh run under `E:\ai_training\compile-350w` on Shared. It uses the Wave 3 harness at `runs/20261201-opt-sprint/bench` and its archived Beans recipes. Override the harness location with `AITK_WAVE3_BENCH` if relocated.

Each family has a matched baseline, strides 2 and 3, and full-graph regional compile. H3 also tests two-of-three coverage and Krea tests stride 2 at 65% offload. Compare steady-state seconds/step, sampled device VRAM, startup/warmup and paired loss MAE in `comparison.md` and `results.json`. Per-arm `telemetry.json` gives observed graphs by step, block registration and allocator peaks. Check `train.log` for a failed arm. Ctrl+C stops the foreground runner.

## Handoff

`h3-krea-compile.bundle` is incremental from `befe720f` and exports `refs/heads/antigravity/h3-krea-compile`. Export used private Git metadata to keep the live install and its shared refs untouched. The linked worktree contains the edits at the original base. Review precedes merge. Shared journaling is outside this workspace's write boundary.

### Earlier runs

- Pytest's default temp directory denied access. A fresh worktree-local base temp fixed it.
- The six-block quantization fixture had too few resident blocks to test cross-block reuse. The final fixture applies the model exclusions and uses 16 blocks.
- The first graph assertion expected one graph. Both models captured two on the first shape. The regression checks that changing length and returning adds none.
- Windows PowerShell's default policy blocked the launcher. The process-local RemoteSigned invocation above passed.
- The BF16 LoRA fixture exposed the scalar eligibility graph break in both models. [Reproduction](native-e3.log)
- The early-stop fixture observed only one release for two staged forwards before the cleanup fix. [Reproduction](offload-before.log)
