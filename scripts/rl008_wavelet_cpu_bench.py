"""RL-008 CPU bench: does weighting Haar subbands of the residual change what a LoRA adapter learns?

Everything runs on the CPU with plain PyTorch (the script refuses a visible CUDA device unless --allow-gpu). Four parts:

1. Transform verification: roundtrip IDWT(DWT(x)) == x and Parseval ||DWT(x)||^2 == ||x||^2 on even/odd 4D/5D shapes,
   levels 1..3, float32/float64; the neutral-weights == MSE identity (fast path bit-exact, transform path roundoff).
2. Synthetic restoration benchmark: a small conv "base model" is pretrained on smooth images only, then frozen; LoRA
   adapters on its convs are trained with each loss on images that carry sharp edges and fine textures inside a bg=0
   subject mask, as a flow-matching velocity task (x_t = (1 - s) x0 + s eps, predict eps - x0, s ~ U). Held-out
   PSNR is measured inside the mask on the low band (level-2 LL), the detail bands (all HF coefficients), an edge band
   and overall, at three noise levels, over several seeds. Arms: mse, weighted_wavelet neutral (Parseval control),
   HF boost 1/1.5/1.5/2.0, and the same boost sigma-gated.
3. Background leakage: with 1e4 spikes in masked-out background pixels, the fraction of loss and of gradient that
   reaches the foreground / background for sqrt(mask)-before-DWT (RL-008), mask-after-DWT, and the legacy half-res loss
   with an area-downsampled mask.
4. The shootout YAML pack verification table (scripts/generate_rl008_wavelet_configs.py).

Writes results.json and a self-contained report.html (inline SVG, no external assets) into --out.

    python scripts/rl008_wavelet_cpu_bench.py                       # ~2-4 min on a desktop CPU
    python scripts/rl008_wavelet_cpu_bench.py --quick --out /tmp/x  # smoke run, seconds
"""
import argparse
import html
import json
import math
import os
import platform
import sys
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from toolkit.util.wavelet_loss import haar2d_forward, haar2d_inverse, hf_gate_from_sigma, weighted_wavelet_loss  # noqa: E402

ARMS = [
    ("mse", dict()),
    ("wavelet_parseval_control", dict(ll=1.0, lh=1.0, hl=1.0, hh=1.0, gate=None)),
    ("wavelet_hf_boost", dict(ll=1.0, lh=1.5, hl=1.5, hh=2.0, gate=None)),
    ("wavelet_hf_sigma_gated", dict(ll=1.0, lh=1.5, hl=1.5, hh=2.0, gate=1.0)),
]
ARM_LABELS = {"mse": "MSE", "wavelet_parseval_control": "Wavelet 1/1/1/1 (control)",
              "wavelet_hf_boost": "Wavelet HF boost 1/1.5/1.5/2", "wavelet_hf_sigma_gated": "HF boost, sigma-gated"}
EVAL_SIGMAS = (0.2, 0.5, 0.8)
BANDS = ("low", "high", "edge", "all")
BAND_LABELS = {"low": "Low band (LL2)", "high": "Detail bands (HF)", "edge": "Edge band", "all": "All pixels"}


# --------------------------------------------------------------------------------------------------------------------
# synthetic data
# --------------------------------------------------------------------------------------------------------------------

def _grid(size: int):
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, size), torch.linspace(-1, 1, size), indexing="ij")
    return ys, xs


def smooth_images(n: int, size: int, channels: int, gen: torch.Generator) -> torch.Tensor:
    """Low-frequency content only: random Gaussian blobs plus a linear gradient per channel."""
    ys, xs = _grid(size)
    out = torch.zeros(n, channels, size, size)
    for i in range(n):
        for c in range(channels):
            img = torch.zeros(size, size)
            for _ in range(3):
                cy, cx = (torch.rand(2, generator=gen) * 1.6 - 0.8).tolist()
                sy, sx = (torch.rand(2, generator=gen) * 0.5 + 0.25).tolist()
                amp = (torch.rand(1, generator=gen).item() * 2 - 1)
                img = img + amp * torch.exp(-(((ys - cy) / sy) ** 2 + ((xs - cx) / sx) ** 2))
            g = torch.rand(2, generator=gen) * 2 - 1
            img = img + 0.5 * (g[0] * xs + g[1] * ys)
            out[i, c] = img
    return out


def subject_images(n: int, size: int, channels: int, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor]:
    """Smooth base + sharp edges (axis-aligned and rotated rectangles) + fine textures (gratings, 2px checkerboard)
    inside an elliptical subject; background set to 0. Returns (images, mask) with mask in {0, 1}, shape (n, 1, H, W)."""
    ys, xs = _grid(size)
    base = smooth_images(n, size, channels, gen)
    imgs = torch.zeros_like(base)
    masks = torch.zeros(n, 1, size, size)
    for i in range(n):
        cy, cx = (torch.rand(2, generator=gen) * 0.5 - 0.25).tolist()
        ry, rx = (torch.rand(2, generator=gen) * 0.3 + 0.5).tolist()
        subject = (((ys - cy) / ry) ** 2 + ((xs - cx) / rx) ** 2) <= 1.0
        img = base[i].clone()
        for _ in range(3):  # rectangles: edges, two of them rotated so the diagonal (HH) band is exercised
            theta = torch.rand(1, generator=gen).item() * math.pi
            cyr, cxr = (torch.rand(2, generator=gen) * 1.2 - 0.6).tolist()
            hy, hx = (torch.rand(2, generator=gen) * 0.3 + 0.1).tolist()
            u = (xs - cxr) * math.cos(theta) + (ys - cyr) * math.sin(theta)
            v = -(xs - cxr) * math.sin(theta) + (ys - cyr) * math.cos(theta)
            rect = (u.abs() <= hx) & (v.abs() <= hy)
            amp = torch.rand(channels, generator=gen) * 2 - 1
            img = img + rect.float().unsqueeze(0) * amp.view(-1, 1, 1)
        # grating texture in an ellipse, period 3-6 px
        tcy, tcx = (torch.rand(2, generator=gen) * 1.0 - 0.5).tolist()
        tr = torch.rand(1, generator=gen).item() * 0.2 + 0.2
        tex_region = (((ys - tcy) / tr) ** 2 + ((xs - tcx) / tr) ** 2) <= 1.0
        period = torch.rand(1, generator=gen).item() * 3 + 3
        theta = torch.rand(1, generator=gen).item() * math.pi
        pix = torch.arange(size).float()
        py, px = torch.meshgrid(pix, pix, indexing="ij")
        grating = torch.sin(2 * math.pi * (px * math.cos(theta) + py * math.sin(theta)) / period)
        img = img + 0.6 * tex_region.float().unsqueeze(0) * grating.unsqueeze(0)
        # 2px checkerboard patch
        ccy, ccx = (torch.rand(2, generator=gen) * 1.0 - 0.5).tolist()
        cr = torch.rand(1, generator=gen).item() * 0.15 + 0.12
        check_region = (((ys - ccy) / cr) ** 2 + ((xs - ccx) / cr) ** 2) <= 1.0
        checker = (((py // 2) + (px // 2)) % 2 * 2 - 1).float()
        img = img + 0.5 * check_region.float().unsqueeze(0) * checker.unsqueeze(0)
        m = subject.float().unsqueeze(0)
        img = img * m
        fg = img[:, subject]
        img = (img - fg.mean()) / (fg.std() + 1e-6) * m  # unit variance inside the subject, exactly 0 outside
        imgs[i] = img
        masks[i] = m
    return imgs, masks


def edge_band(x0: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Pixels within 1 px of a strong gradient of the clean image, inside the mask: (n, 1, H, W) in {0, 1}."""
    gy = x0[..., 1:, :] - x0[..., :-1, :]
    gx = x0[..., :, 1:] - x0[..., :, :-1]
    mag = torch.zeros_like(x0)
    mag[..., 1:, :] += gy.abs()
    mag[..., :, 1:] += gx.abs()
    mag = mag.mean(1, keepdim=True)
    thr = mag[mask > 0].flatten().quantile(0.8)
    edges = (mag > thr).float()
    edges = F.max_pool2d(edges, 3, stride=1, padding=1)
    return edges * mask


# --------------------------------------------------------------------------------------------------------------------
# model: frozen conv base + LoRA adapters
# --------------------------------------------------------------------------------------------------------------------

class LoRAConv(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 3, rank: int = 8):
        super().__init__()
        self.base = nn.Conv2d(cin, cout, k, padding=k // 2)
        self.rank = rank
        self.lora_a = nn.Parameter(torch.zeros(rank, cin * k * k))
        self.lora_b = nn.Parameter(torch.zeros(cout, rank))
        self.lora_on = False

    def enable_lora(self, gen: torch.Generator):
        for p in self.base.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            self.lora_a.copy_(torch.randn(self.lora_a.shape, generator=gen) / math.sqrt(self.lora_a.shape[1]))
            self.lora_b.zero_()
        self.lora_on = True

    def forward(self, x):
        w = self.base.weight
        if self.lora_on:
            w = w + (self.lora_b @ self.lora_a).view_as(w)
        return F.conv2d(x, w, self.base.bias, padding=self.base.padding)


class Denoiser(nn.Module):
    def __init__(self, channels: int, hidden: int = 32, rank: int = 8):
        super().__init__()
        self.c1 = LoRAConv(channels + 1, hidden, rank=rank)
        self.c2 = LoRAConv(hidden, hidden, rank=rank)
        self.c3 = LoRAConv(hidden, hidden, rank=rank)
        self.c4 = LoRAConv(hidden, channels, rank=rank)

    def forward(self, x_t, sigma):
        s = sigma.view(-1, 1, 1, 1).expand(-1, 1, *x_t.shape[-2:])
        h = torch.cat([x_t, s], 1)
        h = F.gelu(self.c1(h))
        h = F.gelu(self.c2(h)) + h
        h = F.gelu(self.c3(h)) + h
        return self.c4(h)

    def enable_lora(self, gen):
        for m in (self.c1, self.c2, self.c3, self.c4):
            m.enable_lora(gen)

    def lora_parameters(self):
        return [p for n, p in self.named_parameters() if "lora_" in n]


def noise_batch(x0: torch.Tensor, gen: torch.Generator, sigma: torch.Tensor = None):
    n = x0.shape[0]
    if sigma is None:
        sigma = torch.rand(n, generator=gen) * 0.96 + 0.02
    eps = torch.randn(x0.shape, generator=gen)
    x_t = (1 - sigma.view(-1, 1, 1, 1)) * x0 + sigma.view(-1, 1, 1, 1) * eps
    return x_t, sigma, eps - x0  # flow-matching velocity target


def pretrain_base(model: Denoiser, size: int, channels: int, steps: int, batch: int, gen: torch.Generator):
    """Smooth-only pretraining: the base learns to denoise low-frequency content, nothing sharp."""
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(steps):
        x0 = smooth_images(batch, size, channels, gen)
        x_t, sigma, v = noise_batch(x0, gen)
        loss = F.mse_loss(model(x_t, sigma), v)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return float(loss.item())


def arm_loss(name: str, spec: dict, v_pred, v, mask_norm, sigma):
    if name == "mse":
        return (F.mse_loss(v_pred, v, reduction="none") * mask_norm).mean()
    loss = weighted_wavelet_loss(v_pred, v, levels=2, ll_weight=spec["ll"], lh_weight=spec["lh"], hl_weight=spec["hl"],
                                 hh_weight=spec["hh"], mask=mask_norm, mask_pre_dwt=True, sigma=sigma,
                                 hf_sigma_gate=spec["gate"], normalize_energy=True)
    return loss.mean()


def psnr(mse: float, peak: float) -> float:
    return 10.0 * math.log10(peak * peak / max(mse, 1e-12))


def haar_support_counts(mask: torch.Tensor, levels: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Count LL and detail coefficients whose Haar support intersects the subject."""
    support = (mask > 0).float()
    detail_count = support.new_zeros((), dtype=torch.long)
    for _ in range(levels):
        height, width = support.shape[-2:]
        if height == width == 1:
            break
        support = F.max_pool2d(support, kernel_size=2, stride=2, ceil_mode=True)
        # Odd trailing rows and columns pass through only into the low band on their axis.
        detail_count += support[..., :, :width // 2].sum(dtype=torch.long)
        detail_count += support[..., :height // 2, :].sum(dtype=torch.long)
        detail_count += support[..., :height // 2, :width // 2].sum(dtype=torch.long)
    return support.sum(dtype=torch.long), detail_count


@torch.no_grad()
def evaluate(model: Denoiser, x0: torch.Tensor, mask: torch.Tensor, edges: torch.Tensor, eval_gen_seed: int
             ) -> Dict[str, Dict[str, float]]:
    """PSNR inside the subject mask per band and noise level. peak = range of the clean subject pixels."""
    peak = float((x0[mask.expand_as(x0) > 0].max() - x0[mask.expand_as(x0) > 0].min()).item())
    m = mask.expand_as(x0)
    low_n, hf_n = haar_support_counts(m, 2)
    out = {}
    for s in EVAL_SIGMAS:
        gen = torch.Generator().manual_seed(eval_gen_seed)
        sigma = torch.full((x0.shape[0],), s)
        x_t, sigma, _ = noise_batch(x0, gen, sigma)
        v_hat = model(x_t, sigma)
        x0_hat = x_t - sigma.view(-1, 1, 1, 1) * v_hat
        err = (x0_hat - x0) * mask
        all_mse = (err.pow(2).sum() / m.sum()).item()
        c = haar2d_forward(err, 2)
        low_mse = (c.ll.pow(2).sum() / low_n.clamp_min(1)).item()
        hf_sum = sum(t.pow(2).sum() for d in c.details for t in d)
        high_mse = (hf_sum / hf_n.clamp_min(1)).item()
        e = edges.expand_as(err)
        edge_mse = ((err * e).pow(2).sum() / e.sum().clamp_min(1)).item()
        out[f"{s:.1f}"] = {"low": psnr(low_mse, peak), "high": psnr(high_mse, peak), "edge": psnr(edge_mse, peak),
                           "all": psnr(all_mse, peak)}
    mean = {b: sum(out[k][b] for k in out) / len(out) for b in BANDS}
    out["mean"] = mean
    return out


def run_restoration(args) -> Dict[str, object]:
    size, channels = args.size, args.channels
    results = {"arms": {name: [] for name, _ in ARMS}, "seeds": list(range(args.seeds)), "steps": args.steps,
               "pretrain_steps": args.pretrain_steps, "size": size, "channels": channels, "batch": args.batch,
               "eval_images": args.eval_images, "lora_rank": args.rank}
    t0 = time.time()
    for seed in range(args.seeds):
        gen = torch.Generator().manual_seed(1000 + seed)
        base = Denoiser(channels, hidden=args.hidden, rank=args.rank)
        torch.manual_seed(1000 + seed)
        base = Denoiser(channels, hidden=args.hidden, rank=args.rank)
        pre_loss = pretrain_base(base, size, channels, args.pretrain_steps, args.batch, gen)
        base_state = {k: v.clone() for k, v in base.state_dict().items()}
        x0_eval, mask_eval = subject_images(args.eval_images, size, channels, torch.Generator().manual_seed(5000 + seed))
        edges_eval = edge_band(x0_eval, mask_eval)
        base.enable_lora(torch.Generator().manual_seed(7000 + seed))
        baseline = evaluate(base, x0_eval, mask_eval, edges_eval, 9000 + seed)
        results.setdefault("baseline_no_lora", []).append({"seed": seed, "pretrain_loss": pre_loss, **baseline})
        # the same training stream (images, noise, sigmas) for every arm: the loss is the only difference
        for name, spec in ARMS:
            model = Denoiser(channels, hidden=args.hidden, rank=args.rank)
            model.load_state_dict(base_state)
            model.enable_lora(torch.Generator().manual_seed(7000 + seed))
            data_gen = torch.Generator().manual_seed(3000 + seed)
            opt = torch.optim.Adam(model.lora_parameters(), lr=args.lr)
            last = []
            for step in range(args.steps):
                x0, mask = subject_images(args.batch, size, channels, data_gen)
                x_t, sigma, v = noise_batch(x0, data_gen)
                mask_norm = mask / mask.mean([1, 2, 3], keepdim=True)  # what latent_mask_multiplier hands the trainer
                v_pred = model(x_t, sigma)
                loss = arm_loss(name, spec, v_pred, v, mask_norm, sigma)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                if step >= args.steps - 20:
                    last.append(loss.item())
            ev = evaluate(model, x0_eval, mask_eval, edges_eval, 9000 + seed)
            results["arms"][name].append({"seed": seed, "final_train_loss": sum(last) / len(last), **ev})
            print(f"seed {seed} {name:26s} mean PSNR low {ev['mean']['low']:.2f} high {ev['mean']['high']:.2f} "
                  f"edge {ev['mean']['edge']:.2f} all {ev['mean']['all']:.2f}  ({time.time() - t0:.0f}s)")
    # aggregate: mean and std over seeds, and the delta vs the mse arm per seed
    summary = {}
    for name, _ in ARMS:
        rows = results["arms"][name]
        summary[name] = {}
        for key in list(rows[0].keys()):
            if key in ("seed", "final_train_loss"):
                continue
            summary[name][key] = {}
            for band in BANDS:
                vals = [r[key][band] for r in rows]
                mse_vals = [r[key][band] for r in results["arms"]["mse"]]
                deltas = [a - b for a, b in zip(vals, mse_vals)]
                summary[name][key][band] = {"mean": _mean(vals), "std": _std(vals), "delta_mean": _mean(deltas),
                                            "delta_std": _std(deltas)}
    results["summary"] = summary
    results["seconds"] = time.time() - t0
    return results


def _mean(v: Sequence[float]) -> float:
    return float(sum(v) / len(v)) if v else float("nan")


def _std(v: Sequence[float]) -> float:
    if len(v) < 2:
        return 0.0
    m = _mean(v)
    return float(math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)))


# --------------------------------------------------------------------------------------------------------------------
# transform verification and leakage
# --------------------------------------------------------------------------------------------------------------------

def verify_transform() -> List[Dict[str, object]]:
    rows = []
    shapes = [(2, 4, 16, 16), (1, 4, 15, 17), (2, 3, 9, 6), (1, 2, 3, 10, 11), (2, 1, 4, 8, 8), (1, 1, 1, 7)]
    for shape in shapes:
        for levels in (1, 2, 3):
            for dtype in (torch.float32, torch.float64):
                g = torch.Generator().manual_seed(len(shape) * 100 + levels)
                x = torch.randn(shape, generator=g).to(dtype)
                c = haar2d_forward(x, levels)
                back = haar2d_inverse(c)
                p, t = torch.randn(shape, generator=g).to(dtype), torch.randn(shape, generator=g).to(dtype)
                mask = (torch.rand((shape[0], 1, *shape[-2:]), generator=g) * 1.5).to(dtype)
                ref = F.mse_loss(p, t, reduction="none") * (mask.unsqueeze(2) if len(shape) == 5 else mask)
                neutral = dict(levels=levels, ll_weight=1.0, lh_weight=1.0, hl_weight=1.0, hh_weight=1.0, mask=mask,
                               temporal_weight=1.0 if len(shape) == 5 else None)
                fast = weighted_wavelet_loss(p, t, **neutral)
                through = weighted_wavelet_loss(p, t, fast_neutral=False, **neutral)
                rows.append({
                    "shape": "x".join(map(str, shape)), "levels_requested": levels, "levels_taken": c.levels,
                    "dtype": str(dtype).replace("torch.", ""),
                    "roundtrip_max_abs": (back - x).abs().max().item(),
                    "parseval_rel": abs(c.energy().item() / x.pow(2).sum().item() - 1.0),
                    "neutral_fast_bit_identical": bool(torch.equal(fast, ref)),
                    "neutral_transform_rel": ((through - ref).abs().max() / ref.abs().max()).item(),
                })
    return rows


def leakage_experiment(size: int = 32, channels: int = 4, spike: float = 1e4) -> Dict[str, Dict[str, float]]:
    """Error only in masked-out background (spikes of +-1e4) plus a small foreground error. For each mask treatment:
    share of the loss that comes from the background, share of the gradient norm landing on background pixels, and the
    foreground gradient's relative deviation from the no-spike reference."""
    g = torch.Generator().manual_seed(42)
    x0, mask = subject_images(2, size, channels, g)
    mask_norm = mask / mask.mean([1, 2, 3], keepdim=True)
    fg_err = torch.randn(x0.shape, generator=g) * 0.3 * mask
    bg_spikes = (torch.rand(x0.shape, generator=g) < 0.1).float() * spike * (torch.randint(0, 2, x0.shape, generator=g) * 2 - 1) * (1 - mask)
    target_clean = torch.zeros_like(x0)
    target_spiked = bg_spikes.clone()
    boost = dict(levels=2, ll_weight=1.0, lh_weight=1.5, hl_weight=1.5, hh_weight=2.0, normalize_energy=True)

    def pre(pred, target):
        return weighted_wavelet_loss(pred, target, mask=mask_norm, mask_pre_dwt=True, **boost).sum()

    def post(pred, target):
        return weighted_wavelet_loss(pred, target, mask=mask_norm, mask_pre_dwt=False, **boost).sum()

    def legacy(pred, target):  # one-level equal-weight bands at half resolution, mask area-downsampled onto them
        c = haar2d_forward(pred - target, 1)
        half = torch.cat([c.ll, *c.details[0]], 1).pow(2)
        mm = F.interpolate(mask_norm, size=half.shape[-2:], mode="area")
        return (half * mm).sum()

    out = {}
    for name, fn in (("pre_dwt_sqrt_mask", pre), ("post_dwt_mask", post), ("legacy_halfres_area_mask", legacy)):
        p_ref = fg_err.clone().requires_grad_(True)
        l_ref = fn(p_ref, target_clean)
        l_ref.backward()
        g_ref = p_ref.grad.clone()
        p = fg_err.clone().requires_grad_(True)
        l = fn(p, target_spiked)
        l.backward()
        grad = p.grad
        bgm = (1 - mask).expand_as(grad) > 0
        fgm = mask.expand_as(grad) > 0
        out[name] = {
            "loss_clean": l_ref.item(), "loss_with_bg_spikes": l.item(),
            "bg_loss_share": max(0.0, (l.item() - l_ref.item())) / max(l.item(), 1e-30),
            "bg_grad_share": (grad[bgm].norm() / grad.norm().clamp_min(1e-30)).item(),
            "fg_grad_rel_change": ((grad[fgm] - g_ref[fgm]).norm() / g_ref[fgm].norm().clamp_min(1e-30)).item(),
            "bg_grad_max_abs": grad[bgm].abs().max().item(),
        }
    return out


def gate_curves() -> Dict[str, List[Tuple[float, float]]]:
    s = torch.linspace(0, 1, 41)
    out = {"ungated (HH 2.0)": [(float(v), 2.0) for v in s]}
    for p in (1.0, 2.0):
        g = hf_gate_from_sigma(s, p)
        out[f"gate power {p:g}"] = [(float(v), float(1 + (2.0 - 1) * gg)) for v, gg in zip(s, g)]
    return out


def verify_pack(pack_dir: str) -> List[Dict[str, object]]:
    from scripts.generate_rl008_wavelet_configs import verify, parity_lock_check
    rows = []
    paths = sorted(os.path.join(pack_dir, f) for f in os.listdir(pack_dir) if f.endswith(".yaml"))
    for p in paths:
        try:
            r = verify(p)
            rows.append({"file": r["file"], "arch": r["arch"], "loss_type": r["loss_type"], "strict_ok": r["strict_ok"],
                         "status": "PASS"})
        except Exception as exc:  # noqa: BLE001
            rows.append({"file": os.path.basename(p), "status": f"FAIL {type(exc).__name__}: {exc}"})
    for msg in parity_lock_check(paths):
        rows.append({"file": "parity lock", "status": f"FAIL {msg}"})
    return rows


# --------------------------------------------------------------------------------------------------------------------
# report (self-contained HTML, inline SVG)
# --------------------------------------------------------------------------------------------------------------------

SERIES = [("#2a78d6", "#3987e5"), ("#eb6834", "#d95926"), ("#1baf7a", "#199e70"), ("#eda100", "#c98500")]

CSS = """
:root { color-scheme: light; --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --axis:#c3c2b7; --border:rgba(11,11,11,0.10);
  --s1:#2a78d6; --s2:#eb6834; --s3:#1baf7a; --s4:#eda100; --good:#006300; }
@media (prefers-color-scheme: dark) { :root { color-scheme: dark; --surface:#1a1a19; --page:#0d0d0d; --ink:#f0efec;
  --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --axis:#383835; --border:rgba(255,255,255,0.10);
  --s1:#3987e5; --s2:#d95926; --s3:#199e70; --s4:#c98500; --good:#0ca30c; } }
body { margin:0; background:var(--page); color:var(--ink); font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1100px; margin:0 auto; padding:28px 20px 60px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:34px 0 10px; } h3 { font-size:14px; margin:18px 0 6px; }
p, li { color:var(--ink2); } .sub { color:var(--muted); margin-bottom:18px; }
.card { background:var(--surface); border:1px solid var(--border); border-radius:10px; padding:16px 18px; margin:12px 0; }
.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; }
.tile .label { color:var(--ink2); font-size:13px; } .tile .value { font-size:26px; font-weight:600; margin-top:2px; }
.tile .note { color:var(--muted); font-size:12px; }
table { border-collapse:collapse; width:100%; font-size:13px; } th, td { text-align:left; padding:6px 8px;
  border-bottom:1px solid var(--grid); } th { color:var(--ink2); font-weight:600; }
td.num, th.num { text-align:right; font-variant-numeric:tabular-nums; }
.ok { color:var(--good); font-weight:600; } .bad { color:#d03b3b; font-weight:600; }
svg text { font:12px system-ui,-apple-system,"Segoe UI",sans-serif; fill:var(--ink2); }
svg .grid { stroke:var(--grid); stroke-width:1; } svg .axis { stroke:var(--axis); stroke-width:1; }
svg .s1 { fill:var(--s1); stroke:var(--s1); } svg .s2 { fill:var(--s2); stroke:var(--s2); }
svg .s3 { fill:var(--s3); stroke:var(--s3); } svg .s4 { fill:var(--s4); stroke:var(--s4); }
svg .line { fill:none; stroke-width:2; stroke-linejoin:round; stroke-linecap:round; }
svg .err { stroke:var(--ink2); stroke-width:1; }
svg .hit { fill:transparent; cursor:default; }
.legend { display:flex; gap:16px; flex-wrap:wrap; margin:6px 0 2px; font-size:13px; color:var(--ink2); }
.legend span.sw { display:inline-block; width:12px; height:12px; border-radius:3px; margin-right:6px; vertical-align:-2px; }
#tip { position:fixed; pointer-events:none; background:var(--surface); color:var(--ink); border:1px solid var(--border);
  border-radius:6px; padding:6px 9px; font-size:12px; box-shadow:0 2px 10px rgba(0,0,0,.12); display:none; z-index:9; }
details summary { cursor:pointer; color:var(--ink2); }
code { font-size:12.5px; }
"""

JS = """
const tip = document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el => {
  el.addEventListener('mousemove', e => { tip.style.display='block'; tip.textContent = el.dataset.tip;
    tip.style.left = (e.clientX + 12) + 'px'; tip.style.top = (e.clientY + 12) + 'px'; });
  el.addEventListener('mouseleave', () => { tip.style.display='none'; });
});
"""


def _fmt(v: float, nd: int = 2) -> str:
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


def _sci(v: float) -> str:
    return "0" if v == 0 else f"{v:.1e}"


def grouped_bars_svg(groups: List[str], series: List[str], values: List[List[float]], errors: List[List[float]],
                     y_label: str, zero_line: bool = True, width: int = 760, height: int = 300) -> str:
    """Grouped bars, series as colors (fixed slot order). values[s][g]; thin bars, rounded data end, 2px gaps."""
    left, right, top, bottom = 56, 16, 14, 44
    pw, ph = width - left - right, height - top - bottom
    allv = [v + e for row, erow in zip(values, errors) for v, e in zip(row, erow)] + \
           [v - e for row, erow in zip(values, errors) for v, e in zip(row, erow)]
    vmin, vmax = min(0.0, min(allv)), max(0.0, max(allv))
    span = (vmax - vmin) or 1.0
    vmin, vmax = vmin - 0.08 * span, vmax + 0.08 * span
    step = _nice_step((vmax - vmin) / 5)
    ticks = [t * step for t in range(math.floor(vmin / step), math.ceil(vmax / step) + 1)
             if vmin <= t * step <= vmax]

    def y(v):
        return top + ph - (v - vmin) / (vmax - vmin) * ph

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{html.escape(y_label)}">']
    for t in ticks:
        out.append(f'<line class="grid" x1="{left}" x2="{left + pw}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    if zero_line:
        out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    gw = pw / len(groups)
    ns = len(series)
    bw = min(24, (gw * 0.7 - 2 * (ns - 1)) / ns)
    for gi, gname in enumerate(groups):
        gx = left + gi * gw + (gw - (ns * bw + 2 * (ns - 1))) / 2
        out.append(f'<text x="{left + gi * gw + gw / 2:.1f}" y="{height - 14}" text-anchor="middle">{html.escape(gname)}</text>')
        for si, sname in enumerate(series):
            v, e = values[si][gi], errors[si][gi]
            x0 = gx + si * (bw + 2)
            y0, y1 = y(max(v, 0)), y(min(v, 0))
            h = max(y1 - y0, 0.5)
            r = min(4, bw / 2, h)
            if v >= 0:  # rounded top, square at the baseline
                d = (f"M{x0:.1f},{y1:.1f} V{y0 + r:.1f} Q{x0:.1f},{y0:.1f} {x0 + r:.1f},{y0:.1f} H{x0 + bw - r:.1f} "
                     f"Q{x0 + bw:.1f},{y0:.1f} {x0 + bw:.1f},{y0 + r:.1f} V{y1:.1f} Z")
            else:
                d = (f"M{x0:.1f},{y0:.1f} V{y1 - r:.1f} Q{x0:.1f},{y1:.1f} {x0 + r:.1f},{y1:.1f} H{x0 + bw - r:.1f} "
                     f"Q{x0 + bw:.1f},{y1:.1f} {x0 + bw:.1f},{y1 - r:.1f} V{y0:.1f} Z")
            tipt = f"{sname} / {gname}: {v:+.2f} dB (±{e:.2f} across seeds)"
            out.append(f'<path class="s{si + 1}" d="{d}" data-tip="{html.escape(tipt)}"/>')
            if e > 0:
                cx = x0 + bw / 2
                out.append(f'<line class="err" x1="{cx:.1f}" x2="{cx:.1f}" y1="{y(v - e):.1f}" y2="{y(v + e):.1f}"/>')
            out.append(f'<rect class="hit" x="{x0 - 1:.1f}" y="{top}" width="{bw + 2:.1f}" height="{ph}" data-tip="{html.escape(tipt)}"/>')
    out.append(f'<text x="{left - 44}" y="{top + ph / 2:.1f}" transform="rotate(-90 {left - 44} {top + ph / 2:.1f})" '
               f'text-anchor="middle">{html.escape(y_label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def lines_svg(curves: Dict[str, List[Tuple[float, float]]], x_label: str, y_label: str, width: int = 760,
              height: int = 260) -> str:
    left, right, top, bottom = 56, 16, 14, 44
    pw, ph = width - left - right, height - top - bottom
    xs = [x for c in curves.values() for x, _ in c]
    ys = [v for c in curves.values() for _, v in c]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    pad = (ymax - ymin or 1.0) * 0.1
    ymin, ymax = ymin - pad, ymax + pad

    def X(x):
        return left + (x - xmin) / (xmax - xmin or 1) * pw

    def Y(v):
        return top + ph - (v - ymin) / (ymax - ymin) * ph

    out = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{html.escape(y_label)}">']
    step = _nice_step((ymax - ymin) / 4)
    for t in [k * step for k in range(math.ceil(ymin / step), math.floor(ymax / step) + 1)]:
        out.append(f'<line class="grid" x1="{left}" x2="{left + pw}" y1="{Y(t):.1f}" y2="{Y(t):.1f}"/>')
        out.append(f'<text x="{left - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    for k in range(5):
        xv = xmin + (xmax - xmin) * k / 4
        out.append(f'<text x="{X(xv):.1f}" y="{height - 14}" text-anchor="middle">{xv:g}</text>')
    out.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}"/>')
    ends = [Y(pts[-1][1]) for pts in curves.values()]
    for si, (name, pts) in enumerate(curves.items()):
        d = " ".join(f"{'M' if i == 0 else 'L'}{X(x):.1f},{Y(v):.1f}" for i, (x, v) in enumerate(pts))
        out.append(f'<path class="line s{si + 1}" d="{d}" style="fill:none"/>')
        for x, v in pts[::8]:
            out.append(f'<circle class="s{si + 1}" cx="{X(x):.1f}" cy="{Y(v):.1f}" r="4" stroke="var(--surface)" '
                       f'stroke-width="2" data-tip="{html.escape(f"{name}: sigma {x:.2f} -> HH weight {v:.2f}")}"/>')
        ex, ev = pts[-1]
        # direct end-label only where the line ends clear of the others; converging lines rely on the legend + hover
        if all(abs(Y(ev) - other) >= 14 for j, other in enumerate(ends) if j != si):
            out.append(f'<text x="{X(ex) - 6:.1f}" y="{Y(ev) - 8:.1f}" text-anchor="end">{html.escape(name)}</text>')
    out.append(f'<text x="{left + pw / 2:.1f}" y="{height - 1}" text-anchor="middle">{html.escape(x_label)}</text>')
    out.append(f'<text x="{left - 44}" y="{top + ph / 2:.1f}" transform="rotate(-90 {left - 44} {top + ph / 2:.1f})" '
               f'text-anchor="middle">{html.escape(y_label)}</text>')
    out.append("</svg>")
    return "\n".join(out)


def _nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def legend_html(names: List[str]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><span class="sw" style="background:var(--s{i + 1})"></span>{html.escape(n)}</span>'
        for i, n in enumerate(names)) + "</div>"


def build_report(res: dict, meta: dict) -> str:
    rest = res["restoration"]
    summ = rest["summary"]
    arms = [a for a, _ in ARMS]
    wave_arms = arms[1:]
    wave_labels = [ARM_LABELS[a] for a in wave_arms]
    groups = [BAND_LABELS[b] for b in BANDS]

    def delta_matrix(key):
        vals = [[summ[a][key][b]["delta_mean"] for b in BANDS] for a in wave_arms]
        errs = [[summ[a][key][b]["delta_std"] for b in BANDS] for a in wave_arms]
        return vals, errs

    vals, errs = delta_matrix("mean")
    chart_delta = grouped_bars_svg(groups, wave_labels, vals, errs, "PSNR change vs MSE arm (dB)")
    per_sigma = ""
    for s in EVAL_SIGMAS:
        v, e = delta_matrix(f"{s:.1f}")
        per_sigma += f'<h3>Noise level sigma = {s:.1f}</h3>' + grouped_bars_svg(groups, wave_labels, v, e,
                                                                              "PSNR change vs MSE (dB)", height=240)
    chart_gate = lines_svg(gate_curves(), "sigma (noise level, 0 = clean)", "effective HH weight")

    # tables
    def psnr_table():
        head = "<tr><th>Arm</th>" + "".join(f'<th class="num">{html.escape(BAND_LABELS[b])}</th>' for b in BANDS) + "</tr>"
        rows = []
        for a in arms:
            cells = "".join(
                f'<td class="num">{_fmt(summ[a]["mean"][b]["mean"])} ± {_fmt(summ[a]["mean"][b]["std"])}'
                + ("" if a == "mse" else f' <span style="color:var(--muted)">({summ[a]["mean"][b]["delta_mean"]:+.2f})</span>')
                + "</td>" for b in BANDS)
            rows.append(f"<tr><td>{html.escape(ARM_LABELS[a])}</td>{cells}</tr>")
        base = rest.get("baseline_no_lora", [])
        if base:
            cells = "".join(f'<td class="num">{_fmt(_mean([r["mean"][b] for r in base]))}</td>' for b in BANDS)
            rows.append(f'<tr><td style="color:var(--muted)">frozen base, no adapter</td>{cells}</tr>')
        return f"<table>{head}{''.join(rows)}</table>"

    def leak_table():
        lk = res["leakage"]
        names = {"pre_dwt_sqrt_mask": "RL-008: sqrt(mask) before the DWT", "post_dwt_mask": "mask after the DWT (full res)",
                 "legacy_halfres_area_mask": "legacy loss_type wavelet: half-res bands, area-downsampled mask"}
        head = ("<tr><th>Mask treatment</th><th class=num>bg share of loss</th><th class=num>bg share of grad norm</th>"
                "<th class=num>fg grad change</th><th class=num>max |grad| on bg px</th></tr>")
        rows = "".join(
            f"<tr><td>{html.escape(names[k])}</td><td class=num>{_sci(v['bg_loss_share'])}</td>"
            f"<td class=num>{_sci(v['bg_grad_share'])}</td><td class=num>{_sci(v['fg_grad_rel_change'])}</td>"
            f"<td class=num>{_sci(v['bg_grad_max_abs'])}</td></tr>" for k, v in lk.items())
        return f"<table>{head}{rows}</table>"

    def transform_table():
        rows = res["transform"]
        head = ("<tr><th>shape</th><th>levels</th><th>dtype</th><th class=num>roundtrip max |err|</th>"
                "<th class=num>Parseval rel err</th><th>neutral fast = MSE</th><th class=num>neutral via DWT rel err</th></tr>")
        body = "".join(
            f"<tr><td>{r['shape']}</td><td>{r['levels_taken']}/{r['levels_requested']}</td><td>{r['dtype']}</td>"
            f"<td class=num>{_sci(r['roundtrip_max_abs'])}</td><td class=num>{_sci(r['parseval_rel'])}</td>"
            f"<td class={'ok' if r['neutral_fast_bit_identical'] else 'bad'}>{'bit-identical' if r['neutral_fast_bit_identical'] else 'DIFFERS'}</td>"
            f"<td class=num>{_sci(r['neutral_transform_rel'])}</td></tr>" for r in rows)
        return f"<table>{head}{body}</table>"

    def pack_table():
        rows = res["pack"]
        head = "<tr><th>file</th><th>arch</th><th>loss_type</th><th>strict keys</th><th>status</th></tr>"
        body = "".join(
            f"<tr><td>{html.escape(r['file'])}</td><td>{html.escape(str(r.get('arch', '')))}</td>"
            f"<td>{html.escape(str(r.get('loss_type', '')))}</td><td>{'ok' if r.get('strict_ok') else ''}</td>"
            f"<td class={'ok' if r['status'] == 'PASS' else 'bad'}>{html.escape(r['status'])}</td></tr>" for r in rows)
        return f"<table>{head}{body}</table>"

    tr = res["transform"]
    worst_rt64 = max(r["roundtrip_max_abs"] for r in tr if r["dtype"] == "float64")
    worst_pars = max(r["parseval_rel"] for r in tr)
    worst_neu32 = max(r["neutral_transform_rel"] for r in tr if r["dtype"] == "float32")
    all_fast = all(r["neutral_fast_bit_identical"] for r in tr)
    leak_pre = res["leakage"]["pre_dwt_sqrt_mask"]
    pack_ok = all(r["status"] == "PASS" for r in res["pack"])
    hf_delta = summ["wavelet_hf_boost"]["mean"]["high"]["delta_mean"]
    low_delta = summ["wavelet_hf_boost"]["mean"]["low"]["delta_mean"]
    ctrl_all = summ["wavelet_parseval_control"]["mean"]["all"]["delta_mean"]

    tiles = f"""
<div class="tiles">
 <div class="card tile"><div class="label">Parseval, worst relative error</div><div class="value">{_sci(worst_pars)}</div>
  <div class="note">{len(tr)} shape/level/dtype cases, odd sizes and 5D included</div></div>
 <div class="card tile"><div class="label">Roundtrip IDWT(DWT(x)) - x, float64</div><div class="value">{_sci(worst_rt64)}</div>
  <div class="note">max abs error over all cases</div></div>
 <div class="card tile"><div class="label">Neutral weights vs MSE</div><div class="value">{'bit-identical' if all_fast else 'DIFFERS'}</div>
  <div class="note">fast path; through the transform: rel {_sci(worst_neu32)} (float32)</div></div>
 <div class="card tile"><div class="label">Background leakage, sqrt(mask) pre-DWT</div><div class="value">{_sci(leak_pre['bg_grad_share'])}</div>
  <div class="note">share of gradient norm on masked-out pixels with 1e4 spikes there</div></div>
</div>"""

    runtime = (f"PyTorch {meta['torch']} on {html.escape(meta['cpu'])}, {meta['threads']} threads, CUDA visible: "
               f"{meta['cuda_visible']}. Restoration bench: {rest['seeds'] and len(rest['seeds'])} seeds x "
               f"{len(ARMS)} arms x {rest['steps']} LoRA steps (rank {rest['lora_rank']}), base pretrained "
               f"{rest['pretrain_steps']} steps on smooth images, {rest['size']}x{rest['size']}x{rest['channels']} "
               f"images, batch {rest['batch']}, {rest['eval_images']} held-out images, {rest['seconds']:.0f} s.")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>RL-008 weighted Haar wavelet loss: CPU diagnostic report</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head>
<body><div id="tip"></div><main>
<h1>RL-008 weighted Haar wavelet loss: CPU diagnostic report</h1>
<div class="sub">Generated {html.escape(meta['when'])} by <code>scripts/rl008_wavelet_cpu_bench.py</code>. {runtime}</div>
{tiles}

<h2>1. Transform identities</h2>
<div class="card"><p>Orthonormal multi-level Haar on the last two axes with an orthogonal passthrough of the trailing row/column
for odd sizes. Every case: roundtrip to float roundoff, Parseval to roundoff, and with all weights 1.0 the loss <em>is</em>
the masked MSE (the neutral fast path returns it bit-for-bit; the transform path agrees to roundoff). Levels shown as
taken/requested (a 1x1 low band stops the recursion).</p>
<details><summary>{len(tr)} cases</summary>{transform_table()}</details></div>

<h2>2. Synthetic restoration bench: what the adapter learns under each loss</h2>
<div class="card">
<p>Held-out PSNR inside the subject mask, averaged over noise levels {', '.join(f'{s:.1f}' for s in EVAL_SIGMAS)} and
{len(rest['seeds'])} seeds, shown as the change against the MSE arm trained on the identical stream of images, noise and
sigmas. Error bars show the standard deviation of the per-seed difference. For low and high PSNR, the denominator counts
level-2 LL and detail coefficients, respectively, whose Haar support intersects the subject. Edge PSNR uses pixels
within 1 px of a strong clean-image gradient. Overall PSNR uses every subject pixel.</p>
{legend_html(wave_labels)}
{chart_delta}
<p>Read it plainly: the Parseval control should sit at zero on every band (it is the same objective as MSE, so any
offset is optimizer noise on an identical stream and bounds what the chart can resolve: here {ctrl_all:+.2f} dB overall).
The HF boost moved the detail band by {hf_delta:+.2f} dB and the low band by {low_delta:+.2f} dB in this synthetic
setting; whether that trade is worth it on real latents is what the GPU shootout pack is for.</p>
<details><summary>Absolute PSNR per arm (mean ± std over seeds; delta vs MSE in parentheses) and per noise level</summary>
{psnr_table()}
{per_sigma}
</details></div>

<h2>3. Background leakage with a bg=0 subject mask</h2>
<div class="card"><p>The target carries ±1e4 spikes on 10 % of the masked-out background pixels and a small legitimate
error inside the subject. A mask applied as sqrt(mask) <em>before</em> the transform contributes nothing from the
background to any subband, so the foreground gradient is exactly the no-spike gradient. A mask applied after the
transform (or the legacy half-resolution loss with an area-downsampled mask) lets 2x2 / 4x4 Haar blocks that straddle the
mask edge carry background energy into kept pixels.</p>{leak_table()}</div>

<h2>4. The sigma gate</h2>
<div class="card"><p>Effective HH weight for a configured boost of 2.0 as a function of the noise level. The gate is
<code>w = 1 + (w - 1) * (1 - sigma)^p</code>; at pure noise every band is weighted 1.0 (plain MSE), at low noise the
full boost applies. The LL weight is never gated.</p>{legend_html(list(gate_curves().keys()))}{chart_gate}</div>

<h2>5. Shootout YAML pack</h2>
<div class="card"><p>Each file read through <code>get_config</code>, checked with <code>AITK_STRICT_CONFIG=1</code>
(no key that nothing reads), built into the typed config classes and passed through <code>validate_configs</code>; the
four arms of a family are byte-identical outside <code>train.loss_type</code> / <code>train.wavelet_*</code>.
Overall: <span class="{'ok' if pack_ok else 'bad'}">{'PASS' if pack_ok else 'FAIL'}</span>.</p>{pack_table()}</div>

<h2>Method notes</h2>
<div class="card"><ul>
<li>Base model: four 3x3 convs (hidden {meta['hidden']}) with a sigma channel, pretrained on smooth-only images so sharp
content has to come from the adapter. LoRA rank {rest['lora_rank']} on every conv, Adam lr {meta['lr']}, identical
init and data stream per seed across arms.</li>
<li>Task: flow-matching velocity. Evaluation reconstructs x0 = x_t - sigma * v_hat at fixed sigmas with fixed noise.</li>
<li>The mask handed to every loss is normalised to mean 1 per sample, as <code>latent_mask_multiplier</code> does in the
trainer; wavelet arms apply it as sqrt(mask) before the DWT with energy normalisation on.</li>
<li>This is a CPU toy to check that the machinery does what it says. Effect sizes on real diffusion latents are an open
question; the pack in section 5 is the experiment that answers it.</li>
</ul></div>
</main><script>{JS}</script></body></html>
"""


# --------------------------------------------------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO, "output", "rl008_wavelet_bench"))
    ap.add_argument("--pack", default=os.path.join(REPO, "config", "examples", "rl008_wavelet_shootout"))
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--pretrain-steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--channels", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--eval-images", type=int, default=32)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = leave the default)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    ap.add_argument("--allow-gpu", action="store_true", help="do not refuse when a CUDA device is visible")
    ap.add_argument("--render-only", action="store_true", help="rebuild report.html from an existing results.json")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds, args.steps, args.pretrain_steps, args.eval_images, args.size = 1, 12, 8, 4, 32
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.render_only:
        with open(os.path.join(args.out, "results.json"), encoding="utf-8") as f:
            res = json.load(f)
        with open(os.path.join(args.out, "report.html"), "w", encoding="utf-8") as f:
            f.write(build_report(res, res["meta"]))
        print(f"re-rendered {os.path.join(args.out, 'report.html')}")
        return 0
    if torch.cuda.is_available() and not args.allow_gpu:
        print("A CUDA device is visible. This bench is CPU-only; set CUDA_VISIBLE_DEVICES=-1 (or pass --allow-gpu).")
        return 2
    if args.threads:
        torch.set_num_threads(args.threads)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    print("transform verification ...")
    transform = verify_transform()
    print("leakage experiment ...")
    leakage = leakage_experiment()
    print("restoration bench ...")
    restoration = run_restoration(args)
    print("pack verification ...")
    pack = verify_pack(args.pack) if os.path.isdir(args.pack) else []
    meta = {"when": time.strftime("%Y-%m-%d %H:%M"), "torch": torch.__version__, "cpu": platform.processor() or platform.machine(),
            "threads": torch.get_num_threads(), "cuda_visible": torch.cuda.is_available(), "hidden": args.hidden,
            "lr": args.lr, "seconds_total": time.time() - t0}
    res = {"transform": transform, "leakage": leakage, "restoration": restoration, "pack": pack, "meta": meta}
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(args.out, "report.html"), "w", encoding="utf-8") as f:
        f.write(build_report(res, meta))
    s = restoration["summary"]
    print("\nmean PSNR change vs mse (dB), averaged over sigmas and seeds:")
    for a in [a for a, _ in ARMS][1:]:
        print(f"  {a:26s} " + "  ".join(f"{b}: {s[a]['mean'][b]['delta_mean']:+.2f}±{s[a]['mean'][b]['delta_std']:.2f}" for b in BANDS))
    print("leakage (bg grad share): " + ", ".join(f"{k}={v['bg_grad_share']:.2e}" for k, v in leakage.items()))
    print(f"wrote {os.path.join(args.out, 'report.html')} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
