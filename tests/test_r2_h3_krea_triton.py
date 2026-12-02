"""Run R2 kernels on the CPU interpreter and compile their production shapes for Ada."""
import os
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from itertools import product
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from extensions_built_in.diffusion_models.krea2.src import mmdit as krea, pointwise as pw
from extensions_built_in.diffusion_models.minimax_h3.src import fused_qk, transformer as h3
from test_activation_offload import build


def test_krea_auto_policy(monkeypatch):
    monkeypatch.delenv("AITK_KREA_ATTN_BACKEND", raising=False)
    calls = []

    def flash(q, k, v, **kw):
        calls.append("flash")
        return q

    monkeypatch.setattr(krea, "_flash_eligible", lambda *_: True)
    monkeypatch.setattr(krea, "_load_flash", lambda: flash)
    config = krea.SingleMMDiTConfig(32, 8, 16, 2, 2, 1, 1, 4, kvheads=1, txtheads=1, txtkvheads=1)
    model = krea.SingleStreamDiT(config)
    args = dict(img=torch.randn(1, 5, 4), pos=torch.randn(1, 8, 3), context=torch.randn(1, 3, 1, 16),
                t=torch.ones(1))
    model(**args)
    assert len(calls) == 5  # four text layers, one Raw block
    calls.clear()
    with patch.object(krea, "sdpa_kernel", wraps=krea.sdpa_kernel) as native:
        model(**args, mask=torch.tensor([[1, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.bool))
        saved_refs = []
        model(**args, reflen=1, isolate_refs=True, ref_kv_capture=saved_refs)
        assert not calls and len(saved_refs) == 1
        monkeypatch.setattr(krea, "_load_flash", lambda: None)
        model = krea.SingleStreamDiT(config)
        assert torch.isfinite(model(**args)).all()
    assert native.call_count == 15
    assert all(call.args == (krea._CUDNN_FIRST,) and call.kwargs == {"set_priority": True}
               for call in native.call_args_list)


def test_offline_r2_sm89(tmp_path, monkeypatch):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    n = 0

    def compile_one(fn, pointers, runtime, const, num_warps=4):
        nonlocal n
        sig = {**pointers, **dict.fromkeys(runtime, "i32"), **dict.fromkeys(const, "constexpr")}
        binary = triton.compile(ASTSource(fn, sig, constexprs=const), target=GPUTarget("cuda", 89, 32),
                                options={"enable_fp_fusion": False, "num_warps": num_warps})
        assert ".target sm_89" in binary.asm["ptx"] and binary.asm["cubin"][:4] == b"\x7fELF"
        n += 1

    for dt in ("bf16", "fp32", "fp16"):
        P = "*" + dt
        for backward in (False, True):
            if dt != "fp32":
                for gx, gs, gh in (product((False, True), repeat=3) if backward else [(False, False, False)]):
                    if backward and not (gx or gs or gh):
                        continue
                    # Frozen modulation does not retain the FP32 activation.
                    missing_x = backward and not gs
                    compile_one(pw.affine_kernel,
                                dict(X="constexpr" if missing_x else "*fp32", SCALE=P, SHIFT=P,
                                     DY=P, OUT="*fp32" if backward and gx else P,
                                     DS="*fp32" if gs else P, DH="*fp32" if gh else P),
                                ["seq"], dict(width=6144, ss=36864, hs=0 if backward else 36864,
                                              BWD=backward, WANT_X=gx, WANT_S=gs, WANT_H=gh,
                                              R=16, C=64, **({"X": None} if missing_x else {})))
            for dw in ((False, True) if backward else (False,)):
                for weight in dict.fromkeys((P, "*fp32")):
                    compile_one(fused_qk.h3_fused_qk_norm_rope_kernel,
                                dict(Q=P, K=P, WQ=weight, WK=weight, COS="*fp32", SIN="*fp32", GQ=P, GK=P,
                                     OQ=P, OK=P, PARTIAL="*fp32" if dw else P), ["rows"],
                                dict(H=56, D=128, ROT=96, STRIDE=3*56*128, EPS=1e-5,
                                     BWD=backward, DW=dw, R=4, BLOCK=128))
            for silu, width, stride in ((True, 14336, 28672), (True, 16384, 16384), (False, 6144, 6144)):
                compile_one(pw.gate_kernel, dict(G=P, X=P, DY=P, OUT=P, DG=P), ["n"],
                            dict(width=width, gs=stride, xs=stride, SILU=silu, BWD=backward, N=512))
            for indexed, width in ((False, 6144), (True, 5376)):
                table = "*fp32" if indexed else P
                ix = "*i64" if indexed else "constexpr"
                const_ix = {} if indexed else dict(IX=None)
                for dg in ((False, True) if backward and not indexed else (False,)):
                    compile_one(pw.residual_kernel, dict(X=P, U=P, G=table, IX=ix, DY=P, OUT=P, DG="*fp32"),
                                ["seq"], dict(width=width, gs=width*6, INDEXED=indexed, BWD=backward,
                                              WANT_GATE=dg, R=16, C=64, **const_ix))
                compile_one(pw.norm_kernel, dict(X=P, W=P, SCALE=table, SHIFT=table, IX=ix, DY=P, INV="*fp32", OUT=P),
                            ["seq"], dict(width=width, ss=width*6, hs=width*6, eps=1e-5, INDEXED=indexed,
                                          BWD=backward, D=8192, **const_ix), num_warps=pw.norm_warps(width))
                if backward:
                    for dw, ds, dh in ([(True, False, False)] if indexed else
                                       [(True, True, True), (False, True, True), (True, False, False),
                                        (False, False, True), (False, True, False)]):
                        compile_one(pw.norm_param_kernel,
                                    dict(X=P, W=P, SCALE=table, IX=ix, DY=P, INV="*fp32", PW="*fp32",
                                         PS="*fp32", PH="*fp32"), ["seq"],
                                    dict(width=width, ss=width*6, INDEXED=indexed, DW=dw, DS=ds, DH=dh,
                                         R=16, C=64, **const_ix))
    print(f"R2: {n} SM89 PTX and ELF CUBIN specializations")
    assert not torch.cuda.is_initialized()


def compare(actual, expected, inputs, tol, label):
    actual = actual if isinstance(actual, tuple) else (actual,)
    expected = expected if isinstance(expected, tuple) else (expected,)
    # Noncontiguous upstream gradients exercise both wrappers' materialization.
    grad = tuple(torch.randn_like(y.transpose(0, 1).contiguous()).transpose(0, 1) for y in actual)
    a = (*actual, *torch.autograd.grad(actual, inputs, grad))
    e = (*expected, *torch.autograd.grad(expected, inputs, grad))
    errors = []
    for i, (y, ref) in enumerate(zip(a, e)):
        assert y.shape == ref.shape and y.dtype == ref.dtype
        error = (y.float() - ref.float()).abs().max().item()
        assert error < tol, (label, i, error, tol)
        errors.append(error)
    return max(errors)


def primitives(dtype, tol):
    torch.manual_seed(172)
    maxima = {}
    def check(key, *args):
        maxima[key] = max(maxima.get(key, 0.), compare(*args, tol, key))
    for heads, d, rot in ((3, 22, 14), (2, 128, 96)):
        packed = torch.randn(2, 7, 3, heads, d, dtype=dtype, requires_grad=True)
        q, k, _ = packed.unbind(2)
        cos, sin = torch.randn(2, 7, rot), torch.randn(2, 7, rot)
        for wd, trained in ((dtype, True), (torch.float32, False), (torch.float32, True)):
            norms = [torch.nn.RMSNorm(d, eps=1e-5).to(wd).requires_grad_(trained) for _ in range(2)]
            for norm in norms:
                with torch.no_grad():
                    norm.weight.normal_(1, .2)
            params = (packed, *(m.weight for m in norms if trained))
            actual = fused_qk.h3_fused_qk_norm_rope(q, k, norms[0].weight, norms[1].weight, cos, sin, 1e-5)
            check("H3 QK", actual, h3._qk_norm_rope(q, k, *norms, cos, sin), params)
    b, s, d = 2, 19, 66
    x, u = (torch.randn(b, s, d, dtype=dtype, requires_grad=True) for _ in range(2))
    packed = torch.randn(b, s, 2*d, dtype=dtype, requires_grad=True)
    g, up = packed.chunk(2, -1)
    check("packed SwiGLU", pw.gate(g, up, True), F.silu(g)*up, (packed,))
    check("sigmoid gate", pw.gate(u, x, False), x*u.sigmoid(), (u, x))
    for indexed in (False, True):
        ix = torch.randint(3, (b, s)) if indexed else None
        shape = (3, 6*d) if indexed else (b, 1, 6*d)
        tables = torch.randn(shape, dtype=torch.float32 if indexed else dtype, requires_grad=not indexed)
        scale, shift, gate, *_ = tables.chunk(6, -1)
        # A shared packed modulation tensor has large row strides.
        mod_grads = () if indexed else (tables,)
        ref_gate = gate[ix].to(dtype) if indexed else gate
        check("residual", pw.residual(x, u, gate, ix), x + ref_gate * u, (x, u, *mod_grads))
        w = torch.randn(d, dtype=dtype, requires_grad=True)
        wn = w if indexed else 1.0 + w.float()
        norm = F.rms_norm(x if indexed else x.float(), (d,), wn, 1e-5).to(dtype)
        sc, sh = (scale[ix].to(dtype), shift[ix].to(dtype)) if indexed else (scale, shift)
        check("norm modulation", pw.norm_modulate(x, w, scale, shift, ix, 1e-5)[0],
              (1 + sc) * norm + sh, (x, w, *mod_grads))
    print(f"R2 interpreted {dtype} max absolute output/gradient error {maxima}", flush=True)


def production_modulation():
    # A full-width stress case exposed one-BF16-ULP errors when recomputing
    # Raw's weighted FP32 RMSNorm with a different parallel reduction tree.
    torch.manual_seed(39)
    with patch.object(pw, "supported", lambda _: True):
        for d, indexed in ((5376, True), (6144, False)):
            for dtype in (torch.float32, torch.bfloat16):
                x = torch.randn(2, 17, d, dtype=dtype, requires_grad=True)
                w = torch.randn(d, dtype=torch.float32)
                norm = torch.nn.RMSNorm(d, eps=1e-5) if indexed else krea.RMSNorm(d)
                weight = norm.weight if indexed else norm.scale
                with torch.no_grad():
                    weight.copy_(w)
                ix = torch.randint(5, (2, 17)) if indexed else None
                mod = torch.randn((5, 6*d) if indexed else (2, 1, 6*d),
                                  dtype=torch.float32 if indexed else dtype, requires_grad=not indexed)
                scale, shift, *_ = mod.chunk(6, -1)
                if indexed:
                    actual = h3._modulate(True, x, norm, scale, shift, ix)
                    ref = h3._norm_modulate(x, norm, scale, shift, ix)
                else:
                    actual = krea._modulate(True, x, norm, scale, shift)
                    ref = krea._norm_modulate(x, norm, scale, shift)
                dy = torch.randn_like(ref)
                params = (x, weight) if indexed else (x, weight, mod)
                grads = torch.autograd.grad(actual, params, dy)
                ref_grads = torch.autograd.grad(ref, params, dy)
                errors = [(y.float() - r.float()).abs().max().item()
                          for y, r in zip((actual, *grads), (ref, *ref_grads))]
                assert max(errors) < (1e-3 if dtype == torch.bfloat16 else 1e-5), (d, dtype, errors)
                print(f"width {d} {dtype} max abs [output, dx, dw, optional dmod] {errors}", flush=True)
                if not indexed and dtype == torch.bfloat16:
                    # With frozen scale and shift the backward receives X=None.
                    actual = krea._modulate(True, x, norm, scale.detach(), shift.detach())
                    torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0], ref_grads[0], atol=0, rtol=0)


def compiled_block(family, policy, dtype=torch.float32):
    from torch._inductor import compile_fx
    from toolkit.regional_compile import regional_backend
    from functorch.compile import make_boxed_func
    from test_h3_krea_compile_opt import Network
    from toolkit.lora_special import LoRAModule
    from toolkit.memory_management.manager import MemoryManager
    from torch.utils._python_dispatch import TorchDispatchMode

    torch.manual_seed(262)
    if family == "h3":
        block = build(num_layers=1).blocks[0]
        layer = block.attn.qkv_proj
        block.adaln_proj.requires_grad_(False)
    else:
        block = krea.SingleStreamBlock(32, 2, 2, kvheads=1)
        layer = block.attn.wq
    block.to(dtype)
    net = Network()
    lora = LoRAModule("r2", layer, network=net, lora_dim=4, alpha=4).to(dtype)
    torch.nn.init.normal_(lora.lora_up.weight, std=.05)
    lora.apply_to()
    params = [p for p in (*block.parameters(), *lora.parameters()) if p.requires_grad]
    breaks, graphs, counts, parts = [], [], [], []
    backend = regional_backend("default", breaks.append)
    native = compile_fx.compile_fx_inner
    def lower(gm, args, **kwargs):
        parts.append(str(gm.graph))
        if os.getenv("AITK_TEST_NATIVE_INDUCTOR") == "1":
            return native(gm, args, **kwargs)
        return make_boxed_func(gm.forward)
    def count(gm, args):
        graphs.append(str(gm.graph))
        return backend(gm, args)
    torch.compiler.reset()
    compiled = torch.compile(block.forward, backend=count, fullgraph=True, dynamic=True)
    maximum = 0.
    tol = 1e-3 if dtype == torch.bfloat16 else 1e-5
    with patch.object(compile_fx, "compile_fx_inner", lower), patch.object(pw, "supported", lambda _: True), \
            patch.object(krea, "_can_fuse_qk", lambda *_: True):
        for s in (11, 259, 11):
            x = torch.randn(1, s, 32, dtype=dtype, requires_grad=True)
            if family == "h3":
                args = (x, torch.randn(2, 16), torch.randint(6, (1, s)), (torch.randn(1,s,12), torch.randn(1,s,12)))
            else:
                args = (x, torch.randn(1,1,192, dtype=dtype, requires_grad=True), torch.randn(1,s,8,2))
            block.fused_pointwise = block.mlp.fused_pointwise = block.attn.fused_pointwise = False
            ref = block(*args, policy=policy)
            block.fused_pointwise = block.mlp.fused_pointwise = block.attn.fused_pointwise = True
            with torch.compiler.set_stance("fail_on_recompile" if graphs else "default"):
                out = compiled(*args, policy=policy)
            inputs = (x, *params) if family == "h3" else (x, args[1], *params)
            # Mean-loss scaling keeps the absolute gradient criterion comparable across lengths.
            maximum = max(maximum, compare(out / s, ref / s, inputs, tol, family))
            torch.testing.assert_close(out, ref, atol=tol, rtol=0)
            counts.append(len(graphs))
    assert counts[0] > 0 and counts == [counts[0]] * 3 and not breaks, (counts, breaks)
    trace = "\n".join(parts)
    mod_op = "affine" if family == "krea" and dtype == torch.bfloat16 else "norm_modulate"
    for name in ("aitk_pointwise.gate", "aitk_pointwise.residual", f"aitk_pointwise.{mod_op}",
                 "aitk_h3.h3_fused_qk_norm_rope" if family == "h3" else "aitk_krea2.norm_rope"):
        assert name in trace, name
    assert "aitk_pointwise.gate_backward" in trace and f"aitk_pointwise.{mod_op}_backward" in trace
    if policy == "flash":
        assert "flash_attn._flash_attn_forward" in trace and "flash_attn._flash_attn_backward" in trace
    print(f"{family} {dtype} R2 custom ops + {policy}, fullgraph count {counts}, max scaled output/grad error {maximum}", flush=True)
    torch.compiler.reset()

    # Exercise the same block with actual bounced linear weights, outside of
    # regional compilation. Only substitute the CUDA eligibility predicate.
    MemoryManager.attach(block, torch.device("cpu"), offload_percent=1)
    assert any(hasattr(m, "_layer_memory_manager") for m in block.modules())
    calls = Counter()

    class RecordOps(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func.namespace.startswith("aitk_"):
                calls[func._schema.name] += 1
            return func(*args, **(kwargs or {}))

    with patch.object(pw, "supported", lambda _: True), patch.object(krea, "_can_fuse_qk", lambda *_: True), \
            patch.object(krea, "_compiled_pointwise", side_effect=AssertionError("created Inductor helper")), RecordOps():
        block(*args, policy="sdpa").sum().backward()
    expected = ({"aitk_h3::h3_fused_qk_norm_rope": 1, "aitk_h3::qk_norm_rope_backward": 1} if family == "h3"
                else {"aitk_krea2::norm_rope": 2, "aitk_krea2::norm_rope_backward": 2})
    for name, hits in ((mod_op, 2), ("residual", 2), ("gate", 1 if family == "h3" else 2)):
        expected[f"aitk_pointwise::{name}"] = expected[f"aitk_pointwise::{name}_backward"] = hits
    assert calls == expected, calls
    print(f"{family} CPU-paged block op counts {dict(calls)}", flush=True)


def test_interpreted_r2():
    pytest.importorskip("triton")
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TRITON_INTERPRET="1",
                            PYTHONPATH=os.pathsep.join(sys.path)))


if __name__ == "__main__":
    for dtype, tolerance in ((torch.float32, 1e-5), (torch.bfloat16, 1e-3)):
        primitives(dtype, tolerance)
    production_modulation()
    from test_h3_attn_and_krea_fused import cpu_flash_ops

    flash = krea._load_flash() is not None
    policy = "flash" if flash else "sdpa"
    with (contextmanager(cpu_flash_ops.__wrapped__)() if flash else nullcontext()), \
            patch.dict(os.environ, AITK_KREA_ATTN_BACKEND=policy, AITK_H3_ATTN_BACKEND=policy), \
            patch.object(krea, "_flash_eligible", lambda *_: flash):
        for family in ("h3", "krea"):
            compiled_block(family, policy)
    # In native BF16 Inductor may remove cast pairs in the surrounding
    # projections and gradient adds. Request eager rounding for strict
    # comparisons to the unfused PyTorch reference.
    from torch._inductor import config
    with config.patch(emulate_precision_casts=True):
        for family in ("h3", "krea"):
            compiled_block(family, "sdpa", torch.bfloat16)
    assert not torch.cuda.is_initialized()
