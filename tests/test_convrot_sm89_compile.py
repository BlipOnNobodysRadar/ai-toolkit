"""Compile the quantization kernels without initializing a CUDA context."""
import hashlib
import os
import re
import subprocess

import pytest
import torch

from toolkit.util import convrot_quant as cr, dynamic_fp8_quant as fp


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="offline compilation needs JIT mode")
def test_offline_sm89(tmp_path):
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.backends.nvidia.compiler import get_ptxas

    target = GPUTarget("cuda", 89, 32)

    def compile_one(fn, types, num_warps=4, aligned=False, check_spills=False, **constants):
        types = iter(types.split())
        signature = {name: "constexpr" if name in constants else next(types) for name in fn.arg_names}
        assert next(types, None) is None
        attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(signature.values())
                 if aligned and t.startswith("*")}
        options = {"num_warps": num_warps}
        if fn.__name__ == "int8_epilogue_kernel":
            options["num_stages"] = 1
        kernel = triton.compile(ASTSource(fn, signature, constants, attrs=attrs), target=target,
                                options=options)
        ptx, cubin = kernel.asm["ptx"], kernel.asm["cubin"]
        assert ".target sm_89" in ptx and cubin.startswith(b"\x7fELF")
        assert fn.__name__ in ptx
        if check_spills:
            source = tmp_path / (fn.__name__ + ".ptx")
            source.write_text(ptx, encoding="utf-8")
            build = subprocess.run([str(get_ptxas(89).path), "-v", "--regAllocOptLevel=2", "-arch=sm_89",
                                    str(source), "-o", str(source.with_suffix(".cubin"))],
                                   capture_output=True, text=True, check=True)
            log = build.stdout + build.stderr
            assert re.search(r"\b0 bytes spill stores, 0 bytes spill loads\b", log), log
            print(fn.__name__, constants, re.search(r"Used \d+ registers", log).group(), "0 spill bytes")
        print(fn.__name__, signature, constants, "warps", num_warps, "ptx", len(ptx), "cubin", len(cubin),
              "sha256", hashlib.sha256(cubin).hexdigest())
        return ptx

    initialized = torch.cuda.is_initialized()
    for dtype in ("bf16", "fp16"):
        for full in (False, True):
            compile_one(fp._partial_amax_kernel, f"*{dtype} *fp32 i32", BLOCK=4096, FULL=full,
                        num_warps=8, check_spills=True)
            compile_one(fp._fp8_quant_kernel, f"*{dtype} *fp32 *u8 *fp32 i32 i32 i32",
                        REDUCE=512, BLOCK=4096, LOCAL=False, FULL=full, num_warps=8, check_spills=True)
            compile_one(fp._fp8_quant_kernel, f"*{dtype} *fp32 *u8 *fp32 i32 i32 i32",
                        REDUCE=1, BLOCK=4096, LOCAL=True, FULL=full, check_spills=True)
        compile_one(fp._backward_prepare_kernel, f"*{dtype} *fp32 *u8 *u8 i32 i32 i32 i32 i32 i32",
                    BLOCK=4096, num_warps=8)
        ptx = compile_one(fp._dequant_fp8_kernel, f"*u8 *fp32 *{dtype} i32", aligned=True, BLOCK=2048)
        assert "ld.global.v4.b32" in ptx
        for rot, width in [(16, 4096), (64, 4096), (64, 16384), (256, 4096), (256, 8192),
                           (256, 16384), (256, 32768)]:
            _, warps = cr._grad_quant_tile(width)
            ptx = compile_one(cr._rot_quant_kernel, f"*{dtype} *i8 *fp32 i32 i32 i32 i32", ROT=rot,
                              WIDTH=width, QMAX=127, num_warps=warps, check_spills=True)
            assert "div.rn.f32" in ptx and "cvt.rni.f32.f32" in ptx
            compile_one(cr._rot_quant_kernel, f"*{dtype} *i8 *fp32 i32 i32 i32", ROT=rot,
                        sk=1, aligned=True, WIDTH=width, QMAX=127, num_warps=warps, check_spills=True)
        ptx = compile_one(cr._get_int8_kernels()[0], f"*{dtype} *i8 *fp32 i32",
                          BLOCK_K=2048, QMAX=127, num_warps=8, check_spills=True)
        assert "div.rn.f32" in ptx and "cvt.rni.f32.f32" in ptx
        for rot in (16, 64, 256):
            compile_one(cr._rot_rescale_kernel, f"*i32 *fp32 *{dtype} i32", ROT=rot, WIDTH=1024)
    compile_one(fp._transpose_byte_kernel, "*u8 *u8 i32 i32 i32 i32", BM=32, BN=128)
    for dtype in ("bf16", "fp16", "fp32"):
        for width in (3072, 5376, 16128, 28672):
            block, warps = cr._prepare_tile(width)
            compile_one(cr._get_grad_quant_kernel(), f"*{dtype} *fp32 *i8 *fp32 i32 i32 i32 i32",
                        num_warps=warps, BLOCK=block, GROUP=block, check_spills=True)
            compile_one(cr.convrot_bwd_prepare, f"*{dtype} *fp32 *i8 *fp32 *i8 *i8 " + " ".join(["i32"]*8),
                        BLOCK=block, num_warps=warps, check_spills=True)
            compile_one(cr.convrot_bwd_prepare, f"*{dtype} *fp32 *i8 *fp32 *i8 *i8 " + " ".join(["i32"]*6),
                        gk=1, wn=1, BLOCK=block, num_warps=warps, aligned=True, check_spills=True)
        compile_one(cr._get_grad_quant_kernel(), f"*{dtype} *fp32 *i8 *fp32 i32 i32 i32 i32",
                    BLOCK=2048, GROUP=128)
        for rot, bn in ((1, 64), (16, 64), (64, 64), (256, 256)):
            ptx = compile_one(cr._grouped_dx_kernel, f"*i8 *fp32 *i8 *{dtype} i32 i32 i32 i32 i32",
                              ROT=rot, BM=16, BN=bn, BK=128, num_warps=16 if bn == 256 else 4)
            assert "mma.sync" in ptx and ".s32.s8.s8.s32" in ptx
        for weight, bias in [(True, True), (True, False), (False, False)]:
            for n in (3072, 5376, 6144, 7168, 14336, 16384, 21504, 28672):
                ptx = compile_one(cr._get_int8_kernels()[1], f"*i32 *fp32 *fp32 *{dtype} *{dtype} i32",
                                  aligned=True, check_spills=True, N=n, HAS_BIAS=bias, HAS_WEIGHT=weight,
                                  BLOCK_M=16, BLOCK_N=256)
                assert "ld.global.v4.b32" in ptx
    assert torch.cuda.is_initialized() == initialized
