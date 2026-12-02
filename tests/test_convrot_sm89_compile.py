"""Compile the quantization kernels without initializing a CUDA context."""
import hashlib
import os

import pytest
import torch

from toolkit.util import convrot_quant as cr, dynamic_fp8_quant as fp


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="offline compilation needs JIT mode")
def test_offline_sm89():
    triton = pytest.importorskip("triton")
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 89, 32)

    def compile_one(fn, types, num_warps=4, **constants):
        types = iter(types.split())
        signature = {name: "constexpr" if name in constants else next(types) for name in fn.arg_names}
        assert next(types, None) is None
        kernel = triton.compile(ASTSource(fn, signature, constants), target=target,
                                options={"num_warps": num_warps})
        ptx, cubin = kernel.asm["ptx"], kernel.asm["cubin"]
        assert ".target sm_89" in ptx and cubin.startswith(b"\x7fELF")
        assert fn.__name__ in ptx
        print(fn.__name__, signature, constants, "warps", num_warps, "ptx", len(ptx), "cubin", len(cubin),
              "sha256", hashlib.sha256(cubin).hexdigest())

    initialized = torch.cuda.is_initialized()
    for dtype in ("bf16", "fp16"):
        compile_one(fp._partial_amax_kernel, f"*{dtype} *fp32 i32", BLOCK=1024)
        compile_one(fp._fp8_quant_kernel, f"*{dtype} *fp32 *u8 *fp32 i32 i32 i32", REDUCE=512, BLOCK=1024)
    compile_one(fp._transpose_byte_kernel, "*u8 *u8 i32 i32 i32 i32", TILE=32)
    for dtype in ("bf16", "fp16", "fp32"):
        for width in (3072, 5376, 16128, 28672):
            block, warps = cr._grad_quant_tile(width)
            compile_one(cr._get_grad_quant_kernel(), f"*{dtype} *fp32 *i8 *fp32 i32 i32 i32 i32",
                        num_warps=warps, BLOCK=block)
        for weight, bias in [(True, True), (True, False), (False, False)]:
            block_m, block_n = (1, 1024) if weight else (4, 256)
            compile_one(cr._get_int8_kernels()[1], f"*i32 *fp32 *fp32 *{dtype} *{dtype} i32 i32",
                        HAS_BIAS=bias, HAS_WEIGHT=weight, BLOCK_M=block_m, BLOCK_N=block_n)
    assert torch.cuda.is_initialized() == initialized
