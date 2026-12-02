"""CPU kernel interpreter and concrete ATen GEMM contracts."""
import os

import pytest
import torch
import torch.nn.functional as F

from toolkit.util import dynamic_fp8_quant as fp


interpreter = pytest.mark.skipif(
    os.getenv("TRITON_INTERPRET") != "1", reason="run with TRITON_INTERPRET=1")


def metrics(label, actual, ref):
    x, y = actual.double().flatten(), ref.double().flatten()
    cosine = F.cosine_similarity(x, y, dim=0).item()
    rel = ((x - y).norm() / y.norm()).item()
    peak = (x - y).abs().max().item()
    print(f"{label} cos={cosine:.9f} rel_l2={rel:.9g} max_abs={peak:.9g}")
    return cosine, rel, peak


@interpreter
@pytest.mark.parametrize("dtype", [torch.half, torch.bfloat16])
def test_fp8_quant_interpreter(dtype):
    pytest.importorskip("triton")
    torch.manual_seed(427)
    # Every E4M3 byte boundary (including subnormals and exact halfway
    # cases), exponent carries, signed zeros, odd sizes, and strided input.
    values = torch.arange(127, dtype=torch.uint8).view(fp.FP8).float()
    ties = (values[1:] + values[:-1]) / 2
    x = torch.cat([values, ties, -values, -ties, torch.tensor([448.])]).to(dtype)
    noisy = torch.randn(199, 71, dtype=dtype).t()
    noisy[7, 27] = 30000
    for sample in (x.reshape(1, -1), torch.zeros(3, 17, dtype=dtype), noisy,
                   torch.tensor([[0, torch.finfo(dtype).smallest_normal / 128]], dtype=dtype)):
        m, k = sample.shape
        data, scale = fp._triton_quantize(sample, ((m + 15) // 16 * 16, k), 3)
        ref, ref_scale = fp._quantize_tensor(sample)
        torch.testing.assert_close(scale, ref_scale, rtol=0, atol=0)
        assert torch.equal(data[:m].view(torch.uint8), ref.view(torch.uint8))
        assert data[m:].view(torch.uint8).count_nonzero() == 0
    raw = torch.randint(256, (71, 37), dtype=torch.uint8).t()
    transposed = fp._triton_transpose_bytes(raw.view(fp.FP8))
    assert transposed.is_contiguous() and torch.equal(transposed.view(torch.uint8), raw.t())


@interpreter
def test_multilayer_lora_fp8_vjp(monkeypatch):
    pytest.importorskip("triton")
    torch.manual_seed(89)
    dtype = torch.bfloat16
    dims = (96, 128, 64)
    weights = [fp._quantize_tensor(torch.randn(n, k) / k**.5) for k, n in zip(dims, dims[1:])]
    x = torch.randn(3, 13, dims[0], dtype=dtype, requires_grad=True)
    factors = [(torch.randn(8, k, dtype=dtype).mul_(.08).requires_grad_(),
                torch.randn(n, 8, dtype=dtype).mul_(.08).requires_grad_()) for k, n in zip(dims, dims[1:])]
    targets = [x, *(p for pair in factors for p in pair)]
    grad = torch.randn(*x.shape[:-1], dims[-1], dtype=dtype)
    gemms = []
    scaled_mm = torch._scaled_mm

    def recorded(lhs, rhs, **kwargs):
        assert lhs.is_contiguous() and rhs.t().is_contiguous() and lhs.shape[0] % 16 == 0
        result = scaled_mm(lhs, rhs, **kwargs)
        gemms.append((lhs.shape[1], rhs.shape[1]))
        return result

    monkeypatch.setattr(torch, "_scaled_mm", recorded)

    def padded_quant(rows, pad_rows=False):
        m, k = rows.shape
        return fp._triton_quantize(rows, ((m + 15) // 16 * 16, k), 2)

    monkeypatch.setattr(fp, "_quantize_tensor", padded_quant)
    monkeypatch.setattr(fp, "transpose_fp8_2d", fp._triton_transpose_bytes)
    # Direct the CPU fixture through the device-only GEMM path. Both
    # branches call the real aten::_scaled_mm (CPU implementation).
    monkeypatch.setattr(fp, "_can_use_scaled_mm", lambda *args: True)
    def run(quant_backward):
        h = x
        for (w, s), (a, b) in zip(weights, factors):
            h = fp._frozen_fp8_linear(h, w, s, None, None, None) + F.linear(F.linear(h, a), b)
        with monkeypatch.context() as mp:
            mp.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8" if quant_backward else "bf16")
            return torch.autograd.grad(h, targets, grad)

    exact = run(False)
    actual = run(True)
    assert gemms == [(96, 128), (128, 64)] * 2 + [(64, 128), (128, 96)]
    for name, got, ref in zip(("dX", "dA1", "dB1", "dA2", "dB2"), actual, exact):
        cos, rel, _ = metrics("FP8 " + name, got, ref)
        assert cos > .999 and rel < .06
    w, _ = weights[0]
    assert torch.equal(fp._triton_transpose_bytes(w).view(torch.uint8), w.view(torch.uint8).t())


def test_scaled_mm_backward_fallback_and_oom(monkeypatch):
    w, scale = fp._quantize_tensor(torch.randn(48, 32))
    g = torch.randn(13, 48).bfloat16()
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8")
    monkeypatch.setattr(fp, "_can_use_scaled_mm", lambda *args: True)

    def unsupported(*args, **kwargs):
        raise RuntimeError("CUBLAS_STATUS_NOT_SUPPORTED")

    monkeypatch.setattr(torch, "_scaled_mm", unsupported)
    assert torch.equal(fp._frozen_fp8_dx(g, w, scale), g @ (w.float() * scale).bfloat16())

    def oom(*args, **kwargs):
        raise torch.OutOfMemoryError("OOM")

    monkeypatch.setattr(torch, "_scaled_mm", oom)
    with pytest.raises(torch.OutOfMemoryError):
        fp._frozen_fp8_dx(g, w, scale)


def test_autocast_module_dtype_and_rounded_fallback():
    from toolkit.util.ostris_quant import convert_linear_to_ostris

    layer = torch.nn.Linear(32, 48, bias=False).requires_grad_(False)
    convert_linear_to_ostris(layer, fp.DynamicFP8Quantizer())
    x = torch.randn(9, 32, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        y = layer(x)
    assert y.dtype == torch.bfloat16
    grad = torch.randn_like(y)
    ref = (layer.weight_fp8.float() * layer.weight_scale).bfloat16()
    assert torch.equal(torch.autograd.grad(y, x, grad)[0], (grad @ ref).float())


def test_requantize_typed_fp8_and_empty_rows():
    torch.manual_seed(51)
    w = torch.randn(13, 37).to(fp.FP8)
    q, s = fp._quantize_tensor(w)
    expected, scale = fp._quantize_tensor(w.float())
    assert torch.equal(q.view(torch.uint8), expected.view(torch.uint8)) and torch.equal(s, scale)
    q, s = fp._quantize_tensor(torch.empty(0, 32, dtype=torch.bfloat16), pad_rows=True)
    assert q.shape == (0, 32) and s == torch.finfo(torch.float32).tiny


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dense_fallback_allocations(dtype):
    from torch.profiler import profile, ProfilerActivity

    torch.manual_seed(29)
    w = torch.randn(512, 512).to(fp.FP8)
    scale = torch.tensor(1.21539e-8)
    reference = (w.float() * scale).to(dtype)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as trace:
        out = fp._dequantize(w, scale, dtype)
    assert torch.equal(out, reference)
    largest = max(e.self_cpu_memory_usage for e in trace.events())
    print(f"CPU {dtype} dense fallback largest allocation {largest} B, output {out.nbytes} B")
    assert largest == out.nbytes


@pytest.mark.parametrize("kind", ["fp8", "int8"])
def test_paged_operators_save_host_masters_and_bias(kind, monkeypatch):
    from toolkit.util import convrot_quant as cr
    torch.manual_seed(224)
    x = torch.randn(7, 32, requires_grad=True)
    bias = torch.randn(48, requires_grad=True)
    grad = torch.randn(7, 48, requires_grad=True)
    if kind == "fp8":
        w, scale = fp._quantize_tensor(torch.randn(48, 32))
        ref = fp._dequantize(w, scale, x.dtype)
        op = lambda host, hs: fp._frozen_fp8_linear(x, w, scale, bias, host, hs)
    else:
        w, s = cr.quantize_int8_rows(torch.randn(48, 32))
        scale = s.view(torch.uint8)
        ref = w.float() * s[:, None]
        monkeypatch.setenv("AITK_CONVROT_INT8_BWD", "0")
        op = lambda host, hs: cr._int8_linear_ste_op(x, w, scale, bias, 127, "float32", host, hs)
    host, hs = w.clone(), scale.clone()
    y = op(host, hs)
    assert [v.data_ptr() for v in y.grad_fn.saved_tensors] == [host.data_ptr(), hs.data_ptr()]
    dx, db = torch.autograd.grad(y, (x, bias), grad, create_graph=True)
    torch.testing.assert_close((dx, db), (grad @ ref, grad.sum(0)))
    upstream = torch.randn_like(dx)
    torch.testing.assert_close(torch.autograd.grad(dx, grad, upstream)[0], upstream @ ref.t())


@pytest.mark.parametrize("kind", ["fp8", "int8"])
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires physical SM89+ CUDA")
def test_cuda_quant_backward_oracle(kind, monkeypatch):
    """The oracle must observe a successful vendor GEMM inside backward."""
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires SM89+")
    from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer

    torch.manual_seed(873)
    qtype = "dynamic_fp8" if kind == "fp8" else "convrot8"
    var = "AITK_DYNAMIC_FP8_BWD_MODE" if kind == "fp8" else "AITK_CONVROT_INT8_BWD"
    op = "_scaled_mm" if kind == "fp8" else "_int_mm"
    layer = torch.nn.Linear(1024, 1536, device="cuda", dtype=torch.bfloat16).requires_grad_(False)
    convert_linear_to_ostris(layer, get_ostris_quantizer(qtype))
    x = torch.randn(129, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn(129, 1536, device=x.device, dtype=x.dtype)
    y = layer(x)
    monkeypatch.setenv(var, "bf16" if kind == "fp8" else "0")
    exact, = torch.autograd.grad(y, x, grad, retain_graph=True)
    actual_mm, calls = getattr(torch, op), []

    def record(a, b, **kwargs):
        assert a.is_contiguous() and b.t().is_contiguous()
        value = actual_mm(a, b, **kwargs)
        calls.append((a.shape, b.shape))
        return value

    monkeypatch.setattr(torch, op, record)
    monkeypatch.setenv(var, "fp8" if kind == "fp8" else "1")
    monkeypatch.setenv("AITK_CONVROT_INT8_BWD_IMPL", "vendor")
    got, = torch.autograd.grad(y, x, grad, retain_graph=kind == "int8")
    assert calls == [((144 if kind == "fp8" else 160, 1536), (1536, 1024))]
    assert metrics(f"CUDA {kind}", got, exact)[0] > .999
    if kind == "int8":
        from toolkit.util import convrot_quant as cr
        grouped_calls = []
        grouped_dx = cr._grouped_int8_dx

        def record_grouped(*args):
            result = grouped_dx(*args)
            grouped_calls.append(result.shape)
            return result

        calls.clear()
        monkeypatch.setattr(cr, "_grouped_int8_dx", record_grouped)
        monkeypatch.setenv("AITK_CONVROT_INT8_BWD_IMPL", "grouped")
        grouped, = torch.autograd.grad(y, x, grad)
        assert grouped_calls == [x.shape] and not calls
        assert metrics("CUDA grouped INT8", grouped, exact)[0] > .999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires physical SM89+ CUDA")
def test_cuda_fused_boundaries():
    if torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("requires SM89+")
    from toolkit.util import convrot_quant as cr
    torch.manual_seed(767)
    codes = torch.arange(256, device="cuda", dtype=torch.uint8).repeat(17).view(fp.FP8)
    s = torch.tensor(1.21539e-8, device="cuda")
    torch.testing.assert_close(fp.dequant_fp8_to_bf16(codes, s), (codes.float() * s).bfloat16(),
                               atol=0, rtol=0, equal_nan=True)
    for rot in (16, 64, 256):
        x = torch.randint(-128, 128, (37, 3072), device="cuda").bfloat16()
        q, scales = cr._rot_quant(x, rot, 127)
        q_ref, s_ref = cr._int8_act_quant_padded(cr.rotate(x, rot), 127)
        assert torch.equal(q, q_ref) and torch.equal(scales, s_ref)
        acc = torch.randint(-65536, 65536, x.shape, device=x.device, dtype=torch.int32)
        s2 = torch.full_like(scales, 1 / 1024)
        old = cr._launch_int8_epilogue(acc, s2, None, None, x.dtype)
        assert torch.equal(cr._rot_rescale(acc, s2, x.dtype, rot), cr.rotate(old, rot))


@interpreter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_fp8_preparation_and_dequant(dtype):
    pytest.importorskip("triton")
    torch.manual_seed(185)
    # All encodings (including signed zero, both NaNs and subnormals),
    # a full vector-load tile and a masked tail.
    w = torch.arange(256, dtype=torch.uint8).repeat(18)[:-3].reshape(307, 15).view(fp.FP8)
    for scale in (torch.tensor(.1234567), torch.tensor(1.e-8), torch.tensor(64.125)):
        got = fp.dequant_fp8_to_bf16(w, scale, dtype)
        ref = (w.float() * scale).to(dtype)
        torch.testing.assert_close(got, ref, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(got[ref == 0].signbit(), ref[ref == 0].signbit())
    x = torch.randn(307, 49).t().to(dtype)
    q, s, wt = fp._triton_prepare(x, (64, 307), 3, w)
    qr, sr = fp._quantize_tensor(x)
    assert torch.equal(wt.view(torch.uint8), w.view(torch.uint8).t()) and wt.is_contiguous()
    assert torch.equal(q[:49].view(torch.uint8), qr.view(torch.uint8)) and torch.equal(s, sr)
    assert q[49:].view(torch.uint8).count_nonzero() == 0


def test_auto_vs_forced_modes(monkeypatch):
    monkeypatch.delenv("AITK_DYNAMIC_FP8_BWD_MODE", raising=False)
    assert fp._prefer_fp8_dx(1, 128, 256)
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "auto")
    assert not fp._prefer_fp8_dx(8192, 3072, 16384)
    assert not fp._prefer_fp8_dx(16384, 128, 3072)
    assert not fp._prefer_fp8_dx(16384, 3072, 3072)
    assert fp._prefer_fp8_dx(16384, 3072, 8192)
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "bf16")
    assert not fp._prefer_fp8_dx(32768, 3072, 16384)
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8")
    assert fp._prefer_fp8_dx(1, 128, 256)


def test_resident_transpose_reuse_invalidation_and_paging(monkeypatch):
    from types import SimpleNamespace
    from toolkit.util.ostris_quant import convert_linear_to_ostris

    layer = torch.nn.Linear(32, 48, dtype=torch.bfloat16, bias=False).requires_grad_(False)
    convert_linear_to_ostris(layer, fp.DynamicFP8Quantizer())
    x = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(32, 48, dtype=x.dtype)
    copies = []
    transpose = fp.transpose_fp8_2d

    def record(w):
        copies.append(w.shape)
        return transpose(w)

    def dx():
        return torch.autograd.grad(layer(x), x, g)[0]

    monkeypatch.setattr(fp, "transpose_fp8_2d", record)
    monkeypatch.setattr(fp, "_can_use_scaled_mm", lambda *args: True)
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8")
    monkeypatch.setenv("AITK_FP8_CACHE_WT", "0")
    ref = dx()
    monkeypatch.setenv("AITK_FP8_CACHE_WT", "1")
    assert torch.equal(dx(), ref) and torch.equal(dx(), ref)
    assert len(copies) == 2
    layer.requantize_(torch.randn(48, 32))
    actual = dx()
    assert len(copies) == 3 and not torch.equal(actual, ref)
    layer._layer_memory_manager = SimpleNamespace(staged_cpu_buffers={
        "weight_fp8": layer.weight_fp8.clone(), "weight_scale": layer.weight_scale.clone()})
    assert torch.equal(dx(), actual) and torch.equal(dx(), actual)
    assert len(copies) == 5


def test_compiled_cache_cold_warm_requantize(monkeypatch):
    from torch._dynamo.backends.registry import lookup_backend
    from toolkit.util.ostris_quant import convert_linear_to_ostris

    layer = torch.nn.Linear(32, 48, dtype=torch.bfloat16, bias=False).requires_grad_(False)
    convert_linear_to_ostris(layer, fp.DynamicFP8Quantizer())
    x = torch.randn(32, 32, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(32, 48, dtype=x.dtype)
    monkeypatch.setenv("AITK_FP8_CACHE_WT", "1")
    monkeypatch.setenv("AITK_DYNAMIC_FP8_BWD_MODE", "fp8")
    monkeypatch.setattr(fp, "_can_use_scaled_mm", lambda *a: True)
    graphs, copies = [], []
    lower, transpose = lookup_backend("aot_eager"), fp.transpose_fp8_2d

    def backend(graph, inputs):
        graphs.append(graph)
        return lower(graph, inputs)

    def record(w):
        copies.append(w.shape)
        return transpose(w)

    monkeypatch.setattr(fp, "transpose_fp8_2d", record)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(layer, backend=backend, dynamic=True, fullgraph=True)
        initial = torch.autograd.grad(compiled(x), x, dy)[0]
        assert torch.equal(torch.autograd.grad(compiled(x), x, dy)[0], initial)
        assert len(copies) == 1 and len(graphs) == 1
        layer.requantize_(torch.randn(48, 32))
        assert not torch.equal(torch.autograd.grad(compiled(x), x, dy)[0], initial)
        assert len(copies) == 2 and len(graphs) == 1
    finally:
        torch._dynamo.reset()


@interpreter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_full_tile_quant_bytes_and_nan(dtype):
    # Separate NaNs so tensorwise amax does not poison the finite-code fixture.
    raw = torch.arange(256, dtype=torch.uint8)
    finite = raw[(raw & 127) != 127]
    x = finite.repeat(8192 // finite.numel() + 1)[:8192].view(fp.FP8).to(dtype)
    for nan in (None, 127, 255):
        if nan is not None:
            x[23] = raw[nan:nan + 1].view(fp.FP8).to(dtype)[0]
        q, s = fp._triton_quantize(x, x.shape, 2)
        qr, sr = fp._quantize_tensor(x)
        torch.testing.assert_close(s, sr, rtol=0, atol=0, equal_nan=True)
        assert torch.equal(q.view(torch.uint8), qr.view(torch.uint8))


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") == "1", reason="requires compilation mode")
def test_offline_sm89_vectorized_amax_quant(tmp_path, monkeypatch, capsys):
    import re
    triton = pytest.importorskip("triton")
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(knobs.nvidia, "dump_ptxas_log", True)
    for dtype in ("*bf16", "*fp16"):
        for fn in (fp._partial_amax_kernel, fp._fp8_quant_kernel):
            sig = dict(x=dtype, partials="*fp32", n="i32")
            const = dict(BLOCK=4096, FULL=True)
            if fn is fp._fp8_quant_kernel:
                sig.update(out="*u8", scale_out="*fp32", padded_n="i32", groups="i32")
                const.update(LOCAL=False, REDUCE=512)
            sig.update({name: "constexpr" for name in const})
            attrs = {(fn.arg_names.index(name),): [["tt.divisibility", 16]]
                     for name, ty in sig.items() if ty.startswith("*")}
            binary = triton.compile(ASTSource(fn, sig, const, attrs), target=GPUTarget("cuda", 89, 32),
                                    options={"num_warps": 8})
            assert binary.asm["cubin"].startswith(b"\x7fELF")
            ptx = binary.asm["ptx"]
            assert re.search(r"ld\.global\.(?:v4\.b32|v2\.b64|b128)", ptx)
            if fn is fp._fp8_quant_kernel:
                assert re.search(r"st\.global\.(?:v4\.b32|v2\.b64|b128)", ptx)
            assert "0 bytes spill stores, 0 bytes spill loads" in capsys.readouterr().out
