"""INT8 backward on real projection widths with CPU ATen and Triton."""
import os

import pytest
import torch

from toolkit.util import convrot_quant as cr
from test_dynamic_fp8_backward import metrics


pytestmark = pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1",
                                reason="run with TRITON_INTERPRET=1")


@pytest.mark.parametrize("width", [3072, 5376])
def test_dit_int8_vjp(width):
    pytest.importorskip("triton")
    torch.manual_seed(207 + width)
    m = 129
    q = torch.randint(-100, 101, (width, width), dtype=torch.int8)
    qt = cr.transpose_i8_2d(q)
    assert qt.is_contiguous() and torch.equal(qt, q.t())
    g = torch.randn(width, m).bfloat16().t()  # Non-contiguous upstream gradient
    g[0] = 0
    g[:, ::173] *= 3
    base = torch.randn(width).mul_(.35).exp_() / (58 * width ** .5)
    for scenario in ("nonuniform", "channel-outliers", "extreme"):
        scales = base.clone()
        if scenario == "channel-outliers":
            scales[::211] *= 8
        elif scenario == "extreme":
            scales[1] *= 128
        gq, gs = cr.convrot_int8_grad_quant(g, scales)
        ref_q, ref_s = cr.quantize_int8_rows(g.float() * scales)
        assert torch.equal(gq[:m], ref_q) and torch.equal(gs[:m], ref_s)
        assert gq[m:].count_nonzero() == 0 and torch.all(gs[m:] == 1)
        acc = torch._int_mm(gq, qt.t())[:m]
        dx = cr._launch_int8_epilogue(acc, gs, None, None, g.dtype)
        reference = g @ (q.to(g.dtype) * scales.to(g.dtype)[:, None])
        spread = (scales.max() / scales.min()).item()
        cos, rel, _ = metrics(f"INT8 {m}x{width}x{width} {scenario} spread={spread:.3f}", dx, reference)
        assert dx[0].count_nonzero() == 0
        # Extreme single-channel leverage is distribution-dependent; report
        # the measurement so the exact STE can be selected for such weights.
        if scenario != "extreme":
            assert cos > .998 and rel < .064
        # Full input and output dimensions, including the inverse rotation.
        # Use two M tiles for the CPU interpreter's integer MMA emulation.
        grouped = cr._grouped_int8_dx(g[:17], q, scales, 256)
        exact = cr.rotate(reference[:17], 256)
        cos, rel, _ = metrics(f"grouped INT8 17x{width}x{width} {scenario}", grouped, exact)
        assert cos > .999 and grouped[0].count_nonzero() == 0
        if scenario == "extreme":
            # The default keeps the original dense inverse rotation.
            dense_rot = cr.rotate(cr._grouped_int8_dx(g[:17], q, scales, 1), 256)
            assert metrics(f"grouped INT8 dense inverse {width} extreme", dense_rot, exact)[0] > .999


def test_rotation_modes(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("triton")
    # Exercise dispatch without creating a CUDA tensor or opening a device.
    x = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, shape=(129, 3072))
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.delenv("AITK_CONVROT_FUSED_ROTATION", raising=False)
    for mode, expected in [(None, (True, False)), ("off", (False, False)),
                           ("backward", (False, True)), ("both", (True, True))]:
        if mode is not None:
            monkeypatch.setenv("AITK_CONVROT_FUSED_ROTATION", mode)
        assert tuple(cr._fuse_rotation(x, 256, d) for d in ("forward", "backward")) == expected


def test_epilogue_tail_and_bias():
    pytest.importorskip("triton")
    torch.manual_seed(2347)
    i = torch.randint(-200000, 200000, (11, 799), dtype=torch.int32)
    a, w, b = torch.rand(11), torch.rand(799), torch.randn(799)
    for bias in (None, b):
        actual = cr._launch_int8_epilogue(i, a, w, bias, torch.float32)
        ref = i.float() * (a[:, None] * w)
        if bias is not None:
            ref += bias
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@pytest.mark.parametrize("rot", [16, 64, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rot_fusions_match_dense_boundaries(rot, dtype):
    pytest.importorskip("triton")
    torch.manual_seed(767)
    # Cover every signed basis coefficient, then multiple data blocks and
    # an incomplete 1024-column output tile on a strided input.
    for x in (torch.eye(rot, dtype=dtype), torch.randn(5 * rot, 11).to(dtype).t()):
        x[0].zero_()
        rot_x = cr.rotate(x, rot)
        q_ref, s_ref = cr.quantize_int8_rows(rot_x)
        q, s = cr._rot_quant(x, rot, 127)
        assert torch.equal(q[:len(x)], q_ref) and torch.equal(s[:len(x)], s_ref)
        assert q[len(x):].count_nonzero() == 0 and torch.all(s[len(x):] == 1)
        acc = torch.randint(-5000, 5000, x.shape, dtype=torch.int32)
        dx = cr._rot_rescale(acc, s, dtype, rot)
        ref = cr.rotate((acc.float() * s[:len(x), None]).to(dtype), rot)
        torch.testing.assert_close(dx, ref, rtol=0, atol=0)


def test_grouped_tail_and_weight_strides():
    pytest.importorskip("triton")
    torch.manual_seed(312)
    g = torch.randn(2051, 21).half().t()
    scales = torch.rand(2051)
    w = torch.randint(-128, 128, (80, 2051), dtype=torch.int8).t()
    dx = cr._grouped_int8_dx(g, w, scales, 16)
    ref = torch.zeros_like(dx, dtype=torch.float32)
    for start in range(0, 2051, 128):
        sl = slice(start, start + 128)
        q, s = cr.quantize_int8_rows(g[:, sl].float() * scales[sl])
        ref += (q.int() @ w[sl].int()).float() * s[:, None]
    torch.testing.assert_close(dx, cr.rotate(ref.half(), 16), atol=0, rtol=0)


@pytest.mark.parametrize("rot", [16, 64, 256])
def test_rot_quant_integer_boundary_matches_both_paths(rot):
    torch.manual_seed(767)
    x = torch.randint(-128, 128, (37, 3072)).bfloat16()
    x[0].zero_()
    rotated = cr.rotate(x, rot).contiguous()
    q, s = cr._rot_quant(x, rot, 127)
    qr, sr = cr._int8_act_quant_padded(rotated)
    assert torch.equal(q, qr) and torch.equal(s, sr)
    qr, sr = torch.zeros_like(q), torch.ones_like(s)
    cr._get_int8_kernels()[0][(len(x),)](rotated, qr, sr, 3072, QMAX=127, BLOCK_K=2048)
    assert torch.equal(q, qr) and torch.equal(s, sr)


def test_two_region_prep_and_frozen_cache():
    torch.manual_seed(89)
    g = torch.randn(131, 35).bfloat16().t()
    g[0].zero_()
    scales = torch.rand(131)
    w = torch.randint(-128, 128, (269, 131), dtype=torch.int8).t()
    expected_q, expected_s = cr._int8_act_quant_padded(g.float() * scales)
    for cache in (False, True):
        q, gs, wt = cr._vendor_backward_prepare(g, scales, w, cache)
        assert torch.equal(q, expected_q) and torch.equal(gs, expected_s)
        assert wt.is_contiguous() and torch.equal(wt, w.t())
        assert (w in cr._wt_cache) == cache
    q, gs, hit = cr._vendor_backward_prepare(g * 2, scales, w, True)
    assert hit is wt and torch.equal(q, expected_q)
    assert torch.equal(gs[:35], cr.quantize_int8_rows(g.float() * 2 * scales)[1])
    w[0].add_(1)
    _, _, miss = cr._vendor_backward_prepare(g, scales, w, True)
    assert miss is not hit and torch.equal(miss, w.t())


def test_streamed_wide_prep():
    torch.manual_seed(73)
    k = 28672
    g = torch.randn(k, 3).bfloat16().t()
    scales = torch.rand(k)
    w = torch.randint(-128, 128, (k, 7), dtype=torch.int8)
    codes, row_scales = cr._int8_act_quant_padded(g.float() * scales)
    q, s, wt = cr._vendor_backward_prepare(g, scales, w, False)
    assert torch.equal(q, codes) and torch.equal(s, row_scales) and torch.equal(wt, w.t())


@pytest.mark.parametrize("codes_only", [False, True])
def test_requantization_releases_resident_transpose(codes_only):
    quant = cr.ConvRotInt8Quantizer(16)
    module = torch.nn.Linear(32, 32)
    w = module.weight.detach()
    quant.quantize_(module, w)
    old = module.cr8_qdata
    cr._vendor_backward_prepare(torch.ones(2, 32), quant._scales(module), old, True)
    assert old in cr._wt_cache
    (quant.requantize_codes_ if codes_only else quant.requantize_)(module, -w)
    assert old not in cr._wt_cache and module.cr8_qdata not in cr._wt_cache


def test_resident_cache_through_compiled_backward(monkeypatch):
    from toolkit.util.ostris_quant import convert_linear_to_ostris, get_ostris_quantizer
    monkeypatch.setattr(cr, "_int8_gemm_supported", lambda device: True)
    # Exercise the vendor preparation on CPU with the same arguments the
    # registered backward supplies on CUDA.
    seen = []
    def interpreted_dx(g, w, scales, rot, cache_wt):
        q, gs, wt = cr._vendor_backward_prepare(g, scales, w, cache_wt)
        seen.append(wt)
        acc = torch._int_mm(q, wt.t())[:len(g)]
        return cr.rotate((acc.float() * gs[:len(g), None]).to(g.dtype), rot)
    monkeypatch.setattr(cr, "_int8_dx", interpreted_dx)
    layer = torch.nn.Linear(32, 32).requires_grad_(False)
    convert_linear_to_ostris(layer, get_ostris_quantizer("convrot8"))
    run = torch.compile(layer, backend="aot_eager", fullgraph=True)
    x = torch.randn(17, 32, requires_grad=True)
    results = []
    for mode in ("0", "1", "1", "0"):
        monkeypatch.setenv("AITK_CONVROT_CACHE_WT", mode)
        results.append(torch.autograd.grad(run(x).sum(), x)[0])
    assert seen[0] is not seen[1] and seen[1] is seen[2]
    assert seen[3] is not seen[2] and layer.cr8_qdata not in cr._wt_cache
    assert all(torch.equal(dx, results[0]) for dx in results)
