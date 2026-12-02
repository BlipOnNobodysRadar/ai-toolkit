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
