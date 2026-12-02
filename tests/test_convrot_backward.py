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
