"""Blockwise ExM state, checkpoint continuity and the actual fused epilogue."""
import os
import subprocess
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from test_foreach_exm import optimizer
from training_extras.vendor.LoraEasyCustomOptimizer import ademamix


def _ten_updates(interpreted):
    from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton

    torch.manual_seed(83)
    initial = torch.randn(17, 31) * .015
    p, q = (torch.nn.Parameter(initial.clone()) for _ in range(2))
    packed, reference = optimizer([p], state_storage_dtype='int8'), optimizer([q], state_storage_dtype='fp32')
    if interpreted:
        packed._triton_backend = lambda *_: exm_triton
    losses = []
    for step in range(10):
        for t, opt in ((p, packed), (q, reference)):
            t.grad = t.detach().clone()
            opt.step()
        losses.append((p.square().mean().item(), q.square().mean().item()))
        if step:
            assert all(a < b for a, b in zip(losses[-1], losses[-2]))
            assert (p - q).norm() < .01 * (q - initial).norm()
    error = (p - q).norm() / (q - initial).norm()
    print(f"ExM ten-step update rel_l2={error.item():.8g}, losses {losses[0]} -> {losses[-1]}")
    assert error < .01
    for k, dtype in (('exp_avg', torch.int8), ('exp_avg_sq', torch.uint8)):
        assert packed.state[p][k].dtype == dtype
        s = packed.state[p][k + '_scale']
        assert s.shape == (3,) and s.dtype == torch.float32 and s.device == p.device


def test_blockwise_cpu_drift_and_resume(tmp_path):
    from test_foreach_exm import test_rawr_resume_after_five_updates_with_pending_gradient as resume
    _ten_updates(False)
    resume(tmp_path, torch.bfloat16, 'int8', True)


def test_blockwise_interpreter_drift_and_resume(tmp_path):
    pytest.importorskip('triton')
    script = """
import sys
from pathlib import Path
from unittest.mock import patch
from test_r3_moss_exm_dpo import _ten_updates
from test_foreach_exm import test_rawr_resume_after_five_updates_with_pending_gradient
from training_extras.optim import resolve
from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton
import torch
_ten_updates(True)
with patch.object(resolve('easy:SimplifiedAdEMAMixExM'), '_triton_backend', lambda *_: exm_triton):
    test_rawr_resume_after_five_updates_with_pending_gradient(Path(sys.argv[1]), torch.bfloat16, 'int8', True)
"""
    subprocess.run([sys.executable, '-B', '-c', "import sys; sys.path.insert(0, 'tests')\n" + script,
                    str(tmp_path)], env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1'), check=True)


def test_rms_codes_small_variance_and_precision_conversion():
    p = torch.nn.Parameter(torch.ones(257))
    fp32 = optimizer([p])
    assert fp32.state_storage_dtype == torch.float32
    p.grad = torch.zeros_like(p)
    fp32.step()
    state = fp32.state[p]
    state['exp_avg_sq'].fill_(1e-12)
    state['exp_avg_sq'][0] = 4e-8
    packed = optimizer([p], state_storage_dtype='int8')
    packed.load_state_dict(fp32.state_dict())
    assert packed.state[p]['exp_avg_sq'][1] == 18
    assert packed.state[p]['exp_avg_sq'][-1] == 255
    automatic = optimizer([p])
    automatic.load_state_dict(packed.state_dict())
    assert automatic.state_storage_dtype == torch.int8
    for k, v in packed.state[p].items():
        assert torch.equal(v, automatic.state[p][k])
    restored = optimizer([p], state_storage_dtype='fp32')
    restored.load_state_dict(packed.state_dict())
    assert restored.state[p]['exp_avg_sq'][1] > 0
    torch.testing.assert_close(restored.state[p]['exp_avg_sq'][[0, -1]],
                               state['exp_avg_sq'][[0, -1]], atol=0, rtol=2e-7)


def test_host_slab_one_upload_and_download(monkeypatch):
    p = torch.nn.Parameter(torch.ones(3, 7))
    opt = optimizer([p], state_storage_dtype='fp32')
    real_zeros, real_copy = torch.zeros, torch.Tensor.copy_
    pinned, transfers = [], []
    def allocate(shape, *, pin_memory, **opts):
        slab = real_zeros(shape, **opts)
        pinned.append(slab)
        return slab

    monkeypatch.setattr(torch, 'zeros', allocate)
    monkeypatch.setattr(torch.Tensor, 'is_cuda', property(lambda t: t is p))
    monkeypatch.setattr(torch.Tensor, 'is_pinned', lambda t: any(t is s or t._base is s for s in pinned))
    monkeypatch.setattr(torch.cuda, 'stream', lambda _: nullcontext())
    def copy(dst, src, **kwargs):
        transfers.append((dst.shape, src.shape))
        return real_copy(dst, src, **kwargs)
    monkeypatch.setattr(torch.Tensor, 'copy_', copy)
    state = opt._moments(p, True)
    pipe = ademamix._MomentPipeline(torch.device('cpu'), Mock(), Mock())
    staged, dma = pipe.prepare([state])
    staged[0]['exp_avg'].fill_(2)
    staged[0]['exp_avg_sq'].fill_(3)
    pipe.updated(dma)
    pipe.finish()
    assert len(pinned) == 1 and transfers == [((2, 3, 7), (2, 3, 7))] * 2
    assert torch.equal(state['exp_avg'], torch.full_like(p, 2))
    assert torch.equal(state['exp_avg_sq'], torch.full_like(p, 3))


def test_offline_sm89_blockwise_epilogue(tmp_path, monkeypatch, capsys):
    triton = pytest.importorskip('triton')
    from triton import knobs
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton as k

    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path))
    monkeypatch.setattr(knobs.nvidia, 'dump_ptxas_log', True)
    for dtype in ('*bf16', '*fp32'):
        for first, local in ((True, False), (False, False), (False, True)):
            fn = k._moments
            sig = dict.fromkeys(fn.arg_names, 'fp32')
            pointers = dict(G='*fp32', P=dtype, M='*i8', V='*u8', EPS='*fp32', AGREEMENTS='*i64',
                            PART='*i32', DENOM='*fp32', RP='*i32', RM='*fp32', RV='*fp32',
                            MS='*fp32', VS='*fp32', SCALE='*fp32', n='i32')
            constants = dict(FIRST=first, BELIEF=True, CAUTIOUS=True, LOCAL=local, EPS_PTR=True, MODE=1, B=256)
            sig.update(pointers, **dict.fromkeys(constants, 'constexpr'))
            binary = triton.compile(ASTSource(fn, sig, constants), target=GPUTarget('cuda', 89, 32),
                                    options={'enable_fp_fusion': False})
            assert '.target sm_89' in binary.asm['ptx'] and binary.asm['cubin'].startswith(b'\x7fELF')
            assert '0 bytes spill stores, 0 bytes spill loads' in capsys.readouterr().out
