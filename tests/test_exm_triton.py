"""CPU fallback, CPU interpretation of the CUDA kernels, and offline sm_89 compilation."""
import os
import importlib
from collections import defaultdict
from pathlib import Path
import subprocess
import sys
import runpy
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
import torch

from training_extras.optim import create_optimizer, resolve


ROOT = Path(__file__).resolve().parents[1]
MOSS = dict(alpha=1., beta1_warmup=900, betas=(.99, .997), min_beta1=.95,
            amsgrad_min_decay_rate=.96, amsgrad_max_decay_rate=.96, weight_decay=.03,
            use_adabelief=True, update_strategy='cautious', torch_compile=False)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_cpu_gate_checkpoint_and_scalar(dtype, monkeypatch):
    ademamix = importlib.import_module(resolve('easy:SimplifiedAdEMAMixExM').__module__)

    def unexpected(*args):
        pytest.fail('CPU attempted to select a CUDA backend')

    monkeypatch.setattr(ademamix, '_exm_cuda_backend', unexpected)
    torch.manual_seed(13)
    p = torch.nn.Parameter(torch.randn(3, 11).to(dtype) * .02)
    q = torch.nn.Parameter(p.detach().clone())
    fast = create_optimizer([p], 'easy:SimplifiedAdEMAMixExM', 5e-5, MOSS)
    scalar = create_optimizer([q], 'easy:SimplifiedAdEMAMixExM', 5e-5, dict(MOSS, foreach=False))
    for _ in range(10):
        q.grad = torch.randn_like(q) * .002
        p.grad = q.grad.clone()
        rng = torch.get_rng_state()
        scalar.step()
        end = torch.get_rng_state()
        torch.set_rng_state(rng)
        fast.step()
        assert torch.equal(end, torch.get_rng_state())
        ref_group = scalar.state_dict()['param_groups'][0].copy()
        # Scalar adaptive_eps caches these device constants. Wave 1 grouped
        # normalization already omits them. Both checkpoint forms load.
        for key in ('eps_t', 'eps2_t', 'eps_floor_t'):
            ref_group.pop(key, None)
        assert fast.state_dict()['param_groups'][0] == ref_group
        assert 'use_triton' not in fast.state_dict()['param_groups'][0]
        assert fast.state[p].keys() == scalar.state[q].keys()
        torch.testing.assert_close(p, q, rtol=0, atol=1e-6 if dtype == torch.float32 else 1e-4)


def _interpret():
    from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton

    torch.manual_seed(39)
    maxima = defaultdict(float)
    # Cross first/steady, both reductions, tails, BF16 RNG order, different
    # state precision, adaptive and constant epsilon, disabled options.
    for n in (31, 2051):
        for dtype, storage in ((torch.float32, torch.float32), (torch.bfloat16, torch.bfloat16),
                               (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)):
            p = torch.nn.Parameter(torch.randn(n, dtype=dtype) * .02)
            q = torch.nn.Parameter(p.detach().clone())
            opts = dict(MOSS, state_storage_dtype=storage, use_newton_schulz=False,
                        use_stable_spam_clipping=False)
            if dtype != storage:
                opts.update(use_adabelief=False, update_strategy='unmodified', eps_floor=None)
            ref = create_optimizer([q], 'easy:SimplifiedAdEMAMixExM', 5e-5, dict(opts, foreach=False))
            candidate = create_optimizer([p], 'easy:SimplifiedAdEMAMixExM', 5e-5, opts)
            # Substitute only the backend selector. step(), normalization, state
            # initialization/writeback and the kernel launcher all run normally.
            candidate._triton_backend = lambda *_: exm_triton
            for step in range(10):
                q.grad = torch.randn_like(q) * .002
                if step == 3:
                    q.grad.mul_(2000)  # exercise RMS > 1 and saturated adaptive epsilon
                if step == 4:
                    q.grad.zero_()
                p.grad = q.grad.clone()
                before = torch.get_rng_state()
                ref.step()
                end = torch.get_rng_state()
                torch.set_rng_state(before)
                candidate.step()
                assert torch.equal(end, torch.get_rng_state())
                assert candidate.state[p].keys() == ref.state[q].keys()
                for key, actual, expected in [('weight', p, q), *[(k, val, ref.state[q][k])
                                               for k, val in candidate.state[p].items()]]:
                    assert actual.dtype == expected.dtype
                    err = (actual.float() - expected.float()).abs().max().item()
                    maxima[str(actual.dtype)] = max(maxima[str(actual.dtype)], err)
                    assert err < (1e-6 if actual.dtype == torch.float32 else 1e-4), (
                        dtype, storage, n, step + 1, key, err)
    print('Ten-step interpreted elementwise maxima:', dict(maxima), flush=True)

    # Isolate the new grouped clipping path with the complete ExM update.
    # Native BF16 inputs, oversized FP32 scratch, late/zero gradients, spike
    # clipping, stochastic rounding and all three scalar histories are covered.
    for dtype in (torch.bfloat16, torch.float32):
        for budget in (128 * 1024**2, 4096):
            ps = [torch.nn.Parameter(torch.randn(shape).to(dtype) * .02)
                  for shape in [(33, 65), (65, 33), (33, 65)]]
            qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
            opts = dict(MOSS, foreach_chunk_bytes=budget, state_storage_dtype=dtype)
            with patch.dict(os.environ, AITK_EXM_OPT_V2='0'):
                old = create_optimizer(qs, 'easy:SimplifiedAdEMAMixExM', 5e-5, opts)
            new = create_optimizer(ps, 'easy:SimplifiedAdEMAMixExM', 5e-5, opts)
            new._triton_backend = old._triton_backend = lambda *_: exm_triton
            worst = 0.
            for step in range(10):
                for i, (p, q) in enumerate(zip(ps, qs)):
                    q.grad = None if i == 2 and step == 0 else torch.randn_like(q) * .002
                    if step == 3:
                        q.grad[0].mul_(4000)
                    elif step == 5:
                        q.grad.zero_()
                    p.grad = None if q.grad is None else q.grad.clone()
                start = torch.get_rng_state()
                old.step()
                end = torch.get_rng_state()
                torch.set_rng_state(start)
                new.step()
                assert torch.equal(end, torch.get_rng_state())
                for p, q in zip(ps, qs):
                    if p.grad is not None:
                        assert torch.equal(p.grad, q.grad)
                    assert new.state[p].keys() == old.state[q].keys()
                    for actual, ref in [(p, q), *[(v, old.state[q][k]) for k, v in new.state[p].items()]]:
                        err = (actual.float() - ref.float()).abs().max().item()
                        worst = max(worst, err)
                        assert err < (1e-5 if actual.dtype == torch.bfloat16 else 1e-6), (step, dtype, err)
            print(f'Ten-step StableSPAM + ExM v2 vs v1 {dtype=} {budget=} max_abs={worst}', flush=True)

    # Exercise the existing RAWR pending-gradient/save/restore fixture through
    # the real fused launcher, including stochastic BF16 writeback after resume.
    old_test = runpy.run_path(str(ROOT / 'tests/test_foreach_exm.py'))
    exm = resolve('easy:SimplifiedAdEMAMixExM')
    with patch.object(exm, '_triton_backend', lambda *_: exm_triton):
        for save_fused in (True, False):
            with TemporaryDirectory() as tmp:
                old_test['test_rawr_resume_after_five_updates_with_pending_gradient'](
                    Path(tmp), torch.bfloat16, torch.bfloat16, save_fused)

        # Same-shape BMM, mixed orientations, and individually oversized FFN
        # factors all hand off their projection scale to the elementwise kernel.
        for budget in (128 * 1024**2, 4096):
            ps = [torch.nn.Parameter(torch.randn(s) * .02) for s in [(33, 65), (65, 33)] * 2]
            qs = [torch.nn.Parameter(p.detach().clone()) for p in ps]
            opts = dict(MOSS, foreach_chunk_bytes=budget, state_storage_dtype=torch.float32)
            fast = exm(ps, lr=5e-5, **opts)
            scalar = exm(qs, lr=5e-5, foreach=False, **opts)
            for step in range(10):
                for p, q in zip(ps, qs):
                    q.grad = torch.randn_like(q) * .002
                    p.grad = q.grad.clone()
                fast.step()
                scalar.step()
                for p, q in zip(ps, qs):
                    torch.testing.assert_close(p.grad, q.grad, rtol=0, atol=0)
                    torch.testing.assert_close(p, q, rtol=0, atol=1e-6)
                    for key, value in fast.state[p].items():
                        torch.testing.assert_close(value, scalar.state[q][key], rtol=0, atol=1e-6)


def test_interpreted_kernel_vs_scalar(tmp_path):
    pytest.importorskip('triton')
    subprocess.run([sys.executable, '-B', '-c',
                    "import runpy; runpy.run_path('tests/test_exm_triton.py')['_interpret']()"],
                   cwd=ROOT, env=dict(os.environ, TRITON_INTERPRET='1', CUDA_VISIBLE_DEVICES='-1',
                                      PYTHONDONTWRITEBYTECODE='1', TEMP=str(tmp_path), TMP=str(tmp_path)), check=True)


def test_optional_backend_fallback(monkeypatch):
    import builtins
    module = importlib.import_module(resolve('easy:SimplifiedAdEMAMixExM').__module__)
    backend = module._exm_cuda_backend.__wrapped__
    monkeypatch.setattr(torch.version, 'cuda', '13.0')
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (7, 5))
    assert backend(torch.device('cuda:0')) is None
    monkeypatch.setattr(torch.cuda, 'get_device_capability', lambda _: (8, 9))
    original = builtins.__import__

    def missing(name, globals=None, locals=None, fromlist=(), level=0):
        if 'exm_triton' in (fromlist or ()):
            raise ImportError('optional Triton backend unavailable')
        return original(name, globals, locals, fromlist, level)

    with patch.object(builtins, '__import__', missing):
        assert backend(torch.device('cuda:0')) is None


def test_offline_ada_compilation(tmp_path, monkeypatch):
    triton = pytest.importorskip('triton')
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from training_extras.vendor.LoraEasyCustomOptimizer import exm_triton as k

    monkeypatch.setenv('TRITON_CACHE_DIR', str(tmp_path))
    target = GPUTarget('cuda', 89, 32)

    def compile_kernel(fn, pointers, consts):
        sig = {name: 'fp32' for name in fn.arg_names}
        sig.update(pointers, **{name: 'constexpr' for name in consts})
        sig['n'] = 'i32'
        binary = triton.compile(ASTSource(fn, sig, constexprs=consts), target=target,
                                options={'enable_fp_fusion': False})
        ptx, cubin = binary.asm['ptx'], binary.asm['cubin']
        assert '.target sm_89' in ptx and f'.entry {fn.__name__}(' in ptx
        assert cubin[:6] == b'\x7fELF\x02\x01' and int.from_bytes(cubin[18:20], 'little') == 190  # ELF64 EM_CUDA
        if fn.__name__.startswith('_spam_'):
            print(f"sm_89 {fn.__name__} {pointers['G']} PTX={len(ptx)} CUBIN={len(cubin)} bytes")

    for dtype in ('*fp32', '*bf16'):
        compile_kernel(k._spam_max, dict(G=dtype, PART='*fp32', tiles='i32'), dict(B=1024))
        compile_kernel(k._spam_clip, dict(G=dtype, OUT='*fp32', MAX='*fp32', OLD='*fp32', NEW='*fp32'),
                       dict(B=1024))
        ptr = dict(G='*fp32', M=dtype, PART='*i32', SCALE='*fp32')
        for mode in (0, 1, 2):
            compile_kernel(k._agreement_counts, ptr, dict(MODE=mode, B=1024))
        noise = '*i32' if dtype == '*bf16' else '*fp32'
        ptr.update(V=dtype, AGREEMENTS='*i64', DENOM='*fp32', RM=noise, RV=noise)
        for weight in ('*fp32', '*bf16'):
            ptr.update(P=weight, RP='*i32' if weight == '*bf16' else '*fp32')
            for first, belief, cautious, local, eps_ptr in (
                    (True, True, True, True, True), (False, True, True, True, True),
                    (False, True, True, False, True), (False, False, False, False, False)):
                compile_kernel(k._moments, dict(ptr, EPS='*fp32' if eps_ptr else 'fp32'),
                               dict(FIRST=first, BELIEF=belief, CAUTIOUS=cautious, LOCAL=local,
                                    EPS_PTR=eps_ptr, MODE=1 if belief else 2, B=1024))
        compile_kernel(k._finish, dict(G='*fp32', DENOM='*fp32', P=dtype, COUNT='*i64', RP='*i32'),
                       dict(B=1024))
    compile_kernel(k._spam_normalize, {name: '*fp32' for name in ('G', 'NORM', 'OLD_M', 'OLD_V', 'NEW_M', 'NEW_V')},
                   dict(B=1024))
    if os.environ.get('CUDA_VISIBLE_DEVICES') == '-1':
        assert not torch.cuda.is_initialized()
