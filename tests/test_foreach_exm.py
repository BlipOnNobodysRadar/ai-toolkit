"""CPU coverage for the MOSS ExM recipe and its scalar reference.

Full-shape timing: python -m testing.bench_foreach_exm --count-dispatch
"""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from training_extras import rawr_checkpoint as rc, rawr_stochastic as rs
from training_extras.optim import create_optimizer, create_scheduler, lora_plus_groups
from toolkit.optimizer import get_optimizer
from toolkit.optimizers import pending_grads


MOSS = dict(alpha=1, beta1_warmup=900, betas=(.99, .997), min_beta1=.95,
            amsgrad_max_decay_rate=.96, amsgrad_min_decay_rate=.96,
            use_adabelief=True, update_strategy='cautious', torch_compile=False)
LR = 5e-5


def optimizer(params, **options):
    return create_optimizer(params, 'easy:SimplifiedAdEMAMixExM', LR, {**MOSS, **options})


def parameters(dtype):
    return [torch.nn.Parameter(torch.randn(shape).to(dtype)) for shape in
            [(8, 16), (16, 8), (8, 16), (3,), (), (3, 2, 2)]]


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('storage', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('wd', [0., .01])
def test_ten_step_moss_parity(dtype, storage, wd, monkeypatch):
    torch.manual_seed(431)
    params = parameters(dtype)
    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opts = dict(state_storage_dtype=storage, weight_decay=wd)
    fast, scalar = optimizer(params, **opts), optimizer(refs, foreach=False, **opts)
    observed = Mock(wraps=torch._foreach_addcmul_)
    monkeypatch.setattr(torch, '_foreach_addcmul_', observed)
    maxima = dict(weights=0., state=0.)
    for step in range(10):
        for i, (p, q) in enumerate(zip(params, refs)):
            # Both late gradients and zero-norm rows among active parameters.
            p.grad = None if i == 3 and step % 3 == 0 else torch.randn_like(p)
            if i == 2 and step in (0, 5):
                p.grad.zero_()
            q.grad = None if p.grad is None else p.grad.clone()
        rng = torch.get_rng_state()
        scalar.step()
        expected_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        fast.step()
        assert torch.equal(expected_rng, torch.get_rng_state())
        for p, q in zip(params, refs):
            diff = (p.float() - q.float()).abs().max().item()
            maxima['weights'] = max(maxima['weights'], diff)
            assert diff < (1e-5 if dtype == torch.float32 else 1e-3)
            assert fast.state[p].keys() == scalar.state[q].keys()
            for key, value in fast.state[p].items():
                ref = scalar.state[q][key]
                assert value.dtype == ref.dtype and value.shape == ref.shape
                diff = (value.float() - ref.float()).abs().max().item()
                maxima['state'] = max(maxima['state'], diff)
                assert diff < (1e-3 if value.dtype == torch.bfloat16 else 1e-5), key
    assert any(len(call.args[0]) > 1 for call in observed.call_args_list)
    print(f'{dtype=} {storage=} {wd=} {maxima=}')


@pytest.mark.parametrize('dtype,storage', [(torch.float32, torch.float32),
                                          (torch.bfloat16, torch.float32),
                                          (torch.bfloat16, torch.bfloat16)])
@pytest.mark.parametrize('save_fast', [True, False])
def test_rawr_resume_after_five_updates_with_pending_gradient(tmp_path, dtype, storage, save_fast):
    torch.manual_seed(493)
    opts = dict(weight_decay=.01, state_storage_dtype=storage)
    schedule = dict(warmup_steps=2, first_cycle_max_steps=7, d=.9, gamma=.9, min_lr=1e-6)
    accumulation = SimpleNamespace(gradient_accumulation_steps=2, gradient_accumulation=1)
    params = parameters(dtype)
    base = optimizer(params, foreach=save_fast, **opts)
    config = rc.configuration(base, 10, schedule)
    sched = create_scheduler(base, 'easy:RAWR', 10, schedule)

    def advance(opt, scheduler):
        for p in opt.param_groups[0]['params']:
            grad = torch.randn_like(p)
            p.grad = grad if p.grad is None else p.grad + grad
        opt.step()
        scheduler.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(5):
        advance(base, sched)
    location = pending_grads.GRAD if save_fast else pending_grads.HIDDEN
    pending_grads.restore(params[0], torch.randn_like(params[0]), location)
    trainer = SimpleNamespace(train_config=accumulation, optimizer=base, grad_accumulation_step=2, step_num=5)
    pending = rc.training_state(trainer, 5)
    assert pending['gradient_locations'][0][0] == location
    pending_grads.materialize(base)
    pending['stochastic'] = dict(supported=True, rng=rs.rng_state())
    path = tmp_path / 'optimizer.pt'
    rc.atomic_save(rc.add_state(base.state_dict(), sched, config, 5, pending), path)
    copies = [torch.nn.Parameter(p.detach().clone()) for p in params]
    saved = torch.load(path, map_location='cpu', weights_only=True)
    payload = rc.capture(saved)
    resumed = optimizer(copies, foreach=True, **opts)
    resumed.load_state_dict(saved)
    resumed.param_groups[0]['lr'] = resumed.param_groups[0]['initial_lr'] = LR
    sched2 = create_scheduler(resumed, 'easy:RAWR', 10, schedule)
    assert rc.restore(sched2, payload, config, 5)
    assert rc.restore_training_state(resumed, payload, accumulation, 5) == 2
    assert torch.equal(copies[0].grad, params[0].grad)
    for _ in range(5):
        advance(base, sched)
    end_rng = torch.get_rng_state()
    rs.restore_rng(payload['payload']['training_state']['stochastic']['rng'])
    for _ in range(5):
        advance(resumed, sched2)
    assert torch.equal(end_rng, torch.get_rng_state())
    assert sched.state_dict() == sched2.state_dict()
    for p, q in zip(params, copies):
        tol = 0. if save_fast else (1e-3 if dtype == torch.bfloat16 else 1e-5)
        torch.testing.assert_close(p, q, rtol=0, atol=tol)
        for k, v in base.state[p].items():
            torch.testing.assert_close(v, resumed.state[q][k], rtol=0,
                                       atol=0. if save_fast else (1e-3 if v.dtype == torch.bfloat16 else 1e-5))


def test_chunk_budget_dtype_missing_grad_oversize_and_closure(monkeypatch):
    params = [torch.nn.Parameter(torch.ones(n, dtype=d)) for n, d in
              [(8, torch.float32)] * 5 + [(8, torch.bfloat16), (50, torch.float32)]]
    opt = optimizer(params, foreach_chunk_bytes=640)
    for p in params[1:]:
        p.grad = torch.ones_like(p)
    calls = Mock(wraps=opt._foreach_chunk)
    scalar = Mock(wraps=opt._scalar_param)
    monkeypatch.setattr(opt, '_foreach_chunk', calls)
    monkeypatch.setattr(opt, '_scalar_param', scalar)
    assert opt.step(lambda: torch.is_grad_enabled())
    assert [len(c.args[1]) for c in calls.call_args_list] == [2, 2, 1]
    assert scalar.call_count == 1 and scalar.call_args.args[0] is params[-1]
    assert params[0] not in opt.state


def test_two_workspaces_take_separate_slices(monkeypatch):
    params = [torch.nn.Parameter(torch.ones(s)) for s in [(8, 48), (48, 8)] * 4]
    opt = optimizer(params, foreach_chunk_bytes=32768)
    updates = Mock(wraps=opt._update_moments_and_weights)
    matrices = Mock(wraps=opt._batch_newton_schulz)
    monkeypatch.setattr(opt, '_update_moments_and_weights', updates)
    monkeypatch.setattr(opt, '_batch_newton_schulz', matrices)
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()
    assert [len(call.args[1]) for call in updates.call_args_list] == [2] * 4
    assert [(len(call.args[0]), call.args[1]) for call in matrices.call_args_list] == [(2, 8), (2, 48)] * 2


def test_rank512_cautious_signs_after_transposed_gemm():
    # A contiguous copy of the tall factor's transpose previously flipped a
    # sign and changed an FP32 weight by >2e-5 on the second update.
    torch.manual_seed(917)
    params = [torch.nn.Parameter(torch.randn(shape) * .02) for shape in [(512, 3072), (3072, 512)]]
    refs = [torch.nn.Parameter(p.detach().clone()) for p in params]
    opts = dict(weight_decay=.01, state_storage_dtype=torch.float32)
    fast, scalar = optimizer(params, **opts), optimizer(refs, foreach=False, **opts)
    for _ in range(2):
        for p, q in zip(params, refs):
            p.grad = torch.randn_like(p) * .002
            q.grad = p.grad.clone()
        fast.step()
        scalar.step()
        for p, q in zip(params, refs):
            torch.testing.assert_close(p, q, atol=1e-5, rtol=0)
            torch.testing.assert_close(fast.state[p]['exp_avg'], scalar.state[q]['exp_avg'], atol=1e-5, rtol=0)


def test_overlapping_parameters_keep_scalar_update_order():
    def layers():
        values = torch.arange(6, dtype=torch.bfloat16)
        return [torch.nn.Parameter(values[:4]), torch.nn.Parameter(values[2:])]
    a, b = layers(), layers()
    fast, scalar = optimizer(a), optimizer(b, foreach=False)
    for i in range(3):
        for j, (p, q) in enumerate(zip(a, b)):
            p.grad = torch.full_like(p, (i + 1) * (j - .5))
            q.grad = p.grad.clone()
        rng = torch.get_rng_state()
        fast.step()
        torch.set_rng_state(rng)
        scalar.step()
        for p, q in zip(a, b):
            assert torch.equal(p, q)


@pytest.mark.parametrize('options', [dict(use_compass=True), dict(update_strategy='grams'),
                                     dict(stochastic_rounding=True), dict(kahan_sum=True), dict(d_coef=1.),
                                     dict(update_strategy_scale=.5), dict(weight_decouple=False)])
def test_exotic_falls_back(options, monkeypatch):
    opt = optimizer(parameters(torch.float32), **options)
    monkeypatch.setattr(opt, '_foreach_chunk', Mock(side_effect=AssertionError('unexpected grouped step')))
    p = opt.param_groups[0]['params'][0]
    p.grad = torch.ones_like(p)
    opt.step()
    assert 'exp_avg' in opt.state[p]


def test_sparse_keeps_scalar_error():
    from pytorch_optimizer.base.exception import NoSparseGradientError
    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.sparse_coo_tensor([[1]], [2.], (3,))
    with pytest.raises(NoSparseGradientError):
        optimizer([p]).step()


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_krea_single_caption_batch(dtype):
    from extensions_built_in.diffusion_models.krea2.src.pipeline import pad_text_features
    features = torch.randn(4, 6).T.requires_grad_()
    batch, mask = pad_text_features([features], torch.device('cpu'), dtype)
    torch.testing.assert_close(batch[0], features.to(dtype), rtol=0, atol=0)
    assert batch.untyped_storage().data_ptr() != features.untyped_storage().data_ptr()
    assert batch.is_contiguous()
    assert torch.equal(mask, torch.ones(1, 6, dtype=torch.long))
    batch.sum().backward()
    assert torch.equal(features.grad, torch.ones_like(features))


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_fused_adamw_lora_plus_rawr_scaler_overflow(dtype):
    net = torch.nn.Module()
    net.lora_down, net.lora_up = [torch.nn.Linear(3, 2, bias=False, dtype=dtype) for _ in range(2)]
    groups = lora_plus_groups([dict(params=list(net.parameters()))], net, .001, 4)
    opt = get_optimizer(groups, 'adamw', .001, dict(fused=True))
    assert [g['lr'] for g in opt.param_groups] == [.001, .004]
    sched = create_scheduler(opt, 'easy:RAWR', 10, dict(warmup_steps=0, min_lr=0))
    scaler = torch.amp.GradScaler('cpu', init_scale=8.)
    for overflow in (False, True, False):
        old = [p.clone() for p in net.parameters()]
        steps = [opt.state[p].get('step', torch.tensor(0.)).item() for p in net.parameters()]
        opt.zero_grad()
        scaler.scale(sum(p.float().sum() for p in net.parameters())).backward()
        if overflow:
            next(net.parameters()).grad.fill_(float('inf'))
        scaler.step(opt)
        scaler.update()
        if not overflow:
            sched.step()
        for p, before, step in zip(net.parameters(), old, steps):
            assert opt.state[p]['step'].item() == step + int(not overflow)
            if overflow:
                assert torch.equal(p, before)
        assert opt.param_groups[1]['lr'] == pytest.approx(4 * opt.param_groups[0]['lr'])
