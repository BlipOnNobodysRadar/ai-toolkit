# Authored by: https://github.com/kozistr
# Source: https://github.com/kozistr/pytorch_optimizer/blob/main/pytorch_optimizer/optimizer/ademamix.py

import math
import os
from functools import lru_cache
from typing import Callable, Dict, Optional, Tuple, Union, List, Literal

import torch

from pytorch_optimizer.base.exception import NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Betas, Closure, Defaults, Loss, ParamGroup
from .utils import apply_weight_decay, copy_stochastic_, UPDATE_STRATEGY, NORM_TYPE, agc, _paper_orthograd, adaptive_eps, _get_compiled_stable_spam_clipping, _stable_spam_clipping_impl, stable_spam_bias_terms, stable_spam_clipping_compiled
from .utils import _stable_spam_clipping_debiased
import logging

logger = logging.getLogger(__name__)


@lru_cache(None)
def _exm_cuda_backend(device):
    if torch.version.cuda and torch.cuda.get_device_capability(device)[0] >= 8:
        try:
            from . import exm_triton
        except (ImportError, OSError):
            return None
        return exm_triton
    return None


_NS_COEFFICIENTS = (
    (3955/1024, -8306/1024, 5008/1024),
    (3735/1024, -6681/1024, 3463/1024),
    (3799/1024, -6499/1024, 3211/1024),
    (4019/1024, -6385/1024, 2906/1024),
    (2677/1024, -3029/1024, 1162/1024),
    (2172/1024, -1833/1024,  682/1024)
)


# https://github.com/kozistr/pytorch_optimizer/blob/6397d56279ad80b26c4bba7fb4b04852b517fdeb/pytorch_optimizer/optimizer/shampoo_utils.py#L533
@torch.no_grad()
def zero_power_via_newton_schulz_6(grad: torch.Tensor, separate_scale=False):
    r"""Compute the zeroth power / orthogonalization of G.

    Newton-Schulz iteration to compute the zeroth power / orthogonalization of G. We opt to use a quintic iteration
    whose coefficients are selected to maximize the slope at zero. For the purpose of minimizing steps, it turns out
    to be empirically effective to keep increasing the slope at zero even beyond the point where the iteration no
    longer converges all the way to one everywhere on the interval. This iteration therefore does not produce UV^T but
    rather something like US'V^T where S' is diagonal with S_{ii}' ~ Uniform(0.5, 1.5), which turns out not to hurt
    model performance at all relative to UV^T, where USV^T = G is the SVD.

    :param grad: torch.Tensor. matrix.
    """
    # Inline reshaping step within the method itself.
    G_shape = grad.shape
    grad = grad.view(grad.size(0), -1)

    X = grad.float()
    if grad.size(0) > grad.size(1):
        X = X.T

    X = X.div(X.norm().add(1e-16))# ensure top singular value <= 1
    #for _ in range(num_steps):
    for a,b,c in _NS_COEFFICIENTS:
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if grad.size(0) > grad.size(1):
        X = X.T

    # Gradient scaling adaptation from: https://github.com/leloykun/adaptive-muon
    scale = torch.einsum('ij,ij->', grad.type_as(X), X).clamp(-1.0, 1.0)
    if separate_scale:
        return X.reshape(G_shape), scale
    X = scale * X

    return X.view(G_shape)

@torch._dynamo.utils.disable_cache_limit()
@torch.compile(fullgraph=True, mode="default")
def zero_power_via_newton_schulz_6_compile(grad: torch.Tensor) -> torch.Tensor:
    return zero_power_via_newton_schulz_6(grad)

@torch.no_grad()

def bias_rms(grad: torch.Tensor) -> torch.Tensor:
    rms_value = torch.sqrt(torch.sum(grad.pow(2), dim=0, keepdim=True))
    grad = grad.div(rms_value.add_(1e-16))
    return grad

@torch._dynamo.utils.disable_cache_limit()
@torch.compile(fullgraph=True, mode="default")
def bias_rms_compile(grad: torch.Tensor) -> torch.Tensor:
    return bias_rms(grad)


class AdEMAMix(BaseOptimizer):
    r"""Better, Faster, Older.

    :param params: ParamGroup. iterable of parameters to optimize or dicts defining parameter groups.
    :param lr: float. learning rate.
    :param betas: Betas. coefficients used for computing running averages of gradient and the squared hessian trace.
    :param weight_decay: float. weight decay (L2 penalty).
    :param weight_decouple: bool. the optimizer uses decoupled weight decay as in AdamW.
    :param fixed_decay: bool. fix weight decay.
    :param clip: float. threshold of root-mean-square of gradient update.
    :param alpha: float. usually between 4 and 10 would work well.
    :param t_alpha_beta3: Optional[float]. total number of iterations is preferred when needed.
    :param eps: float. term added to the denominator to improve numerical stability.
    :param centralization: float. center model grad 
    cautious (bool) (deprecated, use update strategy)
        Use cautious mask on parameter update - https://arxiv.org/abs/2411.16085 (default: False)
    update_strategy (str) (NOTE: for backwards compatibility, cautious parameter being set to true will override to cautious)
        Determine the update strategy to use, valid values are 'unmodified', 'cautious' (https://arxiv.org/abs/2411.16085), 
        and 'grams' (https://arxiv.org/abs/2412.17107) (default: unmodified)
    """

    def __init__(
        self,
        params: ParamGroup,
        lr: float = 1e-3,
        betas: Betas = (0.9, 0.999, 0.9999),
        weight_decay: float = 0.0,
        weight_decouple: bool = False,
        fixed_decay: bool = False,
        clip: float = 0.0,
        alpha: float = 5.0,
        t_alpha_beta3: Optional[float] = None,
        eps: float = 1e-8,
        centralization: float = 0.0,
        cautious: bool = False,
        update_strategy: UPDATE_STRATEGY = 'unmodified',
        adopt: bool = False,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(alpha, 'alpha')
        self.validate_non_negative(t_alpha_beta3, 't_alpha_beta3')
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_non_negative(eps, 'eps')
        self.validate_non_negative(clip, 'clip')
        self.validate_non_negative(centralization, 'centralization')

        if update_strategy is not None and update_strategy not in {'unmodified','cautious','grams'}:
            raise ValueError("Invalid update strategy: {}".format(update_strategy))
        
        # If cautious true, override update strategy to cautious
        if cautious:
            update_strategy = 'cautious'

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'weight_decay': weight_decay,
            'weight_decouple': weight_decouple,
            'clip': clip,
            'fixed_decay': fixed_decay,
            'alpha': alpha,
            't_alpha_beta3': t_alpha_beta3,
            'eps': eps,
            'centralization': centralization,
            'cautious': cautious,
            'update_strategy': update_strategy,
            'adopt': adopt
        }

        super().__init__(params, defaults)

    def __str__(self) -> str:
        return 'AdEMAMix'
    
    def init_group(self, group, **kwargs) -> None:
        pass

    @torch.no_grad()
    def reset(self):
        for group in self.param_groups:
            group['step'] = 0
            beta1, beta2, beta3 = group['betas']

            for p in group['params']:
                state = self.state[p]

                if beta1 > 0.0: # save memory in case beta1 is 0.0
                    state['exp_avg'] = torch.zeros_like(p)
                else: 
                    state['exp_avg'] = None
                state['exp_avg_sq'] = torch.zeros_like(p)
                state['exp_avg_slow'] = torch.zeros_like(p)

    @staticmethod
    def schedule_alpha(t_alpha_beta3: Optional[float], step: int, alpha: float) -> float:
        if t_alpha_beta3 is None:
            return alpha
        return min(step * alpha / t_alpha_beta3, alpha)

    @staticmethod
    def schedule_beta3(t_alpha_beta3: Optional[float], step: int, beta1: float, beta3: float, eps: float) -> float:
        if t_alpha_beta3 is None:
            return beta3

        # Add eps to prevent log 0
        log_beta1, log_beta3 = math.log(beta1 + eps), math.log(beta3)

        return min(
            math.exp(
                log_beta1 * log_beta3 / ((1.0 - step / t_alpha_beta3) * log_beta3 + (step / t_alpha_beta3) * log_beta1)
            ),
            beta3,
        )
    
    @staticmethod
    def get_rms(x: torch.Tensor) -> float:
        r"""Get RMS."""
        return x.norm(2) / math.sqrt(x.numel())

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if 'step' in group:
                group['step'] += 1
            else:
                group['step'] = 1

            beta1, beta2, beta3 = group['betas']

            step = group['step']

            bias_correction1: float = self.debias(beta1, step)
            bias_correction2_sq: float = math.sqrt(self.debias(beta2, step))

            eps = group['eps']
            clip = group['clip']
            centralization = group['centralization']
            adopt = group['adopt']

            alpha_t: float = self.schedule_alpha(group['t_alpha_beta3'], step, group['alpha'])
            beta3_t: float = self.schedule_beta3(group['t_alpha_beta3'], step, beta1, beta3, eps)

            for p in group['params']:
                if p.grad is None:
                    continue
                    
                if p.grad.is_sparse:
                    raise NoSparseGradientError(str(self))
                
                p_fp32 = p
                grad = p.grad

                if p.dtype in {torch.float16, torch.bfloat16}:
                    grad = grad.to(torch.float32)
                    p_fp32 = p.to(torch.float32)
                
                state = self.state[p]

                if len(state) == 0:
                    if beta1 > 0.0: # save memory in case beta1 is 0.0
                        state['exp_avg'] = torch.zeros_like(p)
                    else: 
                        state['exp_avg'] = None
                    state['exp_avg_sq'] = torch.zeros_like(p)
                    state['exp_avg_slow'] = torch.zeros_like(p)

                # center the gradient vector
                if centralization > 0.0 and grad.dim() > 1:
                    grad.sub_(
                        grad.mean(dim=tuple(range(1, grad.dim())), keepdim=True).mul_(centralization)
                    )

                # Clip the gradient 
                if clip > 0.0:
                    grad.div_(((self.get_rms(grad) + eps) / clip).clamp_(min=1.0))

                exp_avg, exp_avg_sq, exp_avg_slow = state['exp_avg'], state['exp_avg_sq'], state['exp_avg_slow']

                if p.dtype in {torch.float16, torch.bfloat16}:
                    if beta1 > 0.0:
                        exp_avg = exp_avg.to(torch.float32)
                    exp_avg_sq, exp_avg_slow = exp_avg_sq.to(torch.float32), exp_avg_slow.to(torch.float32)

                if adopt and step == 0:
                    exp_avg_sq.add_(grad)
                else:
                    og_grad = grad
                    if not adopt:
                        exp_avg_sq.mul_(beta2).addcmul_(og_grad, og_grad, value=1.0 - beta2)
                        de_nom = (exp_avg_sq.sqrt() / bias_correction2_sq).add_(eps)
                    else:
                        de_nom = (exp_avg_sq.sqrt()).add_(eps)
                        exp_avg_sq.mul_(beta2).addcmul_(og_grad, og_grad, value=1.0 - beta2)
                        adopt_clip: float = (step-1)**0.25
                        scaled_adopt_clip = adopt_clip * de_nom
                        grad = grad.clamp(-scaled_adopt_clip, scaled_adopt_clip)

                    if beta1 > 0.0:
                        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    else:
                        exp_avg = grad

                    exp_avg_slow.mul_(beta3_t).add_(grad, alpha=1.0 - beta3_t)

                    update = (exp_avg.div(bias_correction1) + alpha_t * exp_avg_slow)

                    if group['update_strategy'] in {'cautious','grams'}:
                        if group['update_strategy'] == 'cautious':
                            mask = (update * grad > 0).to(grad.dtype)
                            mask.div_(mask.mean().clamp_(min=1e-3))
                            update = update * mask
                        elif group['update_strategy'] == 'grams':
                            update.copy_(torch.sign(grad) * update.abs())

                    update = update / de_nom

                    apply_weight_decay(
                        p=p_fp32,
                        grad=update,
                        lr=group['lr'],
                        weight_decay=group['weight_decay'],
                        weight_decouple=group['weight_decouple'],
                        fixed_decay=group['fixed_decay'],
                        torch_compile=group.get('torch_compile', False),
                    )

                    p_fp32.add_(-group['lr'] * update)
                    
                if p.dtype in {torch.float16, torch.bfloat16}:
                    if beta1 > 0.0:
                        copy_stochastic_(state["exp_avg"], exp_avg)
                    copy_stochastic_(state["exp_avg_sq"], exp_avg_sq)
                    copy_stochastic_(state["exp_avg_slow"], exp_avg_slow)
                    copy_stochastic_(p, p_fp32)

        return loss

class SimplifiedAdEMAMix(BaseOptimizer):
    r"""Connections between Schedule-Free Optimizers, AdEMAMix, and Accelerated SGD Variants.

    :param params: ParamGroup. iterable of parameters to optimize or dicts defining parameter groups.
    :param lr: float. learning rate.
    :param betas: Betas. coefficients used for computing running averages of gradient and the squared hessian trace.
    :param alpha: float. coefficient for mixing the current gradient and EMA.
    :param beta1_warmup: Optional[int]. number of warmup steps used to increase beta1.
    :param min_beta1: float. minimum value of beta1 to start from.
    :param weight_decay: float. weight decay (L2 penalty).
    :param weight_decouple: bool. the optimizer uses decoupled weight decay as in AdamW.
    :param fixed_decay: bool. fix weight decay.
    :param eps: float. term added to the denominator to improve numerical stability.
    :param bias_correction1: bool. whether to use bias_correction in numerator
    :param bias_correction2: bool. whether to use bias_correction in denominator
    """

    def __init__(
        self,
        params: ParamGroup,
        lr: float|torch.Tensor = 1e-4,
        betas: Betas = (0.99, 0.95),
        weight_decay: float = 0.0,
        weight_decouple: bool = True,
        fixed_decay: bool = False,
        alpha: float = 1.0,
        beta1_warmup: Optional[int] = None,
        min_beta1: float = 0.9,
        eps: float = 1e-8,
        eps2: float = 1e-2,
        eps_floor: Optional[float] = None,
        use_orthograd: bool = False,
        adaptive_clip: Optional[float] = None,
        adaptive_clip_eps: float = 1e-3,
        adaptive_clip_type: NORM_TYPE = 'layer',
        update_strategy: UPDATE_STRATEGY = 'unmodified',
        bias_correction1: bool = False,
        bias_correction2: bool = True,
        use_stable_spam_clipping:bool = False,
        use_adopt: bool = False,
        torch_compile: bool = False,          # Compile helper functions (apply_weight_decay, stable_spam_clipping)
        cautious_weight_decay: bool = False,
        compile_step: bool = False,            # Compile the core _core_step_fp32 function via torch.compile
        foreach: bool = False,
        kahan_sum: bool = False,
        sync_chunk_size: int = 256,
        state_storage_dtype: str|torch.dtype = torch.bfloat16,
        state_storage_device: str|torch.device = "cpu",
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(alpha, 'alpha')
        self.validate_non_negative(min_beta1, 'min_beta1')
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_non_negative(eps, 'eps')

        # Loop over the keys in the kwargs dictionary
        for key in kwargs:
            logging.warning(
                f"Unrecognized optimizer argument '{key}'. It will be ignored."
            )
        
        if isinstance(state_storage_dtype, str):
            normalized_str_dtype = state_storage_dtype.strip().lower()
            if normalized_str_dtype == "float32":
                final_dtype = torch.float32
            elif normalized_str_dtype == "float16":
                final_dtype = torch.float16
            elif normalized_str_dtype == "bfloat16":
                final_dtype = torch.bfloat16
            else:
                final_dtype = torch.bfloat16
        else:
            final_dtype = state_storage_dtype

        self.sync_chunk_size = sync_chunk_size
        self.state_storage_dtype = final_dtype
        self.state_storage_device = state_storage_device

        # Cache for placeholder tensors (device -> empty(0) tensor)
        self._empty_tensor_cache: dict = {}
        self._compiled_step = None            # lazy-initialized compiled callable

        # Single shared int32 scratch buffer for stochastic rounding.
        # Grows to the largest parameter size encountered; reused across all params each step.
        self._srng_buf: torch.Tensor | None = None

        # Override zero to tiny
        if eps_floor is not None and eps_floor < eps and eps_floor <= 0:
            eps_floor = torch.finfo(torch.float32).tiny

        if update_strategy is not None and update_strategy not in {'unmodified','cautious','grams', 'both'}:
            raise ValueError("Invalid update strategy: {}".format(update_strategy))

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'alpha': alpha,
            'beta1_warmup': beta1_warmup,
            'min_beta1': min_beta1,
            'weight_decay': weight_decay,
            'weight_decouple': weight_decouple,
            'fixed_decay': fixed_decay,
            'eps': eps,
            'eps2': eps2,
            'eps_floor': eps_floor,
            'use_orthograd': use_orthograd,
            'adaptive_clip': adaptive_clip,
            'adaptive_clip_eps': adaptive_clip_eps,
            'adaptive_clip_type': adaptive_clip_type,
            'update_strategy': update_strategy,
            'bias_correction1': bias_correction1,
            'bias_correction2': bias_correction2,
            'use_stable_spam_clipping':use_stable_spam_clipping,
            'use_adopt':use_adopt,
            'torch_compile': torch_compile,
            'cautious_weight_decay': cautious_weight_decay,
            'compile_step': compile_step,
            'foreach': foreach,
            'kahan_sum': kahan_sum,
            'sync_chunk_size': sync_chunk_size,
            'state_storage_dtype': final_dtype,
            'state_storage_device': state_storage_device,
        }

        super().__init__(params, defaults)

    def __str__(self) -> str:
        return 'SimplifiedAdEMAMix'
    
    def init_group(self, group, **kwargs) -> None:
        pass

    @torch.no_grad()
    def reset(self):
        pass

    @staticmethod
    def linear_hl_warmup_scheduler(step: int, beta_end: float, beta_start: float = 0.0, warmup: int = 1) -> float:

        def f(beta: float, eps: float = 1e-8) -> float:
            return math.log(0.5) / math.log(beta + eps) - 1.0

        def f_inv(t: float) -> float:
            return math.pow(0.5, 1.0 / (t + 1))

        if step < warmup:
            a: float = step / float(warmup)
            return f_inv((1.0 - a) * f(beta_start) + a * f(beta_end))

        return beta_end

    def _get_srng_buf(self, like_tensor: torch.Tensor) -> torch.Tensor:
        r"""Get a reusable int32 scratch buffer for stochastic rounding noise.

        Returns a view of a single shared buffer sized to the largest parameter
        encountered. The buffer is reused across all parameters within a step,
        eliminating per-parameter int32 allocations. Content is NOT preserved
        across calls — callers must refill before each use.
        """
        n = like_tensor.numel()
        if self._srng_buf is None or self._srng_buf.device != like_tensor.device or self._srng_buf.numel() < n:
            self._srng_buf = torch.empty(n, dtype=torch.int32, device=like_tensor.device)
        return self._srng_buf[:n].view(like_tensor.shape)

    def _get_empty_tensor(self, device: torch.device) -> torch.Tensor:
        r"""Get or create cached empty tensor for optional state placeholder."""
        if device not in self._empty_tensor_cache:
            self._empty_tensor_cache[device] = torch.empty(0, device=device)
        return self._empty_tensor_cache[device]

    @staticmethod
    @torch.no_grad()
    def _core_step_fp32(
        grad: torch.Tensor,
        exp_avg: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        p_fp32: torch.Tensor,
        num_sum: torch.Tensor,
        den_sum: torch.Tensor,
        beta1_t: float,
        beta2_t: float,
        alpha_t: float,
        lr_t: float,
        wd_t: float,
        curr_eps_t: float,
        adopt_clip_t: float,
        use_adopt: bool,
        is_step_one_and_adopt: bool,
        bias_correction1: bool,
        bias_correction2: bool,
        weight_decouple: bool,
        fixed_decay: bool,
        cautious_weight_decay: bool,
        use_cautious: bool,
        use_grams: bool,
    ) -> None:
        r"""Core per-parameter step INCLUDING weight decay, LR scale, update strategy, and param update.

        All inputs are FP32 tensors on the compute device.
        Modifies all tensor arguments in-place.
        Branch booleans are compile-time constants resolved during tracing.
        """
        if is_step_one_and_adopt:
            # Step 1 adopt: just initialize exp_avg_sq with grad^2
            exp_avg_sq.addcmul_(grad, grad)
            return

        # 0. Apply L2 weight decay to grad BEFORE EMA updates (correct L2 behavior).
        #    This ensures the weight decay term is incorporated into momentum and
        #    second moment estimates, matching standard Adam L2 regularization.
        #    Cautious and decoupled WD modify p_fp32 directly and are handled in step 9.
        if not cautious_weight_decay and not weight_decouple and wd_t > 0.0:
            grad.add_(p_fp32, alpha=wd_t)

        # 1. Update exp_avg (momentum)
        exp_avg.mul_(beta1_t).add_(grad, alpha=1.0 - beta1_t)

        # 2. Update bias correction accumulators
        num_sum.mul_(beta1_t).add_(1.0)
        den_sum.mul_(beta2_t).add_(1.0 - beta2_t)

        # 3. Denominator computation
        if use_adopt:
            de_nom = exp_avg_sq.sqrt().add_(den_sum.sqrt() * curr_eps_t)
            exp_avg_sq.mul_(beta2_t).addcmul_(grad, grad, value=1.0 - beta2_t)
        else:
            exp_avg_sq.mul_(beta2_t).addcmul_(grad, grad, value=1.0 - beta2_t)
            de_nom = exp_avg_sq.sqrt().add_(den_sum.sqrt() * curr_eps_t)

        # 4. Update = alpha * grad + exp_avg
        update = grad.mul(alpha_t).add_(exp_avg)

        # 5. Update strategies
        if use_cautious:
            mask = (update * grad > 0).to(grad.dtype)
            mask.div_(mask.mean().clamp_(min=1e-3))
            update.mul_(mask)
        if use_grams:
            update.copy_(torch.sign(grad) * update.abs())

        # 6. Divide by denominator
        update.div_(de_nom)

        # 7. Bias correction
        if bias_correction1:
            update.div_(num_sum)
        if bias_correction2:
            update.mul_(den_sum.sqrt())

        # 8. ADOPT clamping
        if use_adopt:
            update.clamp_(-adopt_clip_t, adopt_clip_t)

        # 9. Weight decay (cautious and decoupled only; L2 already applied in step 0)
        if cautious_weight_decay:
            # Apply weight decay only where gradient and parameter agree in sign
            cwd_mask = (grad * p_fp32 >= 0).to(p_fp32.dtype)
            p_fp32.mul_(1.0 - lr_t * wd_t * cwd_mask)
        elif weight_decouple:
            wd_factor = 1.0 if fixed_decay else lr_t
            p_fp32.mul_(1.0 - wd_t * wd_factor)

        # 10. Parameter update
        p_fp32.add_(update, alpha=-lr_t)

    def _compile_core_fns(self) -> None:
        r"""Lazily compile the core step function with torch.compile."""
        if self.defaults.get('compile_step', False):
            try:
                torch._dynamo.config.recompile_limit = max(
                    torch._dynamo.config.recompile_limit, 64
                )
                with torch._dynamo.utils.disable_cache_limit():
                    self._compiled_step = torch.compile(
                        self._core_step_fp32, fullgraph=True, dynamic=False
                    )
                logger.info("SimplifiedAdEMAMix core function compiled with torch.compile(fullgraph=True, dynamic=False).")
            except Exception as e:
                logger.warning(f"torch.compile(fullgraph=True, dynamic=False) failed: {e}. Falling back to uncompiled step.")
                self._compiled_step = self._core_step_fp32
        else:
            self._compiled_step = self._core_step_fp32

    @torch.no_grad()
    def _foreach_step(
        self,
        group,
        active_params: list,
        beta1: float,
        beta2: float,
        compute_device: torch.device,
    ) -> None:
        r"""Foreach step for 1D parameters (ndim == 1, numel >= 16).

        Batches operations using ``torch._foreach_*`` for better GPU utilization.
        Handles the full SimplifiedAdEMAMix pipeline: momentum, denominator,
        update strategy, bias correction, weight decay, parameter update with
        optional Kahan summation and stochastic rounding.
        """
        use_adopt = group['use_adopt']
        update_strategy = group['update_strategy']
        lr = group['lr']
        wd = group['weight_decay']
        wd_decouple = group['weight_decouple']
        fixed_decay = group['fixed_decay']
        cwd = group.get('cautious_weight_decay', False)
        bc1 = group['bias_correction1']
        bc2 = group['bias_correction2']
        alpha = group['alpha']
        use_kahan = group.get('kahan_sum', False)
        step = group['step']
        adopt_clip = (step - 1) ** 0.25

        n = len(active_params)

        # ========= Collect phase: build FP32 tensor lists on compute device =========
        p_fp32_list = [None] * n
        grad_list = [None] * n
        exp_avg_list = [None] * n
        exp_avg_sq_list = [None] * n
        num_sum_list = [None] * n
        den_sum_list = [None] * n
        eps_list = [None] * n
        kahan_comp_list = [None] * n if use_kahan else None
        kahan_sim_list = [None] * n if use_kahan else None
        state_list = [None] * n
        param_kahan_flags = [False] * n
        param_list = [None] * n

        for idx, p in enumerate(active_params):
            state = self.state[p]
            state_list[idx] = state
            param_list[idx] = p

            exp_avg_list[idx] = state["exp_avg"].to(
                compute_device, non_blocking=True, dtype=torch.float32
            )
            exp_avg_sq_list[idx] = state["exp_avg_sq"].to(
                compute_device, non_blocking=True, dtype=torch.float32
            )
            grad_list[idx] = p.grad.data.to(
                compute_device, dtype=torch.float32, non_blocking=True
            )
            p_fp32_list[idx] = p.to(
                compute_device, dtype=torch.float32, non_blocking=True
            )

            # Scalar state as tensors
            num_sum_list[idx] = torch.tensor(
                float(state.get('num_sum', 0.0)), device=compute_device, dtype=torch.float32
            )
            den_sum_list[idx] = torch.tensor(
                float(state.get('den_sum', 0.0)), device=compute_device, dtype=torch.float32
            )

            # Compute adaptive eps per-parameter (BUG-2 fix: foreach now uses adaptive eps)
            eps_list[idx] = adaptive_eps(grad_list[idx], group)

            param_kahan = use_kahan and p.dtype in {torch.float16, torch.bfloat16}
            param_kahan_flags[idx] = param_kahan
            if param_kahan:
                kahan_comp_list[idx] = state['kahan_comp'].to(
                    compute_device, non_blocking=True, dtype=torch.float32
                )
                kahan_sim_list[idx] = torch.empty_like(p_fp32_list[idx])

        # ========= Kahan pre-compensation =========
        if use_kahan:
            for idx in range(n):
                if param_kahan_flags[idx]:
                    p_fp32_list[idx].add_(kahan_comp_list[idx])

        # ========= L2 weight decay BEFORE EMA updates (BUG-1 fix) =========
        # Ensures the weight decay term is incorporated into momentum and
        # second moment estimates, matching standard Adam L2 regularization.
        if wd != 0 and not cwd and not wd_decouple:
            torch._foreach_add_(grad_list, p_fp32_list, alpha=wd)

        # ========= BATCH: momentum update =========
        # exp_avg = beta1 * exp_avg + (1-beta1) * grad
        torch._foreach_mul_(exp_avg_list, beta1)
        torch._foreach_add_(exp_avg_list, grad_list, alpha=1.0 - beta1)

        # ========= BATCH: bias correction accumulators =========
        for idx in range(n):
            num_sum_list[idx].mul_(beta1).add_(1.0)
            den_sum_list[idx].mul_(beta2).add_(1.0 - beta2)

        # ========= BATCH: denominator =========
        # Save current exp_avg_sq for adopt path before update
        if use_adopt:
            old_exp_avg_sq_list = [sq.clone() for sq in exp_avg_sq_list]

        torch._foreach_mul_(exp_avg_sq_list, beta2)
        torch._foreach_addcmul_(exp_avg_sq_list, grad_list, grad_list, value=1.0 - beta2)

        if use_adopt:
            de_nom_list = []
            for idx in range(n):
                dn = old_exp_avg_sq_list[idx].sqrt_().add_(
                    den_sum_list[idx].sqrt() * eps_list[idx]
                )
                de_nom_list.append(dn)
        else:
            de_nom_list = []
            for idx in range(n):
                dn = exp_avg_sq_list[idx].sqrt().add_(
                    den_sum_list[idx].sqrt() * eps_list[idx]
                )
                de_nom_list.append(dn)

        # ========= PER-TENSOR: update = alpha * grad + exp_avg =========
        update_list = []
        for idx in range(n):
            upd = grad_list[idx].mul(alpha).add_(exp_avg_list[idx])
            update_list.append(upd)

        # ========= BATCH: update strategies =========
        if update_strategy in ('cautious', 'both'):
            mask_list = []
            for idx in range(n):
                mask = (update_list[idx] * grad_list[idx] > 0).to(grad_list[idx].dtype)
                mask.div_(mask.mean().clamp_(min=1e-3))
                mask_list.append(mask)
            torch._foreach_mul_(update_list, mask_list)
        if update_strategy in ('grams', 'both'):
            # In-place: sign(grad) * |update|
            sign_list = torch._foreach_sign(grad_list)
            torch._foreach_abs_(update_list)
            torch._foreach_mul_(update_list, sign_list)

        # ========= BATCH: divide by denominator =========
        torch._foreach_div_(update_list, de_nom_list)

        # ========= PER-TENSOR: bias correction =========
        if bc1:
            for idx in range(n):
                update_list[idx].div_(num_sum_list[idx])
        if bc2:
            for idx in range(n):
                update_list[idx].mul_(den_sum_list[idx].sqrt())

        # ========= BATCH: ADOPT clamping =========
        if use_adopt:
            torch._foreach_clamp_(update_list, -adopt_clip, adopt_clip)

        # ========= BATCH: weight decay (cautious and decoupled only; L2 already applied above) =========
        if wd != 0:
            if cwd:
                for idx in range(n):
                    cwd_mask = (grad_list[idx] * p_fp32_list[idx] >= 0).to(p_fp32_list[idx].dtype)
                    p_fp32_list[idx].mul_(1.0 - lr * wd * cwd_mask)
            elif wd_decouple:
                wd_factor = 1.0 if fixed_decay else lr
                torch._foreach_mul_(p_fp32_list, 1.0 - wd * wd_factor)

        # ========= BATCH: LR scale and parameter update =========
        torch._foreach_mul_(update_list, -lr)
        torch._foreach_add_(p_fp32_list, update_list)

        # ========= Write-back phase =========
        for idx in range(n):
            p = param_list[idx]
            state = state_list[idx]
            p_fp32 = p_fp32_list[idx]
            device = p.device
            srng = self._get_srng_buf(exp_avg_list[idx])

            # Kahan write-back
            if param_kahan_flags[idx]:
                kahan_sim = kahan_sim_list[idx]
                kahan_comp = kahan_comp_list[idx]

                kahan_sim.copy_(p_fp32)
                if p.dtype == torch.bfloat16:
                    sim_int = kahan_sim.view(dtype=torch.int32)
                    if srng is not None:
                        srng.random_(0, 1 << 16)
                        sim_int.add_(srng)
                    else:
                        sim_int.add_(torch.randint_like(sim_int, 0, 1 << 16))
                    sim_int.bitwise_and_(-65536)
                else:
                    kahan_sim.copy_(p_fp32.to(p.dtype).to(torch.float32))

                if device.type == "cpu":
                    p.data.copy_(kahan_sim)
                else:
                    p.data.copy_(kahan_sim, non_blocking=True)

                kahan_sim.sub_(p_fp32)

                if self.state_storage_dtype == torch.bfloat16:
                    copy_stochastic_(state['kahan_comp'], kahan_sim, scratch=srng)
                else:
                    state['kahan_comp'].copy_(kahan_sim, non_blocking=True)
            else:
                if device.type == "cpu":
                    if p.dtype == torch.bfloat16:
                        copy_stochastic_(p.data, p_fp32, scratch=srng)
                    else:
                        # Async D2H into pinned memory; the torch.cuda.synchronize after
                        # _foreach_step returns makes this safe. Do not read p on the host before it.
                        p.data.copy_(p_fp32, non_blocking=p.data.is_pinned())
                else:
                    if p.dtype == torch.bfloat16:
                        copy_stochastic_(p, p_fp32, scratch=srng)
                    else:
                        p.data.copy_(p_fp32, non_blocking=True)

            # State write-back
            exp_avg = exp_avg_list[idx]
            exp_avg_sq = exp_avg_sq_list[idx]
            if self.state_storage_dtype == torch.bfloat16:
                copy_stochastic_(state["exp_avg"], exp_avg, scratch=srng)
                copy_stochastic_(state["exp_avg_sq"], exp_avg_sq, scratch=srng)
            else:
                state["exp_avg"].copy_(exp_avg, non_blocking=True)
                state["exp_avg_sq"].copy_(exp_avg_sq, non_blocking=True)

            # Store scalar state back as Python floats (CONSISTENCY-1 fix)
            state['num_sum'] = num_sum_list[idx].item()
            state['den_sum'] = den_sum_list[idx].item()

            # Sync chunking (CONSISTENCY-2 fix: use self.sync_chunk_size)
            if (idx + 1) % self.sync_chunk_size == 0:
                torch.cuda.synchronize()

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if 'step' in group:
                group['step'] += 1
            else:
                group['step'] = 1

            step = group['step']
            adopt_clip: float = (step - 1) ** 0.25

            beta1, beta2 = group['betas']

            use_orthograd = group['use_orthograd']
            adaptive_clip = group['adaptive_clip']
            adaptive_clip_eps = group['adaptive_clip_eps']
            adaptive_clip_type = group['adaptive_clip_type']
            update_strategy = group['update_strategy']
            use_adopt = group['use_adopt']
            use_stable_spam_clipping = group["use_stable_spam_clipping"]
            apply_ortho_to_group = group.get('is_ortho_group', False)
            compile_step = group.get('compile_step', False)
            cwd = group.get('cautious_weight_decay', False)
            use_kahan = group.get('kahan_sum', False)

            if group['beta1_warmup']:
                beta1 = self.linear_hl_warmup_scheduler(
                    step, beta_end=beta1, beta_start=group['min_beta1'], warmup=group['beta1_warmup']
                )

            # Store compiled beta1 and adopt_clip in group for scalar tensor caching
            group['_compiled_beta1'] = beta1
            group['_compiled_adopt_clip'] = adopt_clip

            # ========= Foreach bucketing: collect 1D params for batched processing =========
            use_foreach = group.get('foreach', False)
            foreach_params = []
            if use_foreach:
                # Skip foreach on step 1 + adopt (simple init path, handled per-param)
                skip_foreach = use_adopt and step == 1
                if not skip_foreach:
                    # Params needing per-tensor preprocessing cannot be batched in foreach
                    needs_preprocessing = (
                        (apply_ortho_to_group and use_orthograd) or
                        (adaptive_clip is not None and adaptive_clip > 0) or
                        use_stable_spam_clipping
                    )
                    for p in group['params']:
                        if p.grad is None:
                            continue
                        if p.grad.ndim == 1 and p.numel() >= 16:
                            if needs_preprocessing:
                                continue  # Skip foreach — falls through to per-param path
                            # Lazy-init state if needed
                            state = self.state[p]
                            if len(state) == 0:
                                self._init_param_state(p, state, group, use_kahan)
                            foreach_params.append(p)

                if foreach_params:
                    first_device = foreach_params[0].device
                    foreach_compute_device = (
                        torch.cuda.current_device() if first_device.type == "cpu" else first_device
                    )
                    self._foreach_step(
                        group, foreach_params, beta1, beta2, foreach_compute_device
                    )
                    torch.cuda.synchronize()

            # ========= Lazily compile core function on first step =========
            if self._compiled_step is None:
                self._compile_core_fns()

            for i, p in enumerate(group["params"]):
                if p.grad is None:
                    continue

                # Skip 1D params already handled by foreach
                if use_foreach and p.grad.ndim == 1 and p.numel() >= 16:
                    if not (use_adopt and step == 1):
                        continue

                p_fp32 = p
                grad = p.grad
                if grad.is_sparse:
                    raise NoSparseGradientError(str(self))

                state = self.state[p]
                device = p.device

                if len(state) == 0:
                    self._init_param_state(p, state, group, use_kahan)

                # Determine target GPU device for computation
                if device.type == "cpu":
                    compute_device = torch.cuda.current_device()
                else:
                    compute_device = device

                # Transfer state to compute device
                exp_avg = state["exp_avg"].to(
                    compute_device, non_blocking=True, dtype=torch.float32
                )
                exp_avg_sq = state["exp_avg_sq"].to(
                    compute_device, non_blocking=True, dtype=torch.float32
                )
                grad = grad.to(torch.float32).to(compute_device, non_blocking=True)
                p_fp32 = p.to(compute_device, dtype=torch.float32, non_blocking=True)

                param_kahan = use_kahan and p.dtype in {torch.float16, torch.bfloat16}
                srng = self._get_srng_buf(exp_avg)

                if param_kahan:
                    kahan_comp = state['kahan_comp'].to(
                        compute_device, non_blocking=True, dtype=torch.float32
                    )
                    p_fp32.add_(kahan_comp)

                # ========= Preprocessing (outside compiled step) =========
                if apply_ortho_to_group and use_orthograd:
                    _paper_orthograd(param=p_fp32, grad=grad)

                if adaptive_clip is not None and adaptive_clip > 0:
                    grad = agc(p=p_fp32, grad=grad, agc_clip_val=adaptive_clip,
                               agc_eps=adaptive_clip_eps, norm_type=adaptive_clip_type)

                if use_stable_spam_clipping:
                    if group['torch_compile']:
                        grad = _get_compiled_stable_spam_clipping()(state, grad, step=step)
                    else:
                        grad = _stable_spam_clipping_impl(state, grad, step=step)

                curr_eps = adaptive_eps(grad, group)
                group['_compiled_eps'] = curr_eps

                # ========= Core computation =========
                if compile_step:
                    # Compiled path — pre-allocate and reuse scalar tensors (OPT-1 fix)
                    if '_num_sum_t' not in state or state['_num_sum_t'].device != compute_device:
                        state['_num_sum_t'] = torch.tensor(
                            float(state.get('num_sum', 0.0)), device=compute_device, dtype=torch.float32
                        )
                        state['_den_sum_t'] = torch.tensor(
                            float(state.get('den_sum', 0.0)), device=compute_device, dtype=torch.float32
                        )
                    else:
                        state['_num_sum_t'].fill_(float(state.get('num_sum', 0.0)))
                        state['_den_sum_t'].fill_(float(state.get('den_sum', 0.0)))
                    num_sum_t = state['_num_sum_t']
                    den_sum_t = state['_den_sum_t']

                    is_step_one_and_adopt = use_adopt and step == 1

                    self._compiled_step(
                        grad, exp_avg, exp_avg_sq, p_fp32,
                        num_sum_t, den_sum_t,
                        beta1, beta2, group['alpha'],
                        group['lr'], group['weight_decay'], curr_eps,
                        adopt_clip,
                        use_adopt, is_step_one_and_adopt,
                        group['bias_correction1'], group['bias_correction2'],
                        group['weight_decouple'], group['fixed_decay'],
                        cwd,
                        update_strategy in {'cautious', 'both'},
                        update_strategy in {'grams', 'both'},
                    )

                    # Store scalar state back as Python float (CONSISTENCY-1 fix)
                    state['num_sum'] = num_sum_t.item()
                    state['den_sum'] = den_sum_t.item()
                else:
                    # Uncompiled path
                    if use_adopt and step == 1:
                        exp_avg_sq.addcmul_(grad, grad)
                    else:
                        # BUG-1 fix: Apply L2 weight decay to grad BEFORE EMA updates
                        if not group['weight_decouple'] and not cwd and group['weight_decay'] > 0:
                            grad.add_(p_fp32, alpha=group['weight_decay'])

                        exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)

                        state['num_sum'] = beta1 * state['num_sum'] + 1.0
                        state['den_sum'] = beta2 * state['den_sum'] + (1.0 - beta2)

                        if use_adopt:
                            de_nom = exp_avg_sq.sqrt().add_(math.sqrt(state['den_sum']) * curr_eps)
                            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                        else:
                            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                            de_nom = exp_avg_sq.sqrt().add_(math.sqrt(state['den_sum']) * curr_eps)

                        update = (group['alpha'] * grad + exp_avg)

                        if update_strategy in {'cautious', 'grams', 'both'}:
                            if update_strategy in {'cautious', 'both'}:
                                mask = (update * grad > 0).to(grad.dtype)
                                mask.div_(mask.mean().clamp_(min=1e-3))
                                update = update * mask
                            if update_strategy in {'grams', 'both'}:
                                update.copy_(torch.sign(grad) * update.abs())

                        update.div_(de_nom)

                        if group['bias_correction1']:
                            update.div_(state['num_sum'])
                        if group['bias_correction2']:
                            update.mul_(math.sqrt(state['den_sum']))

                        if use_adopt:
                            update.clamp_(-adopt_clip, adopt_clip)

                        # Apply cautious/decoupled weight decay (L2 already applied above)
                        if cwd or group['weight_decouple']:
                            apply_weight_decay(
                                p=p_fp32,
                                grad=grad,
                                lr=group['lr'],
                                weight_decay=group['weight_decay'],
                                weight_decouple=group['weight_decouple'],
                                fixed_decay=group['fixed_decay'],
                                cautious_weight_decay=cwd,
                                torch_compile=group.get('torch_compile', False),
                            )

                        p_fp32.add_(update, alpha=-group['lr'])

                # ========= Write-back =========
                if param_kahan:
                    kahan_sim = torch.empty_like(p_fp32)
                    kahan_sim.copy_(p_fp32)
                    if p.dtype == torch.bfloat16:
                        sim_int = kahan_sim.view(dtype=torch.int32)
                        if srng is not None:
                            srng.random_(0, 1 << 16)
                            sim_int.add_(srng)
                        else:
                            sim_int.add_(torch.randint_like(sim_int, 0, 1 << 16))
                        sim_int.bitwise_and_(-65536)
                    else:
                        kahan_sim.copy_(p_fp32.to(p.dtype).to(torch.float32))

                    if device.type == "cpu":
                        p.data.copy_(kahan_sim)
                    else:
                        p.data.copy_(kahan_sim, non_blocking=True)

                    kahan_sim.sub_(p_fp32)

                    if self.state_storage_dtype == torch.bfloat16:
                        copy_stochastic_(state['kahan_comp'], kahan_sim, scratch=srng)
                    else:
                        state['kahan_comp'].copy_(kahan_sim, non_blocking=True)
                else:
                    if device.type == "cpu":
                        if p.dtype == torch.bfloat16:
                            copy_stochastic_(p.data, p_fp32, scratch=srng)
                        else:
                            # Async D2H into pinned memory; the group-end torch.cuda.synchronize
                            # below is what makes this safe. Do not read p on the host before it.
                            p.data.copy_(p_fp32, non_blocking=p.data.is_pinned())
                    else:
                        if p.dtype == torch.bfloat16:
                            copy_stochastic_(p, p_fp32, scratch=srng)
                        else:
                            p.data.copy_(p_fp32, non_blocking=True)

                if self.state_storage_dtype == torch.bfloat16:
                    copy_stochastic_(state["exp_avg"], exp_avg, scratch=srng)
                    copy_stochastic_(state["exp_avg_sq"], exp_avg_sq, scratch=srng)
                else:
                    state["exp_avg"].copy_(exp_avg, non_blocking=True)
                    state["exp_avg_sq"].copy_(exp_avg_sq, non_blocking=True)

                # Sync chunking
                if (i + 1) % self.sync_chunk_size == 0:
                    torch.cuda.synchronize()

            # Final synchronization
            torch.cuda.synchronize()

        return loss

    def _init_param_state(self, p, state, group, use_kahan: bool) -> None:
        r"""Initialize optimizer state for a parameter (shared by foreach and per-param paths)."""
        state["exp_avg"] = torch.zeros_like(
            p.data, dtype=self.state_storage_dtype, device=self.state_storage_device
        )
        state["exp_avg_sq"] = torch.zeros_like(
            p.data, dtype=self.state_storage_dtype, device=self.state_storage_device
        )

        if self.state_storage_device == "cpu":
            state["exp_avg"] = state["exp_avg"].pin_memory()
            state["exp_avg_sq"] = state["exp_avg_sq"].pin_memory()

        state['num_sum'] = 0.0
        state['den_sum'] = 0.0

        if use_kahan and p.dtype in {torch.float16, torch.bfloat16}:
            state["kahan_comp"] = torch.zeros(
                p.shape, dtype=torch.float32, device=self.state_storage_device
            )
            if self.state_storage_device == "cpu":
                state["kahan_comp"] = state["kahan_comp"].pin_memory()
    
_MOMENTS = ('exp_avg', 'exp_avg_sq')
_MOMENT_SCALES = ('exp_avg_scale', 'exp_avg_sq_scale')
_QBLOCK = 256


def _unpack_moment(state, key):
    encoded = state[key]
    scale = state[key + '_scale'].repeat_interleave(_QBLOCK)[:encoded.numel()]
    limit = 255 if key == 'exp_avg_sq' else 127
    unit = encoded.float() / limit
    value = (unit * unit.abs()) * scale.reshape(encoded.shape)
    return value.square_() if key == 'exp_avg_sq' else value


def _pack_moment(state, key, value):
    unsigned = key == 'exp_avg_sq'
    flat = (value.sqrt() if unsigned else value).float().reshape(-1)
    if not flat.numel():
        return
    tail = -flat.numel() % _QBLOCK
    blocks = (torch.nn.functional.pad(flat, (0, tail)) if tail else flat).view(-1, _QBLOCK)
    # Quadratically spaced magnitudes retain the sign of small EMA values
    # used by cautious masking and resolve small RMS denominators. Scales
    # store the actual block maximum (no underflow from peak / levels**2).
    scale = blocks.abs().amax(dim=1)
    unit = blocks.abs() / torch.where(scale == 0, 1., scale)[:, None]
    codes = (unit.sqrt_() * (255 if unsigned else 127)).round_() * blocks.sign()
    state[key + '_scale'].copy_(scale)
    state[key].copy_(codes.flatten()[:flat.numel()].reshape(value.shape))


class _MomentPipeline:
    """Two flat storage-precision slots, owned and recycled on one copy stream."""
    def __init__(self, device, compute, copy):
        self.device, self.compute, self.copy = device, compute, copy
        self.slots = [None, None]
        self.slot = 0
        self.pending = None

    def _writeback(self):
        if self.pending is not None:
            done, transfers = self.pending
            self.copy.wait_event(done)
            for host, staged in transfers:
                host.copy_(staged, non_blocking=True)
            self.pending = None

    def prepare(self, states):
        # Enqueue the next upload BEFORE waiting for the last batch to finish.
        # The previous use of this slot (two batches back) is already ordered
        # on the copy stream. Repeated parameters must see their latest update.
        pinned = []
        for i, state in enumerate(states):
            first, second = (state[k] for k in _MOMENTS)
            slab = first._base
            if (slab is not None and second._base is slab and slab.shape == (2, *first.shape)
                    and first.is_contiguous() and second.is_contiguous()
                    and first.storage_offset() == 0 and second.storage_offset() == first.numel()
                    and slab.device.type == 'cpu' and slab.is_pinned()):
                pinned.append((i, _MOMENTS, slab))
            else:
                pinned.extend((i, (key,), state[key]) for key in _MOMENTS
                              if state[key].device.type == 'cpu' and state[key].is_pinned())
        if not pinned:
            return states, []
        with torch.cuda.stream(self.copy):
            if self.pending:
                ids = {id(host) for _, _, host in pinned}
                if any(id(h) in ids for h, _ in self.pending[1]):
                    self._writeback()
            size = sum(host.numel() for _, _, host in pinned)
            buffer = self.slots[self.slot]
            if buffer is None or buffer.numel() < size:
                buffer = self.slots[self.slot] = torch.empty(size, dtype=pinned[0][2].dtype, device=self.device)
            self.slot ^= 1
            staged_states = [dict(s) for s in states]
            transfers, offset = [], 0
            for i, keys, host in pinned:
                view = buffer.narrow(0, offset, host.numel()).view_as(host)
                view.copy_(host, non_blocking=True)
                transfers.append((host, view))
                if len(keys) == 1:
                    staged_states[i][keys[0]] = view
                else:
                    staged_states[i].update(zip(keys, view.unbind()))
                offset += host.numel()
            ready = self.copy.record_event()
            self._writeback()
        self.compute.wait_event(ready)
        return staged_states, transfers

    def updated(self, transfers):
        if transfers:
            self.pending = self.compute.record_event(), transfers

    def finish(self):
        with torch.cuda.stream(self.copy):
            self._writeback()
            # Cover pageable fallbacks and CPU parameters updated on compute.
            self.copy.wait_stream(self.compute)
            return self.copy.record_event()


class SimplifiedAdEMAMixExM(BaseOptimizer):
    r"""Connections between Schedule-Free Optimizers, AdEMAMix, and Accelerated SGD Variants.

    :param params: ParamGroup. iterable of parameters to optimize or dicts defining parameter groups.
    :param lr: float. learning rate.
    :param betas: Betas. coefficients used for computing running averages of gradient and the squared hessian trace.
    :param alpha: float. coefficient for mixing the current gradient and EMA.
    :param beta1_warmup: Optional[int]. number of warmup steps used to increase beta1. Recommend setting to iteration/step count.
    :param min_beta1: float. minimum value of beta1 to start from.
    :param weight_decay: float. weight decay (L2 penalty).
    :param weight_decouple: bool. the optimizer uses decoupled weight decay as in AdamW.
    :param eps: float. term added to the denominator to improve numerical stability.
    :param state_storage_gpu_fraction: For CPU moment storage, the fraction of each
        CUDA device's moment bytes eligible for residency. Whole pairs are selected
        in parameter order. Defaults to AITK_EXM_GPU_STATE_FRACTION or zero.
    :param state_storage_dtype: FP32 for new runs, or the saved precision when
        resuming. Explicit int8 keeps a signed EMA and unsigned RMS on each
        parameter's device with two FP32 scales per 256 elements.
    """

    def __init__(
        self,
        params: ParamGroup,
        lr: float|torch.Tensor = 2e-4,
        betas: Betas = (0.95, 0.997),
        min_beta1: float = 0.95,
        beta1_warmup: Optional[int] = None,
        weight_decay: float = 0.0,
        weight_decouple: bool = True,
        alpha: float = 1.0,
        eps: float = 1e-8,
        eps_floor: Optional[float] = 1e-12,
        use_orthograd: bool = True,
        update_strategy: UPDATE_STRATEGY = 'unmodified',
        update_strategy_scale: float = 1.0,
        use_stable_spam_clipping:bool = True,
        use_compass: bool = False,
        use_adabelief: bool = True,
        use_newton_schulz: bool = True,
        amsgrad_min_decay_rate: float = 0.98,
        amsgrad_max_decay_rate: float = 0.98,
        torch_compile: bool = True,
        sync_chunk_size: int = 256,
        state_storage_dtype: str|torch.dtype|None = None,
        state_storage_device: str|torch.device = "cpu",
        foreach: bool = True,
        foreach_chunk_bytes: int = 128 * 1024**2,
        use_triton: bool = True,
        state_storage_gpu_fraction: Optional[float] = None,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(alpha, 'alpha')
        self.validate_non_negative(min_beta1, 'min_beta1')
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_non_negative(eps, 'eps')

        self._implicit_storage_dtype = state_storage_dtype is None
        final_dtype = torch.float32 if state_storage_dtype is None else state_storage_dtype
        if isinstance(final_dtype, str):
            types = {'float32': torch.float32, 'fp32': torch.float32, 'bfloat16': torch.bfloat16,
                     'bf16': torch.bfloat16, 'float16': torch.float16, 'fp16': torch.float16,
                     'int8': torch.int8}
            final_dtype = types.get(final_dtype.strip().lower())
        if final_dtype not in (torch.int8, torch.float32, torch.bfloat16, torch.float16):
            raise ValueError("unsupported ExM state_storage_dtype")

        self.sync_chunk_size = sync_chunk_size
        if foreach_chunk_bytes <= 0:
            raise ValueError("foreach_chunk_bytes must be positive")
        # Execution policy stays local when resuming old or scalar checkpoints.
        self.foreach = foreach and not any(kwargs.get(k) for k in
                                           ('stochastic_rounding', 'd_coef', 'kahan_sum'))
        self.foreach_chunk_bytes = foreach_chunk_bytes
        self.use_triton = use_triton  # execution policy, never serialized
        self.state_storage_dtype = final_dtype
        self.state_storage_device = state_storage_device
        version = os.environ.get('AITK_EXM_OPT_V2', '1')
        if version not in ('0', '1'):
            raise ValueError("AITK_EXM_OPT_V2 must be 0 or 1")
        self.opt_v2 = version == '1'
        if state_storage_gpu_fraction is None:
            state_storage_gpu_fraction = os.environ.get('AITK_EXM_GPU_STATE_FRACTION', 0.)
        self.state_storage_gpu_fraction = float(state_storage_gpu_fraction)
        if not 0. <= self.state_storage_gpu_fraction <= 1.:
            raise ValueError("state_storage_gpu_fraction must lie in [0, 1]")
        self._resident = set()
        self._copy_streams = {}
        self._step_events = {}

        if not (0.0 <= update_strategy_scale <= 1.0):
            raise ValueError(f"update_strategy_scale ({update_strategy_scale}) must lie in [0.0, 1.0].")

        # Override zero to tiny
        if eps_floor is not None and eps_floor < eps and eps_floor <= 0:
            eps_floor = torch.finfo(torch.float32).tiny

        if update_strategy is not None and update_strategy not in {'unmodified','cautious','grams', 'both'}:
            raise ValueError("Invalid update strategy: {}".format(update_strategy))

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'alpha': alpha,
            'beta1_warmup': beta1_warmup,
            'min_beta1': min_beta1,
            'weight_decay': weight_decay,
            'weight_decouple': weight_decouple,
            'eps': eps,
            'eps2': 1e-2,
            'eps_floor': eps_floor,
            'use_orthograd': use_orthograd,
            'update_strategy': update_strategy,
            'update_strategy_scale': update_strategy_scale,
            'use_stable_spam_clipping':use_stable_spam_clipping,
            'use_compass': use_compass,
            'use_adabelief': use_adabelief,
            'torch_compile': torch_compile,
            'amsgrad_max_decay_rate': amsgrad_max_decay_rate,
            'amsgrad_min_decay_rate': amsgrad_min_decay_rate,
            'use_newton_schulz':use_newton_schulz,
            'sync_chunk_size': sync_chunk_size,
            'state_storage_dtype': final_dtype,
            'state_storage_device':state_storage_device,
        }

        super().__init__(params, defaults)

        if torch_compile:
            # The compiled helpers use dynamic=False + fullgraph=True: one graph
            # per LoRA shape. Past the default limit of 8 that is a hard failure.
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, 64
            )

    def __str__(self) -> str:
        return 'SimplifiedAdEMAMixExM'

    def _join_state_writes(self):
        for event in getattr(self, "_step_events", {}).values():
            event.synchronize()

    def _plan_residency(self):
        # Per-device budget in moment elements (both moments use the same dtype).
        # Include late gradients; parameter order is stable across checkpoint IDs.
        if (self.state_storage_dtype == torch.int8 or not self.opt_v2 or not self.state_storage_gpu_fraction
                or torch.device(self.state_storage_device).type != 'cpu'):
            return
        by_device = {}
        for group in self.param_groups:
            for p in group['params']:
                if p.is_cuda:
                    by_device.setdefault(p.device, {})[p] = p.numel()
        for sizes in by_device.values():
            left = int(sum(sizes.values()) * self.state_storage_gpu_fraction)
            for p, size in sizes.items():
                if p in self._resident:
                    left -= size
            for p, size in sizes.items():
                if p not in self._resident and size <= left and not self.state.get(p):
                    self._resident.add(p)
                    left -= size

    def _allocate_pair(self, p, pin, *, initialize=False):
        if self.state_storage_dtype == torch.int8:
            factory = torch.zeros if initialize else torch.empty
            blocks = (p.numel() + _QBLOCK - 1) // _QBLOCK
            return {
                'exp_avg': factory(p.shape, dtype=torch.int8, device=p.device),
                'exp_avg_sq': factory(p.shape, dtype=torch.uint8, device=p.device),
                **{k: factory(blocks, dtype=torch.float32, device=p.device) for k in _MOMENT_SCALES},
            }
        device = p.device if p in self._resident else torch.device(self.state_storage_device)
        options = dict(dtype=self.state_storage_dtype, device=device)
        factory = torch.zeros_like if initialize else torch.empty_like
        try:
            if device.type == 'cpu' and pin:
                try:
                    if self.opt_v2 and p.is_cuda:
                        if self.state_storage_dtype == torch.float32:
                            alloc = torch.zeros if initialize else torch.empty
                            slab = alloc((2, *p.shape), pin_memory=True, **options)
                            return dict(zip(_MOMENTS, slab.unbind()))
                        return {k: factory(p, pin_memory=True, **options) for k in _MOMENTS}
                    return {k: factory(p, **options).pin_memory() for k in _MOMENTS}
                except RuntimeError:
                    # A driver/OS can reject page locking. Leave both pageable.
                    pass
            return {k: factory(p, **options) for k in _MOMENTS}
        except torch.OutOfMemoryError:
            if p not in self._resident:
                raise
        self._resident.remove(p)
        return self._allocate_pair(p, pin, initialize=initialize)

    def _moments(self, p, cuda_available):
        state = self.state[p]
        if not state:
            state.update(self._allocate_pair(p, cuda_available, initialize=True))
        return state

    def _triton_backend(self, group, p):
        if (self.use_triton and group.get('use_triton', True) and p.is_cuda
                and p.dtype in (torch.float32, torch.bfloat16)
                and self.state_storage_dtype in (torch.float32, torch.bfloat16, torch.int8)
                and isinstance(group['alpha'], (int, float))):
            return _exm_cuda_backend(p.device)
        return None

    def _batches(self, group, cuda_available):
        """Yield (original last index, parameters, use foreach) in RNG/writeback order."""
        enabled = (
            self.foreach and group.get('foreach', True)
            and not any(group.get(k) for k in ('use_compass', 'stochastic_rounding', 'kahan_sum', 'd_coef'))
            and not (group['use_orthograd'] and group.get('is_ortho_group'))
            and not (group['torch_compile'] and (group['use_stable_spam_clipping'] or group['use_newton_schulz']))
            and group['update_strategy'] in (None, 'unmodified', 'cautious')
            and group['update_strategy_scale'] in (0., 1.)
            and isinstance(group['lr'], (float, int)) and isinstance(group['weight_decay'], (float, int))
            and group['weight_decouple']
        )
        if not enabled:
            for i, p in enumerate(group['params']):
                if p.grad is not None:
                    yield i, [p], False
            return
        batch, size, last_key = [], 0, None
        weights, gradients = set(), set()
        last = 0
        for i, p in enumerate(group['params']):
            if p.grad is None:
                continue
            # StableSPAM, RMS and packing use at most five full FP32 rows at
            # once. Newton-Schulz and the moment update subdivide this window
            # independently. Oversized fused singletons retain scalar normalization.
            cost = (5 * p.numel() + 16) * 4
            fits = (8 * p.numel() + 16) * 4 <= self.foreach_chunk_bytes
            eligible = ((fits or self._triton_backend(group, p) is not None)
                        and type(p) in (torch.Tensor, torch.nn.Parameter) and type(p.grad) is torch.Tensor
                        and p.dtype in (torch.float32, torch.float16, torch.bfloat16)
                        and p.device.type in ('cpu', 'cuda') and not (cuda_available and p.device.type == 'cpu')
                        and p.numel() > 0 and p.is_contiguous() and p.grad.is_contiguous()
                        and p.grad.layout == torch.strided)
            if eligible:
                p_store = p.untyped_storage().data_ptr()
                g_store = p.grad.untyped_storage().data_ptr()
                # Preserve sequential semantics for tied/overlapping views,
                # including a gradient backed by another parameter's storage.
                eligible = (p_store != g_store and p_store not in weights
                            and p_store not in gradients and g_store not in weights)
                state = self.state.get(p)
                if state and not all(state[k].is_contiguous() and state[k].shape == p.shape
                                     for k in ('exp_avg', 'exp_avg_sq')):
                    eligible = False
            host_writes = (self.state_storage_dtype != torch.int8 and p.is_cuda
                           and torch.device(self.state_storage_device).type == 'cpu')
            key = (p.device, p.dtype, p.numel(), bool(p.ndim), i // self.sync_chunk_size if host_writes else None)
            if batch and (not eligible or key != last_key or size + cost > self.foreach_chunk_bytes):
                yield last, batch, True
                batch, size = [], 0
                weights.clear()
                gradients.clear()
            if eligible:
                weights.add(p_store)
                gradients.add(g_store)
                batch.append(p)
                size += cost
                last, last_key = i, key
            else:
                yield i, [p], False
        if batch:
            yield last, batch, True

    @staticmethod
    def _batch_spam(grad, states, step, eps, backend=None):
        # vmap the existing tensor-only StableSPAM equation. Each row retains its
        # own maxima/norms and scalar checkpoint entries, including late gradients.
        keys = ('ssc_m_max_t', 'ssc_m_norm_t', 'ssc_v_norm_t')
        zero = grad.new_zeros((), dtype=torch.float32)
        history = [torch.stack([s.get(k, zero).to(grad.device) for s in states]) for k in keys]
        corrections = tuple(1.0 - g ** step for g in (.999, .85, .99999))
        def clip(g, m, n, v):
            return _stable_spam_clipping_debiased(g, m, n, v, *corrections, eps=eps)
        if backend is None:
            grad, *values = torch.vmap(clip)(grad, *history)
        else:
            with torch.cuda.device_of(grad):
                grad, *values = backend.stable_spam(grad, history, step, eps)
        for key, packed in zip(keys, values):
            for state, value in zip(states, packed.unbind()):
                state[key] = value
        return grad

    @staticmethod
    def _batch_newton_schulz(rows, n, separate_scale=False):
        # Match the reference GEMM strides for tall and wide inputs. Packing a
        # transposed tall input as a contiguous wide matrix can flip cautious
        # signs on rank-512 gradients. Explicit BMM avoids per-iteration vmap views.
        matrices = rows.view(len(rows), n, -1)
        wide = matrices.mT if n > matrices.size(2) else matrices
        x = wide / torch.linalg.vector_norm(wide, dim=(1, 2), keepdim=True).add_(1e-16)
        for a, b, c in _NS_COEFFICIENTS:
            gram = torch.bmm(x, x.mT)
            # The reference scales the left operand *before* the GEMM.
            # Moving these coefficients into a GEMM epilogue can flip the
            # cautious sign mask on full rank-512 matrices at later steps.
            poly = (c * gram).bmm(gram).add_(b * gram)
            x = poly.bmm(x).add_(a * x)
        result = (x.mT if n > matrices.size(2) else x).reshape_as(rows)
        # Same per-matrix dot in the original flattened order, including tall factors.
        dot = torch.bmm(rows.unsqueeze(1), result.unsqueeze(2)).view(-1, 1)
        dot.clamp_(-1., 1.)
        return (result, dot) if separate_scale else result.mul_(dot)

    def _normalized_gradients(self, group, params, states, separate_scale=False, spam_backend=None):
        """Batch equal-length reductions, including both orientations of a LoRA factor."""
        fused = spam_backend is not None and group['use_stable_spam_clipping']
        spam_eps = group['eps'] if group['eps_floor'] is None else group['eps_floor']
        if fused:
            raw = (params[0].grad.view(1, -1) if len(params) == 1 else
                   torch.stack([p.grad.view(-1) for p in params]))
            rows = self._batch_spam(raw, states, group['step'], spam_eps, spam_backend)
        if len(params) == 1 and (8 * params[0].numel() + 16) * 4 > self.foreach_chunk_bytes:
            # Wave 1 used the scalar normalization (including its epsilon cache)
            # for these larger factors. Keep its GEMM layout and peak workspace.
            p = params[0]
            grad = rows.view_as(p) if fused else p.grad.float()
            grad, eps, scale = self._scalar_gradient(grad, None, group, states[0], {}, separate_scale, fused)
            return grad.reshape(1, -1), eps.reshape(1, 1), [scale]
        if not fused:
            rows = torch.stack([p.grad.view(-1) for p in params]).float()
            if group['use_stable_spam_clipping']:
                rows = self._batch_spam(rows, states, group['step'], spam_eps)
        rms = rows.square().mean(1, keepdim=True).sqrt_()
        eps = group['eps']
        if group['eps_floor'] is not None and group['eps_floor'] < eps:
            eps = (rms * group['eps2']).clamp_(group['eps_floor'], eps)
        rms.clamp_min_(1.)
        scales = [None] * len(params)
        if separate_scale and not (group['use_newton_schulz'] and params[0].ndim):
            return rows, eps, rms.unbind()
        rows.div_(rms)
        if group['use_newton_schulz'] and params[0].ndim:
            orientations = {}
            for i, p in enumerate(params):
                orientations.setdefault(p.shape[0], []).append(i)
            available = self.foreach_chunk_bytes - rows.nbytes
            for n, indices in orientations.items():
                gram_size = min(n, rows.size(1) // n) ** 2
                # Packed input and both sides of the polynomial update, plus
                # intermediate Gram matrices. Singles use the scalar workspace.
                capacity = max(1, available // (4 * (4 * rows.size(1) + 4 * gram_size)))
                if len(indices) == len(rows) and len(rows) <= capacity:
                    result = self._batch_newton_schulz(rows, n, separate_scale)
                    if separate_scale:
                        rows, factors = result
                        scales = factors.unbind()
                    else:
                        rows = result
                    break
                for start in range(0, len(indices), capacity):
                    subset = indices[start:start + capacity]
                    if len(subset) == 1:
                        row = rows[subset[0]]
                        result = zero_power_via_newton_schulz_6(row.view(n, -1), separate_scale)
                        if separate_scale:
                            result, scales[subset[0]] = result
                        row.copy_(result.reshape(-1))
                        del result
                    else:
                        batch = torch.stack([rows[i] for i in subset])
                        result = self._batch_newton_schulz(batch, n, separate_scale)
                        if separate_scale:
                            result, factors = result
                            for i, factor in zip(subset, factors):
                                scales[i] = factor
                        for i, out in zip(subset, result):
                            rows[i].copy_(out)
                        del batch, out, result
        return rows, eps, scales

    def _update_moments_and_weights(self, group, params, states, rows, eps, beta1, beta2):
        step, device = group['step'], params[0].device
        # Transfer pinned moments at storage precision before casting on the
        # compute device. The packed first moment serves both sign reductions.
        avg = torch.stack([s['exp_avg'].reshape(-1).to(device, non_blocking=True) for s in states]).float()
        var = [s['exp_avg_sq'].to(device, non_blocking=True).float().view(-1) for s in states]
        mask = (rows * avg).gt_(0).clamp_min_(beta1)
        mask.div_(mask.mean(1, keepdim=True).clamp_min_(1e-3))
        avg.mul_(mask).mul_(beta1).add_(rows, alpha=1.0-beta1)
        del mask

        if step == 1:
            residual = (rows - avg).unbind()
            torch._foreach_addcmul_(var, residual, residual)
        else:
            denom = torch.stack(var).view_as(rows).sqrt_().div_((1 - beta2 ** step) ** .5).add_(eps)
            residual = (rows - avg).unbind() if group['use_adabelief'] else rows.unbind()
            new_var = torch._foreach_mul(var, beta2)
            torch._foreach_addcmul_(new_var, residual, residual, value=1.0-beta2)
            decay = max(min(beta2, group['amsgrad_max_decay_rate']), group['amsgrad_min_decay_rate'])
            torch._foreach_mul_(var, decay)
            torch._foreach_maximum_(var, new_var)
            del residual, new_var
            update = rows.mul(group['alpha']).add_(avg)
            if group['update_strategy'] == 'cautious' and group['update_strategy_scale']:
                mask = (update * rows).gt_(0)
                update.mul_(mask.div_(mask.mean(1, keepdim=True).clamp_min_(1e-3)))
            clip = (step - 1) ** .25
            update.div_(denom).div_(1 - beta1 ** step).clamp_(-clip, clip)
        weights = [p.float().view(-1) for p in params]
        if step > 1:
            if group['weight_decay']:
                torch._foreach_mul_(weights, 1.0 - group['lr'] * group['weight_decay'])
            torch._foreach_add_(weights, update.unbind(), alpha=-group['lr'])
        for p, state, w, m, v in zip(params, states, weights, avg, var):
            self._write_back(p, state, w.view_as(p), m.view_as(p), v.view_as(p))

    def _foreach_chunk(self, group, params, beta1, beta2, states, moments):
        backend = self._triton_backend(group, params[0])
        rows, eps, scales = self._normalized_gradients(group, params, states, backend is not None,
                                                      backend if self.opt_v2 else None)
        if backend is not None:
            with torch.cuda.device_of(params[0]):
                for i, (p, state) in enumerate(zip(params, moments)):
                    backend.update(p, state, rows[i], eps[i] if torch.is_tensor(eps) else eps,
                                   group, beta1, beta2, scales[i])
            return
        # Keep the packed gradients, but page through moment and weight
        # workspaces in source order so stochastic writeback consumes the same RNG.
        available = self.foreach_chunk_bytes - rows.nbytes
        capacity = max(1, available // (4 * (7 * rows.size(1) + 16)))
        for start in range(0, len(params), capacity):
            part = slice(start, start + capacity)
            working = moments[part]
            if self.state_storage_dtype == torch.int8:
                working = [{k: _unpack_moment(s, k) for k in _MOMENTS} for s in working]
            self._update_moments_and_weights(group, params[part], working, rows[part],
                                             eps[part] if torch.is_tensor(eps) else eps, beta1, beta2)
            if self.state_storage_dtype == torch.int8:
                for state, updated in zip(moments[part], working):
                    for key in _MOMENTS:
                        _pack_moment(state, key, updated[key])

    def _write_back(self, p, state, weight, avg, var):
        for target, source in ((p, weight), (state['exp_avg'], avg), (state['exp_avg_sq'], var)):
            if target.dtype == torch.bfloat16:
                copy_stochastic_(target, source)
            elif target is not source:
                target.copy_(source, non_blocking=target.device.type != 'cpu' or target.is_pinned())

    def state_dict(self):
        self._join_state_writes()
        return super().state_dict()

    @staticmethod
    def _saved_moment_dtype(values, p):
        avg, var = (values.get(k) for k in _MOMENTS)
        if not all(torch.is_tensor(t) and t.shape == p.shape for t in (avg, var)):
            raise ValueError('ExM needs a complete moment pair with the parameter shape')
        if avg.dtype == torch.int8 and var.dtype == torch.uint8:
            blocks = (p.numel() + _QBLOCK - 1) // _QBLOCK
            for key in _MOMENT_SCALES:
                scale = values.get(key)
                if not torch.is_tensor(scale) or scale.dtype != torch.float32 or scale.shape != (blocks,):
                    raise ValueError(f'Invalid ExM block scales for {key}: expected {blocks} FP32 scales')
            return torch.int8
        if (avg.dtype != var.dtype or avg.dtype not in (torch.bfloat16, torch.float16, torch.float32)
                or any(k in values for k in _MOMENT_SCALES)):
            raise ValueError('Invalid ExM moment encoding or signedness')
        return avg.dtype

    def load_state_dict(self, state_dict):
        self._join_state_writes()
        # Let PyTorch validate groups and remap IDs, but exclude moment storage
        # from its default cast-to-parameter policy. Even a temporary full CUDA
        # copy can OOM an otherwise viable hybrid resume. Hooks before/after the
        # load still see complete state dictionaries.
        tensors, saved_groups = {}, []
        target_dtype = self.state_storage_dtype

        def extract(opt, saved):
            nonlocal target_dtype
            stripped = dict(saved['state'])
            saved_groups.extend(saved['param_groups'])
            dtypes = set()
            for group, live in zip(saved_groups, self.param_groups):
                group_dtypes = set()
                for idx, p in zip(group['params'], live['params']):
                    if idx in stripped:
                        values = stripped[idx]
                        if values:
                            group_dtypes.add(self._saved_moment_dtype(values, p))
                        tensors[idx] = {k: v for k, v in values.items() if torch.is_tensor(v)}
                        stripped[idx] = {k: v for k, v in values.items() if not torch.is_tensor(v)}
                if len(group_dtypes) > 1:
                    raise ValueError('Inconsistent ExM moment encodings within a parameter group')
                if group_dtypes and (type(group.get('step')) is not int or group['step'] <= 0):
                    raise ValueError('Initialized ExM moments require a positive integer group step')
                dtypes.update(group_dtypes)
            if self._implicit_storage_dtype and saved_groups:
                # Legacy explicit conversions could leave an obsolete group tag.
                if not dtypes:
                    dtypes = {g.get('state_storage_dtype', torch.bfloat16) for g in saved_groups}
                if len(dtypes) != 1 or not dtypes <= {torch.int8, torch.bfloat16, torch.float16, torch.float32}:
                    raise ValueError('Implicit ExM resume requires one supported storage dtype')
                target_dtype, = dtypes
            return dict(saved, state=stripped)

        def restore(opt):
            # Old implicit-BF16 checkpoints and new int8 runs both resume in
            # their original precision unless a conversion was explicitly requested.
            self.state_storage_dtype = target_dtype
            self._plan_residency()
            devices = set()
            for group, saved in zip(self.param_groups, saved_groups):
                group['state_storage_dtype'] = self.state_storage_dtype
                for p, idx in zip(group['params'], saved['params']):
                    values = tensors.get(idx, {})
                    if 'exp_avg' in values:
                        pair = self._allocate_pair(p, torch.cuda.is_available())
                        for k in _MOMENTS:
                            encoded = values[k].dtype in (torch.int8, torch.uint8)
                            if encoded and self.state_storage_dtype == torch.int8:
                                pair[k].copy_(values[k])
                                pair[k + '_scale'].copy_(values[k + '_scale'])
                            elif self.state_storage_dtype == torch.int8:
                                _pack_moment(pair, k, values[k].float())
                            else:
                                pair[k].copy_(_unpack_moment(values, k) if encoded else values[k])
                        self.state[p].update(pair)
                        if pair['exp_avg'].is_cuda:
                            devices.add(pair['exp_avg'].device)
                    for k, value in values.items():
                        if k not in _MOMENTS and k not in _MOMENT_SCALES:
                            self.state[p][k] = value.detach().to(device=p.device, copy=True)
                            if p.is_cuda:
                                devices.add(p.device)
            for device in devices:
                self._step_events[device] = torch.cuda.current_stream(device).record_event()

        pre = self.register_load_state_dict_pre_hook(extract)
        post = self.register_load_state_dict_post_hook(restore, prepend=True)
        try:
            super().load_state_dict(state_dict)
        finally:
            pre.remove()
            post.remove()

    def init_group(self, group, **kwargs) -> None:
        pass

    @torch.no_grad()
    def reset(self):
        pass

    @staticmethod
    def linear_hl_warmup_scheduler(step: int, beta_end: float, beta_start: float = 0.0, warmup: int = 1) -> float:

        def f(beta: float, eps: float = 1e-8) -> float:
            return math.log(0.5) / math.log(beta + eps) - 1.0

        def f_inv(t: float) -> float:
            return math.pow(0.5, 1.0 / (t + 1))

        if step < warmup:
            a: float = step / float(warmup)
            return f_inv((1.0 - a) * f(beta_start) + a * f(beta_end))

        return beta_end

    def _scalar_gradient(self, grad, p_fp32, group, state, spam_bias_terms, separate_scale=False, spam_done=False):
        torch_compile = group['torch_compile']
        step = group['step']
        spam_eps = group['eps'] if group['eps_floor'] is None else group['eps_floor']
        if group.get('is_ortho_group') and group['use_orthograd']:
            _paper_orthograd(param=p_fp32, grad=grad)

        if group['use_stable_spam_clipping'] and not spam_done:
            if torch_compile:
                grad = stable_spam_clipping_compiled(state,
                                    grad,
                                    step,
                                    eps=spam_eps,
                                    bias_cache=spam_bias_terms)
            else:
                grad = _stable_spam_clipping_impl(state,
                                    grad,
                                    step=step,
                                    eps=spam_eps)

        # Calculate RMS of grad once
        rms_grad = torch.sqrt(torch.mean(grad.pow(2)))
        curr_eps = adaptive_eps(grad, group, rms_grad=rms_grad)

        # RMS Norm
        rms_grad.clamp_min_(1)
        grad_normed = grad.div(rms_grad)

        if group['use_newton_schulz']:
            if grad_normed.ndim > 0:
                if torch_compile:
                    grad_normed = zero_power_via_newton_schulz_6_compile(grad_normed)
                elif separate_scale:
                    matrix, scale = zero_power_via_newton_schulz_6(grad_normed, True)
                    return matrix, curr_eps, scale
                else:
                    grad_normed = zero_power_via_newton_schulz_6(grad_normed)
            elif grad_normed.numel() > 1:
                if torch_compile:
                    grad_normed = bias_rms_compile(grad_normed)
                else:
                    grad_normed = bias_rms(grad_normed)

        return grad_normed, curr_eps, None

    def _scalar_param(self, p, group, compute_device, state, beta1, beta2, corrections, wd_scalars, spam_bias_terms,
                      moments=None):
        step = group['step']
        adopt_clip, bias_correction1, bias_correction2_sqrt = corrections
        use_compass = group['use_compass']
        use_adabelief = group['use_adabelief']
        update_strategy = group['update_strategy']
        update_strategy_scale = group['update_strategy_scale']
        amsgrad_min_decay_rate = group['amsgrad_min_decay_rate']
        amsgrad_max_decay_rate = group['amsgrad_max_decay_rate']
        torch_compile = group['torch_compile']
        # Transfer at storage precision, then promote on the compute device.
        moments = state if moments is None else moments
        packed = moments if self.state_storage_dtype == torch.int8 else None
        if packed is not None:
            moments = {k: _unpack_moment(packed, k) for k in _MOMENTS}
        exp_avg = moments["exp_avg"].to(compute_device, non_blocking=True).float()
        exp_avg_sq = moments["exp_avg_sq"].to(compute_device, non_blocking=True).float()
        grad = p.grad.to(compute_device, non_blocking=True).float()
        p_fp32 = p.to(compute_device, non_blocking=True).float()
        grad_normed, curr_eps, _ = self._scalar_gradient(grad, p_fp32, group, state, spam_bias_terms)

        # Adaptive ema
        mask = (grad_normed * exp_avg > 0).to(grad_normed.dtype)
        mask.clamp_min_(beta1)
        mask.div_(mask.mean().clamp_(min=1e-3)) # Divide by mean (0.001-1.0)
        exp_avg.mul_(mask)

        exp_avg.mul_(beta1).add_(grad_normed, alpha=1.0 - beta1)

        # Compass amplification + beta1 Bias correction
        if use_compass:
            bias_corrected_axp_avg = exp_avg.div(bias_correction1)
            c_t = grad_normed.add(bias_corrected_axp_avg, alpha=group['alpha'])
        else:
            c_t = grad_normed

        if step == 1:
            if use_compass:
                # Try adding residual to c_t
                grad_residual = c_t.add(grad_normed.add(bias_corrected_axp_avg, alpha=-1))
            else:
                grad_residual = grad_normed - exp_avg
            exp_avg_sq.addcmul_(grad_residual, grad_residual)
        else:
            de_nom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(curr_eps)

            if use_adabelief:
                if use_compass:
                    # Try adding residual to c_t
                    grad_residual = c_t.add(grad_normed.add(bias_corrected_axp_avg, alpha=-1))
                else:
                    grad_residual = grad_normed - exp_avg
                new_exp_avg_sq = exp_avg_sq.mul(beta2).addcmul_(grad_residual, grad_residual, value=1.0 - beta2)
            else:
                new_exp_avg_sq = exp_avg_sq.mul(beta2).addcmul_(c_t, c_t, value=1.0 - beta2)

            # Decaying amsgrad
            torch.maximum(exp_avg_sq.mul(max(min(beta2, amsgrad_max_decay_rate), amsgrad_min_decay_rate)), new_exp_avg_sq, out=exp_avg_sq)

            if use_compass:
                update = c_t
            else:
                update = (group['alpha'] * grad_normed + exp_avg)

            update = apply_update_strategies(update, grad_normed, update_strategy, update_strategy_scale)

            update.div_(de_nom)

            if not use_compass:
                update.div_(bias_correction1)

            update.clamp_(-adopt_clip, adopt_clip)

            wd_lr, wd = group['lr'], group['weight_decay']
            if torch_compile and wd != 0.0 and group['weight_decouple']:  # coupled decay runs eagerly
                # Same values apply_weight_decay would build per param
                # (fp32 on p_fp32's device), but one blocking H2D per
                # step instead of two per parameter.
                if compute_device not in wd_scalars:
                    wd_scalars[compute_device] = tuple(
                        v if isinstance(v, torch.Tensor)
                        else torch.tensor(v, device=compute_device, dtype=torch.float32)
                        for v in (wd_lr, wd)
                    )
                wd_lr, wd = wd_scalars[compute_device]
            apply_weight_decay(
                p=p_fp32,
                grad=grad_normed,
                lr=wd_lr,
                weight_decay=wd,
                weight_decouple=group['weight_decouple'],
                fixed_decay=False,
                torch_compile=group.get('torch_compile', False),
            )

            p_fp32.add_(update, alpha=-group['lr'])
        self._write_back(p, moments, p_fp32, exp_avg, exp_avg_sq)
        if packed is not None:
            for key in _MOMENTS:
                _pack_moment(packed, key, moments[key])

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        cuda_available = torch.cuda.is_available()
        self._plan_residency()
        streams, pipelines, host_devices = {}, {}, set()
        try:
            for group in self.param_groups:
                legacy_writes = set()
                # Per-step lr/wd tensors for the compiled weight decay, one pair per
                # compute device. Rebuilt every step so scheduler lr changes apply.
                wd_scalars = {}
                # Per-step StableSPAM bias corrections for the compiled clip, per device.
                spam_bias_terms = {}
                if 'step' in group:
                    group['step'] += 1
                else:
                    group['step'] = 1

                step = group['step']

                beta1, beta2 = group['betas']
                if group['beta1_warmup']:
                    beta1 = self.linear_hl_warmup_scheduler(
                        step, beta_end=beta1, beta_start=group['min_beta1'], warmup=group['beta1_warmup']
                    )

                beta2 = ((beta2 ** step - beta2) / (beta2 ** step - 1.0))

                corrections = ((step - 1) ** .25, 1 - beta1 ** step, (1 - beta2 ** step) ** .5)
                for i, batch, use_foreach in self._batches(group, cuda_available):
                    p = batch[0]

                    device = p.device
                    if p.grad.is_sparse:
                        raise NoSparseGradientError(str(self))

                    # ========= Asynchronously queue all operations for this parameter =========
                    # Retain CUDA offload when available; CPU-only runs must never
                    # initialize CUDA just because their parameters live on CPU.
                    if device.type == "cpu" and cuda_available and self.state_storage_dtype != torch.int8:
                        compute_device = torch.device("cuda", torch.cuda.current_device())
                    else:
                        compute_device = device
                    if compute_device.type == "cuda" and compute_device not in streams:
                        stream = streams[compute_device] = torch.cuda.current_stream(compute_device)
                        previous = self._step_events.get(compute_device)
                        if previous is not None:
                            stream.wait_event(previous)

                    states = [self._moments(param, cuda_available) for param in batch]
                    writes_host = compute_device.type == "cuda" and (
                        device.type == "cpu" or any(s["exp_avg"].device.type == "cpu" for s in states))
                    pipe, moments, transfers = None, states, []
                    async_host = self.opt_v2 and p.is_cuda and writes_host
                    if async_host:
                        host_devices.add(compute_device)
                        pipe = pipelines.get(compute_device)
                        if pipe is None:
                            if compute_device not in self._copy_streams:
                                self._copy_streams[compute_device] = torch.cuda.Stream(device=compute_device)
                            pipe = pipelines[compute_device] = _MomentPipeline(
                                compute_device, streams[compute_device], self._copy_streams[compute_device])
                        moments, transfers = pipe.prepare(states)

                    try:
                        if use_foreach:
                            self._foreach_chunk(group, batch, beta1, beta2, states, moments)
                        else:
                            self._scalar_param(p, group, compute_device, states[0], beta1, beta2, corrections,
                                               wd_scalars, spam_bias_terms, moments[0])
                    finally:
                        if pipe is not None:
                            pipe.updated(transfers)

                    if writes_host and not async_host:
                        legacy_writes.add(compute_device)
                        if (i + 1) % self.sync_chunk_size == 0:
                            streams[compute_device].synchronize()
                            legacy_writes.discard(compute_device)

                for compute_device in legacy_writes:
                    streams[compute_device].synchronize()
        finally:
            # One host visibility barrier per device, also on exceptional exits.
            # Fully resident updates stay asynchronous until a checkpoint reader.
            events = {}
            for device, stream in streams.items():
                events[device] = (pipelines[device].finish() if device in pipelines else
                                  stream.record_event(self._step_events.get(device)))
            self._step_events.update(events)
            for device in host_devices:
                events[device].synchronize()

        return loss

@torch.no_grad()
def apply_update_strategies(update, grad, update_strategy, scale=1.0):
    """
    Applies update strategies with scaling factors.

    Args:
        update (torch.Tensor): The current update tensor to be modified.
        grad_normed (torch.Tensor): The normalized gradient.
        update_strategy (str): One of 'cautious', 'grams', 'both'.
        scale (float): Scaling factor for the Grams strategies.

    Returns:
        torch.Tensor: The modified update tensor.
    """
    if scale > 0 and update_strategy in {'cautious', 'grams', 'both'}:
        if update_strategy in {'cautious', 'both'}:
            if scale >= 1.0:
                update_before_cautious = update

                # 1. Calculate the "fully cautious" update
                mask = (update_before_cautious * grad > 0).to(grad.dtype)
                mask_mean = mask.mean().clamp_(min=1e-3) # Avoid division by zero or tiny numbers
                mask.div_(mask_mean)
                update = update.mul(mask)
            else:
                update_before_cautious = update

                # 1. Calculate the "fully cautious" update
                mask = (update_before_cautious * grad > 0).to(grad.dtype)
                mask_mean = mask.mean().clamp_(min=1e-3) # Avoid division by zero or tiny numbers
                mask.div_(mask_mean)

                update_if_fully_cautious = update_before_cautious * mask

                update = (1 - scale) * update_before_cautious + scale * update_if_fully_cautious

        if update_strategy in {'grams', 'both'}:
            if scale >= 1.0:
                update = torch.sign(grad).mul_(update.abs())
            else:
                update_before_grams = update

                update_if_fully_grams = torch.sign(grad).mul_(update_before_grams.abs())

                update = (1 - scale) * update_before_grams + scale * update_if_fully_grams

    return update
