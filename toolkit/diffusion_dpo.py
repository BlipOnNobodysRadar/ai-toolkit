"""Offline preference training for flow-matching image and video models.

Reference-Anchored Diffusion-DPO on paired velocity errors. Per pair i:

    err_ref_w, err_ref_l   frozen base (LoRA off), chosen / rejected
    err_pol_w, err_pol_l   policy (LoRA on), same noise eps and timestep t
    delta_w = err_pol_w - err_ref_w        delta_l = err_pol_l - err_ref_l
    z = 0.5 * beta * (delta_l - delta_w)
    loss_i = -logsigmoid(z) + anchor * relu(delta_w) + sft * err_pol_w
    loss   = mean_i(w_i * loss_i)

Two mechanically different but mathematically identical forward layouts:

* **concatenated** (MOSS / Krea 2 images): one 2B forward per pass, chosen
  rows first, rejected rows second.
* **sequential micro-passes** (video, ``dpo_sequential_video_passes``): the
  arms run as separate B-row passes so only one policy graph is alive at a
  time (ref_w, ref_l, pol_l without grad, pol_w with grad + backward, pol_l
  with grad + backward). Because the loss couples err_pol_w and err_pol_l
  through the logsigmoid, the two policy backward passes use the per-pair
  gradient coefficients d(loss)/d(err_pol_*) obtained by autograd on
  detached scalar copies of the errors, so every term of the composite loss
  (including the anchor hinge and SFT) propagates exactly as in the single
  backward of the concatenated layout. The extra cost is one policy forward
  without grad on the rejected arm.
"""

from copy import copy

import torch
import torch.nn.functional as F

from toolkit.config_modules import dataset_is_preference
from toolkit.prompt_utils import concat_prompt_embeds

# architectures whose DPO arms are video latents (B, C, T, H, W); the H3 base
# model's keyframe/silence noise is shared through batch.aux_noise
VIDEO_DPO_ARCHS = ('minimax_h3',)


def validate_dpo_config(trainer):
    train = trainer.train_config
    datasets = trainer.dataset_configs
    feedback = getattr(train, 'dpo_feedback', None) is not None
    if train.loss_type != 'dpo':
        if any(dataset_is_preference(dataset) for dataset in datasets):
            raise ValueError("datasets[].rejected_path / dpo_pairs_path requires train.loss_type: dpo")
        if not feedback:
            return

    model = trainer.model_config
    # ModelConfig strips the UI variant suffix, including on hand-written YAML.
    selected_arch = getattr(trainer, 'config', {}).get('model', {}).get('arch')
    moss_t2i = model.arch == 'moss_image' and selected_arch not in ('moss_image:edit', 'moss_image:base_edit')
    krea_raw_t2i = model.arch == 'krea2' and selected_arch in (None, 'krea2') and not getattr(model, 'assistant_lora_path', None)
    # MiniMax-H3 (fl2va): text-to-video and first-frame i2v. The pre-quantized
    # transformer's training adapter is a frozen live module on both arms and
    # on the reference, so it cancels in the error deltas. The ref2va / omni /
    # vsa variants condition on per-item reference media and stay out.
    h3_video = model.arch == 'minimax_h3' and (selected_arch is None or selected_arch.split(':')[0] == 'minimax_h3')
    if model.model_kwargs.get('edit') or not (moss_t2i or krea_raw_t2i or h3_video):
        raise ValueError('DPO supports MOSS-Image and Krea 2 Raw text-to-image LoRAs and MiniMax-H3 (fl2va) video LoRAs')
    if train.noise_scheduler != 'flowmatch' or train.loss_target != 'noise':
        raise ValueError("DPO requires noise_scheduler: flowmatch and the default flow target")
    if (trainer.network_config is None or trainer.network_config.type != 'lora'
            or not train.train_unet or train.train_text_encoder
            or trainer.adapter_config or trainer.embed_config or trainer.decorator_config):
        raise ValueError('DPO requires a transformer LoRA with a frozen base and text encoder')
    if model.refiner_name_or_path or trainer.guidance_config:
        raise ValueError('DPO does not support a refiner or a guidance process')
    if not datasets or (not feedback and not all(dataset_is_preference(d) and not d.is_reg for d in datasets)):
        raise ValueError('Every DPO dataset must provide a rejected_path or dpo_pairs_path for its chosen items')
    if not feedback and (train.unload_text_encoder or trainer.is_caching_text_embeddings) and not all(
            d.cache_text_embeddings for d in datasets):
        raise ValueError('DPO needs cached captions for every dataset when unloading the text encoder')

    # These modes change the reference weights, condition the noise on one arm,
    # or use an auxiliary loss/conditioning branch that this objective replaces.
    incompatible = (
        'merge_network_on_save', 'short_and_long_captions', 'single_item_batching',
        'dynamic_noise_offset', 'do_signal_correction_noise', 'do_batch_noise_correction',
        'do_blank_stabilization', 'blended_blur_noise', 'training_extras',
        'do_cfg', 'do_random_cfg', 'do_guidance_loss', 'do_differential_guidance',
        'diff_output_preservation', 'blank_prompt_preservation', 'inverted_mask_prior',
        'min_snr_gamma', 'snr_gamma', 'learnable_snr_gos', 'do_fft_loss', 't0_loss_target',
        'train_turbo', 'do_prior_divergence', 'diffusion_feature_extractor_path',
        'adapter_assist_name_or_path',
        'match_noise_norm', 'correct_pred_norm', 'target_norm_std', 'do_signal_amplification',
    )
    for key in incompatible:
        # Weighting the ordinary denoising objective is still meaningful. The
        # preference window always uses unweighted per-image velocity errors.
        if feedback and key in ('training_extras', 'min_snr_gamma', 'snr_gamma', 'do_fft_loss'):
            continue
        if getattr(train, key, None):
            raise ValueError(f'train.{key} is incompatible with DPO')
    if train.optimal_noise_pairing_samples > 1 or train.pred_scaler != 1 or train.target_noise_multiplier != 1:
        raise ValueError('DPO requires ordinary noise pairing and unit target and prediction scales')

    if not feedback:
        from toolkit.data_loader import validate_dpo_config_options
        for dataset in datasets:
            # H3 control images condition the text embedding: shared, not per arm
            validate_dpo_config_options(dataset, allow_control=h3_video)
            if dataset.num_frames > 1 or dataset.auto_frame_count:
                if not h3_video:
                    raise ValueError('Video preference pairs are supported for MiniMax-H3 only')
                if not (dataset.cache_latents or dataset.cache_latents_to_disk):
                    raise ValueError(
                        'DPO video pairs must cache latents (cache_latents_to_disk: true) so the VAE never '
                        'shares the GPU with the two DiT arms; offending dataset: '
                        f'{dataset.folder_path or dataset.dpo_pairs_path}')
        if h3_video and getattr(train, 'dpo_sequential_video_passes', None) is False and any(
                d.num_frames > 1 or d.auto_frame_count for d in datasets):
            from toolkit.print import print_acc
            print_acc('Warning: dpo_sequential_video_passes: false runs both video arms in one 2B forward; '
                      'expect roughly double the activation memory of an ordinary step.')


def prediction_errors(prediction, target):
    """Mean squared velocity error per image, before any batch reduction."""
    if prediction.shape != target.shape:
        raise ValueError(f'DPO prediction shape {prediction.shape} differs from target {target.shape}')
    return (prediction.float() - target.float()).square().flatten(1).mean(1)


def preference_logits(policy_errors, reference_errors, beta):
    """Chosen and rejected halves share pair order. A positive logit favors chosen."""
    chosen_delta, rejected_delta = (policy_errors - reference_errors.detach()).chunk(2)
    return (0.5 * beta) * (rejected_delta - chosen_delta)


def pair_weights(logits, multipliers):
    # Loader multipliers are host scalars. Validate them before H2D, so the
    # validity check does not fence all preceding policy work on CUDA.
    device = multipliers.device if isinstance(multipliers, torch.Tensor) else 'cpu'
    weights = torch.as_tensor(multipliers, device=device, dtype=logits.dtype).detach()
    if logits.ndim != 1 or weights.shape != logits.shape:
        raise ValueError('DPO loss_multiplier requires one scalar per pair')
    valid = (torch.isfinite(weights) & (weights >= 0)).all()
    message = 'DPO loss_multiplier must be finite and nonnegative'
    if not valid.item():
        raise ValueError(message)
    return weights.to(logits.device, non_blocking=True)


def composite_loss(config, preference_loss, positive_drift, chosen_error):
    anchor = getattr(config, 'dpo_anchor_weight', 0.0)
    sft = getattr(config, 'dpo_sft_weight', 0.0)
    if anchor > 0:
        preference_loss = preference_loss + anchor * positive_drift
    if sft > 0:
        preference_loss = preference_loss + sft * chosen_error
    return preference_loss


def pair_objective(config, policy_chosen, policy_rejected, reference_chosen, reference_rejected, multipliers):
    """The weighted mean composite loss and its per-pair pieces.

    All inputs are (B,) error tensors; the policy errors may carry graphs.
    Returns loss, logits, chosen_delta, rejected_delta, weights, positive_drift.
    """
    chosen_delta = policy_chosen - reference_chosen.detach()
    rejected_delta = policy_rejected - reference_rejected.detach()
    logits = (0.5 * config.dpo_beta) * (rejected_delta - chosen_delta)
    weights = pair_weights(logits, multipliers)
    dpo_loss = -F.logsigmoid(logits)
    positive_drift = chosen_delta.relu()
    total_loss = composite_loss(config, dpo_loss, positive_drift, policy_chosen)
    loss = (total_loss * weights).mean()
    return loss, logits, chosen_delta, rejected_delta, weights, positive_drift


def sequential_passes_enabled(train_config, latents):
    """Resolve dpo_sequential_video_passes: explicit bool, or automatic (video latents on)."""
    flag = getattr(train_config, 'dpo_sequential_video_passes', None)
    if flag is None:
        return latents is not None and latents.ndim == 5
    return bool(flag)


@torch.no_grad()
def accumulate_dpo_metrics(trainer, weights, logits, chosen_delta, rejected_delta, positive_drift=None):
    # Normalize telemetry by total pair weight. A zero-weight window contributes zero.
    if positive_drift is None:
        positive_drift = chosen_delta.relu()
    values = torch.stack((logits, logits > 0, chosen_delta, rejected_delta, positive_drift))
    if weights.device.type != 'mps':
        weights = weights.double()
    totals = torch.cat(((values * weights).sum(dim=1), weights.sum().reshape(1)))
    previous = getattr(trainer, '_dpo_metric_totals', None)
    trainer._dpo_metric_totals = totals if previous is None else previous + totals


def publish_dpo_metrics(trainer, *, defer_host=False):
    totals = trainer._dpo_metric_totals
    denominator = torch.where(totals[-1] > 0, totals[-1], 1.0)
    means = totals[:-1] / denominator
    means = means.unbind() if defer_host else means.tolist()
    names = ('margin', 'accuracy', 'chosen_delta', 'rejected_delta', 'chosen_pos_drift')
    trainer.additional_logs.update((f'dpo/{name}', mean) for name, mean in zip(names, means))
    trainer.additional_logs['dpo/gain_gap'] = means[0] * (2 / trainer.train_config.dpo_beta)
    trainer._dpo_metric_totals = None


def paired_batch(batch):
    # The loader batch stays reusable. General preprocessing writes its encoded
    # latents onto this shallow view; captions and item weights remain B-wide.
    paired = copy(batch)
    if batch.latents is None:
        chosen, rejected = batch.tensor, batch.rejected_tensor
    else:
        chosen, rejected = batch.latents, batch.rejected_latents
    if chosen is None or rejected is None or chosen.shape != rejected.shape:
        raise ValueError('DPO requires a matching chosen and rejected tensor for every pair')
    if len(batch.file_items) != chosen.shape[0]:
        raise ValueError('DPO needs one chosen caption per image pair')
    if batch.latents is None:
        paired.tensor = torch.cat((chosen, rejected))
    else:
        paired.tensor = None
        paired.latents = torch.cat((chosen, rejected))
    # i2v keyframes are conditioning from the chosen clip; both arms see them
    first_frames = getattr(batch, 'first_frame_latents', None)
    if first_frames is not None:
        paired.first_frame_latents = torch.cat((first_frames, first_frames))
    # auxiliary in-forward noise (H3 keyframe augmentation, silent audio rows)
    # is drawn once per pair and shared by every pass that sees this batch
    paired.aux_noise = {}
    paired.aux_noise_rows = chosen.shape[0]
    return paired


def arm_views(paired, pair_count):
    """B-row views of a 2B paired batch: (chosen, rejected). Conditioning
    (first frames, captions, aux noise store) is the chosen arm's on both."""
    views = []
    for arm, start in (('chosen', 0), ('rejected', pair_count)):
        view = copy(paired)
        view.dpo_arm = arm
        if paired.latents is not None:
            view.latents = paired.latents[start:start + pair_count]
        if getattr(paired, 'tensor', None) is not None:
            view.tensor = paired.tensor[start:start + pair_count]
        first_frames = getattr(paired, 'first_frame_latents', None)
        if first_frames is not None:
            view.first_frame_latents = first_frames[:pair_count]
        views.append(view)
    return views[0], views[1]


def _predict(trainer, noisy, timesteps, conditioning, batch):
    # Image models keep the historical positional call. Video models need the
    # batch for keyframes, frame counts and the shared aux noise.
    if noisy.ndim == 5:
        return trainer.predict_noise(noisy, timesteps, conditioning, batch=batch)
    return trainer.predict_noise(noisy, timesteps, conditioning)


@torch.no_grad()
def reference_errors(trainer, noisy, timesteps, conditioning, target, batch=None):
    network = trainer.network
    previous_active = network.is_active
    try:
        network.is_active = False
        return prediction_errors(_predict(trainer, noisy, timesteps, conditioning, batch), target)
    finally:
        network.is_active = previous_active


def train_dpo_accumulation(trainer, batch, accum_scale):
    with torch.no_grad():
        paired = paired_batch(batch)
        if getattr(batch, '_feedback_pair_id', None):
            # The ordinary loader owns the exposure counter. A voted pair
            # uses the current curriculum epoch without consuming its images.
            cursor = getattr(trainer, '_clean_share_cursor', None)
            if cursor is not None:
                paired._clean_share_epoch = cursor.position[0] + 1
        noisy, noise, timesteps, prompts, _ = trainer.process_general_training_batch(
            paired, shared_pair_noise=True)
        target = trainer.sd.get_loss_target(noise=noise, batch=paired)
        embeds = batch.prompt_embeds
        if embeds is None:
            if trainer.train_config.unload_text_encoder or trainer.is_caching_text_embeddings:
                raise ValueError('Missing cached caption embedding for a DPO pair')
            embeds = trainer.sd.encode_prompt(prompts)
        sequential = sequential_passes_enabled(trainer.train_config, paired.latents)
    if sequential:
        return _train_dpo_sequential(trainer, batch, paired, noisy, timesteps, embeds, target, accum_scale)
    return _train_dpo_concatenated(trainer, batch, paired, noisy, timesteps, embeds, target, accum_scale)


def _train_dpo_concatenated(trainer, batch, paired, noisy, timesteps, embeds, target, accum_scale):
    conditioning = concat_prompt_embeds([embeds, embeds])
    with torch.no_grad(), trainer.timer('dpo_reference'):
        frozen_errors = reference_errors(trainer, noisy, timesteps, conditioning, target, batch=paired)

    network = trainer.network
    previous_active, previous_multiplier = network.is_active, network.multiplier
    try:
        network.multiplier = batch.get_network_weight_list() * 2
        # Checkpoint recomputation must see the policy LoRA during backward.
        with network:
            with trainer.timer('dpo_policy'):
                policy_errors = prediction_errors(_predict(trainer, noisy, timesteps, conditioning, paired), target)
                pair_count = policy_errors.shape[0] // 2
                loss, logits, chosen_delta, rejected_delta, weights, positive_drift = pair_objective(
                    trainer.train_config, policy_errors[:pair_count], policy_errors[pair_count:],
                    frozen_errors[:pair_count], frozen_errors[pair_count:], batch.loss_multiplier_list)
                if not torch.isfinite(loss.detach()).item():
                    raise FloatingPointError('Non-finite DPO loss')
            with trainer.timer('backward'):
                trainer.accelerator.backward(loss if accum_scale == 1.0 else loss * accum_scale)
    finally:
        network.is_active = previous_active
        network.multiplier = previous_multiplier

    accumulate_dpo_metrics(trainer, weights, logits, chosen_delta, rejected_delta, positive_drift)
    return loss.detach()


def _train_dpo_sequential(trainer, batch, paired, noisy, timesteps, embeds, target, accum_scale):
    """One arm's graph at a time; identical loss and gradients to the 2B layout."""
    pair_count = len(batch.file_items)
    chosen_view, rejected_view = arm_views(paired, pair_count)
    arms = (
        (chosen_view, noisy[:pair_count], timesteps[:pair_count], target[:pair_count]),
        (rejected_view, noisy[pair_count:], timesteps[pair_count:], target[pair_count:]),
    )
    with torch.no_grad(), trainer.timer('dpo_reference'):
        frozen = [reference_errors(trainer, n, t, embeds, tgt, batch=view) for view, n, t, tgt in arms]

    network = trainer.network
    previous_active, previous_multiplier = network.is_active, network.multiplier
    config = trainer.train_config
    try:
        network.multiplier = batch.get_network_weight_list()
        with network:
            with trainer.timer('dpo_policy'):
                # 1. rejected policy error without a graph: it fixes the
                #    per-pair gradient coefficients before any graph is built
                view, n, t, tgt = arms[1]
                with torch.no_grad():
                    rejected_probe = prediction_errors(_predict(trainer, n, t, embeds, view), tgt)
                # 2. chosen policy pass with grad
                view, n, t, tgt = arms[0]
                policy_chosen = prediction_errors(_predict(trainer, n, t, embeds, view), tgt)
                # 3. the objective on detached scalar copies gives the loss and
                #    the exact coefficients d(loss)/d(err) for both arms
                leaf_chosen = policy_chosen.detach().requires_grad_(True)
                leaf_rejected = rejected_probe.detach().requires_grad_(True)
                with torch.enable_grad():
                    loss, logits, chosen_delta, rejected_delta, weights, positive_drift = pair_objective(
                        config, leaf_chosen, leaf_rejected, frozen[0], frozen[1], batch.loss_multiplier_list)
                    if not torch.isfinite(loss.detach()).item():
                        raise FloatingPointError('Non-finite DPO loss')
                    grad_chosen, grad_rejected = torch.autograd.grad(
                        loss, (leaf_chosen, leaf_rejected), allow_unused=True)
                if grad_chosen is None:
                    grad_chosen = torch.zeros_like(leaf_chosen)
                if grad_rejected is None:
                    grad_rejected = torch.zeros_like(leaf_rejected)
            with trainer.timer('backward'):
                # 4. chosen backward: sum_i g_w_i * err_pol_w_i has exactly the
                #    chosen-arm gradient of the full loss (chain rule)
                surrogate = (policy_chosen * grad_chosen.detach()).sum()
                trainer.accelerator.backward(surrogate if accum_scale == 1.0 else surrogate * accum_scale)
                del surrogate, policy_chosen
            if bool((grad_rejected != 0).any()):
                # 5. rejected policy pass with grad, then its backward. The
                #    graph of the chosen arm is already released.
                view, n, t, tgt = arms[1]
                with trainer.timer('dpo_policy'):
                    policy_rejected = prediction_errors(_predict(trainer, n, t, embeds, view), tgt)
                with trainer.timer('backward'):
                    surrogate = (policy_rejected * grad_rejected.detach()).sum()
                    trainer.accelerator.backward(surrogate if accum_scale == 1.0 else surrogate * accum_scale)
                    del surrogate, policy_rejected
    finally:
        network.is_active = previous_active
        network.multiplier = previous_multiplier

    accumulate_dpo_metrics(trainer, weights, logits.detach(), chosen_delta.detach(), rejected_delta.detach(),
                           positive_drift.detach())
    return loss.detach()
