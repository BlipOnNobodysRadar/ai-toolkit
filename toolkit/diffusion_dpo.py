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
  without grad on the rejected arm. Whenever the sequential layout is active
  the LoRA must be deterministic (no dropout / rank_dropout / module_dropout:
  the probe and the replay would draw different masks) and the optimizer must
  step after accumulation (a fused backward-stepping optimizer would update the
  policy between the two backwards).

Accumulation: every microbatch returns its weighted mean loss; the trainer
scales its backward by (pairs in the microbatch) / (pairs in the host
iteration) / gradient_accumulation_steps, so unequal microbatches of one
iteration combine into exactly the mean over all of its pairs (see
SDTrainer.hook_train_loop).
"""

from copy import copy

import torch
import torch.nn.functional as F

from toolkit.grad_consensus import capture_scope
from toolkit.config_modules import dataset_is_preference
from toolkit.optimizers import pending_grads
from toolkit.prompt_utils import concat_prompt_embeds

# architectures whose DPO arms are video latents (B, C, T, H, W); the H3 base
# model's keyframe/silence noise is shared through batch.aux_noise
VIDEO_DPO_ARCHS = ('minimax_h3',)


def dpo_architecture_flags(trainer):
    """(moss_t2i, krea_raw_t2i, h3_video): which DPO-capable architecture the trainer targets."""
    model = trainer.model_config
    # ModelConfig strips the UI variant suffix, including on hand-written YAML.
    selected_arch = (getattr(trainer, 'config', None) or {}).get('model', {}).get('arch')
    moss_t2i = model.arch == 'moss_image' and selected_arch not in ('moss_image:edit', 'moss_image:base_edit')
    krea_raw_t2i = model.arch == 'krea2' and selected_arch in (None, 'krea2') and not getattr(model, 'assistant_lora_path', None)
    # MiniMax-H3 (fl2va): text-to-video and first-frame i2v. The pre-quantized
    # transformer's training adapter is a frozen live module on both arms and
    # on the reference, so it cancels in the error deltas. The ref2va / omni /
    # vsa variants condition on per-item reference media and stay out.
    h3_video = model.arch == 'minimax_h3' and (selected_arch is None or selected_arch.split(':')[0] == 'minimax_h3')
    return moss_t2i, krea_raw_t2i, h3_video


def image_feedback_supported(trainer):
    """Can this job capture periodic ranked-sample feedback (train.dpo_feedback)?

    Feedback archives still images and encodes each to one [1, C, H, W] latent.
    MOSS-Image and Krea 2 Raw text-to-image qualify. MiniMax-H3 renders video
    latents (B, C, T, H, W) even for a single frame, so it is offline pairs only.
    """
    moss_t2i, krea_raw_t2i, _ = dpo_architecture_flags(trainer)
    return bool(moss_t2i or krea_raw_t2i) and not trainer.model_config.model_kwargs.get('edit')


def image_feedback_message(arch):
    return (f'Periodic ranked sample feedback (train.dpo_feedback) captures still images and needs a 4D image latent '
            f'per sample; {arch} renders video latents even for a still, so it supports offline chosen/rejected '
            'pairs (loss_type: dpo) only. Remove train.dpo_feedback or train MOSS-Image / Krea 2 Raw.')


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
    moss_t2i, krea_raw_t2i, h3_video = dpo_architecture_flags(trainer)
    if model.model_kwargs.get('edit') or not (moss_t2i or krea_raw_t2i or h3_video):
        raise ValueError('DPO supports MOSS-Image and Krea 2 Raw text-to-image LoRAs and MiniMax-H3 (fl2va) video LoRAs')
    if feedback and not image_feedback_supported(trainer):
        raise ValueError(image_feedback_message(model.arch))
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
            if not h3_video and getattr(dataset, 'dpo_pairs_path', None):
                # a manifest row's control_path on a model without text-embedding controls: refused here and
                # again at dataset admission, so cached and uncached training enforce one conditioning contract
                from toolkit.data_loader import manifest_control_unsupported_message, manifest_declares_controls
                if manifest_declares_controls(dataset.dpo_pairs_path):
                    raise ValueError(manifest_control_unsupported_message(dataset.dpo_pairs_path, model.arch))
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
    if sequential_passes_configured(train, datasets):
        stochastic = stochastic_lora_modes(trainer.network_config)
        if stochastic:
            raise ValueError(sequential_stochastic_lora_message(stochastic))
    if not feedback:
        mixed = mixed_pair_batch_sizes(train, datasets)
        if mixed is not None:
            raise ValueError(mixed_pair_batch_sizes_message(mixed))


def effective_pair_batch_sizes(train_config, dataset_configs):
    """The per-iteration pair count each preference dataset yields (its own batch_size, else the train one)."""
    sizes = []
    for dataset in dataset_configs or []:
        if not dataset_is_preference(dataset):
            continue
        size = getattr(dataset, 'batch_size', None)
        sizes.append(int(size if size is not None else getattr(train_config, 'batch_size', 1) or 1))
    return sizes


def mixed_pair_batch_sizes(train_config, dataset_configs):
    """Sorted distinct pair counts when a fixed accumulation window (gradient_accumulation_steps > 1) would mix
    iterations of different sizes, else None. Buckets pad their last batch to batch_size, so within one dataset
    every iteration carries the same number of pairs; datasets with different batch sizes are the reachable case."""
    gas = getattr(train_config, 'gradient_accumulation_steps', 1)
    if gas is None or gas <= 1:
        return None
    sizes = sorted(set(effective_pair_batch_sizes(train_config, dataset_configs)))
    return sizes if len(sizes) > 1 else None


def mixed_pair_batch_sizes_message(sizes):
    listed = ', '.join(str(size) for size in sizes)
    return ('Preference datasets with different batch sizes (' + listed + ') would give the iterations of one '
            'gradient_accumulation_steps window different pair counts, and the window weights its iterations '
            'equally, so pairs in the smaller iterations would count more. Use one batch_size for every '
            'preference dataset or gradient_accumulation_steps: 1.')


def window_pair_count_message(expected, got, gradient_accumulation_steps):
    return (f'DPO accumulation window: expected {expected} pairs per iteration, got {got} (gradient_accumulation_'
            f'steps={gradient_accumulation_steps}). The window weights its iterations equally, so a smaller '
            'iteration would overweight its pairs. Use one batch_size for every preference dataset (buckets pad '
            'their remainder batch, so a single dataset always yields batch_size pairs), or '
            'gradient_accumulation_steps: 1.')


def check_window_pair_count(trainer, batch_list):
    """Fail closed when an iteration of a fixed accumulation window carries another pair count than its first.

    The first iteration of a window records its count on the trainer (``_dpo_window_pair_count``); the optimizer
    step and the OOM window discard clear it, and RAWR carries it with the pending gradients. Called before any
    backward of the iteration, so a refused iteration leaves the pending window untouched.
    """
    count = sum(len(batch.file_items) for batch in batch_list if batch is not None)
    expected = getattr(trainer, '_dpo_window_pair_count', None)
    if expected is None:
        trainer._dpo_window_pair_count = count
    elif count != expected:
        raise ValueError(window_pair_count_message(expected, count, trainer.train_config.gradient_accumulation_steps))
    return count


def sequential_passes_configured(train_config, dataset_configs):
    """Can this configuration run the sequential micro-pass layout?

    ``dpo_sequential_video_passes`` true or false is explicit; omitted means
    automatic, which turns the layout on for video latents (any dataset with
    more than one frame).
    """
    flag = getattr(train_config, 'dpo_sequential_video_passes', None)
    if flag is not None:
        return bool(flag)
    return any(getattr(d, 'num_frames', 1) > 1 or getattr(d, 'auto_frame_count', False)
               for d in (dataset_configs or []))


def stochastic_lora_modes(network_config):
    """The configured LoRA options that draw a fresh random mask per forward: {name: value}."""
    if network_config is None:
        return {}
    modes = {}
    dropout = getattr(network_config, 'dropout', None)
    if dropout:
        modes['dropout'] = dropout
    kwargs = getattr(network_config, 'network_kwargs', None) or {}
    for key in ('rank_dropout', 'module_dropout'):
        if kwargs.get(key):
            modes[key] = kwargs[key]
    return modes


def sequential_stochastic_lora_message(modes):
    listed = ', '.join(f'{key}={value}' for key, value in modes.items())
    return ('Sequential DPO micro-passes (dpo_sequential_video_passes) measure the rejected policy error without a '
            'graph and replay that arm for its backward; a LoRA that draws random masks per forward '
            f'({listed}) would use different masks in the probe and the replay, so the gradient would not belong '
            'to the reported loss. Set network.dropout: 0.0 (and no rank_dropout / module_dropout in '
            'network_kwargs), or use dpo_sequential_video_passes: false.')


def sequential_step_in_backward_message(optimizer_name):
    name = f"'{optimizer_name}' " if optimizer_name else ''
    return (f'Optimizer {name}updates parameters inside backward (fused post-accumulate hooks). Sequential DPO '
            'micro-passes run two backward passes per pair (chosen arm, then rejected arm), so such an optimizer '
            'would step between the arms and the rejected pass would see an already-updated policy. Use an optimizer '
            'that steps after accumulation (adamw, adamw8bit, or the unfused variant of this one), or use '
            'dpo_sequential_video_passes: false.')


def sequential_grad_consensus_message():
    return ('grad_consensus_mode soft_and scores one vote per microbatch backward, but sequential DPO micro-passes '
            '(dpo_sequential_video_passes) run two backward passes per pair (chosen arm, then rejected arm), so the '
            "pair's gradient would be split into two votes (or none) and the AND-mask would not describe the pairs. "
            'Use dpo_sequential_video_passes: false (one concatenated backward per pair, one vote) or turn '
            'grad_consensus_mode off.')


def _module_stochastic_modes(module):
    """Stochastic settings a live LoRA module applies in training mode."""
    modes = {}
    dropout = getattr(module, 'dropout', None)
    if isinstance(dropout, torch.nn.Dropout):
        if dropout.p > 0:
            modes['dropout'] = dropout.p
    elif isinstance(dropout, (int, float)) and not isinstance(dropout, bool) and dropout > 0:
        modes['dropout'] = dropout
    for key in ('rank_dropout', 'module_dropout'):
        value = getattr(module, key, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            modes[key] = value
    return modes


def assert_sequential_passes_supported(trainer):
    """Fail closed before the first sequential forward: no backward-stepping optimizer, no RL-010 grad consensus
    (one vote per backward cannot score a two-backward pair), no stochastic LoRA."""
    optimizer = getattr(trainer, 'optimizer', None)
    if optimizer is not None and pending_grads.steps_in_backward(optimizer):
        raise ValueError(sequential_step_in_backward_message(getattr(trainer.train_config, 'optimizer', None)))
    if getattr(trainer, 'grad_consensus', None) is not None:
        raise ValueError(sequential_grad_consensus_message())
    network = trainer.network
    modules = []
    for attr in ('unet_loras', 'text_encoder_loras'):
        modules.extend(getattr(network, attr, None) or [])
    if not modules and hasattr(network, 'get_all_modules'):
        modules = list(network.get_all_modules())
    for module in modules:
        modes = _module_stochastic_modes(module)
        if modes:
            raise ValueError(sequential_stochastic_lora_message(modes))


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


def _control_target_size(item):
    width, height = getattr(item, 'crop_width', None), getattr(item, 'crop_height', None)
    if width and height:
        return (width, height)
    return None


@torch.no_grad()
def encode_pair_prompts(sd, file_items, prompts):
    """Encode the chosen captions of pairs that have no cached embedding.

    Mirrors the text-embedding cache pass: an item's declared ``control_path``
    (dataset option or manifest row) enters the embedding as the model's
    control conditioning, one encode per item. Items without controls are
    encoded as one plain batch, as before. A declared control that the model
    cannot fold into its text embedding is refused instead of being dropped.
    """
    if len(file_items) != len(prompts):
        raise ValueError('DPO needs one chosen caption per image pair')
    controls = [getattr(item, 'control_path', None) for item in file_items]
    if not any(controls):
        return sd.encode_prompt(prompts)
    from toolkit.dataloader_mixins import load_control_image_tensors, pair_label
    if not getattr(sd, 'encode_control_in_text_embeddings', False):
        offending = next(item for item, control in zip(file_items, controls) if control)
        raise ValueError('DPO control_path conditioning needs a model that encodes control images in its text '
                         f'embeddings; this model does not, so the control for {pair_label(offending)} would be '
                         'dropped silently')
    parts = []
    for item, prompt, control in zip(file_items, prompts, controls):
        if not control:
            parts.append(sd.encode_prompt(prompt))
            continue
        images = load_control_image_tensors(control, sd.device_torch, sd.torch_dtype, owner=pair_label(item))
        control_images = images if getattr(sd, 'has_multiple_control_images', False) else images[0]
        parts.append(sd.encode_prompt(prompt, control_images=control_images, target_size=_control_target_size(item)))
    return concat_prompt_embeds(parts)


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
            embeds = encode_pair_prompts(trainer.sd, batch.file_items, prompts)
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
                # one backward per pair = one RL-010 vote, captured exactly here (as SDTrainer.backward_weighted_loss
                # does); the RL-003 penalty gradient is added once per optimizer step in SDTrainer.hook_train_loop
                with capture_scope(getattr(trainer, 'grad_consensus', None)):
                    trainer.accelerator.backward(loss if accum_scale == 1.0 else loss * accum_scale)
    finally:
        network.is_active = previous_active
        network.multiplier = previous_multiplier

    accumulate_dpo_metrics(trainer, weights, logits, chosen_delta, rejected_delta, positive_drift)
    return loss.detach()


def _train_dpo_sequential(trainer, batch, paired, noisy, timesteps, embeds, target, accum_scale):
    """One arm's graph at a time; identical loss and gradients to the 2B layout."""
    # The rejected arm is measured without a graph and replayed with one, so the
    # policy must be the same function in both passes: no per-forward random
    # LoRA masks and no optimizer update between the two backwards.
    assert_sequential_passes_supported(trainer)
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
