// Editor-state contracts for MiniMax-H3 paired video DPO (RL-001).
// Run with: node --test --test-concurrency=1 ui/tests/h3VideoDpoEditor.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const ts = require('./harness/tsrequire.cjs');

const { setNestedValue } = require(ts.uiPath('src/utils/hooks.tsx'));
const { defaultJobConfig } = require(ts.uiPath('src/app/jobs/new/jobConfig.ts'));
const {
  applyDpoFeedbackMode,
  applyDpoMode,
  clearDpoConfig,
  isDpoEligible,
  isDpoFeedbackEnabled,
  isImageDpoEligible,
  isImageFeedbackEligible,
  isSequentialDpoPassesOn,
  isVideoDpoEligible,
} = require(ts.uiPath('src/app/jobs/new/utils.ts'));

const freshJob = () => JSON.parse(JSON.stringify(defaultJobConfig));

const stateHarness = initial => {
  let state = initial;
  const calls = [];
  const setJobConfig = (value, key) => {
    calls.push([key, value]);
    state = key ? setNestedValue(state, value, key) : value;
  };
  return { get state() { return state; }, calls, setJobConfig };
};

test('MiniMax-H3 fl2va and its presets are DPO eligible; reference/image variants are not', () => {
  for (const arch of ['minimax_h3', 'minimax_h3:e3', 'minimax_h3:anything']) {
    assert.equal(isVideoDpoEligible(arch), true, arch);
    assert.equal(isDpoEligible(arch), true, arch);
    assert.equal(isImageDpoEligible(arch), false, arch);
  }
  for (const arch of ['minimax_h3_ref2va', 'minimax_h3_vsa', 'minimax_h3_omni', 'minimax_h3_image', 'p_h3_image', undefined, 'wan22_14b']) {
    assert.equal(isVideoDpoEligible(arch), false, String(arch));
  }
  assert.equal(isDpoEligible('moss_image'), true);
  assert.equal(isDpoEligible('krea2'), true);
});

test('sequential passes default on when the flag is absent and only false turns them off', () => {
  assert.equal(isSequentialDpoPassesOn(undefined), true);
  assert.equal(isSequentialDpoPassesOn(null), true);
  assert.equal(isSequentialDpoPassesOn(true), true);
  assert.equal(isSequentialDpoPassesOn(false), false);
});

test('offline DPO on an H3 job keeps the transformer-LoRA invariants and leaves the pass layout automatic', () => {
  const job = freshJob();
  const process = job.config.process[0];
  process.model.arch = 'minimax_h3:e3';
  process.train.loss_type = 'mse';
  delete process.train.dpo_beta;
  const h = stateHarness(job);
  applyDpoMode(h.state, h.setJobConfig);
  const out = h.state.config.process[0];
  assert.equal(out.train.loss_type, 'dpo');
  assert.equal(out.train.noise_scheduler, 'flowmatch');
  assert.equal(out.train.dpo_beta, 100);
  assert.equal(out.network.type, 'lora');
  assert.equal(out.train.train_text_encoder, false);
  assert.equal('dpo_sequential_video_passes' in out.train, false, 'absent = automatic (on for video latents)');
});

test('leaving DPO removes the manifest and pass-layout fields only when they are set', () => {
  const job = freshJob();
  const process = job.config.process[0];
  process.model.arch = 'minimax_h3';
  process.train.loss_type = 'dpo';
  process.train.dpo_beta = 100;
  process.train.dpo_sequential_video_passes = false;
  process.datasets[0].rejected_path = 'C:/pairs/a1';
  process.datasets[0].dpo_pairs_path = 'C:/pairs/a4_vs_a1.jsonl';
  const h = stateHarness(job);
  clearDpoConfig(h.state, h.setJobConfig);
  const out = h.state.config.process[0];
  assert.equal('dpo_beta' in out.train, false);
  assert.equal('dpo_sequential_video_passes' in out.train, false);
  assert.equal('rejected_path' in out.datasets[0], false);
  assert.equal('dpo_pairs_path' in out.datasets[0], false);

  // nothing to clear: the train/dataset objects are not rewritten for the layout or manifest keys
  const plain = freshJob();
  plain.config.process[0].train.loss_type = 'mse';
  const p = stateHarness(plain);
  clearDpoConfig(p.state, p.setJobConfig);
  const keys = p.calls.map(([key]) => key);
  assert.equal(keys.some(key => key.endsWith('dpo_sequential_video_passes')), false);
  assert.equal(keys.some(key => key.endsWith('dpo_pairs_path')), false);
  assert.equal(keys.some(key => key.endsWith('rejected_path')), true);
});

// --- architecture switches (Astra P1-7): offline video DPO survives an H3 preset change; leaving every
// --- DPO-eligible architecture clears the loss and BOTH pair sources
const path = require('node:path');
const { AI_TOOLKIT_UI_MODELS: archs } = require(path.resolve(__dirname, '../../extensions_built_in/diffusion_models/ui.tsx'));
const { handleModelArchChange } = require(ts.uiPath('src/app/jobs/new/utils.ts'));

const dpoVideoJob = arch => {
  const job = freshJob();
  const process = job.config.process[0];
  process.model.arch = arch;
  process.train.loss_type = 'dpo';
  process.train.dpo_beta = 100;
  process.train.dpo_anchor_weight = 8;
  process.train.dpo_sequential_video_passes = true;
  process.datasets[0].dpo_pairs_path = 'C:/pairs/a4_vs_a1.jsonl';
  process.datasets[0].rejected_path = 'C:/pairs/a1';
  process.datasets[0].num_frames = 124;
  return job;
};

test('switching between MiniMax-H3 presets keeps offline video DPO and its pair manifest', () => {
  for (const [from, to] of [['minimax_h3', 'minimax_h3:e3'], ['minimax_h3:e3', 'minimax_h3']]) {
    const h = stateHarness(dpoVideoJob(from));
    handleModelArchChange(archs, from, to, h.state, h.setJobConfig);
    const out = h.state.config.process[0];
    assert.equal(out.model.arch, to);
    assert.equal(out.train.loss_type, 'dpo', `${from} -> ${to}`);
    assert.equal(out.train.dpo_beta, 100);
    assert.equal(out.train.dpo_anchor_weight, 8);
    assert.equal(out.train.dpo_sequential_video_passes, true);
    assert.equal(out.datasets[0].dpo_pairs_path, 'C:/pairs/a4_vs_a1.jsonl');
    assert.equal(out.datasets[0].rejected_path, 'C:/pairs/a1');
  }
  // an image DPO arch keeps offline DPO as well (the manifest form is shared)
  const h = stateHarness(dpoVideoJob('minimax_h3'));
  handleModelArchChange(archs, 'minimax_h3', 'moss_image', h.state, h.setJobConfig);
  const out = h.state.config.process[0];
  assert.equal(out.train.loss_type, 'dpo');
  assert.equal(out.datasets[0].dpo_pairs_path, 'C:/pairs/a4_vs_a1.jsonl');
});

test('leaving every DPO-eligible architecture resets the loss and clears both pair sources', () => {
  for (const to of ['wan22_5b', 'flux', 'minimax_h3_ref2va']) {
    const h = stateHarness(dpoVideoJob('minimax_h3'));
    handleModelArchChange(archs, 'minimax_h3', to, h.state, h.setJobConfig);
    const out = h.state.config.process[0];
    assert.equal(out.model.arch, to);
    assert.equal(out.train.loss_type, 'mse', to);
    assert.equal('dpo_beta' in out.train, false, to);
    assert.equal('dpo_anchor_weight' in out.train, false, to);
    assert.equal('dpo_sequential_video_passes' in out.train, false, to);
    assert.equal('dpo_feedback' in out.train, false, to);
    assert.equal('rejected_path' in out.datasets[0], false, to);
    assert.equal('dpo_pairs_path' in out.datasets[0], false, to);
  }
});

test('moving an image feedback job to MiniMax-H3 drops the image-only feedback mode', () => {
  const job = freshJob();
  const process = job.config.process[0];
  process.model.arch = 'moss_image';
  process.train.loss_type = 'mse';
  process.train.dpo_feedback = { every: 10, start_after: 0 };
  process.train.dpo_beta = 100;
  const h = stateHarness(job);
  handleModelArchChange(archs, 'moss_image', 'minimax_h3', h.state, h.setJobConfig);
  const out = h.state.config.process[0];
  assert.equal('dpo_feedback' in out.train, false);
  assert.equal('dpo_beta' in out.train, false, 'beta had only the feedback consumer');
  assert.equal(out.train.loss_type, 'mse');
});

// --- Astra re-audit: image-only online feedback is refused on H3 (video latents even for a still)
test('the feedback toggle action is refused on MiniMax-H3 and persists nothing', () => {
  for (const arch of ['minimax_h3', 'minimax_h3:e3', 'minimax_h3:anything']) {
    assert.equal(isImageFeedbackEligible(arch), false, arch);
    const job = freshJob();
    const process = job.config.process[0];
    process.model.arch = arch;
    process.train.loss_type = 'mse';
    process.train.disable_sampling = true;
    delete process.train.dpo_feedback;
    delete process.train.dpo_beta;
    const h = stateHarness(job);
    assert.equal(applyDpoFeedbackMode(h.state, h.setJobConfig), false, arch);
    assert.deepEqual(h.calls, [], `${arch}: nothing is written for a refused action`);
    const out = h.state.config.process[0];
    assert.equal(isDpoFeedbackEnabled(out.train.dpo_feedback), false);
    assert.equal('dpo_beta' in out.train, false);
    assert.equal(out.train.disable_sampling, true, 'sampling is not forced on for a mode that cannot run');
  }
  // the image text-to-image archs keep the action
  for (const arch of ['moss_image', 'moss_image:base', 'krea2']) {
    assert.equal(isImageFeedbackEligible(arch), true, arch);
    const job = freshJob();
    job.config.process[0].model.arch = arch;
    job.config.process[0].train.loss_type = 'mse';
    const h = stateHarness(job);
    assert.equal(applyDpoFeedbackMode(h.state, h.setJobConfig), true, arch);
    assert.deepEqual(h.state.config.process[0].train.dpo_feedback, { every: 10, start_after: 0 });
  }
});
