// Editor-state contracts for MiniMax-H3 paired video DPO (RL-001).
// Run with: node --test --test-concurrency=1 ui/tests/h3VideoDpoEditor.test.cjs
const { test } = require('node:test');
const assert = require('node:assert/strict');
const ts = require('./harness/tsrequire.cjs');

const { setNestedValue } = require(ts.uiPath('src/utils/hooks.tsx'));
const { defaultJobConfig } = require(ts.uiPath('src/app/jobs/new/jobConfig.ts'));
const {
  applyDpoMode,
  clearDpoConfig,
  isDpoEligible,
  isImageDpoEligible,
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
