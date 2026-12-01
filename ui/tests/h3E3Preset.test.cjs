const { test } = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const ts = require('./harness/tsrequire.cjs');
const { AI_TOOLKIT_UI_MODELS: archs } = require(path.resolve(__dirname, '../../extensions_built_in/diffusion_models/ui.tsx'));
const { defaultJobConfig, defaultDatasetConfig } = require(ts.uiPath('src/app/jobs/new/jobConfig.ts'));
const { handleModelArchChange, datasetPreset } = require(ts.uiPath('src/app/jobs/new/utils.ts'));
const { setNestedValue } = require(ts.uiPath('src/utils/hooks.tsx'));
const e3 = archs.find(a => a.name === 'minimax_h3:e3');

test('E3 selection exports champion targets and preserves mixed dataset identities', () => {
  let job = structuredClone(defaultJobConfig);
  const p = job.config.process[0];
  p.network.rank = 8;
  p.network.pretrained_lora_path = "old-adapter";
  p.datasets = [1, 90, 107, 124].map((frames, i) => ({
    ...structuredClone(defaultDatasetConfig), folder_path: 'source-' + i, num_frames: frames,
  }));
  const set = (value, key) => { job = setNestedValue(job, value, key); };
  handleModelArchChange(archs, 'minimax_h3', e3.name, job, set);
  const { model, network, train, datasets } = job.config.process[0];
  assert.equal(model.arch, e3.name);
  assert.match(model.assistant_lora_path, /training_adapter_v3/);
  assert.equal(network.rank, undefined);
  assert.equal(network.pretrained_lora_path, undefined);
  assert.deepEqual([network.linear, network.linear_alpha, network.layer_offloading, network.compute_dtype,
                    network.lora_plus_ratio, network.network_kwargs.use_scalar], [64, 64, false, 'bf16', 4, false]);
  assert.deepEqual(network.network_kwargs.only_if_contains,
    Array.from({length: 44}, (_, i) => 'blocks.' + (i + 6) + '.'));
  assert.deepEqual(network.network_kwargs.ignore_if_contains, ['adaln_proj']);
  assert.deepEqual([train.optimizer, train.lr, train.lr_scheduler, train.ema_config.use_ema, train.ema_config.ema_decay,
                    train.timestep_type, train.logit_normal_mean, train.logit_normal_std],
                   ['adamw', 1e-4, 'constant', true, .98, 'logit_normal', 1, 1.15]);
  assert.deepEqual(datasets.map(d => [d.folder_path, d.num_frames, d.resolution, d.do_audio]),
    [[1, 480], [90, 384], [107, 384], [124, 384]].map(([n,r], i) => ['source-' + i, n, [r], i > 0]));
  handleModelArchChange(archs, e3.name, 'moss_image', job, set);
  const next = job.config.process[0];
  assert.equal(next.network.network_kwargs.only_if_contains, undefined);
  assert.ok(next.datasets.every(d => d.num_frames === 1));
  assert.deepEqual(next.datasets.map(d => d.folder_path), datasets.map(d => d.folder_path));
});

test('new E3 still and video rows have separate defaults', () => {
  assert.deepEqual(datasetPreset(e3, defaultDatasetConfig, 'image').resolution, [480]);
  assert.equal(datasetPreset(e3, defaultDatasetConfig, 'image').num_frames, 1);
  assert.deepEqual(datasetPreset(e3, defaultDatasetConfig, 'video').resolution, [384]);
  assert.equal(datasetPreset(e3, defaultDatasetConfig, 'video').num_frames, 107);
});

test('selecting E3 treats an automatic frame count as video', () => {
  let job = structuredClone(defaultJobConfig);
  Object.assign(job.config.process[0].datasets[0], { num_frames: 1, auto_frame_count: true });
  const set = (value, key) => { job = setNestedValue(job, value, key); };
  handleModelArchChange(archs, 'minimax_h3', e3.name, job, set);
  const [row] = job.config.process[0].datasets;
  assert.deepEqual([row.resolution, row.num_frames, row.do_audio], [[384], 107, true]);
});
