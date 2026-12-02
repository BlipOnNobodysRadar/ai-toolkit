import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { canonicalFolderKey } from '../cron/ownership/resources.ts';

const fixtures = JSON.parse(readFileSync(new URL('./fixtures/save-root-keys.json', import.meta.url), 'utf8'));
for (const [platform, physical, key] of fixtures) {
  test('writer lease key for ' + physical, () => {
    assert.equal(canonicalFolderKey(physical, platform), key);
  });
}
