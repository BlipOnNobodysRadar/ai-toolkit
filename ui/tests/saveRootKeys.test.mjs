import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import { registerHooks } from 'node:module';
import path from 'node:path';
import { test } from 'node:test';
import { canonicalFolderKey } from '../cron/ownership/resources.ts';

// Resolve the worker's extensionless TS import just as its CommonJS build does.
const hook = registerHooks({
  resolve(specifier, context, next) {
    return next(specifier === './resources' ? './resources.ts' : specifier, context);
  },
});
const { writerLeasePath } = await import('../cron/ownership/writerLease.ts');
hook.deregister();

const fixtures = JSON.parse(fs.readFileSync(new URL('./fixtures/save-root-keys.json', import.meta.url), 'utf8'));
for (const [platform, physical, key] of fixtures) {
  test('writer lease key for ' + physical, t => {
    // The supplied paths stand in for physical directories on the fixture's platform.
    t.mock.method(fs.realpathSync, 'native', folder => folder);
    assert.equal(canonicalFolderKey(physical, platform), key);
    const paths = platform === 'win32' ? path.win32 : path.posix;
    const digest = createHash('sha256').update(key).digest('hex');
    assert.equal(writerLeasePath(physical, platform), paths.join(paths.dirname(key), '.aitk_locks', `writer.${digest}.lock`));
  });
}
