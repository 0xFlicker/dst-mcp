import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, mkdir, writeFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';
import { computeRuntimeBuild, runtimeFiles } from '../src/runtime-build.mjs';
import { GameBridge } from '../src/bridge.mjs';

async function fixture(t) {
  const directory = await mkdtemp(join(tmpdir(), 'dst-runtime-build-'));
  t.after(() => rm(directory, { recursive: true, force: true }));
  await mkdir(join(directory, 'src'));
  await Promise.all(runtimeFiles.map(file => writeFile(join(directory, file), `export const source = ${JSON.stringify(file)};\n`)));
  return { directory, root: pathToFileURL(`${directory}/`) };
}

test('runtime identity hashes the fixed source set in deterministic path order', async t => {
  const { directory, root } = await fixture(t);
  await writeFile(join(directory, '.env'), 'unrelated fixture data');
  const build = await computeRuntimeBuild(root);
  assert.equal(build.sha256, '858b3c1259272182ab19bae4955879fed0c7d6a70a41a20f75e9ef43375b6afd');
  assert.deepEqual(build.files, [
    'src/base-site.mjs', 'src/bridge.mjs', 'src/cave-forage.mjs', 'src/drop-route.mjs', 'src/expedition.mjs', 'src/incident.mjs', 'src/labyrinth.mjs', 'src/native-map.mjs', 'src/navigation.mjs', 'src/navigation-store.mjs', 'src/obs.mjs', 'src/oracle.mjs', 'src/orders.mjs', 'src/play.mjs', 'src/recipe-batch.mjs', 'src/runtime-build.mjs',
    'src/server.mjs', 'src/snapshots.mjs', 'src/station-policy.mjs', 'src/station-route.mjs', 'src/summary.mjs', 'src/survival.mjs', 'src/tasks.mjs', 'src/tools.mjs',
  ]);
  assert.ok(Object.isFrozen(build));
  assert.ok(Object.isFrozen(build.files));
});

test('disk edits change a new identity while an existing bridge keeps its startup identity', async t => {
  const { directory, root } = await fixture(t);
  const original = await computeRuntimeBuild(root);
  const bridge = new GameBridge({ runtimeBuild: original });
  await writeFile(join(directory, 'src/bridge.mjs'), 'export const changed = true;\n');
  const changed = await computeRuntimeBuild(root);
  assert.notEqual(changed.sha256, original.sha256);
  assert.deepEqual(bridge.snapshot().runtime_build, original);
  bridge.exchange({ session: 'test', seq: 1, lifecycle: 'frontend', observation: {}, results: [] });
  assert.deepEqual(bridge.snapshot().runtime_build, original);
});

test('a missing required source fails startup identity calculation', async t => {
  const { directory, root } = await fixture(t);
  await rm(join(directory, 'src/tasks.mjs'));
  await assert.rejects(computeRuntimeBuild(root), { code: 'ENOENT' });
});
