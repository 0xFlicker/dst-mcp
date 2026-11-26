import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GameBridge } from '../src/bridge.mjs';
import { latestSnapshot, periodicSnapshots } from '../src/snapshots.mjs';

test('minute frames continue in danger and the latest map waits for safe play', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dst-snapshots-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const bridge = new GameBridge();
  let status = { outputActive: true, outputDuration: 10_000 };
  let seq = 0, frames = 0, maps = 0;
  const errors = [];
  const world = { id: 'test', shard: 'surface' };
  const observe = (session, safe) => bridge.exchange({ session, seq: ++seq, lifecycle: 'in_game', results: [],
    observation: { world, player: { x: 4, z: 3, health: { current: 130 }, in_light: true, moving: !safe },
      threats: safe ? [] : [{ prefab: 'hound' }] } });
  const poll = periodicSnapshots(bridge, { root,
    recorder: operation => operation(async verb => {
      assert.equal(verb, 'GetRecordStatus');
      return status;
    }),
    captureFrame: async () => {
      frames++;
      return { frame: `frame-${frames}.png`, session: bridge.session, world, recording_offset_ms: status.outputDuration };
    },
    captureMap: async () => {
      maps++;
      return { frame: Buffer.from('test'), svg: '<svg/>', recording: { offset_ms: status.outputDuration },
        cells: 10, routes: 2 };
    },
    onError: error => errors.push(error),
  });
  assert.deepEqual(await latestSnapshot(root), { latest: null });
  observe('first', false);
  await Promise.all([poll(), poll()]);
  assert.equal(frames, 1);
  assert.equal((await latestSnapshot(root)).latest.native_map, null);

  observe('first', true);
  status.outputDuration = 16_000;
  await poll();
  const checkIn = (await latestSnapshot(root)).latest;
  assert.equal(checkIn.frame.recording_offset_ms, 10_000);
  assert.equal(checkIn.native_map.recording.offset_ms, 16_000);
  assert.equal(await readFile(checkIn.native_map.overlay, 'utf8'), '<svg/>');

  observe('first', false);
  status.outputDuration = 69_000;
  await poll();
  assert.equal(frames, 1);
  status.outputDuration = 70_000;
  await poll();
  assert.equal(frames, 2);
  assert.equal(maps, 1);
  assert.equal((await latestSnapshot(root)).latest.native_map.recording.offset_ms, 16_000);

  observe('second', true);
  bridge.viewerMapEnabled = false;
  status.outputDuration = 77_000;
  await poll();
  assert.equal((await latestSnapshot(root)).latest.frame.session, 'second');
  assert.equal((await latestSnapshot(root)).latest.native_map, null);
  status = { outputActive: false };
  await poll();
  assert.equal(frames, 3);
  assert.deepEqual(errors, []);
});
