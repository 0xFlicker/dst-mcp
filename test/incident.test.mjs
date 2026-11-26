import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, readdir, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GameBridge } from '../src/bridge.mjs';
import { captureIncident } from '../src/incident.mjs';
import { renderNativeMap } from '../src/native-map.mjs';

const png = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/lWQAAAAASUVORK5CYII=';
const observation = {
  world: { id: 'mine', shard: 'caves', day: 3 },
  player: { x: 2, z: 3, health: { current: 100 } },
  map_samples: [{ x: 2, z: 3, passable: true }, { x: 10, z: 10, passable: false }, { x: 80, z: 80 }],
  adapter: { version: 'fixture' },
};

function exchange(bridge, session, seq, data = observation, lifecycle = 'in_game') {
  return bridge.exchange({ session, seq, lifecycle, observation: data, results: [] });
}

function recorder({ active = true, duringFrame = () => {} } = {}) {
  let elapsed = 12400;
  return operation => operation(async (verb, args) => {
    if (verb === 'GetCurrentProgramScene') return { currentProgramSceneName: 'DST' };
    if (verb === 'GetRecordStatus') {
      elapsed += 100;
      return { outputDuration: elapsed, outputActive: active, outputPaused: false };
    }
    assert.equal(verb, 'GetSourceScreenshot');
    assert.deepEqual(args, { sourceName: 'DST', imageFormat: 'png', imageWidth: 1280 });
    duringFrame();
    return { imageData: 'data:image/png;base64,' + png };
  });
}

test('incident saves an OBS frame, local map and session actions without taking native control', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dst-incident-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const bridge = new GameBridge({ runtimeBuild: { sha256: 'fixture-build' } });
  exchange(bridge, 'old', 1);
  bridge.command('move_to', { x: 50, z: 50 });
  exchange(bridge, 'local', 1);
  const move = bridge.command('move_to', { x: 3, z: 4 });
  const incident = await captureIncident(bridge, 'Check this bend', { root, recorder: recorder() });
  const manifest = JSON.parse(await readFile(incident.manifest, 'utf8'));
  const actions = JSON.parse(await readFile(incident.actions, 'utf8'));
  const map = JSON.parse(await readFile(incident.map_data, 'utf8'));
  assert.equal(manifest.note, 'Check this bend');
  assert.deepEqual(manifest.recording, { scene: 'DST', before_ms: 12500, after_ms: 12600, offset_ms: 12550 });
  assert.deepEqual(actions.map(action => action.id), [move.id]);
  assert.equal(bridge.snapshot().active_action, move.id);
  assert.equal(map.world_key, '["mine","caves"]');
  assert.deepEqual(map.center, { x: 2, z: 3 });
  assert.equal(map.coverage.length, 2);
  assert.match(await readFile(incident.map, 'utf8'), /Local witnessed DST terrain/);
  assert.deepEqual(await readFile(incident.frame), Buffer.from(png, 'base64'));
});

test('incident refuses inactive recording and a session change before writing artifacts', async t => {
  const root = await mkdtemp(join(tmpdir(), 'dst-incident-'));
  t.after(() => rm(root, { recursive: true, force: true }));
  const bridge = new GameBridge();
  exchange(bridge, 'first', 1);
  await assert.rejects(captureIncident(bridge, 'inactive', { root, recorder: recorder({ active: false }) }), /Start or resume/);
  const changed = recorder({ duringFrame: () => exchange(bridge, 'second', 1) });
  await assert.rejects(captureIncident(bridge, 'transition', { root, recorder: changed }), /session or shard changed/);
  assert.deepEqual(await readdir(root), []);
});

test('native map lease is session-bound and withheld while unsafe', () => {
  const bridge = new GameBridge();
  const safe = { ...observation, player: { ...observation.player, in_light: true } };
  exchange(bridge, 'local', 1, safe);
  const id = bridge.requestMapCapture();
  assert.equal(exchange(bridge, 'local', 2, safe).map_capture_id, id);
  assert.equal(exchange(bridge, 'local', 3, { ...safe, threats: [{}] }).map_capture_id, undefined);
  assert.equal(exchange(bridge, 'other', 1, safe).map_capture_id, undefined);
  bridge.releaseMapCapture(id);
  assert.equal(exchange(bridge, 'other', 2, safe).map_capture_id, undefined);
});

test('native overlay projects rotated cells and joins only supplied walked edges', () => {
  const frame = Buffer.alloc(24);
  frame.writeUInt32BE(1000, 16);
  frame.writeUInt32BE(500, 20);
  const points = [
    { x: 0, z: 0, u: 0, v: 0 }, { x: 32, z: 0, u: 0, v: 0.64 },
    { x: 0, z: 32, u: -0.64, v: 0 }, { x: 32, z: 32, u: -0.64, v: 0.64 },
  ];
  const map = { center: { x: 0, z: 0 },
    coverage: [{ x: 1, z: 1, passable: true }, { x: 1.5, z: 1.5, passable: false },
      { x: 2, z: 3, passable: false }, { x: 24, z: 0, passable: true }],
    nodes: [{ id: 1, x: 0, z: 0 }, { id: 2, x: 8, z: 0 }, { id: 3, x: 24, z: 0 }],
    edges: [{ a: 1, b: 2 }] };
  const result = renderNativeMap(frame, points, map);
  assert.equal(result.cells, 3);
  assert.equal(result.routes, 1);
  assert.match(result.svg, /<g opacity="0\.16">/);
  assert.match(result.svg, /fill="url\(#mixed\)"/);
  assert.match(result.svg, /points="500,250 500,240 480,240 480,250"/);
  assert.match(result.svg, /M500,250L500,210/);
  assert.doesNotMatch(result.svg, /L500,130/);
});
