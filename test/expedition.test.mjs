import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { GameBridge } from '../src/bridge.mjs';
import { Expedition } from '../src/expedition.mjs';

test('passive expedition spans shard sessions, retains brief inventory changes and excludes names and stale frames', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'expedition-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  let now = 10000;
  const bridge = new GameBridge({ clock: () => now, startExpedition: (...args) => new Expedition(dir, ...args) });
  const config = { active: true, schema: 'expedition', run_id: 'wilson' };
  bridge.setDemoRecord(config);
  assert.throws(() => bridge.setDemoRecord(config), /Stop/);
  const run = bridge.expedition;
  assert.throws(() => bridge.setCombatMode({ active: true }), /human expedition/);
  assert.throws(() => bridge.setCombatMode({ ambush_armed: true }), /human expedition/);
  assert.throws(() => bridge.setRlPolicy({ active: true }), /human expedition/);
  function tick(session, seq, shard, count) {
    now += 250;
    return bridge.exchange({ session, seq, lifecycle: 'in_game', results: [], observation: {
      world: { day: 2, shard, server_name: 'private' }, player: { name: 'private', x: 1, z: 2 },
      inventory: { counts: { twigs: count } }, map_samples: [{ x: 1, z: 2, tile: 7 }],
      recording: { frame_seq: 5 }, connection: { password: 'private' },
    } });
  }
  assert.equal(tick('a', 1, 'surface', 1).demo_record.schema, 'expedition');
  tick('a', 2, 'surface', 2);
  tick('a', 2, 'surface', 99);
  tick('a', 3, 'surface', 2);
  assert.equal(tick('b', 1, 'caves', 2).demo_record.run_id, 'wilson');
  assert.throws(() => tick('a', 4, 'surface', 99), /Stale/);
  bridge.setDemoRecord({ active: false });
  await run.pending;
  const text = await readFile(run.path, 'utf8');
  assert.doesNotMatch(text, /private/);
  const rows = text.trim().split('\n').map(JSON.parse);
  const events = name => rows.filter(r => r.event === name);
  assert.deepEqual(events('inventory').map(r => r.inventory.counts.twigs), [1, 2, 2]);
  assert.deepEqual(events('map').map(r => r.shard), ['surface', 'caves']);
  assert.deepEqual(events('sample').map(r => r.seq), [1, 3, 1]);
  assert.equal(rows.at(-1).event, 'stop');
  assert.throws(() => bridge.setDemoRecord(config), /EEXIST/);
});

test('expedition reconciles late frames and marks a matching same-shard rewind', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'expedition-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const run = new Expedition(dir, { run_id: 'retry' }, {}, 0);
  function sample(session, seq, day, now) {
    run.observe({ session, seq, lifecycle: 'in_game', observation: {
      recording: { run_id: 'retry', frame_seq: 3 },
      world: { day, time: 0.1, shard: 'caves' },
      inventory: { counts: { panflute: 1 } },
      player: { x: 2, z: 3, health: { current: 100 } },
    } }, now);
  }
  sample('a', 1, 6, 500);
  sample('a', 2, 7, 1000);
  run.committed('a', [{ seq: 3, t: 0.1 }, { seq: 1, t: 0 }]);
  assert.equal(run.stats.gaps, 1);
  run.committed('a', [{ seq: 2, t: 0.05 }, { seq: 2, t: 0.05 }]);
  assert.equal(run.stats.hz, 20);
  sample('b', 1, 6, 1500);
  assert.equal(run.stats.gaps, 0);
  run.finish(2000);
  assert.equal(run.stats.gaps, 3);
  run.committed('b', [{ seq: 1, t: 0 }]);
  assert.equal(run.stats.gaps, 2);
  await run.pending;
  const rows = (await readFile(run.path, 'utf8')).trim().split('\n').map(JSON.parse);
  assert.equal(run.stats.rollbacks, 1);
  assert.equal(rows.find(r => r.event === 'possible_rollback').matched_elapsed_ms, 500);
});
