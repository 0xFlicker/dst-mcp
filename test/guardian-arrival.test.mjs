import assert from 'node:assert/strict';
import test from 'node:test';
import { ErrorCode, McpError } from '@modelcontextprotocol/sdk/types.js';
import { verifiedGuardian, watchGuardianArrival } from '../scripts/guardian-arrival.mjs';

const guardian = { prefab: 'minotaur', target_id: '5', dead: false, guardian_approach: true };
const sighting = {
  connected: true, session: 'client', lifecycle: 'in_game', age_ms: 100,
  observation: { world: { shard: 'caves', id: 'owned' }, player: { health: { current: 43 } }, mobs: [guardian] },
};

test('Guardian arrival requires a fresh living sighting on connected ground in the owned Caves', () => {
  assert.equal(verifiedGuardian(sighting, 'owned'), guardian);
  assert.equal(verifiedGuardian(sighting, 'other'), null);
  assert.equal(verifiedGuardian({ ...sighting, age_ms: 751 }, 'owned'), null);
  assert.equal(verifiedGuardian({ ...sighting, lifecycle: 'ghost' }, 'owned'), null);
  for (const mobs of [[], [{ ...guardian, dead: true }], [{ ...guardian, guardian_approach: false }]]) {
    assert.equal(verifiedGuardian({ ...sighting, observation: { ...sighting.observation,
      mobs, medallion_markers: [{ x: 1, z: 2 }] } }, 'owned'), null);
  }
});

test('verified arrival stops the observed session, saves both owned shards, and records one receipt', async () => {
  const calls = [];
  const saved = { saved: true, shards: { Master: { snapshot: 'master' }, Caves: { snapshot: 'caves' } } };
  const server = { shards: [{}, {}], async request({ op }) {
    calls.push(op);
    return op === 'status' ? { Caves: { world_id: 'owned' } } : saved;
  } };
  const arrival = await watchGuardianArrival(server, {
    signal: new AbortController().signal,
    async call(name, args) {
      calls.push(name);
      if (name === 'dst_observe') return { ...sighting, observation: { ...sighting.observation, inventory: {
        counts: { hambat: 1, carrot: 3 }, beard: { counts: { meat: 2 } },
        items: [{ item_id: 'secret', prefab: 'hambat', weapon_damage: 51, perish_percent: 0.8, location: 'inventory' },
          { item_id: 'other', prefab: 'carrot', count: 3, can_eat: true, hunger_value: 12.5 }],
      } } };
      if (name === 'dst_stop') {
        assert.deepEqual(args, { expected_session: 'client' });
        return { id: 'stop' };
      }
      return { action: { status: 'succeeded' } };
    },
    async onArrival(receipt) { calls.push('evidence'); assert.equal(receipt.result, saved); },
  });
  assert.equal(arrival.guardian, guardian);
  assert.equal(arrival.stock.hp, 43);
  assert.equal(arrival.stock.packed_hunger, 37.5);
  assert.equal(arrival.stock.supplies.meat, 2);
  assert.equal(arrival.stock.supplies.lightbulb, 0);
  assert.equal(arrival.stock.kit[0].damage, 51);
  assert.doesNotMatch(JSON.stringify(arrival.stock), /secret/);
  assert.deepEqual(calls, ['status', 'dst_observe', 'dst_stop', 'dst_action_status', 'shutdown', 'evidence']);
});

test('an outstanding stop can be acknowledged during paired shutdown without delaying it', async () => {
  const saved = { saved: true, shards: { Master: { snapshot: 'master' }, Caves: { snapshot: 'caves' } } };
  const pending = Promise.withResolvers();
  const limit = setTimeout(() => pending.reject(new Error('Shutdown waited for the stop receipt')), 1200);
  const server = { shards: [{}, {}], async request({ op }) {
    if (op === 'status') return { Caves: { world_id: 'owned' } };
    clearTimeout(limit);
    pending.resolve({ action: { id: 'late', status: 'succeeded', result: { stopped: true } } });
    return saved;
  } };
  const arrival = await watchGuardianArrival(server, {
    signal: new AbortController().signal,
    async call(name, args) {
      if (name === 'dst_observe') return sighting;
      if (name === 'dst_stop') return { id: 'late' };
      assert.equal(args.id, 'late');
      assert.ok(args.wait_ms > 300);
      return pending.promise;
    },
    async onArrival() {},
  });
  assert.equal(arrival.result, saved);
  assert.equal(arrival.stop.result.stopped,true);
});

test('arrival stays armed after multiple MCP read timeouts and stops only on a fresh observation', async () => {
  const saved = { saved: true, shards: { Master: { snapshot: 'master' }, Caves: { snapshot: 'caves' } } };
  const server = { shards: [{}, {}], async request({ op }) {
    return op === 'status' ? { Caves: { world_id: 'owned' } } : saved;
  } };
  let reads = 0, warnings = 0, stops = 0;
  const receipt = await watchGuardianArrival(server, {
    signal: new AbortController().signal,
    async call(name) {
      if (name === 'dst_observe') {
        reads += 1;
        if (reads <= 2) throw new McpError(ErrorCode.RequestTimeout, 'Request timed out');
        return reads === 3 ? { ...sighting, age_ms: 1000 } : sighting;
      }
      if (name === 'dst_stop') { stops += 1; return { id: 'stop' }; }
      return { action: { status: 'succeeded' } };
    },
    onReadTimeout() { warnings += 1; },
    async onArrival() {},
  });
  assert.equal(receipt.result, saved);
  assert.deepEqual({ reads, warnings, stops }, { reads: 4, warnings: 1, stops: 1 });
});
