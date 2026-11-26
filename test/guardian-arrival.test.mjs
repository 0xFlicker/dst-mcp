import assert from 'node:assert/strict';
import test from 'node:test';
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
      if (name === 'dst_observe') return sighting;
      if (name === 'dst_stop') {
        assert.deepEqual(args, { expected_session: 'client' });
        return { id: 'stop' };
      }
      return { action: { status: 'succeeded' } };
    },
    async onArrival(receipt) { calls.push('evidence'); assert.equal(receipt.result, saved); },
  });
  assert.equal(arrival.guardian, guardian);
  assert.deepEqual(calls, ['status', 'dst_observe', 'dst_stop', 'dst_action_status', 'shutdown', 'evidence']);
});
