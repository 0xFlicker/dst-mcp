import test from 'node:test';
import assert from 'node:assert/strict';
import { Oracle } from '../src/oracle.mjs';

test('HD overlay discards delayed selections and resends until acknowledged', async () => {
  const oracle = new Oracle();
  const requests = [];
  const ui = { selected_target: 'biome_forest' };
  const bridge = {
    lifecycle: 'in_game', session: 'one', clock: () => 1000,
    observation: { player: {}, world: { shard: 'surface' }, map_oracle: ui },
    tasks: { navigationKey: 'world', mapPredictor: {
      tileMap: { size: () => 20 },
      predict: args => new Promise(resolve => requests.push({ args, resolve })),
    } },
  };
  const result = { shard: 'surface', predictions: { biome_forest: { heat: [], peaks: [] } } };
  oracle.poll(bridge);
  ui.selected_target = 'livingtree';
  oracle.poll(bridge);
  assert.deepEqual(requests[1].args.targets, ['biome_forest']);
  assert.equal(requests[1].args.backend, 'http');
  requests[0].resolve(result);
  await new Promise(setImmediate);
  assert.equal(oracle.poll(bridge), undefined);
  requests[1].resolve(result);
  await new Promise(setImmediate);
  const reply = oracle.poll(bridge);
  assert.equal(reply.selected, 'livingtree');
  assert.equal(oracle.poll(bridge), reply);
  ui.full_id = reply.id;
  assert.equal(oracle.poll(bridge), undefined);
  assert.equal(requests.length, 2);
  bridge.session = 'two';
  assert.equal(oracle.poll(bridge), undefined);
  assert.equal(requests.length, 3);
});
