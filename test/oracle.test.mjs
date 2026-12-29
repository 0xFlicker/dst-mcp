import test from 'node:test';
import assert from 'node:assert/strict';
import { DEFAULT_V3_CHECKPOINT_URLS, Oracle } from '../src/oracle.mjs';

test('default MapUNet checkpoint URLs point cleanly to .local/map_model/v3', () => {
  assert.match(DEFAULT_V3_CHECKPOINT_URLS.surface.pathname, /\/\.local\/map_model\/v3\/surface_unet_v3\.pt$/);
  assert.match(DEFAULT_V3_CHECKPOINT_URLS.caves.pathname, /\/\.local\/map_model\/v3\/caves_unet_v3\.pt$/);
});

test('HD overlay queries native v3 channels, discards delayed selections, and resends until acknowledged', async () => {
  const oracle = new Oracle();
  const requests = [];
  const ui = { selected_target: 'biome_forest_all' };
  const bridge = {
    lifecycle: 'in_game', session: 'one', clock: () => 1000,
    observation: { player: {}, world: { shard: 'surface' }, map_oracle: ui },
    tasks: { navigationKey: 'world', mapPredictor: {
      tileMap: { size: () => 20 },
      predict: args => new Promise(resolve => requests.push({ args, resolve })),
    } },
  };
  const forestResult = { shard: 'surface', predictions: { biome_forest_all: { heat: [], peaks: [] } } };
  const treeResult = { shard: 'surface', predictions: { poi_livingtree: { heat: [[10, 20, 0.72]], peaks: [{ x: 10, z: 20, probability: 0.72 }] } } };
  oracle.poll(bridge);
  ui.selected_target = 'poi_livingtree';
  oracle.poll(bridge);
  assert.deepEqual(requests[0].args.targets, ['biome_forest_all']);
  assert.deepEqual(requests[1].args.targets, ['poi_livingtree']);
  assert.equal(requests[1].args.backend, 'http');
  assert.equal(requests[1].args.oracleOverlay, true);
  requests[0].resolve(forestResult);
  await new Promise(setImmediate);
  assert.equal(oracle.poll(bridge), undefined);
  requests[1].resolve(treeResult);
  await new Promise(setImmediate);
  const reply = oracle.poll(bridge);
  assert.equal(reply.selected, 'poi_livingtree');
  assert.equal(reply.prediction.peaks[0].probability, 0.72);
  assert.equal(oracle.poll(bridge), reply);
  ui.full_id = reply.id;
  assert.equal(oracle.poll(bridge), undefined);
  assert.equal(requests.length, 2);
  bridge.session = 'two';
  assert.equal(oracle.poll(bridge), undefined);
  assert.equal(requests.length, 3);
});
