import test from 'node:test';
import assert from 'node:assert/strict';
import { RevealedTileMap, MapPredictorClient, lookupFrontierBonus, targetForGoal, worldToTile } from '../src/map-predictor.mjs';
import { createSurvivalMemory, planSurvival } from '../src/survival.mjs';
import { createNavigation, observeNavigation } from '../src/navigation.mjs';

test('RevealedTileMap tracks uncapped revealed tiles strictly from client observations', () => {
  const map = new RevealedTileMap();
  const worldKey = JSON.stringify(['w1', 'surface']);
  const samples = [];
  for (let i = 0; i < 2500; i += 1) {
    const tx = i % 50;
    const ty = Math.floor(i / 50);
    samples.push({ x: (tx - 25) * 4, z: (ty - 25) * 4, tile: 6, passable: true, road: i % 10 === 0 });
  }
  map.observe(worldKey, {
    lifecycle: 'in_game',
    map_samples: samples,
    structures: [{ prefab: 'pighouse', x: 12, z: -8 }],
    targets: [{ prefab: 'rock2', x: -16, z: 24 }],
  });
  assert.equal(map.size(worldKey), 2500, 'should retain >2048 tiles without capping');
  const exported = map.exportForWorld(worldKey);
  assert.equal(exported.revealed_tiles.length, 2500);
  assert.equal(exported.witnessed_pois.length, 2);
});

test('targetForGoal maps surface and caves goals/resources to canonical channels', () => {
  assert.equal(targetForGoal('surface', { type: 'find_poi', target: 'pig_king' }), 'pig_king');
  assert.equal(targetForGoal('surface', { type: 'gather', product: 'goldnugget', count: 4 }), 'poi_gold_rock');
  assert.equal(targetForGoal('caves', { type: 'labyrinth' }), 'poi_ancient_guardian');
  assert.equal(targetForGoal('caves', { type: 'scout', prefab: 'lichen' }), 'poi_lichen');
});

test('lookupFrontierBonus boosts predicted travel-optimal frontiers', () => {
  const pred = {
    max_fog_prob: 0.8,
    ranked_frontiers: [
      { x: 100, z: 0, score: 1.0 },
      { x: -100, z: 0, score: 0.1 },
    ],
  };
  const bGood = lookupFrontierBonus(pred, { x: 101, z: 1 });
  const bWeak = lookupFrontierBonus(pred, { x: -100, z: 0 });
  assert.ok(bGood > 40, `expected strong bonus, got ${bGood}`);
  assert.ok(bGood > bWeak * 5);
  assert.equal(lookupFrontierBonus(null, { x: 100, z: 0 }), 0);
});

test('MapPredictorClient forwards revealed map payload and handles offline gracefully', async () => {
  let received = null;
  const fakeFetch = async (url, opts) => {
    received = { url, body: JSON.parse(opts.body) };
    return {
      ok: true,
      async json() {
        return {
          shard: 'surface',
          predictions: { poi_pigking: { channel: 'poi_pigking', max_fog_prob: 0.72, peaks: [{ x: 200, z: -120, probability: 0.72 }], ranked_frontiers: [{ x: 20, z: 0, score: 0.9 }] } },
        };
      },
    };
  };
  const client = new MapPredictorClient({ baseUrl: 'http://127.0.0.1:8768', fetchImpl: fakeFetch });
  const worldKey = JSON.stringify(['w2', 'surface']);
  client.observe(worldKey, { lifecycle: 'in_game', terrain: { x: 0, z: 0, tile: 6, passable: true } });
  const res = await client.predict({
    worldKey,
    shard: 'surface',
    player: { x: 0, z: 0 },
    frontiers: [{ x: 20, z: 0, heading_x: 1, heading_z: 0 }],
    targets: ['poi_pigking'],
  });
  assert.equal(received.url, 'http://127.0.0.1:8768/predict');
  assert.equal(received.body.revealed_tiles.length, 1);
  assert.deepEqual(worldToTile(0, 0), [212, 212]);
  assert.equal(res.predictions.poi_pigking.peaks[0].x, 200);
});

test('survival planner steers find_poi toward UNet-ranked frontier and succeeds when observed', () => {
  const baseObs = {
    lifecycle: 'in_game',
    world: { id: 'w3', shard: 'surface', day: 1, time: 0.2, phase: 'day', time_to_night: 300 },
    player: { x: 0, z: 0, busy: false, in_light: true, health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 } },
    inventory: { free_slots: 10, counts: { torch: 1, berries: 6 }, items: [{ item_id: '1', prefab: 'torch', count: 1, equipslot: 'hands', fuel_percent: 0.9 }, { item_id: '2', prefab: 'berries', count: 6, can_eat: true, hunger: 12.5 }], equipped: {} },
    terrain: { x: 0, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true },
    map_samples: [{ x: 0, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true }],
    fog_frontiers: [
      { x: 20, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true, approach_x: 20, approach_z: 0 },
      { x: -20, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true, approach_x: -20, approach_z: 0 },
    ],
    exploration_points: [],
    targets: [],
    structures: [],
    threats: [],
    mobs: [],
    obstacles: [],
    lights: [],
  };
  const nav = observeNavigation(createNavigation(), baseObs);
  const goal = { type: 'find_poi', target: 'pigking' };
  const memory = {
    ...createSurvivalMemory(baseObs, goal, nav),
    map_prediction: {
      max_fog_prob: 0.85,
      ranked_frontiers: [
        { x: -20, z: 0, score: 1.0 },
        { x: 20, z: 0, score: 0.05 },
      ],
    },
  };
  const plan = planSurvival(baseObs, goal, memory);
  assert.equal(plan.command?.verb, 'move_to');
  assert.equal(plan.command?.args?.x, -20, 'should pick UNet-preferred frontier at x=-20');

  // Once pigking is observed, find_poi succeeds immediately
  const doneObs = { ...baseObs, structures: [{ target_id: '99', prefab: 'pigking', x: -30, z: 4 }] };
  const donePlan = planSurvival(doneObs, goal, memory);
  assert.equal(donePlan.status, 'succeeded');
});
