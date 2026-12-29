import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_POI_WATCH, RevealedTileMap, MapPredictorClient, lookupFrontierBonus, resolveFindPoiSpec, resolveTargetChannel, targetForGoal, worldToTile } from '../src/map-predictor.mjs';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { createSurvivalMemory, planSurvival } from '../src/survival.mjs';
import { createNavigation, observeNavigation } from '../src/navigation.mjs';
import { resolveMapPython } from '../scripts/map-python.mjs';

test('RevealedTileMap tracks uncapped revealed tiles and detects odd/even tile parity', () => {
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
    terrain: { x: 2, z: 2, tile: 6, passable: true, tile_center: { x: 2, z: 2 } },
    map_samples: samples,
    structures: [{ prefab: 'pighouse', x: 12, z: -8 }],
    targets: [{ prefab: 'rock2', x: -16, z: 24 }],
  });
  assert.equal(map.size(worldKey), 2500, 'should retain >2048 tiles without capping');
  const exported = map.exportForWorld(worldKey);
  assert.equal(exported.width, 511);
  assert.equal(exported.revealed_tiles.length, 2500);
  assert.equal(exported.witnessed_pois.length, 2);

  // Two samples at x=1 and x=3 collide on provisional odd grid (511) but occupy distinct tiles on even grid (512)
  const evenKey = JSON.stringify(['w_even', 'caves']);
  map.observe(evenKey, {
    lifecycle: 'in_game',
    map_samples: [
      { x: 1, z: 0, tile: 17, passable: true },
      { x: 3, z: 0, tile: 17, passable: true },
    ],
  });
  map.observe(evenKey, { lifecycle: 'in_game', terrain: { x: 0, z: 0, tile: 17, passable: true, tile_center: { x: 0, z: 0 } } });
  const evenExport = map.exportForWorld(evenKey);
  assert.equal(evenExport.width, 512);
  const evenXs = evenExport.revealed_tiles.map(t => t[0]).sort((a, b) => a - b);
  assert.deepEqual(evenXs, [256, 257], 'pre-parity samples must not collide before even parity is locked');

  // Pre-parity A->B->A recency must be preserved when both coordinates flush to tile 256
  const recKey = JSON.stringify(['w_recency', 'caves']);
  map.observe(recKey, { lifecycle: 'in_game', map_samples: [{ x: 0, z: 0, tile: 17, passable: true }] });
  map.observe(recKey, { lifecycle: 'in_game', map_samples: [{ x: 1, z: 0, tile: 17, passable: false }] });
  map.observe(recKey, { lifecycle: 'in_game', map_samples: [{ x: 0, z: 0, tile: 17, passable: true }] });
  map.observe(recKey, { lifecycle: 'in_game', terrain: { x: 20, z: 0, tile: 17, passable: true, tile_center: { x: 20, z: 0 } } });
  const tile256 = map.exportForWorld(recKey).revealed_tiles.find(t => t[0] === 256 && t[1] === 256);
  assert.equal(tile256?.[3], 1, 'latest observation (passable=true) must win on A->B->A flush');
});

test('targetForGoal and resolveFindPoiSpec validate shard-specific v3 aliases and reject invalid targets', () => {
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'pig_king' }), { target: 'poi_pigking', need: 'pig_king' });
  assert.deepEqual(targetForGoal('surface', { type: 'gather', product: 'goldnugget', count: 4 }), { target: 'poi_gold_rock', need: 'goldnugget' });
  assert.deepEqual(targetForGoal('surface', { type: 'gather', product: 'livinglog', count: 2 }), { target: 'poi_livingtree', need: 'livinglog' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'livingtree' }), { target: 'poi_livingtree', need: 'livingtree' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'mandrake' }), { target: 'poi_mandrake', need: 'mandrake' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'junkyard' }), { target: 'poi_junkyard', need: 'junkyard' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'terrarium' }), { target: 'poi_terrarium', need: 'terrarium' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'crab king' }), { target: 'poi_crabking', need: 'crab king' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'pearl' }), { target: 'poi_pearl', need: 'pearl' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'moon quay' }), { target: 'poi_moon_quay', need: 'moon quay' });
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'mangroves' }), { target: 'poi_mangroves', need: 'mangroves' });
  assert.deepEqual(targetForGoal('caves', { type: 'find_poi', target: 'labyrinth gateway' }), { target: 'poi_labyrinth_gateway', need: 'labyrinth gateway' });
  assert.deepEqual(targetForGoal('caves', { type: 'find_poi', target: 'labyrinth approach' }), { target: 'biome_labyrinth_approach', need: 'labyrinth approach' });
  assert.deepEqual(targetForGoal('caves', { type: 'find_poi', target: 'toadstool mud' }), { target: 'biome_toadstool_mud', need: 'toadstool mud' });
  assert.equal(targetForGoal('caves', { type: 'labyrinth' }), null, 'labyrinth uses labyrinthStep and should not request unused predictions');
  assert.deepEqual(targetForGoal('caves', { type: 'scout', prefab: 'lichen' }), { target: 'poi_lichen', need: 'lichen' });
  assert.equal(resolveTargetChannel('surface', 'forest'), 'biome_forest_all');
  assert.equal(resolveTargetChannel('surface', 'moonstone forest'), 'biome_moonstone_forest');
  assert.equal(resolveTargetChannel('surface', 'mandrake forest'), 'biome_mandrake_forest');
  assert.equal(resolveTargetChannel('surface', 'deep forest'), 'biome_deep_forest');
  assert.equal(resolveTargetChannel('surface', 'triple mactusk'), 'biome_triple_mactusk');
  assert.equal(resolveTargetChannel('surface', 'waterlogged'), 'biome_ocean_waterlogged');
  assert.equal(resolveTargetChannel('caves', 'labyrinth gateway'), 'poi_labyrinth_gateway');
  assert.equal(resolveFindPoiSpec('surface', 'poi_'), null);
  assert.equal(resolveFindPoiSpec('surface', 'ancient_guardian'), null);
  assert.equal(resolveFindPoiSpec('caves', 'ancient_guardian')?.channel, 'poi_ancient_guardian');
  assert.equal(resolveFindPoiSpec('caves', 'labyrinth_gateway')?.confirmedLabyrinth, true);
  assert.deepEqual(worldToTile(0, 0, 425, 425), [213, 213]);
  assert.deepEqual(worldToTile(0, 0, 454, 454), [227, 227]);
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

test('MapPredictorClient handles offline errors, changed frontiers, and out-of-order responses', async () => {
  let clock = 1000;
  const resolvers = [];
  const fakeFetch = (_url, _opts) => new Promise((resolve, reject) => resolvers.push({ resolve, reject }));
  const client = new MapPredictorClient({ baseUrl: 'http://127.0.0.1:8768', fetchImpl: fakeFetch, now: () => clock });
  const worldKey = JSON.stringify(['w2', 'surface']);
  const tiles = Array.from({ length: 12 }, (_, i) => ({ x: i * 4, z: 0, tile: 6, passable: true }));
  client.observe(worldKey, { lifecycle: 'in_game', map_samples: tiles });

  const fA = [{ x: 20, z: 0 }];
  const fB = [{ x: -20, z: 0 }];
  client.refreshAsync({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers: fA, target: 'poi_pigking' });
  client.refreshAsync({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers: fB, target: 'poi_pigking' });
  assert.equal(resolvers.length, 2);

  // Resolve newer request #2 FIRST, then older request #1 — #1 must be discarded!
  resolvers[1].resolve({ ok: true, async json() { return { predictions: { poi_pigking: { max_fog_prob: 0.9, ranked_frontiers: [{ x: -20, z: 0, score: 1.0 }] } } }; } });
  await new Promise(r => setImmediate(r));
  resolvers[0].resolve({ ok: true, async json() { return { predictions: { poi_pigking: { max_fog_prob: 0.1, ranked_frontiers: [{ x: 20, z: 0, score: 1.0 }] } } }; } });
  await new Promise(r => setImmediate(r));

  const cachedB = client.getCached(worldKey, 'poi_pigking', { player: { x: 0, z: 0 }, frontiers: fB });
  assert.equal(cachedB?.ranked_frontiers[0].x, -20, 'newer response must win over out-of-order older response');
  assert.equal(client.getCached(worldKey, 'poi_pigking', { player: { x: 0, z: 0 }, frontiers: fA }), null, 'changed frontiers invalidate cache');

  // Exact frontier coordinates prevent tile-boundary collisions (x=1.99 vs x=2.01)
  assert.notEqual(
    client._cacheKey(worldKey, 'poi_pigking', { x: 0, z: 0 }, [{ x: 1.99, z: 0 }]),
    client._cacheKey(worldKey, 'poi_pigking', { x: 0, z: 0 }, [{ x: 2.01, z: 0 }]),
  );

  // Offline failure must clear stale cache
  clock += 20_000;
  client.refreshAsync({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers: fB, target: 'poi_pigking' });
  resolvers[2].reject(new Error('ECONNREFUSED'));
  await new Promise(r => setImmediate(r));
  assert.equal(client.getCached(worldKey, 'poi_pigking', { player: { x: 0, z: 0 }, frontiers: fB }), null);
});

test('MapPredictorClient default 2500ms timeout tolerates 600ms responses and aborts stalled requests', async t => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  let clock = 1000;
  let mode = 'slow_ok';
  const abortAwareFetch = (_url, opts) => new Promise((resolve, reject) => {
    const onAbort = () => reject(Object.assign(new Error('The operation was aborted'), { name: 'AbortError' }));
    if (opts?.signal?.aborted) return onAbort();
    opts?.signal?.addEventListener('abort', onAbort, { once: true });
    if (mode === 'slow_ok') {
      setTimeout(() => {
        opts?.signal?.removeEventListener('abort', onAbort);
        resolve({
          ok: true,
          async json() {
            return { predictions: { poi_pigking: { max_fog_prob: 0.7, ranked_frontiers: [{ x: 20, z: 0, score: 1.0 }] } } };
          },
        });
      }, 600);
    }
  });

  const client = new MapPredictorClient({ baseUrl: 'http://127.0.0.1:8768', fetchImpl: abortAwareFetch, now: () => clock });
  const worldKey = JSON.stringify(['w_timeout', 'surface']);
  const tiles = Array.from({ length: 12 }, (_, i) => ({ x: i * 4, z: 0, tile: 6, passable: true }));
  client.observe(worldKey, { lifecycle: 'in_game', map_samples: tiles });
  const frontiers = [{ x: 20, z: 0 }];

  // 1. 600ms response succeeds cleanly under the 2500ms default timeout (would fail under old 450ms)
  const slowPromise = client.predict({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers, targets: ['poi_pigking'] });
  t.mock.timers.tick(600);
  const slowRes = await slowPromise;
  assert.equal(slowRes.predictions.poi_pigking.max_fog_prob, 0.7);

  // 2. Non-blocking refreshAsync caches a 600ms response, then clears cache when a later refresh stalls past 2500ms
  client.refreshAsync({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers, target: 'poi_pigking' });
  t.mock.timers.tick(600);
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(client.getCached(worldKey, 'poi_pigking', { player: { x: 0, z: 0 }, frontiers })?.max_fog_prob, 0.7);

  mode = 'stall';
  clock += 20_000;
  const stallPromise = client.predict({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers, targets: ['poi_pigking'] });
  t.mock.timers.tick(2499);
  let settledEarly = false;
  stallPromise.then(() => { settledEarly = true; }, () => { settledEarly = true; });
  await Promise.resolve();
  assert.equal(settledEarly, false, 'must not abort before 2500ms deadline');
  t.mock.timers.tick(1);
  await assert.rejects(stallPromise, { name: 'AbortError' });

  clock += 20_000;
  client.refreshAsync({ worldKey, shard: 'surface', player: { x: 0, z: 0 }, frontiers, target: 'poi_pigking' });
  t.mock.timers.tick(2500);
  await Promise.resolve();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(client.getCached(worldKey, 'poi_pigking', { player: { x: 0, z: 0 }, frontiers }), null);
});

test('survival planner steers find_poi accurately, rejects invalid targets, and ignores unrelated predictions during food detours', () => {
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
  const goal = { type: 'find_poi', target: 'pig_king' };
  const memory = {
    ...createSurvivalMemory(baseObs, goal, nav),
    map_prediction: {
      target: 'poi_pigking',
      need: 'pig_king',
      prediction: {
        max_fog_prob: 0.85,
        ranked_frontiers: [
          { x: -20, z: 0, score: 1.0 },
          { x: 20, z: 0, score: 0.05 },
        ],
      },
    },
  };
  const plan = planSurvival(baseObs, goal, memory);
  assert.equal(plan.command?.verb, 'move_to');
  assert.equal(plan.command?.args?.x, -20, 'should pick UNet-preferred frontier at x=-20');

  // Advertised alias `pig_king` succeeds on exact `pigking` prefab
  const doneObs = { ...baseObs, structures: [{ target_id: '99', prefab: 'pigking', x: -30, z: 4 }] };
  assert.equal(planSurvival(doneObs, goal, memory).status, 'succeeded');

  // Invalid target `poi_` must be blocked even when arbitrary structures are visible
  assert.equal(planSurvival(doneObs, { type: 'find_poi', target: 'poi_' }, memory).status, 'blocked');

  // Ambiguous DECIDUOUS turf alone must NOT complete pig_king_biome (requires witnessed pigking or statueglommer)
  const decObs = { ...baseObs, terrain: { x: 0, z: 0, tile: 30, terrain_type: 'DECIDUOUS', terrain_class: 'forest', passable: true } };
  assert.notEqual(planSurvival(decObs, { type: 'find_poi', target: 'pig_king_biome' }, memory).status, 'succeeded');
  const pkObs = { ...decObs, structures: [{ target_id: '77', prefab: 'pigking', x: 8, z: 4 }] };
  assert.equal(planSurvival(pkObs, { type: 'find_poi', target: 'pig_king_biome' }, memory).status, 'succeeded');

  // Dynamic watched_pois completes glommer and custom watched prefabs (e.g. chester_eyebone)
  const glommerObs = {
    ...baseObs,
    adapter: { version: '0.19.68', capabilities: ['poi_watch'] },
    poi_watch: ['statueglommer', 'chester_eyebone'],
    watched_pois: [{ target_id: '88', prefab: 'statueglommer', x: 10, z: -6, distance: 11.6, map_visible: true }],
  };
  assert.equal(planSurvival(glommerObs, { type: 'find_poi', target: 'glommer' }, memory).status, 'succeeded');
  assert.equal(planSurvival(glommerObs, { type: 'find_poi', target: 'pig_king_biome' }, memory).status, 'succeeded');
  const chesterObs = { ...glommerObs, watched_pois: [{ target_id: '89', prefab: 'chester_eyebone', x: 4, z: 2, distance: 4.5, map_visible: true }] };
  assert.equal(planSurvival(chesterObs, { type: 'find_poi', target: 'chester_eyebone' }, memory).status, 'succeeded');

  // Stale mod adapter without poi_watch capability blocks watch-only targets cleanly
  const staleAdapterObs = { ...baseObs, adapter: { version: '0.19.67', capabilities: ['observed_map'] } };
  const stalePlan = planSurvival(staleAdapterObs, { type: 'find_poi', target: 'glommer' }, memory);
  assert.equal(stalePlan.status, 'blocked');
  assert.match(stalePlan.reason, /poi_watch/);

  // Unambiguous swamp biome still succeeds on MARSH terrain
  const swampObs = { ...baseObs, terrain: { x: 0, z: 0, tile: 8, terrain_type: 'MARSH', terrain_class: 'marsh', passable: true } };
  assert.equal(planSurvival(swampObs, { type: 'find_poi', target: 'swamp' }, memory).status, 'succeeded');

  // Competing food deficit must NOT be steered by an unrelated pig_king prediction
  const hungryObs = {
    ...baseObs,
    player: { ...baseObs.player, hunger: { current: 25, max: 150 } },
    inventory: { free_slots: 10, counts: { torch: 1 }, items: [{ item_id: '1', prefab: 'torch', count: 1, equipslot: 'hands', fuel_percent: 0.9 }], equipped: {} },
    fog_frontiers: [
      { x: 20, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true, approach_x: 20, approach_z: 0 },
      { x: -20, z: 0, tile: 3, terrain_type: 'ROCKY', terrain_class: 'rocky', passable: true, approach_x: -20, approach_z: 0 },
    ],
  };
  const hungryNav = observeNavigation(createNavigation(), hungryObs);
  const hungryMem = { ...memory, navigation: hungryNav };
  const foodPlan = planSurvival(hungryObs, goal, hungryMem);
  assert.equal(foodPlan.safety, 'food');
  assert.equal(foodPlan.command?.args?.x, 20, 'food detour must pick grassland (+20) over rocky (-20) despite pig_king prediction');
});

test('dst_watch_pois MCP tool manages dynamic poi_watch defaults, overrides, exchange payload, and RevealedTileMap ingestion', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    // 1. Inspect defaults before connecting
    const initial = await client.callTool({ name: 'dst_watch_pois', arguments: { shard: 'surface' } });
    assert.ok(!initial.isError);
    assert.ok(initial.structuredContent.defaults.includes('statueglommer'));
    assert.deepEqual(initial.structuredContent.active_watch, [...DEFAULT_POI_WATCH.surface]);

    // 2. Add custom prefab & remove a default
    const added = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'add', prefabs: ['chester_eyebone', 'mandrake_planted'], shard: 'surface' } });
    assert.ok(added.structuredContent.active_watch.includes('mandrake_planted'));
    const removed = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'remove', prefabs: ['reeds'], shard: 'surface' } });
    assert.ok(!removed.structuredContent.active_watch.includes('reeds'));

    // 3. Bridge exchange pushes active poi_watch to Lua mod and ingests returned watched_pois
    const reply = bridge.exchange({
      session: 's-poi',
      seq: 1,
      lifecycle: 'in_game',
      observation: {
        lifecycle: 'in_game',
        world: { id: 'w-poi', shard: 'surface', day: 1, time: 0.1, phase: 'day' },
        player: { x: 0, z: 0 },
        terrain: { x: 0, z: 0, tile: 6, passable: true, tile_center: { x: 2, z: 2 } },
        watched_pois: [{ target_id: '501', prefab: 'statueglommer', x: 12, z: -8, distance: 14.4, map_visible: true }],
        poi_watch: ['statueglommer', 'mandrake_planted'],
      },
      results: [],
    });
    assert.ok(Array.isArray(reply.poi_watch));
    assert.ok(reply.poi_watch.includes('statueglommer'));
    assert.ok(reply.poi_watch.includes('mandrake_planted'));
    assert.ok(!reply.poi_watch.includes('reeds'));
    const exported = bridge.tasks.mapPredictor.tileMap.exportForWorld(JSON.stringify(['w-poi', 'surface']));
    assert.ok(exported.witnessed_pois.some(([, , prefab]) => prefab === 'statueglommer'));

    // 4. Replace & reset + atomic capacity validation + active-goal priority + explicit custom alias precedence + 128-char boundary
    const replaced = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'replace', prefabs: ['statueglommer'] } });
    assert.deepEqual(replaced.structuredContent.active_watch, ['statueglommer']);

    // Atomic capacity validation: adding beyond 64 must fail without mutating state
    const full64 = Array.from({ length: 64 }, (_, i) => `custom_poi_${i}`);
    const rep64 = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'replace', prefabs: full64 } });
    assert.ok(!rep64.isError);
    assert.equal(rep64.structuredContent.active_watch.length, 64);
    const overCap = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'add', prefabs: ['one_too_many'] } });
    assert.equal(overCap.isError, true);
    assert.match(overCap.structuredContent.error, /capacity exceeded/);

    // Active find_poi goal prefabs are prioritized ahead of background watches so they are never truncated
    bridge.tasks.active = { goal: { type: 'find_poi', target: 'moonbase' } };
    const activeWithGoal = bridge.activePoiWatch('surface');
    assert.equal(activeWithGoal.length, 64);
    assert.equal(activeWithGoal[0], 'moonbase');
    bridge.tasks.active = null;

    // Reset restores defaults
    const reset = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'reset' } });
    assert.deepEqual(reset.structuredContent.active_watch, [...DEFAULT_POI_WATCH.surface]);

    // Explicitly watched prefabs resolve to exact poi_* channel (never broader biome_*) or custom prefab
    const meatAdded = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'add', prefabs: ['meat'] } });
    assert.ok(!meatAdded.isError);
    const meatSpec = resolveFindPoiSpec('surface', 'meat', bridge.activePoiWatch('surface'), bridge.explicitCustomPoiWatch());
    assert.deepEqual(meatSpec?.prefabs, ['meat']);
    assert.equal(meatSpec?.customPrefab, true);
    assert.equal(resolveFindPoiSpec('surface', 'statueglommer', ['statueglommer'], ['statueglommer'])?.channel, 'poi_glommer');
    assert.equal(resolveFindPoiSpec('caves', 'ancient_altar', ['ancient_altar'], ['ancient_altar'])?.channel, 'poi_ancient_altar');
    assert.equal(resolveFindPoiSpec('caves', 'minotaur', ['minotaur'], ['minotaur'])?.channel, 'poi_ancient_guardian');

    // Delayed Lua ack (both stale array and omitted poi_watch field) waits cleanly instead of failing or moving
    const delayedObs = {
      lifecycle: 'in_game',
      world: { id: 'w-delay', shard: 'surface', day: 1, time: 0.2, phase: 'day', time_to_night: 300 },
      player: { x: 0, z: 0, busy: false, in_light: true, health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 } },
      inventory: { free_slots: 10, counts: { torch: 1, berries: 6 }, items: [{ item_id: '1', prefab: 'torch', count: 1, equipslot: 'hands', fuel_percent: 0.9 }, { item_id: '2', prefab: 'berries', count: 6, can_eat: true, hunger: 12.5 }], equipped: {} },
      adapter: { version: '0.19.68', capabilities: ['poi_watch'] },
      poi_watch: ['statueglommer'], // does not include mandrake_planted yet
      watched_pois: [],
      fog_frontiers: [{ x: 20, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', passable: true, approach_x: 20, approach_z: 0 }],
    };
    const delayMem = {
      ...createSurvivalMemory(delayedObs, { type: 'find_poi', target: 'mandrake_planted' }, observeNavigation(createNavigation(), delayedObs)),
      poi_watch: ['statueglommer', 'mandrake_planted'],
      poi_watch_custom: ['mandrake_planted', 'statueglommer'],
    };
    const waitingPlan = planSurvival(delayedObs, { type: 'find_poi', target: 'mandrake_planted' }, delayMem);
    assert.equal(waitingPlan.status, 'waiting');
    assert.match(waitingPlan.reason, /acknowledge updated poi_watch/);
    const omittedWatchObs = { ...delayedObs };
    delete omittedWatchObs.poi_watch;
    assert.equal(planSurvival(omittedWatchObs, { type: 'find_poi', target: 'mandrake_planted' }, delayMem).status, 'waiting');
    // Visible pigking must NOT falsely complete an explicit statueglommer search
    const pigkingOnlyObs = { ...delayedObs, structures: [{ target_id: '77', prefab: 'pigking', x: 8, z: 4 }] };
    assert.notEqual(planSurvival(pigkingOnlyObs, { type: 'find_poi', target: 'statueglommer' }, delayMem).status, 'succeeded');
    const ackedObs = { ...delayedObs, poi_watch: ['statueglommer', 'mandrake_planted'] };
    const activePlan = planSurvival(ackedObs, { type: 'find_poi', target: 'mandrake_planted' }, delayMem);
    assert.equal(activePlan.command?.verb, 'move_to');

    // 128-character prefab ID is accepted by both dst_watch_pois and find_poi MCP schema (129 rejected)
    const id128 = 'a'.repeat(128);
    const id129 = 'a'.repeat(129);
    await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'reset' } });
    const w128 = await client.callTool({ name: 'dst_watch_pois', arguments: { mode: 'add', prefabs: [id128] } });
    assert.ok(!w128.isError);
    const plan128 = await client.callTool({ name: 'dst_plan', arguments: { goal: { type: 'find_poi', target: id128 } } });
    assert.ok(!(plan128.content?.[0]?.text ?? '').includes('too_big'));
    const plan129 = await client.callTool({ name: 'dst_plan', arguments: { goal: { type: 'find_poi', target: id129 } } });
    assert.equal(plan129.isError, true);
    assert.match(plan129.content?.[0]?.text ?? '', /<=128|too_big|Too big|Input validation error/i);
  } finally {
    await client.close();
    await server.close();
  }
});

test('resolveMapPython selects platform-native venv interpreter or explicit override', () => {
  assert.equal(
    resolveMapPython({ root: 'C:\\repo', platform: 'win32', env: {}, exists: p => p.endsWith('Scripts\\python.exe') }),
    'C:\\repo\\.local\\venv\\Scripts\\python.exe',
  );
  assert.equal(
    resolveMapPython({ root: '/repo', platform: 'darwin', env: {}, exists: p => p.endsWith('bin/python') }),
    '/repo/.local/venv/bin/python',
  );
  assert.equal(
    resolveMapPython({ root: 'C:\\repo', platform: 'win32', env: { DST_MAP_PYTHON: 'C:\\py\\python.exe' }, exists: () => false }),
    'C:\\py\\python.exe',
  );
  assert.equal(
    resolveMapPython({ root: 'C:\\repo', platform: 'win32', env: {}, exists: () => false }),
    'python',
  );
});

test('map-python launcher propagates exit codes and forwards launcher termination cleanly', async t => {
  const launcher = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../scripts/map-python.mjs');
  const waitExit = (proc, timeoutMs = 5000) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out after ${timeoutMs}ms waiting for process exit`)), timeoutMs);
    proc.once('error', err => { clearTimeout(timer); reject(err); });
    proc.once('exit', (code, signal) => { clearTimeout(timer); resolve({ code, signal }); });
  });
  const waitWithTimeout = (promise, timeoutMs, label) => new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error(`Timed out after ${timeoutMs}ms waiting for ${label}`)), timeoutMs);
    promise.then(
      val => { clearTimeout(timer); resolve(val); },
      err => { clearTimeout(timer); reject(err); },
    );
  });
  const waitForPidDead = async (pid, timeoutMs = 2000) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      try {
        process.kill(pid, 0);
      } catch (err) {
        if (err?.code === 'ESRCH') return true;
      }
      await new Promise(r => setTimeout(r, 40));
    }
    return false;
  };
  const createControlServer = async () => {
    const sockets = new Set();
    const records = new Map();
    const waiters = new Map();
    const srv = net.createServer(sock => {
      sockets.add(sock);
      sock.on('error', () => {});
      const closed = new Promise(resolve => sock.once('close', () => {
        sockets.delete(sock);
        resolve();
      }));
      let buf = '';
      sock.on('data', chunk => {
        buf += chunk.toString('utf8');
        let nl;
        while ((nl = buf.indexOf('\n')) !== -1) {
          const line = buf.slice(0, nl).replace(/\r$/, '');
          buf = buf.slice(nl + 1);
          const m = line.match(/^([A-Z_]+):([1-9]\d*)$/);
          if (!m) continue;
          const tag = m[1];
          const pid = Number(m[2]);
          if (!Number.isSafeInteger(pid) || pid <= 0) continue;
          const rec = { tag, pid, sock, closed };
          records.set(tag, rec);
          const w = waiters.get(tag);
          if (w) {
            waiters.delete(tag);
            w(rec);
          }
        }
      });
    });
    await new Promise((resolve, reject) => {
      srv.once('error', reject);
      srv.listen(0, '127.0.0.1', resolve);
    });
    const { port } = srv.address();
    return {
      port,
      waitForRecord(tag, proc, stderrRef, timeoutMs = 5000) {
        if (records.has(tag)) return Promise.resolve(records.get(tag));
        return new Promise((resolve, reject) => {
          const onExit = (code, signal) => {
            cleanup();
            reject(new Error(`Launcher exited early (code=${code}, signal=${signal}) before ${tag}; stderr=${stderrRef.text}`));
          };
          const timer = setTimeout(() => {
            cleanup();
            reject(new Error(`Timed out after ${timeoutMs}ms waiting for ${tag}; stderr=${stderrRef.text}`));
          }, timeoutMs);
          const cleanup = () => {
            clearTimeout(timer);
            waiters.delete(tag);
            proc.off('exit', onExit);
          };
          waiters.set(tag, rec => {
            cleanup();
            resolve(rec);
          });
          proc.once('exit', onExit);
        });
      },
      async closeAll() {
        for (const s of sockets) {
          try { s.destroy(); } catch {}
        }
        await new Promise(resolve => srv.close(() => resolve()));
      },
    };
  };

  // 1. Ordinary non-zero exit code propagation (all platforms)
  const pCode = spawn(process.execPath, [launcher, '-e', 'process.exit(17)'], {
    env: { ...process.env, DST_MAP_PYTHON: process.execPath },
    stdio: 'ignore',
  });
  const codeExit = await waitExit(pCode);
  assert.equal(codeExit.code, 17);

  // 2. POSIX SIGTERM signal forwarding to child process (Windows TerminateProcess is non-catchable;
  // Windows orphan cleanup is enforced by map_model._lifecycle.arm_parent_exit_watchdog)
  if (process.platform !== 'win32') {
    const ctl = await createControlServer();
    const stderrRef = { text: '' };
    const childScript = [
      'const net = require("node:net");',
      'const sock = net.connect(Number(process.env.TEST_CONTROL_PORT), "127.0.0.1", () => {',
      '  sock.write("PID:" + process.pid + "\\n");',
      '});',
      'sock.on("end", () => process.exit(0));',
      'sock.on("close", () => process.exit(0));',
      'sock.on("error", () => process.exit(0));',
      'setTimeout(() => process.exit(0), 15000);',
    ].join(' ');
    const p = spawn(
      process.execPath,
      [launcher, '-e', childScript],
      {
        env: { ...process.env, DST_MAP_PYTHON: process.execPath, TEST_CONTROL_PORT: String(ctl.port) },
        stdio: ['ignore', 'ignore', 'pipe'],
      },
    );
    p.stderr.on('data', d => { stderrRef.text += d.toString('utf8'); });
    try {
      const childRec = await ctl.waitForRecord('PID', p, stderrRef, 5000);
      assert.ok(
        childRec.pid !== process.pid && childRec.pid !== p.pid,
        `expected distinct child PID, got ${childRec.pid}`,
      );

      const termDone = waitExit(p, 5000);
      p.kill('SIGTERM');
      const res = await termDone;
      assert.ok(res.signal === 'SIGTERM' || res.code !== 0, `expected SIGTERM exit, got ${JSON.stringify(res)}`);
      await waitWithTimeout(childRec.closed, 2000, 'child control socket close after launcher SIGTERM');
      const dead = await waitForPidDead(childRec.pid, 1500);
      assert.equal(dead, true, `child process ${childRec.pid} must not remain alive after launcher SIGTERM`);
    } finally {
      if (p.exitCode === null && p.signalCode === null) {
        try { p.kill('SIGKILL'); } catch {}
      }
      // Closing the owned control socket triggers clean child exit if still alive (no raw-PID SIGKILL)
      await ctl.closeAll();
    }
  } else {
    // 3. Windows forced launcher termination triggers Python parent-exit watchdog and grandchild cleanup
    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
    const py = resolveMapPython();
    const probe = spawn(py, ['-c', 'import sys; print("PY_OK")'], { cwd: repoRoot, stdio: ['ignore', 'pipe', 'pipe'] });
    let probeOut = '';
    let probeErr = '';
    probe.stdout.on('data', d => { probeOut += d.toString('utf8'); });
    probe.stderr.on('data', d => { probeErr += d.toString('utf8'); });
    let probeRes;
    try {
      probeRes = await waitExit(probe, 5000);
    } catch (err) {
      if (err?.code === 'ENOENT') {
        t.skip(`Skipping Windows parent-exit watchdog test: Python interpreter (${py}) not found`);
        return;
      }
      throw err;
    } finally {
      if (probe.exitCode === null && probe.signalCode === null) {
        try { probe.kill(); } catch {}
      }
    }
    if (probeRes.code === 9009 || /Python was not found/i.test(probeErr)) {
      t.skip(`Skipping Windows parent-exit watchdog test: Python interpreter (${py}) unavailable`);
      return;
    }
    assert.equal(
      probeRes.code,
      0,
      `Python interpreter probe failed unexpectedly (code=${probeRes.code}, stderr=${probeErr})`,
    );
    assert.ok(probeOut.includes('PY_OK'), `Python interpreter probe produced unexpected stdout: ${probeOut}`);

    const ctl = await createControlServer();
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-wd-'));
    const markerFile = path.join(tmpDir, 'marker.txt');
    const workerFile = path.join(tmpDir, 'worker.py');
    const stderrRef = { text: '' };
    const winWorkerScript = [
      'import os, socket, subprocess, sys, threading, time',
      'sys.path.insert(0, os.getcwd())',
      'from map_model._lifecycle import arm_parent_exit_watchdog, spawn_child_process, stop_child_process',
      'port = int(os.environ["TEST_CONTROL_PORT"])',
      'marker = os.environ["TEST_MARKER_FILE"]',
      'wsock = socket.create_connection(("127.0.0.1", port), timeout=5.0)',
      'wsock.settimeout(None)',
      'gc_code = "\\n".join([',
      '    "import os, socket, sys",',
      '    "s = socket.create_connection((\'127.0.0.1\', int(sys.argv[1])), timeout=5.0)",',
      '    "s.sendall((\'GRANDCHILD_PID:\' + str(os.getpid()) + chr(10)).encode())",',
      '    "s.settimeout(20.0)",',
      '    "try:",',
      '    "    s.recv(1)",',
      '    "except OSError:",',
      '    "    pass",',
      '    "s.close()",',
      '])',
      'gc = None',
      'def _on_ctl_close():',
      '    try:',
      '        wsock.recv(1)',
      '    except OSError:',
      '        pass',
      '    if gc is not None:',
      '        stop_child_process(gc, graceful_timeout=0.0)',
      '    os._exit(0)',
      'try:',
      '    arm_parent_exit_watchdog(grace_sec=0.4)',
      '    gc = spawn_child_process([sys.executable, "-c", gc_code, str(port)], stdin=subprocess.DEVNULL)',
      '    threading.Thread(target=_on_ctl_close, daemon=True).start()',
      '    wsock.sendall(("WORKER_PID:" + str(os.getpid()) + chr(10)).encode())',
      '    deadline = time.monotonic() + 20.0',
      '    while time.monotonic() < deadline:',
      '        time.sleep(0.05)',
      'except KeyboardInterrupt:',
      '    with open(marker, "w", encoding="utf-8") as fh:',
      '        fh.write("WATCHDOG_INTERRUPTED\\n")',
      '        fh.flush()',
      '    end = time.monotonic() + 10.0',
      '    while time.monotonic() < end:',
      '        time.sleep(0.05)',
    ].join('\n');
    fs.writeFileSync(workerFile, winWorkerScript, 'utf8');
    const p = spawn(
      process.execPath,
      [launcher, workerFile],
      {
        env: { ...process.env, TEST_CONTROL_PORT: String(ctl.port), TEST_MARKER_FILE: markerFile },
        stdio: ['ignore', 'ignore', 'pipe'],
      },
    );
    p.stderr.on('data', d => { stderrRef.text += d.toString('utf8'); });
    try {
      const [workerRec, gcRec] = await Promise.all([
        ctl.waitForRecord('WORKER_PID', p, stderrRef, 5000),
        ctl.waitForRecord('GRANDCHILD_PID', p, stderrRef, 5000),
      ]);
      assert.ok(workerRec.pid !== process.pid && workerRec.pid !== p.pid);
      assert.ok(gcRec.pid !== process.pid && gcRec.pid !== p.pid && gcRec.pid !== workerRec.pid);

      const termDone = waitExit(p, 5000);
      p.kill();
      await termDone;

      await waitWithTimeout(workerRec.closed, 4000, 'Windows Python worker socket close after launcher termination');
      await waitWithTimeout(gcRec.closed, 4000, 'Windows dummy grandchild socket close after launcher termination');
      assert.equal(
        await waitForPidDead(workerRec.pid, 2000),
        true,
        `Windows Python worker ${workerRec.pid} must exit after launcher termination`,
      );
      assert.equal(
        await waitForPidDead(gcRec.pid, 2000),
        true,
        `Windows dummy grandchild ${gcRec.pid} must not survive launcher termination`,
      );
    } finally {
      if (p.exitCode === null && p.signalCode === null) {
        try { p.kill(); } catch {}
      }
      await ctl.closeAll();
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }

    // 3b. Direct arm_parent_exit_watchdog proof on Windows (independent sibling launcher so
    // libuv's kill-on-close Job Object does not pre-empt the Python watchdog interrupt)
    const ctlWd = await createControlServer();
    const tmpDirWd = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-map-wd2-'));
    const markerFileWd = path.join(tmpDirWd, 'marker.txt');
    const workerFileWd = path.join(tmpDirWd, 'worker.py');
    fs.writeFileSync(workerFileWd, winWorkerScript, 'utf8');
    const stderrWd = { text: '' };
    const dummyParent = spawn(process.execPath, ['-e', 'setInterval(() => {}, 1000)'], { stdio: 'ignore' });
    const pyWorker = spawn(py, [workerFileWd], {
      cwd: repoRoot,
      env: {
        ...process.env,
        DST_MAP_LAUNCHER_PID: String(dummyParent.pid),
        TEST_CONTROL_PORT: String(ctlWd.port),
        TEST_MARKER_FILE: markerFileWd,
      },
      stdio: ['ignore', 'ignore', 'pipe'],
    });
    pyWorker.stderr.on('data', d => { stderrWd.text += d.toString('utf8'); });
    try {
      const [workerRecWd, gcRecWd] = await Promise.all([
        ctlWd.waitForRecord('WORKER_PID', pyWorker, stderrWd, 5000),
        ctlWd.waitForRecord('GRANDCHILD_PID', pyWorker, stderrWd, 5000),
      ]);
      const parentDone = waitExit(dummyParent, 5000);
      dummyParent.kill();
      await parentDone;

      await waitWithTimeout(workerRecWd.closed, 4000, 'Windows Python worker socket close after watchdog interrupt');
      await waitWithTimeout(gcRecWd.closed, 4000, 'Windows dummy grandchild socket close after watchdog forced exit');
      assert.equal(
        fs.existsSync(markerFileWd) ? fs.readFileSync(markerFileWd, 'utf8').trim() : '',
        'WATCHDOG_INTERRUPTED',
        'worker exit must be driven by arm_parent_exit_watchdog interrupt when launcher exits without Job Object kill',
      );
      assert.equal(
        await waitForPidDead(workerRecWd.pid, 2000),
        true,
        `Windows Python worker ${workerRecWd.pid} must exit after watchdog interrupt`,
      );
      assert.equal(
        await waitForPidDead(gcRecWd.pid, 2000),
        true,
        `Windows dummy grandchild ${gcRecWd.pid} must not survive watchdog forced exit`,
      );
    } finally {
      if (dummyParent.exitCode === null && dummyParent.signalCode === null) {
        try { dummyParent.kill(); } catch {}
      }
      if (pyWorker.exitCode === null && pyWorker.signalCode === null) {
        try { pyWorker.kill(); } catch {}
      }
      await ctlWd.closeAll();
      fs.rmSync(tmpDirWd, { recursive: true, force: true });
    }
  }
});

test('dst_predict_map prefers healthy HTTP :8768 in auto mode, falls back to in-client Lua when HTTP is down, and honors explicit lua/http', async () => {
  let clock = 1000;
  const bridge = new GameBridge({ clock: () => clock });
  bridge.tasks.mapPredictor.now = () => clock;
  const httpCalls = [];
  let httpOnline = true;
  bridge.tasks.mapPredictor.fetchImpl = async (url, opts) => {
    httpCalls.push({ url, body: JSON.parse(opts.body) });
    if (!httpOnline) throw new Error('ECONNREFUSED');
    return {
      ok: true,
      async json() {
        return {
          shard: 'surface',
          backend: 'http',
          predictions: { poi_pigking: { channel: 'poi_pigking', kind: 'poi', max_fog_prob: 0.77, peaks: [], ranked_frontiers: [] } },
        };
      },
    };
  };
  const server = createMcp(bridge);
  const client = new Client({ name: 'map-lua-route-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const baseObs = {
      lifecycle: 'in_game',
      adapter: { version: '0.28.1', capabilities: ['observed_map', 'poi_watch', 'map_lua'] },
      world: { id: 'w-lua-1', shard: 'surface', day: 1, phase: 'day' },
      player: { x: 4, z: -8, health: { current: 150 } },
      terrain: { x: 4, z: -8, tile: 6, passable: true, tile_center: { x: 2, z: -6 } },
      map_samples: Array.from({ length: 12 }, (_, i) => ({ x: i * 4, z: 0, tile: 6, passable: true })),
      fog_frontiers: [{ x: 44, z: 0, approach_x: 40, approach_z: 0, heading_x: 1, heading_z: 0 }],
      map_unet: { ready: true, loaded_shard: 'surface', revealed_tiles: 12 },
    };
    bridge.exchange({ session: 's-map-1', seq: 1, lifecycle: 'in_game', observation: baseObs, results: [] });

    // 1. Default backend='auto' prefers healthy local HTTP :8768 even without bridge.oracle.slot.result
    const autoHttpRes = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], top_k: 3 } });
    assert.equal(autoHttpRes.isError, undefined);
    assert.equal(autoHttpRes.structuredContent.backend, 'http');
    assert.equal(autoHttpRes.structuredContent.predictions.poi_pigking.max_fog_prob, 0.77);
    assert.equal(httpCalls.length, 1);

    // 2. When HTTP :8768 is offline, backend='auto' seamlessly falls back to in-client pure-Lua MapUNet
    httpOnline = false;
    const fallbackPromise = client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], top_k: 3 } });
    await new Promise(r => setImmediate(r));
    const exQ = bridge.exchange({ session: 's-map-1', seq: 2, lifecycle: 'in_game', observation: baseObs, results: [] });
    assert.ok(exQ.map_predict_query && exQ.map_predict_query.id, 'bridge must emit map_predict_query to client on HTTP fallback');
    assert.equal(exQ.map_predict_query.shard, 'surface');
    assert.deepEqual(exQ.map_predict_query.targets, ['poi_pigking']);
    assert.equal(exQ.map_predict_query.top_k, 3);
    assert.equal(httpCalls.length, 2);

    bridge.exchange({
      session: 's-map-1',
      seq: 3,
      lifecycle: 'in_game',
      observation: {
        ...baseObs,
        map_predict_result: {
          id: exQ.map_predict_query.id,
          shard: 'surface',
          backend: 'lua',
          taxonomy_hash: 'test-hash',
          latency_ms: 14.2,
          slice_count: 8,
          max_slice_ms: 1.9,
          revealed_tiles: 12,
          revealed_land_tiles: 12,
          predictions: {
            poi_pigking: {
              channel: 'poi_pigking',
              kind: 'poi',
              max_fog_prob: 0.88,
              peaks: [{ x: 120, z: 40, prob: 0.88 }],
              ranked_frontiers: [{ x: 44, z: 0, score: 0.92 }],
            },
          },
        },
      },
      results: [],
    });
    const fallbackRes = await fallbackPromise;
    assert.equal(fallbackRes.isError, undefined);
    assert.equal(fallbackRes.structuredContent.backend, 'lua');
    assert.equal(fallbackRes.structuredContent.predictions.poi_pigking.max_fog_prob, 0.88);
    assert.equal(bridge.snapshot().observation.map_predict_result, undefined, 'map_predict_result must be stripped from stored observation');
    assert.equal(bridge.snapshot().map_unet?.loaded_shard, 'surface');

    // 3. render_png=true routes to HTTP :8768 in auto mode, and rejects cleanly under explicit backend='lua'
    httpOnline = true;
    const pngLuaErr = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], render_png: true, backend: 'lua' } });
    assert.equal(pngLuaErr.isError, true);
    const pngAuto = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], render_png: true } });
    assert.equal(pngAuto.isError, undefined);
    assert.equal(httpCalls.length, 3);
    assert.equal(httpCalls[2].body.render_png, true);

    // 4. Explicit backend='http' bypasses client Lua and succeeds directly
    const httpRes = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], backend: 'http' } });
    assert.equal(httpRes.isError, undefined);
    assert.equal(httpCalls.length, 4);

    // 5. Session change rejects any in-flight Lua map_predict_query cleanly (explicit backend='lua' fails fast)
    const abortedPromise = client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'], backend: 'lua' } });
    await new Promise(r => setImmediate(r));
    bridge.exchange({ session: 's-map-2', seq: 1, lifecycle: 'in_game', observation: baseObs, results: [] });
    const abortedRes = await abortedPromise;
    assert.equal(abortedRes.isError, true);

    // 6. observation.map_unet.error disables Lua routing in canUseLuaMapPredict
    bridge.exchange({
      session: 's-map-2',
      seq: 2,
      lifecycle: 'in_game',
      observation: { ...baseObs, map_unet: { ready: false, error: 'map_unet_surface.lua failed to load' } },
      results: [],
    });
    assert.equal(bridge.canUseLuaMapPredict('surface'), false);
    const errAutoRes = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'] } });
    assert.equal(errAutoRes.isError, undefined);
    assert.equal(errAutoRes.structuredContent.backend, 'http');
    assert.equal(httpCalls.length, 5);

    // 7. During HTTP cooldown, runtime Lua failure under backend='auto' falls back cleanly to HTTP :8768
    bridge.exchange({ session: 's-map-2', seq: 3, lifecycle: 'in_game', observation: baseObs, results: [] });
    bridge.tasks.mapPredictor.httpFailedAt = clock; // enter HTTP cooldown so auto starts on Lua
    const runtimeAutoPromise = client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'] } });
    await new Promise(r => setImmediate(r));
    const exFail = bridge.exchange({ session: 's-map-2', seq: 4, lifecycle: 'in_game', observation: baseObs, results: [] });
    bridge.exchange({
      session: 's-map-2',
      seq: 5,
      lifecycle: 'in_game',
      observation: { ...baseObs, map_predict_result: { id: exFail.map_predict_query.id, error: 'transient_lua_err' } },
      results: [],
    });
    const runtimeAutoRes = await runtimeAutoPromise;
    assert.equal(runtimeAutoRes.isError, undefined);
    assert.equal(runtimeAutoRes.structuredContent.backend, 'http');
    assert.equal(httpCalls.length, 6);

    // 8. After cooldown expires and HTTP is online again, auto stays on HTTP :8768
    clock += 15_000;
    const recoveredRes = await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_pigking'] } });
    assert.equal(recoveredRes.isError, undefined);
    assert.equal(recoveredRes.structuredContent.backend, 'http');
    assert.equal(httpCalls.length, 7);

    // 9. Preserve 3e70266 guard: HUD oracleOverlay=true refreshes MUST NOT overwrite map_guidance summary!
    const wk = bridge.tasks.navigationKey;
    const beforeSummary = bridge.tasks.mapPredictor.getLastSummary(wk);
    assert.ok(beforeSummary?.targets?.poi_pigking);
    bridge.tasks.mapPredictor.fetchImpl = async () => ({
      ok: true,
      async json() {
        return {
          shard: 'surface',
          backend: 'http',
          predictions: { poi_livingtree: { channel: 'poi_livingtree', kind: 'poi', max_fog_prob: 0.66, peaks: [], heat: [], ranked_frontiers: [] } },
        };
      },
    });
    await bridge.tasks.mapPredictor.predict({
      worldKey: wk,
      shard: 'surface',
      player: { x: 4, z: -8 },
      frontiers: [],
      targets: ['poi_livingtree'],
      backend: 'http',
      oracleOverlay: true,
    });
    const afterSummary = bridge.tasks.mapPredictor.getLastSummary(wk);
    assert.ok(afterSummary?.targets?.poi_pigking, 'oracleOverlay=true must preserve prior map_guidance');
    assert.equal(afterSummary?.targets?.poi_livingtree, undefined, 'oracleOverlay=true must not clobber map_guidance');
  } finally {
    await client.close();
    await server.close();
  }
});
