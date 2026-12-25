import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { DEFAULT_POI_WATCH, RevealedTileMap, MapPredictorClient, lookupFrontierBonus, resolveFindPoiSpec, targetForGoal, worldToTile } from '../src/map-predictor.mjs';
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

test('targetForGoal and resolveFindPoiSpec validate shard-specific aliases and reject invalid targets', () => {
  assert.deepEqual(targetForGoal('surface', { type: 'find_poi', target: 'pig_king' }), { target: 'poi_pigking', need: 'pig_king' });
  assert.deepEqual(targetForGoal('surface', { type: 'gather', product: 'goldnugget', count: 4 }), { target: 'poi_gold_rock', need: 'goldnugget' });
  assert.equal(targetForGoal('caves', { type: 'labyrinth' }), null, 'labyrinth uses labyrinthStep and should not request unused predictions');
  assert.deepEqual(targetForGoal('caves', { type: 'scout', prefab: 'lichen' }), { target: 'poi_lichen', need: 'lichen' });
  assert.equal(resolveFindPoiSpec('surface', 'poi_'), null);
  assert.equal(resolveFindPoiSpec('surface', 'ancient_guardian'), null);
  assert.equal(resolveFindPoiSpec('caves', 'ancient_guardian')?.channel, 'poi_ancient_guardian');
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
    const p = spawn(
      process.execPath,
      [launcher, '-e', 'console.log("PID:" + process.pid); setInterval(() => {}, 1000);'],
      { env: { ...process.env, DST_MAP_PYTHON: process.execPath }, stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let childPid = null;
    try {
      childPid = await new Promise((resolve, reject) => {
        let out = '';
        const timer = setTimeout(() => reject(new Error(`Timed out waiting for child PID; got: ${out}`)), 5000);
        p.stdout.on('data', chunk => {
          out += chunk.toString();
          const m = out.match(/PID:(\d+)/);
          if (m) {
            clearTimeout(timer);
            resolve(Number(m[1]));
          }
        });
        p.once('exit', code => {
          clearTimeout(timer);
          reject(new Error(`Launcher exited early (${code}) before printing child PID`));
        });
      });

      const termDone = waitExit(p, 5000);
      p.kill('SIGTERM');
      const res = await termDone;
      assert.ok(res.signal === 'SIGTERM' || res.code !== 0, `expected SIGTERM exit, got ${JSON.stringify(res)}`);
      let alive = true;
      try {
        process.kill(childPid, 0);
      } catch (err) {
        if (err?.code === 'ESRCH') alive = false;
      }
      assert.equal(alive, false, `child process ${childPid} must not remain alive after launcher SIGTERM`);
    } finally {
      if (p.exitCode === null && p.signalCode === null) {
        try { p.kill('SIGKILL'); } catch {}
      }
      if (childPid != null) {
        try { process.kill(childPid, 'SIGKILL'); } catch {}
      }
    }
  } else {
    // 3. Windows forced launcher termination triggers Python parent-exit watchdog
    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
    const py = resolveMapPython();
    const probe = spawn(py, ['-c', 'import map_model._lifecycle'], { cwd: repoRoot, stdio: 'ignore' });
    const probeRes = await waitExit(probe, 5000).catch(() => ({ code: 1 }));
    if (probeRes.code !== 0) {
      t.diagnostic('Skipping Windows parent-exit watchdog subprocess check: Python interpreter unavailable');
      return;
    }
    const p = spawn(
      process.execPath,
      [launcher, '-c', 'import os, time; from map_model._lifecycle import arm_parent_exit_watchdog; arm_parent_exit_watchdog(grace_sec=0.1); print(f"PID:{os.getpid()}", flush=True); time.sleep(30)'],
      { env: { ...process.env }, stdio: ['ignore', 'pipe', 'pipe'] },
    );
    let childPid = null;
    try {
      childPid = await new Promise((resolve, reject) => {
        let out = '';
        const timer = setTimeout(() => reject(new Error(`Timed out waiting for child PID; got: ${out}`)), 5000);
        p.stdout.on('data', chunk => {
          out += chunk.toString();
          const m = out.match(/PID:(\d+)/);
          if (m) {
            clearTimeout(timer);
            resolve(Number(m[1]));
          }
        });
        p.once('exit', code => {
          clearTimeout(timer);
          reject(new Error(`Launcher exited early (${code}) before printing child PID`));
        });
      });
      const termDone = waitExit(p, 5000);
      p.kill();
      await termDone;
      const deadline = Date.now() + 3000;
      let alive = true;
      while (Date.now() < deadline) {
        try {
          process.kill(childPid, 0);
          await new Promise(r => setTimeout(r, 50));
        } catch (err) {
          if (err?.code === 'ESRCH') { alive = false; break; }
        }
      }
      assert.equal(alive, false, `Windows Python child ${childPid} must exit after launcher termination`);
    } finally {
      if (p.exitCode === null && p.signalCode === null) {
        try { p.kill(); } catch {}
      }
      if (childPid != null) {
        try { process.kill(childPid, 'SIGKILL'); } catch {}
      }
    }
  }
});
