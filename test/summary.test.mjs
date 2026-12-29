import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import { compassDir, expandRecipeIngredients, summarizeSnapshot } from '../src/summary.mjs';

function makeDenseObservation() {
  const mapSamples = [];
  for (let i = 0; i < 400; i++) {
    const angle = (i % 16) * (Math.PI / 8);
    const r = 4 + Math.floor(i / 16) * 2;
    const x = Math.round(Math.cos(angle) * r * 10) / 10;
    const z = Math.round(Math.sin(angle) * r * 10) / 10;
    const terrain_type = i % 50 === 0 ? 'ROCKY' : i % 37 === 0 ? 'FOREST' : i % 61 === 0 ? 'SAVANNA' : 'GRASS';
    mapSamples.push({ x, z, tile: 6, terrain_type, terrain_class: terrain_type.toLowerCase(), road: i % 20 === 0, passable: true, overhang: false, web: false });
  }
  const recipes = {};
  for (const [name, ingredients] of [
    ['torch', [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }]],
    ['rope', [{ prefab: 'cutgrass', amount: 3 }]],
    ['boards', [{ prefab: 'log', amount: 4 }]],
    ['cutstone', [{ prefab: 'rocks', amount: 3 }]],
    ['transistor', [{ prefab: 'goldnugget', amount: 2 }, { prefab: 'cutstone', amount: 1 }]],
    ['researchlab2', [{ prefab: 'boards', amount: 4 }, { prefab: 'cutstone', amount: 2 }, { prefab: 'transistor', amount: 2 }]],
    ['footballhat', [{ prefab: 'pigskin', amount: 1 }, { prefab: 'rope', amount: 1 }]],
    ['hambat', [{ prefab: 'pigskin', amount: 1 }, { prefab: 'twigs', amount: 2 }, { prefab: 'meat', amount: 2 }]],
    ['lantern', [{ prefab: 'lightbulb', amount: 2 }, { prefab: 'twigs', amount: 3 }, { prefab: 'rope', amount: 2 }]],
    ['axe', [{ prefab: 'twigs', amount: 1 }, { prefab: 'flint', amount: 1 }]],
    ['pickaxe', [{ prefab: 'twigs', amount: 2 }, { prefab: 'flint', amount: 2 }]],
    ['shovel', [{ prefab: 'twigs', amount: 2 }, { prefab: 'flint', amount: 2 }]],
    ['hammer', [{ prefab: 'twigs', amount: 3 }, { prefab: 'rocks', amount: 3 }, { prefab: 'cutgrass', amount: 6 }]],
    ['spear', [{ prefab: 'twigs', amount: 2 }, { prefab: 'rope', amount: 1 }, { prefab: 'flint', amount: 1 }]],
  ]) {
    recipes[name] = {
      name, product: name, known: true, needs_prototyper: name === 'researchlab2', can_build: name === 'torch',
      structure: name === 'researchlab2', buffered: false, supported: true, technology: { SCIENCE: 1 }, amount: 1,
      ingredients,
    };
  }
  return {
    lifecycle: 'in_game',
    world: { id: 'world-dense-1', shard: 'surface', server_name: 'SECRET_SERVER_NAME', day: 2, phase: 'dusk', season: 'autumn', time_to_night: 42 },
    player: {
      prefab: 'wilson', name: 'SECRET_PLAYER_NAME', x: 0, z: 0,
      health: { current: 138, percent: 0.92 }, hunger: { current: 112, max: 150, percent: 0.75 }, sanity: { current: 165, percent: 0.825 },
      in_light: true, moving: false, busy: false, working: false, attacking: false, controls_enabled: true, movement_prediction: false,
    },
    inventory: {
      free_slots: 7, main_free_slots: 4, full: false,
      counts: { twigs: 12, cutgrass: 18, flint: 4, rocks: 6, goldnugget: 3, pigskin: 2, torch: 1, lantern: 1, hambat: 1, footballhat: 1, backpack: 1, meat: 0 },
      equipped: {
        head: { item_id: '501', prefab: 'footballhat', percent: 0.88, location: 'equipped' },
        body: { item_id: '502', prefab: 'backpack', percent: 1, location: 'equipped' },
        hands: { item_id: '503', prefab: 'hambat', perish_percent: 0.82, weapon_damage: 54.2, location: 'equipped' },
      },
      items: [
        { item_id: '504', prefab: 'torch', percent: 0.75, location: 'inventory', count: 1 },
        { item_id: '505', prefab: 'lantern', percent: 0.64, location: 'backpack', count: 1 },
        { item_id: '506', prefab: 'pigskin', location: 'backpack', count: 2 },
        { item_id: '507', prefab: 'goldnugget', location: 'inventory', count: 3 },
      ],
      beard: {
        slots: 2, free_slots: 1,
        counts: { meat: 4, smallmeat: 0 },
        items: [{ item_id: '601', prefab: 'meat', count: 4 }],
      },
    },
    lights: [{ target_id: '701', prefab: 'campfire', x: 3, z: 0, radius: 5.2 }],
    terrain: { x: 0, z: 0, tile: 6, terrain_type: 'GRASS', terrain_class: 'grassland', road: true, passable: true },
    map_samples: mapSamples,
    fog_frontiers: Array.from({ length: 24 }, (_, i) => ({ x: 30 + i, z: i, heading_x: 1, heading_z: 0 })),
    exploration_points: Array.from({ length: 8 }, (_, i) => ({ x: Math.cos(i) * 12, z: Math.sin(i) * 12, passable: true })),
    obstacles: Array.from({ length: 15 }, (_, i) => ({ target_id: String(800 + i), prefab: 'evergreen', x: 5 + i, z: 2, clearance: 1 })),
    targets: [
      { target_id: '1001', prefab: 'rock2', action: 'MINE', products: ['rocks', 'flint', 'goldnugget'], x: 10, z: 0, distance: 10 },
      { target_id: '1002', prefab: 'pighouse', action: 'HAMMER', products: ['pigskin', 'boards', 'cutstone'], x: 0, z: 14, distance: 14 },
      { target_id: '1003', prefab: 'pighead', action: 'HAMMER', products: ['pigskin', 'twigs'], x: -8, z: 8, distance: 11.3 },
      { target_id: '1004', prefab: 'goldnugget', action: 'PICKUP', product: 'goldnugget', x: 4, z: 4, distance: 5.7 },
      { target_id: '1005', prefab: 'evergreen', action: 'CHOP', products: ['log'], x: 0, z: -12, distance: 12 },
      { target_id: '1006', prefab: 'flower_cave_triple', action: 'PICK', product: 'lightbulb', x: -16, z: 0, distance: 16 },
      { target_id: '1007', prefab: 'ruins_statue_head', action: 'MINE', products: ['thulecite'], x: 18, z: -18, distance: 25.5 },
    ],
    structures: [
      { target_id: '2001', prefab: 'wormhole', x: -20, z: -20, distance: 28.3, travel_available: true },
      { target_id: '2002', prefab: 'cave_entrance_open', x: 0, z: -18, distance: 18, travel_available: true },
      { target_id: '2003', prefab: 'researchlab', x: 2, z: -2, distance: 2.8 },
      { target_id: '2004', prefab: 'minotaurchest', x: 6, z: 0, distance: 6, opened: false },
    ],
    watched_pois: [
      { target_id: '2005', prefab: 'statueglommer', x: 15, z: 15, distance: 21.2, map_visible: true },
    ],
    mobs: [
      { target_id: '3001', prefab: 'beefalo', x: 12, z: -12, distance: 17, attackable: true, dead: false },
      { target_id: '3002', prefab: 'spider', x: -5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true, dead: false },
    ],
    threats: [
      { target_id: '3002', prefab: 'spider', x: -5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true, dead: false },
    ],
    recipes,
  };
}

test('compassDir maps DST world deltas (+x East, +z North) cleanly', () => {
  assert.equal(compassDir(0.1, 0.1), 'here');
  assert.equal(compassDir(10, 0), 'E');
  assert.equal(compassDir(10, 10), 'NE');
  assert.equal(compassDir(0, 10), 'N');
  assert.equal(compassDir(-10, 10), 'NW');
  assert.equal(compassDir(-10, 0), 'W');
  assert.equal(compassDir(-10, -10), 'SW');
  assert.equal(compassDir(0, -10), 'S');
  assert.equal(compassDir(10, -10), 'SE');
});

test('expandRecipeIngredients expands live recipes and static fallbacks without cycles', () => {
  const obsRecipes = {
    researchlab2: { ingredients: [{ prefab: 'boards', amount: 4 }, { prefab: 'cutstone', amount: 2 }, { prefab: 'transistor', amount: 2 }] },
    boards: { ingredients: [{ prefab: 'log', amount: 4 }] },
    cutstone: { ingredients: [{ prefab: 'rocks', amount: 3 }] },
    transistor: { ingredients: [{ prefab: 'goldnugget', amount: 2 }, { prefab: 'cutstone', amount: 1 }] },
    loop_a: { ingredients: [{ prefab: 'loop_b', amount: 1 }] },
    loop_b: { ingredients: [{ prefab: 'loop_a', amount: 1 }] },
  };
  const expanded = expandRecipeIngredients(['researchlab2', 'molehat', 'loop_a'], obsRecipes);
  for (const needed of ['boards', 'cutstone', 'transistor', 'log', 'rocks', 'goldnugget', 'mole', 'wormlight']) {
    assert.ok(expanded.includes(needed), `expected ${needed} in expanded ingredients`);
  }
});

test('terse MCP summary shrinks a ~50KB observation to <4KB, strips private names, and surfaces matches/threats/POIs/biomes/guidance', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'summary-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const obs = makeDenseObservation();
    const rawBytes = Buffer.byteLength(JSON.stringify(obs));
    assert.ok(rawBytes > 40_000, `fixture should be realistic (~50KB), got ${rawBytes}`);
    bridge.exchange({ session: 's-sum', seq: 1, lifecycle: 'in_game', observation: obs, results: [] });

    // Set interests via dst_set_interests: recipe expands into goldnugget/log/rocks, plus meat & thulecite & custom non-default POI
    const interestRes = await client.callTool({
      name: 'dst_set_interests',
      arguments: { action: 'set', items: ['meat', 'thulecite'], pois: ['ancient_altar', 'mandrake_planted'], recipes: ['researchlab2'] },
    });
    assert.equal(interestRes.isError, undefined);
    assert.ok(interestRes.structuredContent.expanded_items.includes('goldnugget'));
    assert.ok(interestRes.structuredContent.expanded_items.includes('log'));
    assert.ok(interestRes.structuredContent.expanded_items.includes('meat'));
    assert.ok(interestRes.structuredContent.synced_poi_watch.includes('mandrake_planted'));
    assert.ok(interestRes.structuredContent.synced_poi_watch.includes('ancient_altar'));
    assert.ok(interestRes.structuredContent.active_poi_watch.includes('mandrake_planted'));

    // Next exchange delivers interest-synced poi_watch to Lua
    const reply = bridge.exchange({ session: 's-sum', seq: 2, lifecycle: 'in_game', observation: obs, results: [] });
    assert.ok(reply.poi_watch.includes('mandrake_planted'));

    // Populate a cached MapUNet prediction to verify graceful map_guidance readout
    const wk = bridge.tasks.navigationKey;
    bridge.tasks.mapPredictor.cache.set(`${wk}|poi_pigking`, {
      key: 'k', at: Date.now(),
      prediction: {
        max_fog_prob: 0.84,
        ranked_frontiers: [{ x: 40, z: 0, score: 0.91, walk_tiles: 14, backtrack_risk: 0.1, branch_id: 'b1', rationale: 'high mass' }],
      },
    });

    // Default dst_observe returns terse summary (~2-4 KB)
    const terseCall = await client.callTool({ name: 'dst_observe', arguments: {} });
    const terse = terseCall.structuredContent;
    const terseText = JSON.stringify(terse);
    const terseBytes = Buffer.byteLength(terseText);
    assert.equal(terse.summary, true);
    assert.ok(terseBytes < 4500, `expected terse summary <4.5KB, got ${terseBytes} bytes`);
    assert.ok(!terseText.includes('SECRET_PLAYER_NAME'), 'must never expose player display name');
    assert.ok(!terseText.includes('SECRET_SERVER_NAME'), 'must never expose server name');

    // Check vitals, gear, light, backpack & beard
    assert.equal(terse.vitals.day, 2);
    assert.equal(terse.vitals.hp, 138);
    assert.equal(terse.gear.head.prefab, 'footballhat');
    assert.equal(terse.gear.hands.dmg, 54.2);
    assert.equal(terse.inv.backpack.pigskin, 2);
    assert.equal(terse.inv.beard.counts.meat, 4);
    assert.equal(terse.light.carried.length, 2);
    assert.equal(terse.light.ground[0].prefab, 'campfire');

    // Check matching ground items + harvestable/workable yield sources
    const byId = Object.fromEntries(terse.matches.map(m => [m.id, m]));
    assert.deepEqual(byId['1004'].yields, ['goldnugget']);
    assert.equal(byId['1004'].dir, 'NE');
    assert.ok(byId['1001'].yields.includes('goldnugget'));
    assert.equal(byId['1001'].dir, 'E');
    assert.ok(byId['1002'].yields.includes('boards') && byId['1002'].yields.includes('cutstone'));
    assert.ok(byId['1005'].yields.includes('log'));
    assert.ok(byId['1007'].yields.includes('thulecite'));
    assert.ok(byId['3001'].yields.includes('meat'), 'beefalo mob should match meat interest');

    // Check threats, POIs, biomes, map_guidance, watched recipes
    assert.equal(terse.threats[0].prefab, 'spider');
    assert.equal(terse.threats[0].state, 'targeting');
    assert.equal(terse.threats[0].dir, 'W');
    assert.ok(terse.pois.some(p => p.prefab === 'wormhole' && p.travel === true));
    assert.ok(terse.pois.some(p => p.prefab === 'cave_entrance_open'));
    assert.ok(terse.pois.some(p => p.prefab === 'statueglommer'));
    assert.ok(terse.pois.some(p => p.prefab === 'minotaurchest'));
    assert.equal(terse.biomes.current, 'GRASS');
    assert.ok(terse.biomes.nearby.some(bi => bi.biome === 'ROCKY'));
    assert.equal(terse.map_guidance.target, 'poi_pigking');
    assert.equal(terse.map_guidance.frontiers[0].branch_id, 'b1');
    assert.equal(terse.recipes[0].recipe, 'researchlab2');

    // Explicit raw: true returns full raw snapshot
    const rawCall = await client.callTool({ name: 'dst_observe', arguments: { raw: true } });
    assert.equal(rawCall.structuredContent.summary, undefined);
    assert.equal(rawCall.structuredContent.observation.map_samples.length, 400);

    // raw_logs: N includes recent non-observation trace tail
    const withLogs = await client.callTool({ name: 'dst_observe', arguments: { raw_logs: 5 } });
    assert.ok(Array.isArray(withLogs.structuredContent.raw_logs) && withLogs.structuredContent.raw_logs.length >= 1);
    assert.ok(withLogs.structuredContent.raw_logs.every(r => r.event !== 'observation'));

    // Removing/resetting interests cleans up only interest-synced POIs without disturbing defaults
    await client.callTool({ name: 'dst_set_interests', arguments: { action: 'remove', pois: ['mandrake_planted'] } });
    assert.equal(bridge.activePoiWatch('surface').includes('mandrake_planted'), false);
    assert.equal(bridge.activePoiWatch('surface').includes('statueglommer'), true);
    const reset = await client.callTool({ name: 'dst_set_interests', arguments: { action: 'reset' } });
    assert.deepEqual(reset.structuredContent.items, []);
    assert.deepEqual(reset.structuredContent.pois, []);
    assert.deepEqual(reset.structuredContent.recipes, []);
  } finally {
    await client.close();
    await server.close();
  }
});

test('summarizeSnapshot gracefully prefers mapPredictor.getLastSummary() and forwards task AG/labyrinth signals', () => {
  const bridge = new GameBridge();
  bridge.exchange({
    session: 's-map', seq: 1, lifecycle: 'in_game', results: [],
    observation: {
      lifecycle: 'in_game',
      world: { id: 'w-g', shard: 'caves', day: 5, phase: 'night' },
      player: { x: 0, z: 0, health: { current: 150 }, hunger: { current: 100 }, sanity: { current: 100 } },
    },
  });
  let receivedWorldKey = null;
  bridge.tasks.mapPredictor.getLastSummary = worldKey => {
    receivedWorldKey = worldKey;
    return {
      world_key: worldKey,
      shard: 'caves',
      backend: 'http',
      at: Date.now(),
      revealed_tiles: 420,
      targets: {
        labyrinth: {
          channel: 'biome_labyrinth',
          kind: 'biome',
          max_fog_prob: 0.92,
          top_peak: { x: 80, z: 120, prob: 0.92, dir: 'NE', dist: 144.2 },
          frontiers: [{ x: 24, z: 32, dir: 'NE', dist: 40, score: 0.9, walk_tiles: 12, backtrack_risk: 0.1, branch_id: 1, rationale: 'shortest' }],
        },
      },
    };
  };
  const snap = {
    ...bridge.snapshot(),
    active_task: {
      id: 'task-9',
      goal: { type: 'labyrinth' },
      status: 'succeeded',
      reason: 'guardian_sighted',
      guardian_sighted: { sighted: true, on_approach: true, target_id: '777', x: 10, z: 12, distance: 15.6 },
      labyrinth_contact: { confirmed: true, source: 'brick', x: 4, z: 4, ready_for_labyrinth_task: true },
    },
  };
  const sum = summarizeSnapshot(bridge, snap);
  assert.ok(receivedWorldKey, 'getLastSummary should receive active worldKey');
  assert.equal(sum.map_guidance.backend, 'http');
  assert.equal(sum.map_guidance.targets.labyrinth.max_fog_prob, 0.92);
  assert.equal(sum.map_guidance.targets.labyrinth.frontiers[0].branch_id, 1);
  assert.equal(sum.active_task.guardian_sighted.target_id, '777');
  assert.equal(sum.active_task.labyrinth_contact.ready_for_labyrinth_task, true);
});
