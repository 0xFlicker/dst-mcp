import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import fengari from 'fengari';
import {
  MapPredictorClient,
  TARGET_ALIASES,
  branchIdForPoint,
  compassDir,
  resolveFindPoiSpec,
  resolveTargetChannel,
} from '../src/map-predictor.mjs';
import { GameBridge } from '../src/bridge.mjs';
import { createNavigation, observeNavigation, retainDiverseFrontiers } from '../src/navigation.mjs';
import { createSurvivalMemory, planSurvival } from '../src/survival.mjs';
import {
  confirmedLabyrinthContact,
  guardianContact,
  labyrinthStep,
  mazeFrontiers,
  revealedMaze,
} from '../src/labyrinth.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

const brick = (x, z, web = false) => ({ x, z, terrain_type: 'BRICK', passable: true, web });
const gap = (x, z) => ({ x, z, terrain_type: 'IMPASSABLE', passable: false, web: false });
const mud = (x, z) => ({ x, z, terrain_type: 'MUD', passable: true, web: false });

function caveBaseObs(extra = {}) {
  const lantern = { prefab: 'lantern', item_id: 'lamp', count: 1, location: 'equipped', percent: 0.9 };
  return {
    lifecycle: 'in_game',
    adapter: { version: '0.28.1', capabilities: ['observed_map', 'poi_watch', 'map_lua'] },
    world: { id: 'cave-v2', shard: 'caves', day: 5, time: 0.4, phase: 'night', time_to_night: 0 },
    player: {
      x: 0, z: 0, busy: false, moving: false, in_light: true, controls_enabled: true, movement_prediction: false,
      health: { current: 150, max: 150 },
      hunger: { current: 130, max: 150 },
      sanity: { current: 150, max: 200 },
    },
    inventory: { free_slots: 8, counts: { lantern: 1 }, items: [lantern], equipped: { hands: lantern } },
    terrain: mud(0, 0),
    map_samples: [mud(0, 0)],
    fog_frontiers: [
      { x: 24, z: 0, tile: 17, terrain_type: 'MUD', terrain_class: 'mud', passable: true, approach_x: 20, approach_z: 0 },
      { x: -24, z: 0, tile: 17, terrain_type: 'MUD', terrain_class: 'mud', passable: true, approach_x: -20, approach_z: 0 },
    ],
    exploration_points: [],
    structures: [],
    targets: [],
    watched_pois: [],
    poi_watch: ['tentacle_pillar', 'toadstool_cap'],
    threats: [],
    mobs: [],
    obstacles: [],
    lights: [],
    ...extra,
  };
}

test('MapPredictorClient bounded stale-tile/revision cache avoids cache-miss thrash while respecting frontier shifts', async () => {
  let clock = 1000;
  const calls = [];
  const client = new MapPredictorClient({
    fetchImpl: async (_url, opts) => {
      calls.push(JSON.parse(opts.body));
      return {
        ok: true,
        async json() {
          return {
            shard: 'caves',
            backend: 'http',
            revealed_tiles: 20,
            predictions: {
              poi_ancient_altar: {
                channel: 'poi_ancient_altar',
                kind: 'poi',
                max_fog_prob: 0.82,
                peaks: [{ x: 200, z: 0, probability: 0.82 }],
                ranked_frontiers: [
                  {
                    x: 24, z: 0, dir: 'E', dist: 24, score: 1.2, walk_tiles: 6,
                    backtrack_risk: 0.12, branch_id: 'b:0:0', rationale: '82% peak ~200u (walk 6t); low-cost fork',
                  },
                ],
                alternative_frontiers: [
                  {
                    x: 24, z: 0, dir: 'E', dist: 24, score: 1.2, walk_tiles: 6,
                    backtrack_risk: 0.12, branch_id: 'b:0:0', rationale: '82% peak ~200u (walk 6t); low-cost fork',
                  },
                ],
              },
            },
          };
        },
      };
    },
    now: () => clock,
  });

  const worldKey = JSON.stringify(['cave-cache', 'caves']);
  const initSamples = Array.from({ length: 12 }, (_, i) => ({ x: i * 4, z: 0, tile: 17, passable: true }));
  client.observe(worldKey, { lifecycle: 'in_game', terrain: { x: 0, z: 0, tile: 17, passable: true, tile_center: { x: 2, z: 2 } }, map_samples: initSamples });

  const f0 = [{ x: 24, z: 0 }, { x: -24, z: 0 }];
  client.refreshAsync({ worldKey, shard: 'caves', player: { x: 0, z: 0 }, frontiers: f0, target: 'poi_ancient_altar' });
  await new Promise(r => setImmediate(r));
  assert.equal(client.httpHealthy, true);

  // Wilson moves 2 tiles (8u) and reveals 3 new tiles -> revision bumps & frontier nudges 2u:
  // bounded getCached MUST HIT instead of thrashing to null!
  client.observe(worldKey, {
    lifecycle: 'in_game',
    map_samples: [{ x: 52, z: 0, tile: 17, passable: true }, { x: 56, z: 0, tile: 17, passable: true }],
  });
  const fNudged = [{ x: 26, z: 1 }, { x: -24, z: 0 }];
  const warm = client.getCached(worldKey, 'poi_ancient_altar', { player: { x: 8, z: 0 }, frontiers: fNudged });
  assert.ok(warm, 'bounded tile/revision nudge with overlapping frontier must hit cache');
  assert.equal(warm.max_fog_prob, 0.82);

  // Strict mode rejects nudged key, and far player displacement (>6 tiles) invalidates bounded cache
  assert.equal(client.getCached(worldKey, 'poi_ancient_altar', { player: { x: 8, z: 0 }, frontiers: fNudged, strict: true }), null);
  assert.equal(client.getCached(worldKey, 'poi_ancient_altar', { player: { x: 80, z: 0 }, frontiers: fNudged }), null);
  // Disjoint frontiers (>6u away from all ranked_frontiers) also invalidate bounded cache
  assert.equal(client.getCached(worldKey, 'poi_ancient_altar', { player: { x: 4, z: 0 }, frontiers: [{ x: -100, z: 100 }] }), null);

  // getLastSummary exposes terse alternative frontiers for src/summary.mjs
  const summary = client.getLastSummary(worldKey);
  assert.equal(summary.backend, 'http');
  assert.equal(summary.shard, 'caves');
  assert.equal(summary.targets.poi_ancient_altar.frontiers[0].dir, 'E');
  assert.equal(summary.targets.poi_ancient_altar.frontiers[0].branch_id, 'b:0:0');
  assert.match(summary.targets.poi_ancient_altar.frontiers[0].rationale, /82% peak/);
  clock += 65_000;
  assert.equal(client.getLastSummary(worldKey), null, 'expired summary returns null');
});

test('SurvivalTasks briefly defers unguided exploration at leg boundary when CUDA :8768 is healthy and cache is cold', async () => {
  let clock = 5000;
  const bridge = new GameBridge({ clock: () => clock });
  bridge.tasks.mapPredictor.now = () => clock;
  const resolvers = [];
  bridge.tasks.mapPredictor.fetchImpl = (_url, opts) => new Promise(resolve => {
    resolvers.push({ body: JSON.parse(opts.body), resolve });
  });
  bridge.tasks.mapPredictor.httpHealthy = true; // confirmed healthy local CUDA :8768

  const samples = Array.from({ length: 12 }, (_, i) => ({ x: i * 4 - 20, z: 0, tile: 17, terrain_type: 'MUD', passable: true }));
  const obs = caveBaseObs({ map_samples: samples });
  bridge.exchange({ session: 's-warm', seq: 1, lifecycle: 'in_game', observation: obs, results: [] });

  bridge.tasks.start({ type: 'find_poi', target: 'ancient_altar' });
  // Exchange 2: cache is cold and :8768 prediction is in-flight -> waits briefly instead of dispatching unguided heuristic move
  clock += 50;
  const ex2 = bridge.exchange({ session: 's-warm', seq: 2, lifecycle: 'in_game', observation: obs, results: [] });
  assert.equal(ex2.command, null, 'must defer unguided move_to while fast :8768 prediction is in flight');
  assert.equal(resolvers.length, 1);

  // :8768 returns within 60ms favoring the WEST (-24, 0) frontier strongly
  resolvers[0].resolve({
    ok: true,
    async json() {
      return {
        shard: 'caves',
        backend: 'http',
        predictions: {
          poi_ancient_altar: {
            channel: 'poi_ancient_altar',
            kind: 'poi',
            max_fog_prob: 0.91,
            peaks: [{ x: -180, z: 0, probability: 0.91 }],
            ranked_frontiers: [
              { x: -24, z: 0, score: 1.5, walk_tiles: 6, dir: 'W', dist: 24, backtrack_risk: 0.1, branch_id: 'b:-1:0', rationale: '91% peak' },
              { x: 24, z: 0, score: 0.05, walk_tiles: 6, dir: 'E', dist: 24, backtrack_risk: 0.3, branch_id: 'b:0:0', rationale: 'weak' },
            ],
          },
        },
      };
    },
  });
  await new Promise(r => setImmediate(r));

  // Exchange 3: cache is now warm -> dispatches MapUNet-steered WEST (-20, 0) move immediately!
  clock += 60;
  const ex3 = bridge.exchange({ session: 's-warm', seq: 3, lifecycle: 'in_game', observation: obs, results: [] });
  assert.equal(ex3.command?.verb, 'move_to');
  assert.equal(ex3.command?.args?.x, -20, 'must take MapUNet-steered west frontier once warm prediction lands');

  // If :8768 stalls past 250ms on a new cold target, proceed once and do not double-wait on the next tick.
  bridge.tasks.cancel();
  bridge.exchange({ session: 's-warm', seq: 4, lifecycle: 'in_game', observation: obs, results: [{ id: ex3.command.id, status: 'cancelled' }] });
  bridge.tasks.start({ type: 'find_poi', target: 'labyrinth' });
  clock += 100;
  const exWait = bridge.exchange({ session: 's-warm', seq: 5, lifecycle: 'in_game', observation: obs, results: [] });
  assert.equal(exWait.command, null, 'defers while under 250ms budget');
  clock += 260;
  const exProceed = bridge.exchange({ session: 's-warm', seq: 6, lifecycle: 'in_game', observation: obs, results: [] });
  assert.equal(exProceed.command?.verb, 'move_to', 'proceeds cleanly once 250ms cap elapses');
});

test('100%-false BRICK Labyrinth shortcut is removed in find_poi and confirmedLabyrinthContact requires maze corridor + dropperweb', () => {
  // 1. Raw BRICK/BRICK_GLOW room (Sacred/Military/Atrium Ruins: open brick, no dropperweb, no void-bounded corridor)
  const rawBrickSamples = [];
  for (let x = -8; x <= 12; x += 4) {
    for (let z = -8; z <= 12; z += 4) {
      rawBrickSamples.push({ x, z, terrain_type: x === 0 ? 'BRICK_GLOW' : 'BRICK', passable: true, web: false });
    }
  }
  const sacredObs = caveBaseObs({
    terrain: { x: 0, z: 0, terrain_type: 'BRICK', passable: true, web: false, tile_center: { x: 0, z: 0 } },
    map_samples: rawBrickSamples,
    structures: [{ target_id: 'altar1', prefab: 'ancient_altar', x: 8, z: 0 }],
  });
  assert.equal(confirmedLabyrinthContact(sacredObs), null, 'open Sacred/Military BRICK room must NOT confirm Labyrinth');
  const navSacred = observeNavigation(createNavigation(), sacredObs);
  const memSacred = createSurvivalMemory(sacredObs, { type: 'find_poi', target: 'labyrinth' }, navSacred);
  const planSacred = planSurvival(sacredObs, { type: 'find_poi', target: 'labyrinth' }, memSacred);
  assert.notEqual(planSacred.status, 'succeeded', 'find_poi("labyrinth") must NOT falsely succeed on raw BRICK turf');

  // 2. Confirmed Labyrinth contact: void-bounded 8u brick corridor + dropperweb
  const corridorSamples = [];
  for (let x = 2; x <= 26; x += 4) {
    corridorSamples.push(brick(x, 2, false), brick(x, 6, false), gap(x, -2), gap(x, 10));
  }
  const labObs = caveBaseObs({
    player: { ...caveBaseObs().player, x: 4, z: 4 },
    terrain: brick(4, 4, false),
    map_samples: corridorSamples,
    structures: [{ target_id: 'dw1', prefab: 'dropperweb', x: 14, z: 4 }],
  });
  const contact = confirmedLabyrinthContact(labObs);
  assert.ok(contact?.confirmed, 'void-bounded brick corridor + dropperweb must confirm Labyrinth');
  assert.equal(contact.source, 'corridor_dropperweb');
  assert.equal(contact.ready_for_labyrinth_task, true);

  const navLab = observeNavigation(createNavigation(), labObs);
  const memLab = createSurvivalMemory(labObs, { type: 'find_poi', target: 'labyrinth' }, navLab);
  const planLab = planSurvival(labObs, { type: 'find_poi', target: 'labyrinth' }, memLab);
  assert.equal(planLab.status, 'succeeded');
  assert.equal(planLab.labyrinth_contact?.confirmed, true);
  assert.deepEqual(planLab.next_goal_hint, { type: 'labyrinth' });
});

test('ui_map_oracle.lua rejects raw BRICK Labyrinth shortcut and exposes biome_pig_village + Ruins sub-biomes', () => {
  const luaSrc = readFileSync(new URL('../mod/scripts/dst_mcp/ui_map_oracle.lua', import.meta.url), 'utf8');
  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    lua.lua_pushstring(state, to_luastring(luaSrc));
    lua.lua_setglobal(state, to_luastring('UI_ORACLE_SRC'));
    const checkScript = `
      local mo_mod = assert(load(UI_ORACLE_SRC, "@ui_map_oracle.lua"))()
      local shard = "caves"
      local player = { IsValid = function() return true end, Transform = { GetWorldPosition = function() return 0, 0, 0 end } }
      local mo = mo_mod.new(_G, {
        now = function() return 10 end,
        get_shard = function() return shard end,
        pref_get = function() return nil end,
        pref_set = function() end,
        map_unet_status = function() return { revealed_tiles = 20, running = false } end,
        map_unet_accept = function() end,
      })

      -- 1. Surface catalog exposes biome_pig_village
      shard = "surface"
      assert(mo.set_selected_target("biome_pig_village") == true, "biome_pig_village must be selectable in surface catalog")

      -- 2. Caves catalog exposes all Ruins sub-biomes and blue mushtree
      shard = "caves"
      for _, ch in ipairs({"biome_ruins_sacred", "biome_ruins_military", "biome_ruins_wilds", "biome_ruins_village", "biome_blue_mushtree", "biome_labyrinth"}) do
        assert(mo.set_selected_target(ch) == true, ch .. " must be selectable in caves catalog")
      end

      -- 3. Raw BRICK/BRICK_GLOW without dropperweb+void must NOT mark biome_labyrinth witnessed
      mo.set_selected_target("biome_labyrinth")
      mo.ingest_local_survey("w-lab", "caves",
        { terrain_type = "BRICK_GLOW", passable = true, x = 0, z = 0 },
        { { terrain_type = "BRICK", passable = true, x = 4, z = 0 } },
        {}, { { prefab = "ancient_altar", x = 8, z = 0 } }, {}, {}, player, {}, {})
      assert(mo.get_state().witnessed == nil, "raw BRICK must NOT falsely witness biome_labyrinth in HUD")

      -- 4. dropperweb beside void-bounded BRICK DOES mark biome_labyrinth witnessed
      mo.ingest_local_survey("w-lab", "caves",
        { terrain_type = "BRICK", passable = true, x = 0, z = 0 },
        { { terrain_type = "BRICK", passable = true, x = 4, z = 0 }, { terrain_type = "IMPASSABLE", passable = false, x = 4, z = 8 } },
        {}, { { prefab = "dropperweb", x = 6, z = 0 } }, {}, {}, player, {}, {})
      assert(mo.get_state().witnessed ~= nil, "dropperweb + void-bounded BRICK must witness biome_labyrinth in HUD")
    `;
    const status = lauxlib.luaL_dostring(state, to_luastring(checkScript));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
  } finally {
    lua.lua_close(state);
  }
});

test('newly exposed MapUNet v2 channels resolve cleanly via TARGET_ALIASES, resolveFindPoiSpec, and Lua alias remapping', async () => {
  assert.equal(resolveTargetChannel('surface', 'pig village'), 'biome_pig_village');
  assert.equal(resolveFindPoiSpec('surface', 'pig_village')?.channel, 'biome_pig_village');
  assert.equal(TARGET_ALIASES.surface['pig village'], 'biome_pig_village');

  for (const [alias, expected] of [
    ['ruins sacred', 'biome_ruins_sacred'],
    ['ruins military', 'biome_ruins_military'],
    ['ruins wilds', 'biome_ruins_wilds'],
    ['ruins village', 'biome_ruins_village'],
    ['blue mushtree', 'biome_blue_mushtree'],
    ['blue_mushroom', 'biome_blue_mushtree'],
  ]) {
    assert.equal(resolveTargetChannel('caves', alias), expected, `alias ${alias}`);
    assert.equal(resolveFindPoiSpec('caves', alias)?.channel, expected, `find_poi ${alias}`);
  }

  // Verify alias remapping when falling back to Lua MobileUNet (which only knows canonical channel names)
  const sentTargets = [];
  const client = new MapPredictorClient({
    fetchImpl: async () => { throw new Error('ECONNREFUSED'); },
    luaPredictFn: async req => {
      sentTargets.push(req.targets);
      return {
        shard: req.shard,
        predictions: Object.fromEntries(req.targets.map(t => [t, { channel: t, kind: 'biome', max_fog_prob: 0.65, peaks: [], ranked_frontiers: [] }])),
      };
    },
  });
  const res = await client.predict({
    worldKey: JSON.stringify(['w-alias', 'surface']),
    shard: 'surface',
    player: { x: 0, z: 0 },
    targets: ['pig village'],
  });
  assert.deepEqual(sentTargets, [['biome_pig_village']]);
  assert.equal(res.backend, 'lua');
  assert.equal(res.predictions['pig village']?.channel, 'biome_pig_village');
});

test('retainDiverseFrontiers and observeNavigation preserve early untested side forks past the 512 frontier cap', () => {
  // Build 600 frontiers: early untested side fork at (-200, 200), then 599 dense frontiers along east corridor
  const all = [
    { x: -200, z: 200, anchor: 1 },
    ...Array.from({ length: 599 }, (_, i) => ({ x: 100 + (i % 40) * 2, z: Math.floor(i / 40) * 2, anchor: 2 })),
  ];
  const kept = retainDiverseFrontiers(all, 512, 32);
  assert.equal(kept.length, 512);
  assert.ok(kept.some(f => f.x === -200 && f.z === 200), 'early untested side fork must not be FIFO-evicted');

  // Also test compassDir and branchIdForPoint conventions
  assert.equal(compassDir({ x: 0, z: 0 }, { x: 20, z: 0 }), 'E');
  assert.equal(compassDir({ x: 0, z: 0 }, { x: 0, z: 20 }), 'N');
  assert.equal(compassDir({ x: 0, z: 0 }, { x: -20, z: -20 }), 'SW');
  assert.equal(branchIdForPoint(100, -50), 'b:1:-1');
});

test('labyrinth supports smooth mud-threshold entry, AG-peak tie-breaking, and kill-run guardian_sighted handoff', () => {
  // 1. Mud-threshold entry into confirmed Labyrinth brick
  const map_samples = [mud(0, 0), mud(-2, 4)];
  for (let x = 2; x <= 26; x += 4) {
    map_samples.push(brick(x, 2, false), brick(x, 6, false), gap(x, -2), gap(x, 10));
  }
  const thresholdObs = caveBaseObs({
    player: { ...caveBaseObs().player, x: -2, z: 4 },
    terrain: mud(-2, 4),
    map_samples,
  });
  const entryStep = labyrinthStep(thresholdObs, { type: 'labyrinth' });
  assert.equal(entryStep.status, 'running');
  assert.equal(entryStep.command?.verb, 'move_to');
  assert.equal(entryStep.command?.args?.avoid_webs, true);
  assert.equal(entryStep.command?.args?.x, 2, 'must step smoothly from dry threshold mud onto entrance brick');

  // 2. Optional UNet AG-peak tie-breaker on symmetric deep-maze fork (only when no local clues exist)
  const forkObs = caveBaseObs({
    player: { ...caveBaseObs().player, x: 12, z: 4 },
    terrain: brick(12, 4, false),
    map_samples: [],
  });
  for (let x = -6; x <= 30; x += 4) {
    forkObs.map_samples.push(brick(x, 2, false), brick(x, 6, false), gap(x, -2), gap(x, 10));
  }
  const grid = revealedMaze(forkObs);
  const eastBiased = mazeFrontiers(grid, forkObs, { peaks: [{ x: 200, z: 4, probability: 0.7 }] });
  const westBiased = mazeFrontiers(grid, forkObs, { peaks: [{ x: -200, z: 4, probability: 0.7 }] });
  assert.ok(eastBiased[0].x > 12, 'AG peak east should break symmetric fork tie eastward');
  assert.ok(westBiased[0].x < 12, 'AG peak west should break symmetric fork tie westward');

  // 3. Guardian sighting metadata & kill-run handoff (on_guardian: 'handoff') vs default paired-save stop
  const agMob = { prefab: 'minotaur', target_id: 'ag-1', dead: false, guardian_approach: true, x: 30, z: 4 };
  const agObs = { ...forkObs, mobs: [agMob] };
  const contact = guardianContact(agObs);
  assert.deepEqual(contact, { sighted: true, on_approach: true, target_id: 'ag-1', x: 30, z: 4, distance: 18 });

  const defaultPlan = planSurvival(agObs, { type: 'labyrinth' });
  assert.equal(defaultPlan.status, 'blocked');
  assert.equal(defaultPlan.guardian_sighted?.target_id, 'ag-1');
  assert.equal(defaultPlan.handoff_ready, true);

  const handoffPlan = planSurvival(agObs, { type: 'labyrinth', on_guardian: 'handoff' });
  assert.equal(handoffPlan.status, 'succeeded');
  assert.equal(handoffPlan.guardian_sighted?.target_id, 'ag-1');
  assert.equal(handoffPlan.handoff_ready, true);

  // 4. End-to-end SurvivalTasks kill-run handoff finishes with status='succeeded' + guardian_sighted
  const bridge = new GameBridge();
  bridge.exchange({ session: 's-ag', seq: 1, lifecycle: 'in_game', observation: forkObs, results: [] });
  const started = bridge.tasks.start({ type: 'labyrinth', on_guardian: 'handoff' });
  bridge.exchange({ session: 's-ag', seq: 2, lifecycle: 'in_game', observation: forkObs, results: [] });
  bridge.exchange({ session: 's-ag', seq: 3, lifecycle: 'in_game', observation: agObs, results: [] });
  const finalTask = bridge.tasks.status(started.id);
  assert.equal(finalTask.status, 'succeeded');
  assert.equal(finalTask.guardian_sighted?.target_id, 'ag-1');
  assert.equal(finalTask.guardian_sighted?.on_approach, true);
});
