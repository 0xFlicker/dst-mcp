import assert from 'node:assert/strict';
import { test } from 'node:test';
import { caveSearchInterest } from '../src/cave-forage.mjs';
import { createNavigation, observeNavigation, searchSector } from '../src/navigation.mjs';
import { createSurvivalMemory, planSurvival, recordSurvivalResult } from '../src/survival.mjs';

const goal = { type: 'scout', prefab: 'dropperweb' };
const land = (x, z, terrain_type) => ({ x, z, terrain_type, passable: true, road: false });

// Keep supplies fixed to compare route choices independently of arrival,
// resource pickups, pursuit, and lamp maintenance in the original observations.
function view(terrain, fog_frontiers, map_samples = [], structures = []) {
  const lamp = { prefab: 'lantern', item_id: 'lamp', percent: 0.9, location: 'equipped', count: 1 };
  return {
    lifecycle: 'in_game', world: { shard: 'caves', day: 6, phase: 'day' },
    player: { x: terrain.x, z: terrain.z, health: { current: 150 }, hunger: { current: 150, max: 150 },
      in_light: true, busy: false, controls_enabled: true },
    inventory: { items: [lamp], counts: { lantern: 1, lightbulb: 20 }, equipped: { hands: lamp } },
    terrain, fog_frontiers, map_samples, structures, targets: [], threats: [], recipes: {},
  };
}

function scout(terrain, fog_frontiers, map_samples, structures, searched = []) {
  const observation = view(terrain, fog_frontiers, map_samples, structures);
  const navigation = observeNavigation({ ...createNavigation(), searched }, observation);
  return planSurvival(observation, goal, createSurvivalMemory(observation, goal, navigation));
}

test('only a witnessed movement stall backs the survey off a cave rim', () => {
  const search = { type: 'scout', prefab: 'lichen' };
  const far = land(22, -7, 'MUD');
  const rim = { ...land(0, 0, 'IMPASSABLE'), overhang: true };
  const state = view(rim, [{ ...far, native_route: true }]);
  state.mud_landings = [far];
  state.exploration_points = [{ ...land(0, 12, 'MUD'), overhang: true },
    { ...land(-14, 0, 'MUD'), web: true }, land(-8, -8, 'FUNGUSGREEN')];
  const memory = createSurvivalMemory(state, search, observeNavigation(createNavigation(), state));
  const click = { verb: 'move_to', args: { x: 14, z: 0, native_route: true } };
  const pause = 'Movement stalled without 0.25 units of displacement; choose another destination';
  for (const [status, error] of [['cancelled', pause], ['failed', 'Player is busy; wait for the current animation'],
    ['failed', 'Emergency light restoration is still in progress'], ['failed', 'Destination is webbed ground']]) {
    const next = recordSurvivalResult(memory, { ...click, status, error }, state);
    assert.deepEqual(planSurvival(state, search, next).command.args, { x: 22, z: -7, native_route: true });
  }
  const failed = recordSurvivalResult(memory, { ...click, status: 'failed', error: pause }, state);
  assert.deepEqual(planSurvival(state, search, failed).command.args, { x: -8, z: -8 });
  const bank = view(land(-8, -8, 'FUNGUSGREEN'), []);
  bank.mud_landings = [far, land(-8, 18, 'MUD')];
  assert.deepEqual(planSurvival(bank, search, failed).command.args, { x: -8, z: 18, native_route: true });
  bank.player.z = -23;
  bank.mud_landings = [far];
  assert.deepEqual(planSurvival(bank, search, failed).command.args, { x: 22, z: -7, native_route: true });
});

test('a brief banana tree sighting favors nearby mud in the Wilds direction until visited', () => {
  const tree = { x: 6, z: -29, prefab: 'cave_banana_tree', action: 'PICK', target_id: 'tree',
    product: 'cave_banana', approach: { reachable: false, reason: 'blocked' } };
  const south = land(0, -24, 'MUD'), west = land(-24, 0, 'MUD');
  const state = view(land(0, 0, 'MUD'), [west, south]);
  state.targets = [tree];
  const navigation = observeNavigation(createNavigation(), state);
  const search = { type: 'scout', prefab: 'lichen' };
  const rank = () => caveSearchInterest(state, navigation, search.prefab);
  assert.ok(rank()(south) > rank()(west));
  state.targets = [];
  const step = planSurvival(state, search, createSurvivalMemory(state, search, navigation));
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: 0, z: -24 } });
  navigation.nodes.push(south);
  assert.equal(rank()(south), rank()(west));
  navigation.nodes.pop();
  navigation.resources[0].prefab = 'cave_banana';
  assert.equal(rank()(south), rank()(west), 'A dropped banana does not identify a grove');
});

test('a distant lichen search competes with newly revealed mud after another outing', () => {
  const search = { type: 'scout', prefab: 'lichen' };
  const old = land(-24, 0, 'FUNGUSGREEN');
  let navigation = observeNavigation(createNavigation(), view(land(0, 0, 'FUNGUSGREEN'), [old]));
  const held = { need: search.prefab, kind: 'frontier', x: old.x, z: old.z, anchor: navigation.last };
  navigation.destinations = [held];
  for (let x = 4; x < 40; x += 4) navigation = observeNavigation(navigation, view(land(x, 0, 'ROCKY'), []));
  const fresh = land(64, 0, 'MUD');
  const observation = view(land(40, 0, 'MUD'), [fresh]);
  navigation = observeNavigation(navigation, observation);
  const memory = createSurvivalMemory(observation, search, navigation);
  const step = planSurvival(observation, search, memory);
  assert.deepEqual(step.command.args, { x: fresh.x, z: fresh.z });
  assert.equal(step.exploration.returning, false);
  memory.failed_moves.push(fresh);
  const fallback = planSurvival(observation, search, memory);
  assert.equal(fallback.exploration.returning, true);
  assert.equal(fallback.exploration.destination.x, old.x);
  assert.equal(fallback.command.args.x, 0, 'Route to the witnessed lookout, never click a remote fog hint.');
});

test('a fresh staircase prompts the lichen scout to reassess a moving fog edge', () => {
  const search = { type: 'scout', prefab: 'lichen' };
  const towardStairs = land(22, 0, 'SINKHOLE'), onward = land(-24, 0, 'FUNGUSGREEN');
  const observation = view(land(0, 0, 'FUNGUSGREEN'), [towardStairs, onward]);
  const navigation = observeNavigation(createNavigation(), observation);
  navigation.destinations = [{ need: search.prefab, kind: 'frontier', x: 22, z: 0, anchor: navigation.last }];
  const memory = createSurvivalMemory(observation, search, navigation);
  assert.equal(planSurvival(observation, search, memory).command.args.x, towardStairs.x);
  observation.structures = [{ prefab: 'cave_exit', x: 30, z: 4 }];
  assert.equal(planSurvival(observation, search, memory).command.args.x, onward.x);
  observation.obstacles = [{ x: -10, z: 0, clearance: 2 }];
  assert.equal(planSurvival(observation, search, memory).command.args.x, towardStairs.x);
});

test('pod scouting on mud passes local lichen and still takes a witnessed crossing', () => {
  const search = { type: 'scout', prefab: 'monkeybarrel' };
  const landing = { x: -13, z: 0 };
  const plant = { prefab: 'lichen', x: -15, z: 0, route_landing: landing };
  const observation = view(land(0, 0, 'MUD'), [land(24, 0, 'MUD')], [], [plant]);
  const navigation = observeNavigation(createNavigation(), observation);
  const memory = createSurvivalMemory(observation, search, navigation);
  for (const reason of ['clear', 'collider', 'webbed ground']) {
    plant.approach = { reachable: reason === 'clear', reason };
    const step = planSurvival(observation, search, memory);
    assert.deepEqual(step.command.args, { x: 24, z: 0 });
    assert.equal(step.exploration.destination.kind, 'frontier');
  }
  plant.approach = { reachable: false, reason: 'blocked' };
  assert.deepEqual(planSurvival(observation, search, memory).command.args, { ...landing, native_route: true });
  memory.failed_moves.push(landing);
  assert.deepEqual(planSurvival(observation, search, memory).command.args, { x: 24, z: 0 });
});

test('a pod scout follows a fresh rocky crossing and can still return when the exit closes', () => {
  for (const dir of [-1, 1]) {
    const search = { type:'scout', prefab:'monkeybarrel' };
    const landing = { x:-18*dir, z:12 };
    const plant = { prefab:'lichen', x:-22*dir, z:12, route_landing:landing };
    const forward = { ...land(22*dir, 0, 'ROCKY'), heading_x:dir, heading_z:0 };
    const back = { ...land(-22*dir, 0, 'MUD'), heading_x:-dir, heading_z:0 };
    const state = view(land(0, 0, 'ROCKY'), [back,forward], [], [plant]);
    let nav = createNavigation();
    for (let x=-16; x<0; x+=4) nav = observeNavigation(nav, view(land(dir*x, 0, 'ROCKY'), []));
    nav = observeNavigation(nav, state);
    const mem = createSurvivalMemory(state, search, nav);
    assert.equal(planSurvival(state, search, mem).command.args.x, forward.x);
    state.fog_frontiers = [];
    assert.deepEqual(planSurvival(state, search, mem).command.args, { ...landing, native_route:true });
  }
});

test('the cave heading bonus requires a nearby trail and a real fog direction', () => {
  const origin = land(0,0,'MUD');
  const state = view(origin, []);
  const forward = { ...land(22,0,'ROCKY'), heading_x:1 };
  const reverse = { ...land(-22,0,'ROCKY'), heading_x:-1 };
  const trail = { nodes:[land(-12,0,'ROCKY')] };
  const score = caveSearchInterest(state, trail, 'dropperweb');
  assert.ok(score(forward) > score(reverse));
  assert.equal(score(land(22,0,'ROCKY')), score(land(-22,0,'ROCKY')));
  const stale = caveSearchInterest(state, { nodes:[land(-100,0,'MUD')] }, 'dropperweb');
  assert.equal(stale(forward),stale(reverse));
  const oldPlant = { prefab:'lichen', x:70, z:0 };
  const distant = caveSearchInterest(state, { structures:[oldPlant] }, 'monkeybarrel');
  assert.equal(distant(land(70,0,'MUD')),distant(land(-70,0,'MUD')));
});

test('a remembered village web yields to fresh terrain but remains a fallback sighting', () => {
  const state = view(land(0,0,'MUD'), [{ ...land(24,0,'BRICK'), heading_x:1, heading_z:0 }]);
  let nav = createNavigation();
  for (let x=-48; x<=0; x+=4) nav = observeNavigation(nav, view(land(x,0,'MUD'), []));
  nav = observeNavigation(nav, state);
  const web = { prefab:'dropperweb', x:-48, z:0, target_id:'web', anchor:nav.nodes[0].id };
  nav.structures = [web];
  const plan = () => planSurvival(state, goal, createSurvivalMemory(state, goal, nav));
  assert.equal(plan().command.args.x, 24);
  nav.coverage.push(land(-48,0,'BRICK'));
  assert.ok(plan().command.args.x < 0);
  nav.coverage = [];
  state.fog_frontiers = [];
  assert.ok(plan().command.args.x < 0);
  state.structures = [{...web,x:5}];
  assert.equal(plan().status,'succeeded');
});

test('World 11 mud fork follows the unflagged brick near bulbs and stops short of the fog', () => {
  const south = { ...land(-326, -572, 'BRICK'), approach_x: -326, approach_z: -556 };
  const step = scout(land(-326, -528, 'MUD'), [land(-309, -511, 'TRIM'), south],
    [land(-313.4, -557.46, 'MUD')], [{ prefab: 'flower_cave', x: -317, z: -558 }]);
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: -326, z: -556 } });
  assert.equal(step.exploration.destination.z, -572);
  assert.equal(step.status, 'running', 'The terrain cue is not a web sighting.');
});

test('World 18 east bank favors a revealed mud landing beyond the Ruins tiles', () => {
  const bank = { ...land(414.38, 385.52, 'MUD'), native_route: true };
  const step = scout(land(394, 377, 'UNDERROCK'), [land(385, 399, 'BRICK'), bank],
    [land(366, 377, 'TILES'), bank]);
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: bank.x, z: bank.z, native_route: true } });
});

test('the entrance bonus uses nearby witnessed solid mud and bulbs and ends on brick', () => {
  const entrance = land(24, 0, 'BRICK_GLOW'), opposite = land(-24, 0, 'BRICK');
  const bank = land(20, 0, 'MUD');
  const flower = { x: 18, z: 4, prefab: 'flower_cave_triple' };
  const origin = land(0, 0, 'UNDERROCK');
  const score = (terrain, sample, structures = []) => caveSearchInterest({ player: origin, terrain },
    { coverage: [sample], structures }, 'dropperweb');
  const clear = score(origin, bank, [flower]);
  assert.ok(clear(entrance) > score(origin, bank)(entrance));
  assert.ok(clear(entrance) > clear(opposite));
  for (const invalid of [{ ...bank, passable: false }, { ...bank, overhang: true }, land(60, 0, 'MUD')]) {
    const blocked = score(origin, invalid, [flower]);
    assert.equal(blocked(entrance), blocked(opposite));
  }
  const onBrick = score(land(0, 0, 'BRICK'), bank, [flower]);
  assert.equal(onBrick(entrance), onBrick(opposite));
  const distant = score(origin, land(64, 0, 'MUD'), [{ ...flower, x: 64 }]);
  assert.equal(distant(land(66, 0, 'BRICK')), distant(opposite));
});

test('a completed scout across a sector boundary discounts that fork, preserving fresh exits and other goals', () => {
  const origin = land(0, 0, 'MUD');
  const visited = land(16.1, 0, 'BRICK'), fresh = land(-24, 0, 'BRICK');
  const past = { x: 15.9, z: 0, visits: 2 };
  past.sector = searchSector(past);
  assert.notEqual(past.sector, searchSector(visited));
  const choose = need => scout(origin, [visited, fresh], [land(-20, 0, 'MUD')],
    [{ prefab: 'flower_cave', x: 17, z: 0 }], [{ ...past, need }]).command.args.x;
  assert.equal(choose('lichen'), visited.x);
  assert.equal(choose('dropperweb'), fresh.x);
  assert.equal(scout(origin, [visited], [], [], [{ ...past, need: 'dropperweb' }]).command.args.x, visited.x);
});
