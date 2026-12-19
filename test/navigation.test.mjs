import { test } from 'node:test';
import { resourceNeed } from '../src/survival.mjs';
import assert from 'node:assert/strict';
import { createNavigation, observeNavigation, blockNavigationEdge, worldNavigationKey, snapshotNavigation, restoreNavigation, commitNavigationPlan, recordNavigationResult, guardSiteOnApproach, surfaceClockworkOnApproach, mobileHazardOnApproach } from '../src/navigation.mjs';
import { rememberedRoute } from '../src/station-route.mjs';

const frame = (x, z = 0, targets = []) => ({ lifecycle: 'in_game', player: { x, z }, targets });
const gold = { target_id: 'gold-rock', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], x: -20, z: 0 };

test('idle surface clockworks screen the whole approach while allowing an outward escape', () => {
  const start = { x: 0, z: 0 }, finish = { x: 30, z: 0 };
  const bishop = { target_id: 'bishop', prefab: 'bishop', x: 16, z: 6, dead: false, targeting_player: false };
  const state = { ...frame(0), world: { shard: 'surface', day: 1, time: .25 }, mobs: [bishop], threats: [] };
  assert.equal(surfaceClockworkOnApproach(state, start, finish), bishop);
  assert.equal(surfaceClockworkOnApproach(state, start, { x: -12, z: 0 }), undefined);
  const navigation = observeNavigation(createNavigation(), state);
  assert.equal(mobileHazardOnApproach(navigation, start, finish), true);
  state.world.shard = 'caves';
  assert.equal(surfaceClockworkOnApproach(state, start, finish), null);
});

test('terrain memory preserves revealed samples without projecting road labels onto nearby positions', () => {
  const initial = observeNavigation(createNavigation(), { ...frame(0), terrain: { x: 0, z: 0, tile: 4, road: true },
    fog_frontiers: [{ x: 0, z: 12, tile: 6, road: false }] });
  const next = observeNavigation(initial, { ...frame(2), terrain: { x: 2, z: 0, tile: 6, road: false },
    fog_frontiers: [{ x: 0, z: 12, tile: 6, road: false }] });
  assert.equal(next.nodes[0].road, true, 'Nearby nonroad ground cannot relabel the prior sample.');
  assert.equal(initial.nodes[0].tile, 4, 'Observation must not mutate prior snapshots.');
  assert.equal(next.frontiers[0].road, false);
  assert.equal(next.frontiers[0].tile, 6);
  const corrected = observeNavigation(next, { ...frame(0), terrain: { x: 0, z: 0, tile: 7, road: false } });
  assert.equal(corrected.nodes[0].tile, 7, 'The same visible location can change after ordinary turf work.');
});

test('a remembered resource routes over witnessed corners, never an inferred shortcut', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  const anchor = memory.resources[0].anchor;
  for (const [x, z] of [[4, 0], [8, 0], [8, 4], [8, 8]]) memory = observeNavigation(memory, frame(x, z));
  assert.deepEqual(rememberedRoute(memory, { x: 8, z: 8 }, anchor), { x: 8, z: 4, anchor, edge: '4:5', distance: 16 });
  assert.equal(memory.resources[0].target_id, 'gold-rock', 'Old target IDs are hints only.');
  assert.equal(memory.resources.length, 1);
  const blocked = blockNavigationEdge(memory, rememberedRoute(memory, { x: 8, z: 8 }, anchor));
  assert.equal(rememberedRoute(blocked, { x: 8, z: 8 }, anchor), null);
  assert.equal(memory.edges.length, 4, 'Update must not mutate the previous snapshot.');
});

test('missing nearby resources expire, distant unseen resources survive, and new IDs replace sightings', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  memory = observeNavigation(memory, frame(4));
  assert.equal(memory.resources.length, 1);
  memory = observeNavigation(memory, frame(-20));
  assert.equal(memory.resources.length, 0);
  memory = observeNavigation(memory, frame(-20, 0, [{ ...gold, target_id: 'new-rock' }]));
  assert.deepEqual(memory.resources.map(item => item.target_id), ['new-rock']);
});

test('unobserved position jumps do not connect islands of remembered terrain', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  const anchor = memory.resources[0].anchor;
  memory = observeNavigation(memory, frame(100));
  assert.equal(memory.edges.length, 0);
  assert.equal(rememberedRoute(memory, { x: 100, z: 0 }, anchor), null);
});

test('a dense forest preserves the gold lookout until a fresh visit rules it out', () => {
  const initial = observeNavigation(createNavigation(), frame(0, 0, [gold]));
  const trees = Array.from({ length: 512 }, (_, i) => ({ prefab: 'evergreen', target_id: String(i),
    x: 15 + i % 20, z: Math.floor(i / 20), action: 'CHOP', product: 'log' }));
  const full = observeNavigation(initial, frame(10, 0, trees));
  assert.equal(full.resources.length, 512);
  assert.equal(full.resources[0].target_id, gold.target_id);
  assert.equal(full.resources[1].target_id, '1');
  assert.equal(observeNavigation(full, frame(0)).resources.some(site => site.prefab === 'rock2'), false);
});

test('spatial memory bounds storage while continuing to record new terrain', () => {
  let memory = createNavigation();
  for (let index = 0; index < 1100; index += 1) {
    memory = observeNavigation(memory, frame(index * 4, 0, [{ ...gold, target_id: String(index), x: index * 4 - 20 }]));
  }
  assert.equal(memory.nodes.length, 1024);
  assert.equal(memory.resources.length, 512);
  assert.equal(memory.edges.length, 1023);
  assert.equal(memory.nodes.at(-1).x, 4396);
  assert.ok(memory.resources.every(resource => memory.nodes.some(node => node.id === resource.anchor)));
});

test('unvisited directions retain their observer anchor, expire when walked or no longer passable', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0), fog_frontiers: [{ x: 0, z: 12 }] });
  const anchor = memory.frontiers[0].anchor;
  for (let x = 4; x <= 20; x += 4) memory = observeNavigation(memory, frame(x));
  assert.deepEqual(memory.frontiers, [{ x: 0, z: 12, anchor }]);
  assert.deepEqual(rememberedRoute(memory, { x: 20, z: 0 }, anchor), { x: 16, z: 0, anchor, edge: '5:6', distance: 20 });
  memory = observeNavigation(memory, frame(0));
  assert.equal(memory.frontiers.length, 0, 'Revisiting its observer with no matching local hint invalidates the frontier.');
  memory = observeNavigation(memory, { ...frame(0), fog_frontiers: [{ x: 0, z: 12 }] });
  assert.equal(memory.frontiers.length, 1);
  memory = observeNavigation(memory, frame(0, 8));
  assert.equal(memory.frontiers.length, 0, 'Walked terrain is no longer a frontier.');
});

test('a missing far resource is suppressed when its observation position is revisited', () => {
  let memory = observeNavigation(createNavigation(), frame(0, 0, [{ ...gold, x: 30 }]));
  for (let x = -4; x >= -20; x -= 4) memory = observeNavigation(memory, frame(x));
  assert.equal(memory.resources.length, 1);
  for (let x = -16; x <= 0; x += 4) memory = observeNavigation(memory, frame(x));
  assert.equal(memory.resources.length, 0, 'A failed lookout must not keep attracting return trips.');
  memory = observeNavigation(memory, frame(-4));
  assert.equal(memory.resources.length, 0);
  memory = observeNavigation(memory, frame(0, 0, [{ ...gold, x: 30 }]));
  assert.equal(memory.resources.length, 1, 'Fresh sighting can restore the hint; suppression does not claim destruction.');
});

test('revealed coverage and ordinary passable endpoints never manufacture fog frontiers', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0),
    terrain: { x: 0, z: 0, terrain_class: 'rocky' },
    exploration_points: [{ x: 12, z: 0, terrain_class: 'rocky' }],
    map_samples: [{ x: 12, z: 0, passable: true, terrain_type: 'ROCKY', terrain_class: 'rocky' }] });
  assert.equal(memory.frontiers.length, 0);
  assert.equal(memory.coverage.find(sample => sample.x === 12).terrain_type, 'ROCKY');
  memory = observeNavigation(memory, { ...frame(0), fog_frontiers: [
    { x: 44, z: 0, unknown_x: 46, unknown_z: 0, approach_x: 28, approach_z: 0, terrain_class: 'rocky' }] });
  assert.equal(memory.frontiers[0].x, 44, 'Remember the actual boundary, not an invented short boundary.');
  assert.equal(memory.frontiers[0].approach_x, 28);
  assert.ok(!memory.coverage.some(sample => sample.x === 46), 'Unknown points are visibility hints, not sampled land.');
  memory = observeNavigation(memory, { ...frame(4), map_samples: [{ x: 46, z: 0, passable: true }] });
  assert.equal(memory.frontiers.length, 0, 'A newly witnessed old unknown point retires its old boundary.');
});

test('search evidence requires actual movement and survives intent changes by need', () => {
  const search = { need: 'goldnugget', origin: { x: 0, z: 0 }, destination: { kind: 'local', x: 12, z: 0, anchor: 1 } };
  let memory = commitNavigationPlan(createNavigation(), { exploration: search });
  memory = commitNavigationPlan(memory, { exploration: { ...search, need: 'food', destination: { kind: 'local', x: 0, z: 12, anchor: 1 } } });
  assert.equal(memory.destinations.length, 2, 'Food preparation retains the selected gold direction.');
  const action = { verb: 'move_to', status: 'succeeded' };
  assert.equal(recordNavigationResult(memory, action, frame(0), { exploration: search }).searched.length, 0);
  memory = recordNavigationResult(memory, action, frame(12), { exploration: search });
  assert.deepEqual(memory.searched, [{ need: 'goldnugget', sector: '0:0', x: 0, z: 0, visits: 1 }]);
  assert.deepEqual(memory.destinations.map(entry => entry.need), ['food']);
});

test('world snapshots retain geography and search but strip native IDs and transient authority', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0, 0, [gold]), world: { day: 3, time: 0.4 },
    structures: [{ target_id: 'native-nest', prefab: 'tallbirdnest', x: -24, z: 0 }] });
  memory = { ...memory, searched: [{ need: 'food', sector: '0:0', x: 0, z: 0, visits: 2 }],
    destinations: [{ need: 'food', kind: 'local', x: 12, z: 0, anchor: 1 }] };
  const snapshot = snapshotNavigation(memory);
  assert.ok(!JSON.stringify(snapshot).includes('gold-rock'));
  assert.ok(!JSON.stringify(snapshot).includes('native-nest'));
  const restored = restoreNavigation(JSON.parse(JSON.stringify(snapshot)));
  assert.match(restored.resources[0].target_id, /^hint:/);
  assert.equal(restored.last, null);
  assert.deepEqual(restored.destinations, []);
  assert.deepEqual(restored.searched, memory.searched);
  assert.equal(worldNavigationKey({ id: 'a', shard: 'surface' }), '["a","surface"]');
  assert.notEqual(worldNavigationKey({ id: 'a', shard: 'surface' }), worldNavigationKey({ id: 'a', shard: 'caves' }));
  assert.equal(worldNavigationKey({ day: 1 }), null);
  assert.throws(() => restoreNavigation({ nodes: [] }), /Invalid navigation snapshot/);
  assert.throws(() => restoreNavigation({ ...snapshot, resources: [{ ...snapshot.resources[0], target_id: 'native-id' }] }), /synthetic spatial hint/);
  assert.throws(() => restoreNavigation({ ...snapshot, coverage: [{ x: Infinity, z: 0 }] }), /coordinates/);
});

test('rollback clock clears mutable sightings and searches without joining an unwalked return', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0, 0, [gold]), world: { day: 5, time: 0.7 } });
  memory = observeNavigation(memory, { ...frame(4), world: { day: 5, time: 0.8 } });
  memory = { ...memory, searched: [{ need: 'food', sector: '0:0', x: 0, z: 0, visits: 2 }],
    destinations: [{ need: 'food', kind: 'local', x: 12, z: 0, anchor: 1 }] };
  const restored = observeNavigation(memory, { ...frame(8), world: { day: 5, time: 0.2 } });
  assert.equal(restored.nodes.length, 3);
  assert.equal(restored.edges.length, 1, 'Rollback movement cannot create a witnessed edge.');
  assert.deepEqual(restored.resources, []);
  assert.deepEqual(restored.searched, []);
  assert.deepEqual(restored.destinations, []);
});

test('a fresh forward boundary cannot retire a remote or rearward remembered frontier', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0), fog_frontiers: [{ x: 0, z: 12 }] });
  for (let x = 4; x <= 80; x += 4) memory = observeNavigation(memory, frame(x));
  memory = observeNavigation(memory, { ...frame(84), fog_frontiers: [{ x: 108, z: 0 }] });
  assert.ok(memory.frontiers.some(candidate => candidate.x === 0 && candidate.z === 12), 'Remote hints remain return lookouts.');
  let nearby = observeNavigation(createNavigation(), { ...frame(0), fog_frontiers: [{ x: -12, z: 0 }] });
  nearby = observeNavigation(nearby, { ...frame(4), fog_frontiers: [{ x: 28, z: 0 }] });
  assert.ok(nearby.frontiers.some(candidate => candidate.x === -12), 'A genuinely different rearward frontier is preserved.');
});

test('resource sightings across water retain only a witnessed usable approach lookout', () => {
  const grass = { target_id: 'shore-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass',
    x: 373.9700012207, z: 294.98001098633 };
  let memory = observeNavigation(createNavigation(), { ...frame(380, 295), targets: [{ ...grass,
    approach: { reachable: true, reason: 'clear', x: grass.x, z: grass.z } }] });
  const usableAnchor = memory.resources[0].anchor;
  for (const x of [376, 372, 368, 364, 360]) memory = observeNavigation(memory, frame(x, 310));
  memory = observeNavigation(memory, { ...frame(360.50003051758, 294.75451660156), targets: [{ ...grass,
    approach: { reachable: false, reason: 'water', x: 364, z: 295 } }] });
  assert.equal(memory.resources[0].anchor, usableAnchor, 'A blocked opposite-shore sighting cannot overwrite the usable original lookout.');
  assert.equal(memory.resources[0].approach_reachable, true);
  assert.equal(restoreNavigation(snapshotNavigation(memory)).resources[0].approach_reachable, true);
  const firstBlocked = observeNavigation(createNavigation(), { ...frame(360, 295), targets: [{ ...grass,
    approach: { reachable: false, reason: 'water', x: 364, z: 295 } }] });
  assert.equal(firstBlocked.resources[0].approach_reachable, false);
  assert.equal(firstBlocked.resources.length, 1, 'Inaccessibility from one side does not erase the resource sighting.');
});

test('a reload off the old sample re-enters a connected graph without inventing an edge', () => {
  let memory = observeNavigation(createNavigation(), frame(0));
  memory = observeNavigation(memory, frame(4));
  memory = restoreNavigation(snapshotNavigation(memory));
  memory = observeNavigation(memory, frame(6));
  assert.equal(memory.nodes.length, 3);
  assert.equal(memory.edges.length, 1);
  assert.deepEqual(rememberedRoute(memory, { x: 6, z: 0 }, 1), { x: 4, z: 0, anchor: 1, distance: 6 });
  assert.deepEqual(memory.edges, [{ key: '1:2', a: 1, b: 2 }], 'A local graph entrypoint is a move suggestion, never a new witnessed edge.');
  assert.deepEqual(rememberedRoute(memory, { x: 4, z: 0 }, 1), { x: 0, z: 0, anchor: 1, edge: '1:2', distance: 4 });
});

test('overlapping live graph components use the nearest destination-connected entrypoint', () => {
  const memory = { ...createNavigation(), nodes: [
    { id: 69, x: 329.54995727539, z: 275.82891845703 },
    { id: 70, x: 331.59088134766, z: 280.18688964844 },
    { id: 108, x: 329.59121704102, z: 279.21984863281 },
  ], edges: [{ key: '69:70', a: 69, b: 70 }], next_id: 109 };
  const player = { x: 329.16424560547, z: 278.94598388672 };
  const entry = memory.nodes[1], end = memory.nodes[0];
  const distance = Math.hypot(entry.x - player.x, entry.z - player.z) + Math.hypot(entry.x - end.x, entry.z - end.z);
  assert.deepEqual(rememberedRoute(memory, player, 69), { x: entry.x, z: entry.z, anchor: 69, distance },
    'Node108 is 0.507u away but disconnected; connected node70 is 2.726u away.');
  assert.equal(memory.edges.length, 1);
  assert.equal(rememberedRoute(memory, { x: 350, z: 275 }, 69), null, 'No arbitrary long entrypoint is invented.');
});

test('a retraced frontier route advances past reached samples and keeps advancing after native arrival', () => {
  // Day-one replay around (-65.3,193.3). At both ends the return trip
  // produced several samples closer to Wilson than the original trail.
  const trail = [
    [-51.232,192.478], [-56.021,192.763], [-60.768,193.046], [-65.563,193.333],
    [-65.627,193.337], [-68.888,196.761], [-65.534,193.315], [-60.838,193.050],
    [-60.757,193.046], [-65.246,193.299], [-65.257,193.300], [-60.769,193.047],
    [-60.721,193.044], [-65.229,193.298], [-65.336,193.304], [-61.117,193.066],
    [-60.965,193.058], [-65.313,193.303],
  ];
  const nodes = trail.map(([x,z], i) => ({ id: i+1, x, z }));
  const memory = { ...createNavigation(), nodes, edges: nodes.slice(1).map(({ id }) =>
    ({ key: `${id-1}:${id}`, a: id-1, b: id })) };
  let player = { x: -65.286, z: 193.301 };
  for (const id of [3, 2, 1]) {
    const target = nodes[id-1];
    const { distance, ...leg } = rememberedRoute(memory, player, 1);
    assert.ok(distance >= Math.hypot(player.x - target.x, player.z - target.z));
    assert.deepEqual(leg, { x: target.x, z: target.z, anchor: 1, edge: `${id}:${id+1}` });
    const length = Math.hypot(player.x-target.x, player.z-target.z);
    assert.ok(length > 1, 'A move inside the native arrival radius cannot advance the route.');
    player = { x: target.x + 0.9*(player.x-target.x)/length, z: target.z + 0.9*(player.z-target.z)/length };
  }
  assert.equal(rememberedRoute(memory, player, 1), null);
});

test('verified resource gain retires only its matching exploration destination', () => {
  const memory = { ...createNavigation(), destinations: [
    { need: 'cutgrass', kind: 'terrain', x: 340.07, z: 292.35, anchor: 146 },
    { need: 'goldnugget', kind: 'frontier', x: 180, z: 80, anchor: 1 },
    { need: 'food', kind: 'terrain', x: 100, z: 100, anchor: 2 },
  ] };
  const action = { verb: 'harvest', status: 'succeeded', result: { product: 'cutgrass', gained: 2, count: 2 } };
  const observation = { inventory: { counts: { cutgrass: 2 } } };
  let next = recordNavigationResult(memory, action, observation, {}, resourceNeed(action.result.product));
  assert.deepEqual(next.destinations.map(entry => entry.need), ['goldnugget', 'food']);
  assert.equal(memory.destinations.length, 3, 'Completion does not mutate prior intent snapshots.');
  const food = { verb: 'harvest', status: 'succeeded', result: { product: 'berries', gained: 1, count: 3 } };
  next = recordNavigationResult(next, food, { inventory: { counts: { berries: 3 } } }, {}, resourceNeed(food.result.product));
  assert.deepEqual(next.destinations.map(entry => entry.need), ['goldnugget'], 'Food pickup preserves the unrelated gold commitment.');
  for (const failed of [
    { ...action, status: 'failed' },
    { ...action, result: { ...action.result, gained: 0 } },
    { ...action, result: { product: 'cutgrass', gained: 2 } },
  ]) assert.deepEqual(recordNavigationResult(memory, failed, observation, {}, 'cutgrass').destinations, memory.destinations);
  assert.deepEqual(recordNavigationResult(memory, action, { inventory: { counts: { cutgrass: 1 } } }, {}, 'cutgrass').destinations,
    memory.destinations, 'A native receipt without matching observed inventory does not retire intent.');
});

test('a fresh survey retires unsupported local hints before they can revive as remote returns', () => {
  let memory = observeNavigation(createNavigation(), { ...frame(0), fog_frontiers: [{ x: 0, z: 18 }] });
  for (let x = 4; x <= 20; x += 4) memory = observeNavigation(memory, { ...frame(x),
    ...(x === 20 ? { fog_frontiers: [{ x: 60, z: 0 }] } : {}) });
  assert.ok(memory.frontiers.some(candidate => candidate.z === 18));
  assert.ok(memory.frontiers.some(candidate => candidate.x === 60));
  memory = observeNavigation(memory, { ...frame(0), map_samples: [{ x: 0, z: 0, passable: true }],
    fog_frontiers: [{ x: 0, z: -20 }] });
  assert.ok(!memory.frontiers.some(candidate => candidate.z === 18), 'Unsupported local intent is actually retired.');
  assert.ok(memory.frontiers.some(candidate => candidate.x === 60), 'A genuine remote hint lies outside this local survey.');
  memory = observeNavigation(memory, frame(0, -40));
  assert.ok(!memory.frontiers.some(candidate => candidate.z === 18), 'Moving beyond 48u cannot revive the retired hint.');
  assert.ok(memory.frontiers.some(candidate => candidate.x === 60));
  assert.deepEqual(memory.searched, []);
  assert.ok(!memory.coverage.some(sample => sample.z === 18), 'Retirement does not invent revealed coverage.');
});

test('visible pigguard sightings retain a fixed guarded area through pursuit, absence, and safe snapshot restore', () => {
  const guard = { target_id: 'native-guard', prefab: 'pigguard', x: 0, z: 0, targeting_player: false, attackable: false };
  let memory = observeNavigation(createNavigation(), { ...frame(-30), threats: [guard], mobs: [guard] });
  assert.equal(memory.resources.length, 1);
  assert.equal(memory.resources[0].action, 'OBSERVE', 'A visible unsupported guard is a spatial sighting, not an attack capability.');
  for (let index = 1; index <= 6; index += 1) memory = observeNavigation(memory, { ...frame(-30 - index * 8),
    threats: [{ ...guard, x: -index * 8, targeting_player: true }] });
  assert.deepEqual(memory.resources[0].guard_site, { x: 0, z: 0 });
  assert.equal(memory.resources[0].x, -48, 'Live sighting position may move while the guarded area stays fixed.');
  memory = observeNavigation(memory, frame(-48));
  assert.equal(memory.resources.length, 1, 'Absence near a chased position is not evidence that the guarded area cleared.');
  assert.equal(guardSiteOnApproach(memory, { x: -60, z: 0 }, { x: -40, z: 0 }), null, 'Chase breadcrumbs do not become guard sites.');
  const snapshot = snapshotNavigation(memory), restored = restoreNavigation(snapshot);
  assert.deepEqual(restored.resources[0].guard_site, { x: 0, z: 0 });
  assert.match(restored.resources[0].target_id, /^hint:OBSERVE:pigguard:/);
  assert.ok(!JSON.stringify(snapshot).includes('native-guard'));
  const cached = { ...createNavigation(), nodes: [{ id: 1, x: 0, z: 0 }], next_id: 2,
    resources: [{ target_id: 'cached', prefab: 'pigguard', action: 'ATTACK', products: [], x: 5, z: 6, anchor: 1 }] };
  assert.deepEqual(snapshotNavigation(cached).resources[0].guard_site, { x: 5, z: 6 }, 'Existing witnessed coordinates initialize the first fixed site.');
});

test('guard areas reject the actual repeated approach while allowing outward exits and leaving pigmen unchanged', () => {
  const memory = { ...createNavigation(), resources: [{ prefab: 'pigguard', x: 231.006, z: -146.177,
    guard_site: { x: 222.991, z: -142.300 } }] };
  assert.ok(guardSiteOnApproach(memory, { x: 269.349, z: -157.252 }, { x: 250, z: -148 }),
    'The previously repeated approach enters the30u area around the first observed guards.');
  assert.ok(guardSiteOnApproach(memory, { x: 180, z: -142.3 }, { x: 265, z: -142.3 }),
    'Endpoints outside the area cannot justify a segment crossing through it.');
  assert.equal(guardSiteOnApproach(memory, { x: 245, z: -142.3 }, { x: 255, z: -142.3 }), null,
    'A survivor already inside the area may move outward.');
  const pigmen = { resources: [{ prefab: 'pigman', x: 222.991, z: -142.3 }] };
  assert.equal(guardSiteOnApproach(pigmen, { x: 269.349, z: -157.252 }, { x: 250, z: -148 }), null);
});

test('station coordinates survive FIFO lookout eviction, fresh observation and honest invalidation', () => {
  let m = { ...createNavigation(), nodes: Array.from({ length: 1024 }, (_, i) => ({ id: i + 1, x: 4 * i, z: 0 })),
    next_id: 1025, last: 1024, structures: [{ prefab: 'researchlab', x: 0, z: 0, anchor: 1, target_id: 'live-1' }] };
  m = observeNavigation(m, frame(4096));
  assert.equal(m.structures[0].anchor, null);
  m = restoreNavigation(snapshotNavigation(m));
  assert.equal(m.structures[0].prefab, 'researchlab');
  const bad = snapshotNavigation(m);
  bad.structures[0].anchor = 42_000;
  assert.throws(() => restoreNavigation(bad), /observer node/);
  const seen = { prefab: 'researchlab', x: 0.1, z: 0, target_id: 'fresh-2' };
  m = observeNavigation(m, { ...frame(12), structures: [seen] });
  assert.equal(m.structures.length, 1);
  assert.equal(m.structures[0].anchor, m.last);
  m = observeNavigation(m, { ...frame(5), structures: [] });
  assert.deepEqual(m.structures, []);
});

test('a house seen across fog remains a bounded scout hint after reload and map churn', () => {
  const house = { prefab: 'pighouse', x: 117.94, z: 18.36, target_id: 'live-house',
    action: 'HAMMER', products: ['pigskin'], approach: { reachable: false, reason: 'unrevealed' } };
  let m = observeNavigation(createNavigation(), { ...frame(91,13,[house]), structures: [house] });
  assert.equal(m.resources[0].approach_reachable, false);
  m = restoreNavigation(snapshotNavigation(m));
  m = observeNavigation(m, { ...frame(91,13), structures: [{ ...house, target_id: 'new-instance' }] });
  assert.equal(m.structures.length, 1, 'Location deduplicates the synthetic ID on reobservation.');
  m.nodes = Array.from({ length: 1024 }, (_, i) => ({ id: i + 1, x: 4 * i, z: 0 }));
  m.last = 1024;
  m.next_id = 1025;
  const sightings = Array.from({ length: 40 }, (_, i) => ({ target_id: String(i), prefab: 'spiderden', x: 4096 + i, z: 0 }));
  sightings.push({ prefab: 'researchlab', x: 4096, z: 4, target_id: 'my-lab' });
  m = restoreNavigation(snapshotNavigation(observeNavigation(m, { ...frame(4096), structures: sightings })));
  assert.equal(m.structures.length, 32);
  const hint = m.structures.find(s => s.prefab === 'pighouse');
  assert.deepEqual(hint, { prefab: 'pighouse', x: 117.94, z: 18.36, target_id:'hint:structure:pighouse:117.94:18.36', anchor:null });
  assert.ok(m.structures.some(s => s.prefab === 'researchlab'));
  m = observeNavigation(m, { ...frame(112,18), world: { phase:'night' }, structures:[] });
  assert.ok(m.structures.some(s => s.prefab === 'pighouse'), 'Missing in darkness is insufficient evidence of depletion.');
  m = observeNavigation(m, { ...frame(117,18), structures:[] });
  assert.ok(!m.structures.some(s => s.prefab === 'pighouse'), 'A fresh empty inspection clears the old landmark.');
});

test('a close pig head without a fresh HAMMER action retires its pigskin landmark', () => {
  const head = { prefab: 'pighead', x: 10, z: 0, target_id: 'head' };
  let m = observeNavigation(createNavigation(), { ...frame(0), structures: [head] });
  assert.equal(m.structures.length, 1);
  m = observeNavigation(m, { ...frame(7), structures: [head] });
  assert.equal(m.structures.length, 0);
  m = observeNavigation(m, { ...frame(7,0,[{ ...head, action:'HAMMER' }]), structures:[head] });
  assert.equal(m.structures.length, 1, 'Current client work evidence can reacquire the source.');
});

test('living tree and its stump share a durable location and use fresh action IDs after reload', () => {
  for (const prefab of ['livingtree', 'livingtree_halloween']) {
    const tree = { prefab, x: 16, z: 0, target_id: 'standing', action: 'CHOP', products: ['livinglog'] };
    let memory = observeNavigation(createNavigation(), { ...frame(0, 0, [tree]), structures: [tree] });
    memory = restoreNavigation(snapshotNavigation(memory));
    assert.match(memory.structures[0].target_id, /^hint:structure:/);
    const stump = { ...tree, target_id: 'new-stump-id', action: 'DIG', required_tool: 'shovel' };
    memory = observeNavigation(memory, { ...frame(14, 0, [stump]), structures: [stump] });
    assert.equal(memory.structures.length, 1);
    assert.equal(memory.resources.find(r => r.prefab === prefab).target_id, 'new-stump-id');
    memory = observeNavigation(memory, { ...frame(14), world: { phase: 'night' }, structures: [] });
    assert.ok(memory.structures.some(r => r.prefab === prefab));
    memory = observeNavigation(memory, { ...frame(14), structures: [] });
    assert.ok(!memory.structures.some(r => r.prefab === prefab));
  }
});

test('evicting a guard lookout retains its surveyed exclusion area', () => {
  const guard = { prefab: 'pigguard', action: 'OBSERVE', target_id: 'guard', x: 12, z: 16, guard_site: { x: 0, z: 0 }, anchor: 1, products: [] };
  let memory = { ...createNavigation(), nodes: Array.from({ length: 1024 }, (_, i) => ({ id: i + 1, x: i * 4, z: 0 })),
    next_id: 1025, last: 1024, resources: [guard] };
  memory = restoreNavigation(snapshotNavigation(observeNavigation(memory, frame(4096))));
  assert.equal(memory.resources[0].anchor, null);
  assert.ok(guardSiteOnApproach(memory, { x: -32, z: 0 }, { x: 32, z: 0 }));
});

test('a short observed bend is retained in the walked trail before the next four-unit sample', () => {
  let m = createNavigation();
  for (const [x,z] of [[0,0],[0,2],[2,2],[4,2]]) m = observeNavigation(m, frame(x,z));
  assert.deepEqual(m.nodes.map(n => [n.x,n.z]), [[0,0],[0,2],[4,2]]);
  assert.deepEqual(m.edges.map(e => [e.a,e.b]), [[1,2],[2,3]]);
  assert.equal(restoreNavigation(snapshotNavigation(m)).last_sample, undefined);
});

test('rewind restores only earlier witnessed landmarks and discards later removals, constructions and action IDs', () => {
  const lab = { prefab:'researchlab2', target_id:'live-station', x:3, z:0 };
  const house = { prefab:'pighouse', action:'HAMMER', target_id:'live-house', x:5, z:0 };
  const day = (n, time, x, structures) => ({ ...frame(x), world:{ day:n, time }, structures });
  let m = observeNavigation(createNavigation(), day(2,0.4,0,[lab,house]));
  m = observeNavigation(m, day(6,0.2,5,[])); // The previous branch lost both here.
  m = observeNavigation(m, day(6,0.4,12,[{ ...lab,x:15 }]));
  m = restoreNavigation(snapshotNavigation(m));
  m = observeNavigation(m, day(6,0.08,100,[]));
  assert.deepEqual(m.structures.map(s => [s.prefab,s.x,s.anchor]), [['pighouse',5,null],['researchlab2',3,null]]);
  assert.ok(m.structures.every(s => s.target_id.startsWith('hint:structure:') && !s.action));
  assert.ok(m.landmark_history.every(e => e.clock <= 6.08));
  assert.deepEqual(m.resources, []);
  const inspected = observeNavigation(m, day(6,0.085,0,[]));
  assert.deepEqual(inspected.structures, []);
});
