import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createNavigation, observeNavigation, snapshotNavigation, restoreNavigation,
  commitNavigationPlan, recordNavigationResult } from '../src/navigation.mjs';
import { stationRoute, rememberedRoute } from '../src/station-route.mjs';

const station = (x, z, anchor = null) => ({ x, z, anchor, prefab: 'researchlab' });
const frame = (x, z, extra = {}) => ({ lifecycle: 'in_game', player: { x, z }, structures: [], ...extra });
const ray = (x, z, to_x, to_z) => ({ x, z, to_x, to_z });

test('a remembered resource or frontier uses the shorter verified crossing and can take the walked detour', () => {
  // Wilson visited a U-shaped trail before seeing the safe horizontal survey.
  let m = createNavigation();
  for (const [x,z] of [[24,0],[24,4],[24,8],[20,8],[16,8],[12,8],[8,8],[4,8],[0,8],[0,4],[0,0]])
    m = observeNavigation(m, frame(x,z));
  const o = frame(0,0,{ map_corridors: [ray(0,0,24,0)] });
  const direct = rememberedRoute(m, o.player, 1, o);
  assert.deepEqual(direct, { x:24, z:0, anchor:1, kind:'route', distance:24 });
  const blocked = (from,to) => from.z === 0 && to.z === 0 && Math.min(from.x,to.x) <= 12 && Math.max(from.x,to.x) >= 12;
  const detour = rememberedRoute(m, o.player, 1, o, { unsafe:blocked });
  assert.deepEqual(detour, { x:0, z:4, anchor:1, kind:'route', distance:40, edge:'10:11' });
  assert.equal(rememberedRoute(m,o.player,1,o,{ unsafe:blocked, failedMoves:[{x:0,z:4}] }), null);
});

test('a disconnected lookout is never offered as a partial scout or a jump between nearby banks', () => {
  const m = { ...createNavigation(), nodes: [{id:1,x:8,z:0},{id:2,x:0.4,z:0},{id:3,x:0,z:0}],
    edges:[{a:1,b:2,key:'1:2'}] };
  const o = frame(0,0,{ exploration_points:[{x:0,z:12}] });
  assert.equal(rememberedRoute(m,o.player,1,o),null);
  const connected = frame(0,0,{ exploration_points:[{x:12,z:0}] });
  assert.equal(rememberedRoute(m,connected.player,1,connected).x,8);
});

test('a partially walked leg can rejoin an old lookout route from its exact observed endpoint', () => {
  let m = observeNavigation(createNavigation(), frame(0,0,{ map_corridors:[ray(0,0,0,8)] }));
  for (const x of [4,8,10]) m = observeNavigation(m, frame(x,0));
  const o = frame(10,0,{ exploration_points:[] });
  assert.deepEqual(rememberedRoute(m,o.player,1,o), { x:0, z:0, kind:'route', anchor:1, distance:10 },
    'One click follows the connected straight trail through the intermediate samples.');
  const across = frame(10,0.5,{ exploration_points:[] });
  assert.equal(rememberedRoute(m,across.player,1,across),null, 'The same connection is unavailable off the witnessed leg.');
});

// The blue mushroom return recorded roughly 4.8 units between straight samples.
function walkedTrail(bend = 0) {
  let m = createNavigation();
  for (let i = 0; i <= 16; i++) {
    const x = i * 4.8, z = i === 1 ? bend : 0;
    m = observeNavigation(m, frame(x, z, { terrain: { x, z, passable: true } }));
  }
  const o = frame(0, 0, { exploration_points: [{ x: 0, z: 12 }] });
  return { m, o, route: options => rememberedRoute(m, o.player, m.last, o, options) };
}

test('normal walked samples on a confirmed straight share a bounded leg while retry edges stay attributable', () => {
  const { route } = walkedTrail();
  const leg = route();
  assert.deepEqual([leg.x, leg.z, leg.edge], [6 * 4.8, 0, undefined]);
  assert.equal(leg.distance, 16 * 4.8);
  const retry = route({ failedMoves: [{ x: 6 * 4.8, z: 0 }] });
  assert.deepEqual([retry.x, retry.edge], [4.8, '1:2']);
  const limited = route({ unsafe: (from, to) => Math.abs(to.x - from.x) > 15 });
  assert.equal(limited.x, 3 * 4.8, 'The whole proposed leg must be safe, even if each edge is safe.');
});

test('longer walks respect small bends, disconnected edges, colliders and remembered mobile threats', () => {
  const bent = walkedTrail(0.04).route();
  assert.deepEqual([bent.x, bent.z, bent.edge], [4.8, 0.04, '1:2']);
  const { m, o, route } = walkedTrail();
  o.obstacles = [{ x: 17, z: 0, clearance: 1.2 }];
  assert.equal(route(), null);
  o.obstacles = [];
  m.recent_hazards = [{ kind: 'frog', x: 17, z: 0 }];
  assert.equal(route(), null);
  const disconnected = walkedTrail();
  disconnected.m.edges.splice(3, 1);
  assert.equal(disconnected.route(), null);
});

test('the verified station-side endpoint is usable without saved map memory', () => {
  const lab = { ...station(15, 1), approach: { reachable: true, x: 13, z: 1 } };
  assert.deepEqual(stationRoute(null, frame(0, 1, { structures: [lab] }), lab), { x: 13, z: 1, kind: 'route', distance: 13 });
  lab.approach.reachable = false;
  assert.equal(stationRoute(null, frame(0, 1, { structures: [lab] }), lab), null);
});

test('disconnected walked positions and nearby surveyed cells cannot bridge a water gap', () => {
  const m = { ...createNavigation(), last: 1, nodes: [{ id: 1, x: 0, z: 0 }, { id: 2, x: 0.4, z: 0 }, { id: 3, x: 8, z: 0 }],
    edges: [{ a: 2, b: 3, key: '2:3' }], coverage: [{ x: 0, z: 0, passable: true }, { x: 4, z: 0, passable: true }] };
  assert.equal(stationRoute(m, frame(0, 0), station(8, 0, 3)), null);
  // Current terrain checks extend onto the old trail here. The tiny test gap
  // is crossed only because this *new* observation certifies its ground.
  const r = stationRoute(m, frame(0, 0, { exploration_points: [{ x: 12, z: 0, passable: true }] }), station(8, 0, 3));
  assert.equal(r.kind, 'route');
  assert.deepEqual([r.x, r.z], [8, 0]);
});

test('a surveyed route rounds a guard and can initially lead away from the station', () => {
  let m = createNavigation();
  const walks = [
    [-36, 0, [ray(-36, 0, -36, 24), ray(-36, 0, -12, 0)]],
    [-36, 24, [ray(-36, 24, -36, 36)]],
    [-36, 36, [ray(-36, 36, -12, 36)]],
    [-12, 36, [ray(-12, 36, 12, 36)]],
    [12, 36, [ray(12, 36, 36, 36)]],
    [36, 36, [ray(36, 36, 36, 12)]],
    [36, 12, [ray(36, 12, 36, 0)]],
  ];
  for (const [x,z,corridors] of walks) m = observeNavigation(m, frame(x,z,{ map_corridors: corridors }));
  m = restoreNavigation(snapshotNavigation(m));
  m.resources = [{ prefab: 'pigguard', guard_site: { x: 0, z: 0 } }];
  const r = stationRoute(m, frame(-36, 0), station(36, 0));
  assert.equal(r.kind, 'route');
  assert.equal(r.x, -36);
  assert.ok(r.z >= 12 && r.z <= 32, 'Straight confirmed cells form one walk along the safe flank.');
  assert.equal(r.distance, 144);
});

test('scouting keeps its committed direction and retires explored sectors on observed arrival', () => {
  let memory = createNavigation();
  const east = { x: 12, z: 0 }, north = { x: 0, z: 12 };
  const o = frame(0, 0, { exploration_points: [east, north] }), lab = station(80, 0);
  const choice = stationRoute(memory, o, lab, { unsafe: (_from, to) => to.x > 0 });
  assert.equal(choice.kind, 'scout');
  assert.deepEqual([choice.x, choice.z], [0, 12]);
  memory = commitNavigationPlan(memory, choice);
  assert.deepEqual(stationRoute(memory, o, lab).exploration.destination, choice.exploration.destination);
  const arrived = recordNavigationResult(memory, { verb: 'move_to', status: 'succeeded' }, frame(0, 12), choice);
  assert.equal(arrived.searched.length, 1);
  assert.deepEqual(arrived.destinations, []);
  const replanned = stationRoute(arrived, frame(0, 12, { exploration_points: [{ x: 0, z: 0 }, { x: 0, z: 24 }] }), lab);
  assert.equal(replanned.z, 24, 'A dead end does not send Wilson back and forth across the same inspected sector.');
  assert.equal(stationRoute(memory, o, lab, { failedMoves: [north], unsafe: (_from, to) => to.x > 0 }), null);
});

test('a nearby certified vantage gets the station in view even after scouting the outer edge of its sector', () => {
  const lab = station(40,0), need = 'station:researchlab:40:0';
  const m = { ...createNavigation(), destinations:[{need,kind:'station_scout',x:0,z:12}],
    searched:[{need,sector:'0:0',x:1,z:0,visits:1}] };
  const o = frame(0,0,{exploration_points:[{x:12,z:0},{x:0,z:12}]});
  assert.deepEqual(stationRoute(m,o,lab).exploration.destination,{kind:'station_scout',x:12,z:0});
  m.searched[0].x=11;
  assert.deepEqual(stationRoute(m,o,lab).exploration.destination,{kind:'station_scout',x:0,z:12});
});

test('station survey geometry survives trail eviction and reload without joining a gap across water', () => {
  const lab = {...station(0,12),target_id:'lab'}, o = frame(12,0);
  let m = observeNavigation(createNavigation(), frame(0,0,{structures:[lab],map_corridors:[ray(0,0,0,12)]}));
  m = observeNavigation(m,frame(0,12,{structures:[lab],map_corridors:[ray(0,12,12,12)]}));
  m = observeNavigation(m,frame(12,12,{structures:[lab],map_corridors:[ray(12,12,12,0)]}));
  // Fill the remaining rolling trail with nodes far from the station.
  while (m.nodes.length < 1024) m.nodes.push({id:m.next_id++,x:200+m.nodes.length*4,z:0});
  m.last=m.nodes.at(-1).id;
  for (let i=0;i<4;i++) m=observeNavigation(m,frame(4400+10*i,0));
  m=restoreNavigation(snapshotNavigation(m));
  assert.equal(m.nodes.some(n=>n.x<100),false);
  assert.ok(m.station_surveys.some(g=>g.x===0 && g.z===12));
  const route=stationRoute(m,o,lab);
  assert.equal(route.kind,'route');
  assert.deepEqual([route.x,route.z],[12,12]);
  assert.equal(route.distance,24);
  // Only the certified grid arms have become durable; there is no hop
  // from a player displaced from their entry onto a nearby old path.
  assert.equal(stationRoute(m,frame(10,0),lab),null);
});

test('fresh true intersections rejoin old witnessed routes without proximity shortcuts', () => {
  const m = { ...createNavigation(), last: null, nodes: [{ id: 1, x: 7, z: -3 }, { id: 2, x: 7, z: 5 }, { id: 3, x: 15, z: 5 }],
    edges: [{ a: 1, b: 2, key: '1:2' }, { a: 2, b: 3, key: '2:3' }] };
  const o = frame(0, 0, { exploration_points: [{ x: 12, z: 0 }] });
  const r = stationRoute(m, o, station(15, 5, 3));
  assert.deepEqual([r.kind, r.x, r.z], ['route', 7, 0]);
  const away = stationRoute(m, frame(0, -3.5, { exploration_points: [{ x: 12, z: -3.5 }] }), station(15, 5, 3));
  assert.equal(away.kind, 'scout', 'Passing half a unit from the old trail does not certify a new intersection.');
});

test('cached grid entry cannot imply a connection from a different actor location', () => {
  const packet = [ray(0.4, 0, 0, 0), ray(0, 0, 24, 0)];
  let m = observeNavigation(createNavigation(), frame(0.4, 0, { map_corridors: packet }));
  m = observeNavigation(m, frame(1.4, 2, { map_corridors: packet }));
  assert.equal(m.nodes[0].grid.entry_x, 0.4);
  const restored = restoreNavigation(snapshotNavigation(m));
  assert.equal(stationRoute(restored, frame(1.4, 2, { map_corridors: packet }), station(24, 0)), null,
    'A reloaded actor away from the actual entry does not inherit an old connection.');
  const bad = snapshotNavigation(m);
  bad.nodes[0].grid.max_x = 1000;
  assert.throws(() => restoreNavigation(bad), /invalid surveyed grid/);
});

test('station scouting discovers the end of an inlet, then follows the newly connected shore home', () => {
  // Only the sensor sees the fixture geography. The planner starts with a
  // known station coordinate on the other bank and no route across the inlet.
  const land = (x, z) => x < 0 || x > 8 || Math.abs(z) > 48;
  function sense(p) {
    const x = Math.round(p.x / 4) * 4, z = Math.round(p.z / 4) * 4;
    const corridors = [], endpoints = [];
    if (land(x, z)) {
      if (p.x !== x || p.z !== z) corridors.push(ray(p.x, p.z, x, z));
      for (const [dx, dz] of [[1,0], [-1,0], [0,1], [0,-1]]) {
        let reach = 0;
        for (let i = 1; i <= 24 && land(x + dx * i, z + dz * i); i++) if (i % 4 === 0) reach = i;
        if (reach) corridors.push(ray(x, z, x + reach * dx, z + reach * dz));
      }
    }
    for (let heading = 0; heading < 8; heading++) {
      const dx = Math.cos(heading * Math.PI / 4), dz = Math.sin(heading * Math.PI / 4);
      if (Array.from({ length: 12 }, (_, i) => land(p.x + (i + 1) * dx, p.z + (i + 1) * dz)).every(Boolean))
        endpoints.push({ x: p.x + 12 * dx, z: p.z + 12 * dz });
    }
    return frame(p.x, p.z, { map_corridors: corridors, exploration_points: endpoints });
  }
  let memory = createNavigation(), pos = { x: -20, z: 0 };
  const lab = station(20, 0), kinds = new Set();
  for (let leg = 0; leg < 40 && Math.hypot(pos.x - lab.x, pos.z - lab.z) > 2; leg++) {
    const observation = sense(pos);
    memory = observeNavigation(memory, observation);
    const plan = stationRoute(memory, observation, lab);
    assert.ok(plan, 'An uninspected landward direction remains.');
    kinds.add(plan.kind);
    memory = commitNavigationPlan(memory, plan);
    const from = pos, ticks = Math.ceil(Math.hypot(plan.x - from.x, plan.z - from.z));
    for (let tick = 1; tick <= ticks; tick++) {
      pos = { x: from.x + (plan.x - from.x) * tick / ticks, z: from.z + (plan.z - from.z) * tick / ticks };
      assert.ok(land(pos.x, pos.z), 'A selected movement segment may not cross the inlet.');
      memory = observeNavigation(memory, sense(pos));
    }
    memory = recordNavigationResult(memory, { verb: 'move_to', status: 'succeeded' }, sense(pos), plan);
  }
  assert.ok(Math.hypot(pos.x - lab.x, pos.z - lab.z) <= 2);
  assert.deepEqual(kinds, new Set(['scout', 'route']));
});

test('a native interior stall survives child replacement and reload, permits a detour, and expires', () => {
  let m = createNavigation();
  const clock = { day: 3, time: 0.2 };
  for (const [x,z,cs] of [
    [8,0,[ray(8,0,24,0),ray(8,0,8,8)]],
    [8,8,[ray(8,8,24,8)]],
    [24,8,[ray(24,8,24,0)]],
  ]) m = observeNavigation(m, frame(x,z,{ world: clock, map_corridors: cs }));
  const lab = { ...station(24,0), approach: { reachable: true, x: 22, z: 0 } };
  const o = frame(8,0,{ world: clock, structures: [lab] });
  const plan = { navigation: stationRoute(m, o, lab) };
  const failed = { verb: 'move_to', status: 'failed', args: { x: 22, z: 0 },
    error: 'Movement stalled for 4 seconds without 0.25 units of displacement; replan the approach' };
  assert.deepEqual(recordNavigationResult(m, { ...failed, status: 'cancelled' }, o, plan).stalls, []);
  assert.deepEqual(recordNavigationResult(m, { ...failed, error: 'Player is busy' }, o, plan).stalls, []);
  m = restoreNavigation(snapshotNavigation(recordNavigationResult(m, failed, o, plan)));
  assert.equal(m.stalls.length, 1);
  const around = stationRoute(m, o, lab);
  assert.equal(around.kind, 'route');
  assert.deepEqual([around.x, around.z], [8, 8], 'A different surveyed leg is selected after reload.');
  const expired = observeNavigation(m, { ...o, world: { day: 4, time: 0.21 } });
  assert.deepEqual(expired.stalls, []);
  assert.equal(stationRoute(expired, o, lab).x, 22);
});

test('visible pond and boulder colliders exclude old straight corridors until the path clears', () => {
  let memory = createNavigation();
  for (const [x,z,cs] of [[8,0,[ray(8,0,24,0),ray(8,0,8,8)]],
    [8,8,[ray(8,8,24,8)]], [24,8,[ray(24,8,24,0)]]]) {
    memory = observeNavigation(memory, frame(x,z,{map_corridors:cs}));
  }
  const lab = { ...station(24,0), approach:{reachable:true,x:22,z:0} };
  const view = obstacles => frame(8,0,{structures:[lab],obstacles});
  const pond = {x:10.1,z:0,clearance:2.4}, rock = {x:15,z:0.8,clearance:1.5};
  const detour = stationRoute(memory, view([pond, rock]), lab);
  assert.deepEqual([detour.x, detour.z], [8,8]);
  const direct = stationRoute(memory, view([]), lab);
  assert.deepEqual([direct.x, direct.z], [22,0]);
});

test('a turn inside one walked sampling interval does not create an owner-to-entry or actor-to-anchor chord', () => {
  // Wilson walked up then right around a narrow inlet. The diagonal (0,0)
  // to (2,2) would cut water. The new survey starts at (2,2) and proves a
  // separate, short leg to its own grid origin (4,4).
  let m = observeNavigation(createNavigation(), frame(0,0));
  m = observeNavigation(m, frame(0,2));
  m = observeNavigation(m, frame(2,2,{ map_corridors: [ray(2,2,4,4), ray(4,4,24,4)] }));
  assert.equal(m.nodes.length, 2, 'Preserve the observed right-angle corner.');
  assert.equal(m.nodes.at(-1).grid.entry_x, 2);
  assert.equal(stationRoute(m, frame(0,0), station(24,4)), null, 'The stored grid is disconnected from its owner.');
  assert.equal(stationRoute(m, frame(0.3,0.1), station(24,4)), null, 'Being near the last node supplies no new leg.');
  const inView = frame(2,0,{ exploration_points: [{ x:2,z:12 }] });
  const joined = stationRoute(m, inView, station(24,4));
  assert.equal(joined.kind, 'route', 'A fresh real land intersection can join that grid.');
  assert.deepEqual([joined.x,joined.z], [2,2]);
});

test('passive frogs leaving sight do not reopen the interrupted station approach; memory expires', () => {
  const lab = station(-50, 0);
  const frog = { target_id: 'fresh-frog', prefab: 'frog', x: 4, z: 0, targeting_player: false };
  let m = createNavigation();
  const sample = (x, time, threats, endpoints) => frame(x, 0, { world: { day: 8, time }, threats, exploration_points: endpoints });
  let o = sample(18, 0.2, [frog], [{ x:6,z:0 }, { x:30,z:0 }]);
  m = observeNavigation(m,o);
  assert.equal(stationRoute(m,o,lab).x, 30, 'The outward leg is immediately available.');
  for (let i = 1; i <= 6; i++) {
    o = sample(20, 0.2 + i / 500, [], [{ x:8,z:0 }, { x:20,z:12 }]);
    m = observeNavigation(m,o);
    const around = stationRoute(m,o,lab);
    assert.deepEqual([around.x,around.z], [20,12], 'A recently seen frog still screens its actual position.');
  }
  assert.ok(!JSON.stringify(snapshotNavigation(m)).includes('fresh-frog'), 'Moving frog sightings are session-local.');
  m = observeNavigation(m,sample(34,0.22,[{ ...frog, targeting_player:true }],[]));
  assert.equal(m.recent_hazards.length,0, 'Current hostile pursuit supersedes a passive sighting.');
  m = observeNavigation(m,sample(34,0.23,[frog],[]));
  o = sample(20,0.31,[],[{ x:8,z:0 }, { x:20,z:12 }]);
  m = observeNavigation(m,o);
  assert.equal(m.recent_hazards.length,0);
  assert.equal(stationRoute(m,o,lab).x,8, 'After the timeout the former passage is eligible again.');
});

test('the moving pigman from the live shore encounter keeps one safe flank until Wilson passes', () => {
  let m = createNavigation();
  const lab = station(436,-4), grid = [
    [400,-4,[ray(400,-4,424,-4),ray(400,-4,400,-24)]],
    [424,-4,[ray(424,-4,436,-4)]],
    [400,-24,[ray(400,-24,424,-24)]],
    [424,-24,[ray(424,-24,436,-24)]],
    [436,-24,[ray(436,-24,436,-4)]],
  ];
  for (const [x,z,corridors] of grid) m = observeNavigation(m,frame(x,z,{ map_corridors:corridors }));
  const mob = (x,z) => ({ prefab:'pigman', target_id:'transformed', x, z, werepig:true, targeting_player:false, hazard:'hostile_tag' });
  const sight = (x,z,time,mob) => frame(x,z,{ world:{ day:8,time }, threats:[mob] });
  const o = sight(400,-4,0.4,mob(413.5,-2.4));
  m = observeNavigation(m,o);
  const first = stationRoute(m,o,lab);
  assert.equal(first.kind,'route');
  assert.equal(first.z,-24);
  assert.equal(first.exploration.destination.kind,'station_detour');
  m = commitNavigationPlan(m,first);
  const partial = frame(400,-12,{ world:{ day:8,time:0.405 }, threats:[mob(410.6,-2.7)],
    map_corridors:[ray(400,-12,400,-24),ray(400,-12,400,-4)] });
  m = observeNavigation(m,partial);
  const ongoing = stationRoute(m,partial,lab);
  assert.equal(ongoing.z,-24);
  assert.deepEqual(ongoing.exploration.destination,first.exploration.destination, 'A changed mob position does not reverse an open flank.');
  const lost = frame(400,-12,{ world:{ day:8,time:0.41 }, threats:[], map_corridors:partial.map_corridors });
  m = observeNavigation(m,lost);
  assert.equal(m.recent_hazards.length,1);
  const normal = frame(400,-12,{ world:{ day:8,time:0.415 }, threats:[], mobs:[
    { ...mob(410.6,-2.7), werepig:false, hostile:false },
  ] });
  m = observeNavigation(m,normal);
  assert.equal(m.recent_hazards.length,0, 'Seeing an ordinary, non-hostile pig clears the transient hostile hint.');
});

test('day-five house approach stays open beside an idle resident but closes on actual aggression', () => {
  const house = { prefab: 'pighouse', x: 117.94, z: 18.36,
    approach: { reachable: true, x: 117.94, z: 18.36 } };
  const resident = { prefab: 'pigman', target_id: 'resident', x: 119.4114, z: 19.3652,
    targeting_player: false, attacking: false, hazard: 'hostile_tag' };
  const packet = mob => frame(109.5239, 2.1027, { world: { day: 5, time: 0.71324 },
    structures: [house], threats: [mob] });
  let m = createNavigation();
  for (const threat of [
    { ...resident, targeting_player: true, hazard: 'attacking_player' },
    { ...resident, attacking: true },
    { ...resident, werepig: true, hazard: 'aggressive_species' },
  ]) {
    m = observeNavigation(m, packet(threat));
    assert.equal(m.recent_hazards[0]?.kind, 'hostile_pig');
    assert.equal(stationRoute(m, packet(threat), house), null);
    m = observeNavigation(m, packet(resident));
    assert.equal(m.recent_hazards.length, 0, 'A fresh idle sighting clears the previous transient obstruction.');
    const route = stationRoute(m, packet(resident), house);
    assert.deepEqual([route.x, route.z], [house.x, house.z]);
  }
});

test('an obstruction further along a trail affects the path at its fork', () => {
  let m = createNavigation();
  const lab = station(436,0);
  for (const [x,z,cs] of [[380,0,[ray(380,0,404,0),ray(380,0,380,16)]],[404,0,[ray(404,0,428,0)]],
    [428,0,[ray(428,0,436,0)]],[380,16,[ray(380,16,404,16)]],[404,16,[ray(404,16,428,16)]],
    [428,16,[ray(428,16,436,16)]],[436,16,[ray(436,16,436,0)]]]) {
    m = observeNavigation(m,frame(x,z,{ map_corridors:cs }));
  }
  const route = stationRoute(m,frame(380,0),lab,{ unsafe:(from,to) =>
    Math.abs(from.z) < 10 && Math.abs(to.z) < 10 && Math.min(from.x,to.x) <= 412 && Math.max(from.x,to.x) >= 412 });
  assert.equal(route.kind,'route');
  assert.deepEqual([route.x,route.z],[380,16], 'An apparently free first step down a dead end is never dispatched.');
});
