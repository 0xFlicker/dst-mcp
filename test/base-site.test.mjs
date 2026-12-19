import { test } from 'node:test';
import assert from 'node:assert/strict';
import { surveyBaseSites } from '../src/base-site.mjs';
import { commitNavigationPlan, createNavigation, observeNavigation, restoreNavigation, snapshotNavigation } from '../src/navigation.mjs';
import { planSurvival } from '../src/survival.mjs';

const goal = { type: 'craft', recipe: 'researchlab2' };
const turf = (x, z, terrain_class = 'forest') => ({ x, z, terrain_class, passable: true });
const forest = x => [turf(x, 0), turf(x + 12, 0), turf(x - 12, 0), turf(x, 12)];
const mark = (prefab, x, z = 0) => ({ prefab, x, z, target_id: prefab });
function state() {
  return {
    lifecycle: 'in_game', world: { day: 2, phase: 'day', time_to_night: 240 },
    player: { x: 0, z: 0, health: { current: 150 }, hunger: { current: 100 }, in_light: true },
    inventory: { counts: { torch: 1, twigs: 2, cutgrass: 2, boards: 4, cutstone: 2, transistor: 2 },
      items: [{ prefab: 'torch', item_id: 't', count: 1, percent: 1, location: 'inventory' }], equipped: {} },
    recipes: {
      researchlab2: { structure: true, product: 'researchlab2', can_build: true, placement: { x: 2, z: 0 },
        ingredients: [{ prefab: 'boards', amount: 4 }, { prefab: 'cutstone', amount: 2 }, { prefab: 'transistor', amount: 2 }] },
    },
    map_samples: forest(2), exploration_points: [], targets: [], structures: [], threats: [],
  };
}

test('nearest gold, roads and small dirt patches can coexist with an eligible site; observed access improves its rank', () => {
  const obs = state();
  const site = obs.recipes.researchlab2.placement;
  obs.targets.push(mark('rock2', 1));
  obs.map_samples.push(turf(4, 0, 'dirt'));
  const first = surveyBaseSites(obs)(site);
  assert.equal(first.reason, undefined);
  obs.structures.push(mark('wormhole', 20), mark('pigking', 60));
  assert.ok(surveyBaseSites(obs)(site).access > first.access);
  obs.map_samples.push(turf(19, 9, 'rocky'), turf(0, -15, 'grassland'));
  assert.match(surveyBaseSites(obs)(site).reason, /Mosaic/);
});

test('a visible grave keeps a permanent engine buffered even on otherwise suitable forest', () => {
  const obs = state();
  obs.structures = [mark('gravestone', 16)];
  assert.match(surveyBaseSites(obs)(obs.recipes.researchlab2.placement).reason, /gravestone/);
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'precraft', args: { recipe: 'researchlab2' } });
});

test('precraft in prototype range, carry the kit away from an unsuitable site, then place at a newly surveyed location', () => {
  const obs = state();
  obs.structures = [mark('multiplayer_portal', 30)];
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'precraft', args: { recipe: 'researchlab2' } });
  obs.recipes.researchlab2.buffered = true;
  const unavailable = planSurvival(obs, goal);
  assert.equal(unavailable.status, 'blocked');
  assert.match(unavailable.reason, /spawn portal/);
  obs.exploration_points = [turf(12, 0), turf(-12, 0)];
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'move_to', args: { x: -12, z: 0 } });
  obs.player.x = -60;
  obs.recipes.researchlab2.placement = { x: -58, z: 0 };
  obs.map_samples = forest(-58);
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'craft', args: { recipe: 'researchlab2', x: -58, z: 0 } });
});

test('buffering an engine at an excluded site at night waits for stationary light', () => {
  const obs = state();
  obs.world = { day: 2, phase: 'night', time_to_night: 0 };
  obs.structures = [mark('multiplayer_portal', 0), mark('researchlab', 2)];
  const torch = obs.inventory.items[0];
  torch.location = 'equipped';
  obs.inventory.equipped.hands = torch;
  const dark = planSurvival(obs, goal);
  assert.equal(dark.status, 'waiting');
  assert.match(dark.reason, /stationary light/);

  obs.lights = [{ target_id: 'campfire', prefab: 'campfire', x: 0, z: 0, radius: 4 }];
  const lit = planSurvival(obs, goal);
  assert.deepEqual(lit.command, { verb: 'precraft', args: { recipe: 'researchlab2' } });
  assert.deepEqual(lit.workspace, { x: 0, z: 0 });
});

test('remembered meteor evidence survives mining, a restart and a subsequent safe-looking patch of turf', () => {
  const obs = state();
  obs.structures = [mark('rock_moon', 0)];
  let nav = observeNavigation(createNavigation(), obs);
  obs.structures = [];
  obs.world.time = 0.1;
  nav = restoreNavigation(snapshotNavigation(observeNavigation(nav, obs)));
  assert.equal(nav.structures.some(s => s.prefab === 'rock_moon'), false);
  assert.match(surveyBaseSites(obs, nav)({ x: 88, z: 0 }).reason, /moon boulder/);
  assert.equal(planSurvival(obs, goal, { navigation: nav }).command.verb, 'precraft');
});

test('click the surveyed build site within range even when the recorded walk went around a bend', () => {
  const obs = state();
  obs.recipes.researchlab2.buffered = true;
  obs.structures = [mark('cave_entrance', 0)];
  const nav = createNavigation();
  // Wilson previously stood at the dry field beyond the cave setback.
  nav.nodes = [turf(0, 0), turf(0, 8), turf(8, 8), turf(16, 8), turf(24, 8), turf(32, 8), turf(40, 8)]
    .map((p, i) => ({ ...p, id: i + 1 }));
  nav.edges = nav.nodes.slice(1).map((n, i) => ({ a: i + 1, b: n.id, key: `${i+1}:${n.id}` }));
  nav.last = 1;
  nav.coverage = forest(40).map(p => ({ ...p, z: p.z + 8 }));
  const plan = planSurvival(obs, goal, { navigation: nav });
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 40, z: 8, native_route: true } });
  assert.match(plan.reason, /cave mouth/);
  nav.edges = nav.edges.slice(1);
  assert.deepEqual(planSurvival(obs, goal, { navigation: nav }).command, plan.command);
});

test('a buffered engine can leave a revealed roadless spur via a surveyed corridor beyond walked ground', () => {
  const obs = state();
  Object.assign(obs.player, { x: 60, z: 8 });
  Object.assign(obs.recipes.researchlab2, { buffered: true, placement: { x: 62, z: 8 } });
  obs.map_samples = [turf(60,-24), turf(48,-24), turf(72,-24), turf(60,-36)];
  obs.exploration_points = [turf(60,-4)];
  const nav = createNavigation();
  nav.landmark_history = [{ prefab: 'multiplayer_portal', x: 0, z: 0, present: true }];
  nav.nodes = [-8,-4,0,4,8].map((z, i) => ({ ...turf(60,z), id: i + 1 }));
  nav.edges = nav.nodes.slice(1).map(n => ({ a: n.id - 1, b: n.id, key: `${n.id-1}:${n.id}` }));
  nav.last = 5;
  const corridor = { x: 60, z: -8, min_x: 60, max_x: 60, min_z: -24, max_z: 0, entry_x: 60, entry_z: -8 };
  nav.nodes[0].grid = corridor;
  const retreat = planSurvival(obs, goal, { navigation: nav });
  assert.equal(retreat.command?.verb, 'move_to');
  assert.equal(retreat.command.args.x, 60);
  assert.ok(retreat.command.args.z < 8 && retreat.command.args.z >= -24);

  delete nav.nodes[0].grid;
  assert.equal(planSurvival(obs, goal, { navigation: nav }).status, 'blocked',
    'Revealed forest alone supplies no route through a shore obstacle.');
});

test('overlapping meteor exclusions keep a reachable frontier through locally worse travel legs', () => {
  const obs = state();
  obs.recipes.researchlab2.buffered = true;
  Object.assign(obs.player, { x: 214, z: 28 });
  let nav = createNavigation();
  // Rounded client sightings from the day-two reversal between z=16 and z=28.
  nav.landmark_history = [[173,19], [197.5,-21.6], [257.4,6.2], [234.6,61.7], [246.5,54.2]]
    .map(([x, z]) => ({ prefab: 'burntground', x, z, present: true }));
  const path = [];
  for (let x = 214; x >= 118; x -= 4) path.push(turf(x, 28));
  for (let z = 24; z >= -56; z -= 4) path.push(turf(116, z));
  nav.nodes = path.map((p, i) => ({ ...p, id: i + 1 }));
  nav.edges = nav.nodes.slice(1).map(n => ({ a: n.id - 1, b: n.id, key: `${n.id-1}:${n.id}` }));
  const destination = { ...turf(70, -56), anchor: nav.nodes.at(-1).id };
  nav.frontiers = [{ ...turf(267,19), anchor: 1 }, destination];
  const assess = surveyBaseSites(obs, nav);
  assert.ok(assess(destination).clearance > assess(obs.player).clearance);
  for (let i = 0; i < 6; i++) {
    const { x, z } = obs.player;
    obs.recipes.researchlab2.placement = { x: x + 2, z };
    obs.exploration_points = [turf(x, z - 12), turf(x, z + 12)];
    const plan = planSurvival(obs, goal, { navigation: nav });
    assert.equal(plan.command?.verb, 'move_to');
    assert.deepEqual([plan.exploration?.destination.x, plan.exploration?.destination.z], [70, -56]);
    if (!i) assert.ok(assess(plan.command.args).clearance < assess(obs.player).clearance);
    // Straight samples can share one click. At the elbow, follow the
    // witnessed turn before continuing down the second straight.
    const next = plan.command.args;
    if (x > 118) assert.ok(next.x >= 118 && next.x < x && next.z === 28);
    else if (x === 118) assert.deepEqual([next.x, next.z], [116, 24]);
    else assert.ok(next.x === 116 && next.z < z && next.z >= -56);
    nav = commitNavigationPlan(nav, plan);
    Object.assign(obs.player, plan.command.args);
  }
  assert.deepEqual([obs.player.x, obs.player.z], [116, -56]);
});

test('unknown or cave-adjacent terrain defers a lasting engine; in-field science can still unlock tools', () => {
  const obs = state();
  obs.map_samples = [];
  assert.equal(planSurvival(obs, goal).command.verb, 'precraft');
  obs.map_samples = forest(2);
  obs.structures = [mark('cave_entrance_open', 23)];
  assert.equal(planSurvival(obs, goal).command.verb, 'precraft');
  obs.recipes.researchlab = { product: 'researchlab', structure: true, can_build: true, placement: { x: 2, z: 0 },
    ingredients: [{ prefab: 'goldnugget', amount: 1 }] };
  obs.inventory.counts.goldnugget = 1;
  const field = planSurvival(obs, { type: 'craft', recipe: 'researchlab' }, { autumn_progression: true });
  assert.deepEqual(field.command, { verb: 'craft', args: { recipe: 'researchlab', temporary: true, x: 2, z: 0 } });
});
