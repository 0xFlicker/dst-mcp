import { test } from 'node:test';
import assert from 'node:assert/strict';
import { surveyBaseSites } from '../src/base-site.mjs';
import { createNavigation, observeNavigation, restoreNavigation, snapshotNavigation } from '../src/navigation.mjs';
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

test('carry a buffered engine along witnessed steps toward a surveyed site without a speculative shortcut', () => {
  const obs = state();
  obs.recipes.researchlab2.buffered = true;
  obs.structures = [mark('cave_entrance', 0)];
  const nav = createNavigation();
  // The surveyed field lies around a bend. Its exact site is beyond the
  // cave setback. Only the walked corner is reachable from Wilson.
  nav.nodes = [turf(0, 0), turf(0, 8), turf(8, 8), turf(16, 8), turf(24, 8), turf(32, 8), turf(40, 8)]
    .map((p, i) => ({ ...p, id: i + 1 }));
  nav.edges = nav.nodes.slice(1).map((n, i) => ({ a: i + 1, b: n.id, key: `${i+1}:${n.id}` }));
  nav.last = 1;
  nav.coverage = forest(40).map(p => ({ ...p, z: p.z + 8 }));
  const plan = planSurvival(obs, goal, { navigation: nav });
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 0, z: 8 } });
  assert.match(plan.reason, /cave mouth/);
  nav.edges = nav.edges.slice(1);
  assert.equal(planSurvival(obs, goal, { navigation: nav }).status, 'blocked');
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
