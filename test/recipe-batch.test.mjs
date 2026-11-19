import { test } from 'node:test';
import assert from 'node:assert/strict';
import { alchemyBatch } from '../src/recipe-batch.mjs';
import { planSurvival } from '../src/survival.mjs';

const recipe = (product, materials, fields = {}) => ({
  product, ingredients: Object.entries(materials).map(([prefab, amount]) => ({ prefab, amount })), can_build: true, ...fields,
});

function observedRecipes() {
  return {
    boards: recipe('boards', { log: 4 }),
    cutstone: recipe('cutstone', { rocks: 3 }),
    transistor: recipe('transistor', { goldnugget: 2, cutstone: 1 }),
    researchlab2: recipe('researchlab2', { boards: 4, cutstone: 2, transistor: 2 },
      { structure: true, needs_prototyper: true, can_build: false, placement: { x: 1, z: 0 } }),
    researchlab: recipe('researchlab', { log: 4, rocks: 4, goldnugget: 1 }, { structure: true, placement: { x: 2, z: 0 } }),
    torch: recipe('torch', { twigs: 2, cutgrass: 2 }),
  };
}

function batch(counts, recipes = observedRecipes()) {
  return alchemyBatch(recipes, prefab => counts[prefab] ?? 0);
}

function state(counts) {
  return {
    lifecycle: 'in_game', world: { day: 3, phase: 'day', time_to_night: 300 },
    player: { x: 0, z: 0, health: { current: 150 }, hunger: { current: 130 }, in_light: true, skills: ['wilson_torch_7'] },
    inventory: { counts: { twigs: 2, cutgrass: 2, torch: 1, ...counts },
      items: [{ item_id: 'torch', prefab: 'torch', count: 1, percent: 0.9, location: 'inventory' }], equipped: {}, full: false },
    structures: [{ prefab: 'researchlab', target_id: 'lab', x: 10, z: 0, approach: { reachable: true, x: 8, z: 0 } }],
    map_samples: [[1, 0], [13, 0], [-11, 0], [1, 12]].map(([x, z]) => ({ x, z, terrain_class: 'forest', passable: true })),
    recipes: observedRecipes(), targets: [], threats: [], exploration_points: [{ x: 5, z: 0 }],
  };
}

const goal = { type: 'craft', recipe: 'researchlab2' };
const deficits = result => Object.fromEntries(result.missing.map(({ prefab, amount }) => [prefab, amount]));

test('engine batch scales shared nested inputs once and credits carried refinements including house salvage', () => {
  assert.deepEqual(deficits(batch({})), { log: 16, rocks: 12, goldnugget: 4 });
  assert.deepEqual(deficits(batch({ boards: 2, cutstone: 2 })), { log: 8, rocks: 6, goldnugget: 4 });
  assert.deepEqual(deficits(batch({ boards: 2, cutstone: 2, transistor: 1, rocks: 2 })), { log: 8, rocks: 1, goldnugget: 2 });
  const ready = batch({ boards: 4, cutstone: 2, transistor: 2 });
  assert.deepEqual(ready.missing, []);
  assert.deepEqual(ready.crafts, []);
});

test('multiple output refinements carry surplus between branches and unused optional gold conversion is not required', () => {
  const recipes = observedRecipes();
  recipes.cutstone.amount = 3;
  recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 4 });
  assert.deepEqual(deficits(batch({}, recipes)), { log: 16, rocks: 6, goldnugget: 4 });
  recipes.transistor.supported = false;
  assert.equal(batch({}, recipes).unavailable, 'transistor');
  assert.equal(batch({ transistor: 2 }, recipes).unavailable, undefined);
});

test('the planner gathers the last raw input before refining or returning for the engine', () => {
  const obs = state({ log: 16, rocks: 12, goldnugget: 3 });
  obs.targets = [{ target_id: 'last-gold', prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP', x: 4, z: 0, distance: 4 }];
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'harvest', args: { target_id: 'last-gold' } });
  obs.inventory.counts.goldnugget++;
  obs.targets = [];
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'move_to', args: { x: 8, z: 0 } });
  obs.player.x = 8;
  obs.recipes.researchlab2.needs_prototyper = false;
  const crafted = [];
  for (let i = 0; i < 11; i++) {
    const cmd = planSurvival(obs, goal).command;
    assert.equal(cmd.verb, 'craft');
    const name = cmd.args.recipe;
    for (const { prefab, amount } of obs.recipes[name].ingredients) {
      assert.ok(obs.inventory.counts[prefab] >= amount);
      obs.inventory.counts[prefab] -= amount;
    }
    obs.inventory.counts[name] = (obs.inventory.counts[name] ?? 0) + 1;
    crafted.push(name);
    const engine = obs.recipes.researchlab2;
    engine.can_build = engine.ingredients.every(({ prefab, amount }) => obs.inventory.counts[prefab] >= amount);
  }
  assert.deepEqual(crafted, ['boards', 'boards', 'boards', 'boards', 'cutstone', 'cutstone', 'cutstone', 'cutstone', 'transistor', 'transistor', 'researchlab2']);
  obs.structures.push({ prefab: 'researchlab2', target_id: 'engine', x: 9, z: 0 });
  assert.equal(planSurvival(obs, goal).status, 'succeeded');
});

test('prefer observed refined drops and only use a pig house when the source policy permits it', () => {
  const obs = state({ log: 8, rocks: 12, goldnugget: 4, hammer: 1 });
  const hammer = { item_id: 'hammer', prefab: 'hammer', percent: 1, location: 'equipped', equipped: 'hands' };
  obs.inventory.items.push(hammer);
  obs.inventory.equipped.hands = hammer;
  const house = { target_id: 'house', prefab: 'pighouse', action: 'HAMMER', products: ['pigskin', 'boards', 'cutstone'],
    x: 2, z: 0, distance: 2, approach: { reachable: true } };
  obs.targets = [house];
  assert.notEqual(planSurvival(obs, goal).command?.args.target_id, 'house');
  const memory = { sources: { pighouse: true } };
  assert.deepEqual(planSurvival(obs, goal, memory).command, { verb: 'work', args: { target_id: 'house' } });
  obs.targets.push({ target_id: 'dropped', prefab: 'boards', product: 'boards', action: 'PICKUP', x: 3, z: 0, distance: 3 });
  assert.deepEqual(planSurvival(obs, goal, memory).command, { verb: 'harvest', args: { target_id: 'dropped' } });
  obs.inventory.counts.log = 16;
  obs.inventory.counts.goldnugget = 3;
  obs.targets = [house];
  assert.notEqual(planSurvival(obs, goal, memory).command?.args.target_id, 'house', 'A house cannot supply the missing gold.');
});

test('a local replacement station collects its own share and a buffered engine can be placed straight away', () => {
  const obs = state({ log: 16, rocks: 12, goldnugget: 4 });
  obs.structures = [];
  obs.targets = [{ target_id: 'logs', prefab: 'log', product: 'log', action: 'PICKUP', x: 2, z: 0, distance: 2 }];
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'harvest', args: { target_id: 'logs' } });
  Object.assign(obs.inventory.counts, { log: 0, rocks: 0, goldnugget: 0 });
  Object.assign(obs.recipes.researchlab2, { buffered: true, can_build: true });
  assert.deepEqual(planSurvival(obs, goal).command, { verb: 'craft', args: { recipe: 'researchlab2', x: 1, z: 0 } });
});
