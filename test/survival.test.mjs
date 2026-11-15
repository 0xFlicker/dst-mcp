import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt } from '../src/survival.mjs';
import { createNavigation, observeNavigation, blockNavigationEdge } from '../src/navigation.mjs';

function recipe(product, ingredients, extra = {}) {
  return { product, ingredients: Object.entries(ingredients).map(([prefab, amount]) => ({ prefab, amount })), can_build: true, known: true, ...extra };
}

function observation() {
  return {
    lifecycle: 'in_game', player: { x: 0, z: 0, busy: false, controls_enabled: true,
      health: { current: 150, percent: 1 }, hunger: { current: 100 }, in_light: true },
    world: { day: 1, phase: 'day', time_to_night: 300 },
    inventory: { counts: { cutgrass: 4, twigs: 4 }, items: [], equipped: {}, full: false },
    targets: [], structures: [], threats: [], exploration_points: [],
    recipes: {
      torch: recipe('torch', { cutgrass: 2, twigs: 2 }),
      axe: recipe('axe', { twigs: 1, flint: 1 }),
      pickaxe: recipe('pickaxe', { twigs: 2, flint: 2 }),
      researchlab: recipe('researchlab', { goldnugget: 1, log: 4, rocks: 4 }, { structure: true, placement: { x: 2, z: 0 } }),
      backpack: recipe('backpack', { cutgrass: 4, twigs: 4 }, { known: false, needs_prototyper: true, can_build: false }),
      rope: recipe('rope', { cutgrass: 3 }),
      armorwood: recipe('armorwood', { log: 8, rope: 2 }),
    },
  };
}

function addItem(state, prefab, extra = {}) {
  const item = { item_id: String(state.inventory.items.length + 10), prefab, count: 1, location: 'inventory', ...extra };
  state.inventory.items.push(item);
  state.inventory.counts[prefab] = (state.inventory.counts[prefab] ?? 0) + item.count;
  if (item.equipped) state.inventory.equipped[item.equipped] = item;
  return item;
}

const gather = { type: 'gather', product: 'flint', count: 2 };

test('gather repeats from inventory evidence, skipping failed targets', () => {
  const state = observation();
  state.targets = [
    { target_id: '100', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 1 },
    { target_id: '101', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 2 },
  ];
  const memory = createSurvivalMemory(state);
  const first = planSurvival(state, gather, memory);
  assert.deepEqual(first.command, { verb: 'harvest', args: { target_id: '100' } });
  const failed = recordSurvivalResult(memory, { ...first.command, status: 'failed' }, state);
  assert.deepEqual(planSurvival(state, gather, failed).command.args, { target_id: '101' });
  assert.deepEqual(memory.failed_targets, [], 'Memory update must not mutate callers or read-only plans.');
  const dispatched = recordSurvivalResult(memory, { ...first.command, status: 'succeeded' }, state);
  assert.equal(planSurvival(state, gather, dispatched).status, 'running', 'Acknowledged harvest is not inventory evidence.');
  state.inventory.counts.flint = 2;
  assert.equal(planSurvival(state, gather, dispatched).status, 'succeeded');
});

test('torch reserves use the current game recipe, not hardcoded ingredients', () => {
  const state = observation();
  state.recipes.torch = recipe('torch', { cutgrass: 7, twigs: 5 });
  state.targets = [{ target_id: '1', prefab: 'grass', product: 'cutgrass', action: 'PICK', distance: 1 }];
  const plan = planSurvival(state, gather);
  assert.equal(plan.preparing, 'torch');
  assert.deepEqual(plan.deficits, [{ prefab: 'cutgrass', amount: 10 }]);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: '1' } });
});

test('crafting preserves enough grass and twigs for replacement light', () => {
  const state = observation();
  state.inventory.counts.flint = 1;
  state.targets = [{ target_id: '1', prefab: 'sapling', product: 'twigs', action: 'PICK', distance: 1 }];
  const plan = planSurvival(state, { type: 'craft', recipe: 'axe' });
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: '1' } });
  assert.deepEqual(plan.deficits, [{ prefab: 'twigs', amount: 1 }]);
  state.inventory.counts.twigs = 5;
  assert.deepEqual(planSurvival(state, { type: 'craft', recipe: 'axe' }).command, { verb: 'craft', args: { recipe: 'axe' } });
});

test('science dependency chain crafts and equips a pickaxe before mining gold', () => {
  const state = observation();
  state.inventory.counts.twigs = 10;
  state.inventory.counts.cutgrass = 8;
  state.inventory.counts.flint = 2;
  state.targets = [{ target_id: '5', prefab: 'rock2', products: ['rocks', 'flint', 'goldnugget'], action: 'MINE', required_tool: 'pickaxe', distance: 5 }];
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
  const item = addItem(state, 'pickaxe');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: item.item_id } });
  state.inventory.equipped.hands = item;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: '5' } });
  state.targets = [{ target_id: '6', prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP', distance: 5 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: '6' } });
});

test('science and backpack goal reserves backpack ingredients before leaving to mine', () => {
  const state = observation();
  state.targets = [{ target_id: '1', prefab: 'grass', product: 'cutgrass', action: 'PICK', distance: 2 }];
  const plan = planSurvival(state, { type: 'science_and_backpack' });
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: '1' } });
  assert.deepEqual(plan.deficits, [{ prefab: 'cutgrass', amount: 4 }]);
  assert.match(plan.reason, /backpack/);
  assert.equal(plan.safety, undefined, 'Gathering backpack extras must remain interruptible when night approaches.');
});

test('a rock cannot bootstrap a pickaxe without loose flint', () => {
  const state = observation();
  state.inventory.counts.twigs = 6;
  state.targets = [{ target_id: '5', prefab: 'rock1', products: ['rocks', 'flint'], action: 'MINE', required_tool: 'pickaxe', distance: 5 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  const plan = planSurvival(state, gather, createSurvivalMemory(state));
  assert.equal(plan.command.verb, 'move_to');
  assert.match(plan.reason, /Loose flint/);
});

test('refining recurses through observed rope recipe and repeats until count is met', () => {
  const state = observation();
  state.inventory.counts.log = 8;
  state.inventory.counts.cutgrass = 8;
  const goal = { type: 'craft', recipe: 'log_suit' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'rope' } });
  state.inventory.counts.rope = 1;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'rope' } });
  state.inventory.counts.rope = 2;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'armorwood' } });
});

test('structure placement comes from client validation and command acceptance is not completion', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { goldnugget: 1, log: 4, rocks: 4 });
  const goal = { type: 'craft', recipe: 'science_machine' };
  const plan = planSurvival(state, goal);
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'researchlab', x: 2, z: 0 } });
  let memory = recordSurvivalResult(createSurvivalMemory(state), { ...plan.command, status: 'succeeded', result: { built: true } }, state);
  assert.equal(planSurvival(state, goal, memory).status, 'running', 'Needs a witnessed structure, not the submitted recipe.');
  state.structures = [{ target_id: '90', prefab: 'researchlab', x: 2, z: 0 }];
  memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded' }, state);
  state.structures = [];
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded', 'Previously witnessed structures remain player memory.');
  assert.equal(planSurvival(state, { ...goal, count: 2 }, memory).status, 'blocked');
});

test('backpack prototyping approaches the observed science machine and equips the result', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { cutgrass: 8, twigs: 8 });
  state.structures = [{ target_id: '90', prefab: 'researchlab', x: 10, z: 0 }];
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: 8, z: 0 } });
  state.player.x = 8;
  state.recipes.backpack.can_build = true;
  state.recipes.backpack.needs_prototyper = false;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'backpack' } });
  const pack = addItem(state, 'backpack');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: pack.item_id } });
  state.inventory.equipped.body = pack;
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('a backpack crafted onto the ground with occupied body is picked up before another craft', () => {
  const state = observation();
  const armor = addItem(state, 'armorwood', { location: 'equipped', equipped: 'body' });
  addItem(state, 'torch', { count: 2, percent: 1 });
  state.structures = [{ target_id: 'machine', prefab: 'researchlab', x: 2, z: 0 }];
  state.recipes.backpack.can_build = true;
  const goal = { type: 'science_and_backpack' };
  let memory = createSurvivalMemory(state, goal);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'backpack' } });
  state.inventory.counts.cutgrass = 0;
  state.inventory.counts.twigs = 0;
  state.targets = [
    { target_id: 'new-backpack', prefab: 'backpack', product: 'backpack', action: 'PICKUP', x: 1, z: 0, distance: 1 },
    { target_id: 'grass', prefab: 'grass', product: 'cutgrass', action: 'PICK', x: 2, z: 0, distance: 2 },
  ];
  memory = recordSurvivalResult(memory, { verb: 'craft', args: { recipe: 'backpack' }, status: 'succeeded',
    result: { crafted_ground: true, collected: false, target_id: 'new-backpack' } }, state);
  const pickup = planSurvival(state, goal, memory);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'new-backpack' } });
  assert.deepEqual(planSurvival(state, { type: 'craft', recipe: 'backpack' }, memory).command, pickup.command);
  assert.equal(state.inventory.equipped.body, armor);
  assert.equal(state.inventory.counts.backpack, undefined, 'Ground craft evidence must not invent ownership.');
  memory = recordSurvivalResult(memory, { ...pickup.command, status: 'succeeded', result: { gained: 1 } }, state);
  assert.equal(planSurvival(state, goal, memory).status, 'running', 'A pickup result still needs current inventory evidence.');
  const pack = addItem(state, 'backpack', { item_id: 'new-backpack' });
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: pack.item_id } });
  state.inventory.equipped.body = pack;
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
});

test('ground backpack recovery retains light, food, threat, and failed-pickup guards', () => {
  const state = observation();
  const goal = { type: 'craft', recipe: 'backpack' };
  const target = { target_id: 'pack', prefab: 'backpack', product: 'backpack', action: 'PICKUP', x: 15, z: 0, distance: 15 };
  state.targets = [target];
  state.inventory.counts.cutgrass = 0;
  state.inventory.counts.twigs = 0;
  const torch = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'pack' } },
    'An existing backpack takes priority over gathering replacement-torch reserves in daylight.');
  state.world = { day: 1, phase: 'night', time_to_night: 0 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.equal(planSurvival(state, goal).command.verb, 'harvest');
  state.player.hunger.current = 10;
  const food = addItem(state, 'berries', { can_eat: true });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: food.item_id } });
  state.player.hunger.current = 100;
  state.threats = [{ prefab: 'spider', x: 15, z: 3, distance: Math.hypot(15, 3) }];
  assert.equal(planSurvival(state, goal).status, 'blocked');
  state.threats = [];
  assert.equal(planSurvival(state, goal, { failed_targets: ['pack'] }).status, 'blocked');
});

test('buffered structures place already-consumed materials without gathering them again', () => {
  const state = observation();
  state.recipes.researchlab.buffered = true;
  state.recipes.researchlab.can_build = true;
  const plan = planSurvival(state, { type: 'craft', recipe: 'researchlab' });
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'researchlab', x: 2, z: 0 } });
  assert.deepEqual(plan.deficits, []);
});

test('hunger chooses basic edible food and never automatically eats monster meat', () => {
  const state = observation();
  state.player.hunger.current = 20;
  addItem(state, 'monstermeat', { can_eat: true });
  const carrot = addItem(state, 'carrot', { can_eat: true });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item.prefab !== 'carrot');
  assert.equal(planSurvival(state, gather).status, 'blocked');
  state.targets = [{ target_id: '1', prefab: 'berrybush', product: 'berries', action: 'PICK', distance: 2 }];
  const plan = planSurvival(state, gather);
  assert.equal(plan.safety, 'food');
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: '1' } });
});

test('night safety crafts then equips light before travel, food, or work', () => {
  const state = observation();
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  state.player.in_light = false;
  state.player.hunger.current = 10;
  addItem(state, 'carrot', { can_eat: true });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } });
  const torch = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.equal(planSurvival(state, gather).command.verb, 'eat');
});

test('night work never replaces an equipped torch with a tool', () => {
  const state = observation();
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  addItem(state, 'torch', { percent: 0.8, equipped: 'hands', location: 'equipped' });
  addItem(state, 'pickaxe');
  state.targets = [{ target_id: '5', prefab: 'rock1', products: ['rocks', 'flint'], action: 'MINE', required_tool: 'pickaxe', distance: 5 }];
  const plan = planSurvival(state, gather);
  assert.equal(plan.status, 'waiting');
  assert.match(plan.reason, /torch equipped/);
  assert.equal(planSurvival(state, { type: 'craft', recipe: 'axe' }).status, 'waiting');
  state.world.phase = 'dusk';
  state.world.time_to_night = 14;
  assert.equal(planSurvival(state, gather).status, 'waiting', 'Do not repeatedly equip a tool then interrupt it immediately before night.');
});

test('a low torch is replaced and missing light ingredients in darkness block clearly', () => {
  const state = observation();
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  addItem(state, 'torch', { percent: 0.1, equipped: 'hands', location: 'equipped' });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } });
  const spare = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'equip', args: { item_id: spare.item_id } });
  state.inventory.equipped = {};
  state.inventory.items = [];
  state.inventory.counts = {};
  state.player.in_light = false;
  assert.match(planSurvival(state, gather).reason, /immediate player intervention/);
});

test('two nearly exhausted torches cannot cause an endless equip swap', () => {
  const state = observation();
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  addItem(state, 'torch', { percent: 0.1, equipped: 'hands', location: 'equipped' });
  addItem(state, 'torch', { percent: 0.15 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } });
  const fresh = addItem(state, 'torch', { percent: 0.8 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'equip', args: { item_id: fresh.item_id } });
});

test('survive reserves both first and replacement torch ingredients before dusk', () => {
  const state = observation();
  const goal = { type: 'survive' };
  Object.assign(state.inventory.counts, { cutgrass: 2, twigs: 2 });
  state.targets = [{ target_id: '1', prefab: 'grass', product: 'cutgrass', action: 'PICK', distance: 2 }];
  const reserve = planSurvival(state, goal);
  assert.deepEqual(reserve.command, { verb: 'harvest', args: { target_id: '1' } });
  assert.deepEqual(reserve.deficits, [{ prefab: 'cutgrass', amount: 2 }]);
  Object.assign(state.inventory.counts, { cutgrass: 4, twigs: 4 });
  assert.equal(planSurvival(state, goal).status, 'waiting');
  state.world.phase = 'dusk';
  state.world.time_to_night = 10;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  Object.assign(state.inventory.counts, { cutgrass: 2, twigs: 2 });
  const torch = addItem(state, 'torch', { percent: 1, equipped: 'hands', location: 'equipped' });
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.equal(planSurvival(state, goal).status, 'waiting');
  torch.percent = 0.19;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
});

test('one unheld torch still reserves replacement materials; two usable torches do not', () => {
  const state = observation();
  state.inventory.counts = {};
  addItem(state, 'torch', { percent: 1 });
  state.targets = [
    { target_id: '1', prefab: 'grass', product: 'cutgrass', action: 'PICK', distance: 2 },
    { target_id: '2', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 3 },
  ];
  assert.deepEqual(planSurvival(state, gather).deficits, [{ prefab: 'cutgrass', amount: 2 }]);
  addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'harvest', args: { target_id: '2' } });
});

test('surviving requires a live next daylight observation, not elapsed commands', () => {
  const state = observation();
  const memory = createSurvivalMemory(state);
  const goal = { type: 'survive' };
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  state.world.day = 2;
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  addItem(state, 'torch', { percent: 1, equipped: 'hands', location: 'equipped' });
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  state.world.phase = 'day';
  state.world.time_to_night = 300;
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  state.lifecycle = 'ghost';
  assert.equal(planSurvival(state, goal, memory).status, 'blocked');
});

test('danger and hunger interrupts are actionable and light has priority', () => {
  const state = observation();
  assert.equal(survivalInterrupt(state), null);
  state.world.time_to_night = 14;
  assert.equal(survivalInterrupt(state).kind, 'light');
  state.world.time_to_night = 300;
  state.player.hunger.current = 10;
  assert.equal(survivalInterrupt(state), null, 'Do not repeatedly cancel a food harvest when there is nothing yet to eat.');
  addItem(state, 'carrot', { can_eat: true });
  assert.equal(survivalInterrupt(state).kind, 'food');
  state.threats = [{ prefab: 'spider', distance: 5 }];
  assert.equal(survivalInterrupt(state).terminal, true);
  assert.equal(planSurvival(state, gather).status, 'blocked');
  state.threats = [];
  state.player.health.current = 20;
  assert.equal(survivalInterrupt(state).terminal, true);
});

test('exploration uses only observed local routes and remembers actual movement', () => {
  const state = observation();
  const memory = createSurvivalMemory(state);
  state.exploration_points = [{ x: 12, z: 0 }, { x: 100, z: 0 }, { x: NaN, z: 0 }];
  const plan = planSurvival(state, gather, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  const noMovement = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded' }, state);
  assert.equal(noMovement.exploration_steps, 0, 'Dispatch coordinates are not travelled coordinates.');
  state.player.x = 12;
  const moved = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded' }, state);
  assert.equal(moved.exploration_steps, 1);
  assert.equal(planSurvival(state, gather, moved).status, 'blocked');
  state.exploration_points = [{ x: 24, z: 0 }];
  assert.equal(planSurvival(state, gather, { ...moved, exploration_steps: 40 }).status, 'running', 'New witnessed terrain is not capped by an arbitrary exploration count.');
});

test('resource choice skips an approach near a threat and selects a clear alternative', () => {
  const state = observation();
  state.threats = [{ prefab: 'tallbird', x: 15, z: 0, distance: 15 }];
  state.targets = [
    { target_id: '1', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 12, z: 0, distance: 12 },
    { target_id: '2', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 0, z: 20, distance: 20 },
  ];
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'harvest', args: { target_id: '2' } });
  state.targets.pop();
  const blocked = planSurvival(state, gather);
  assert.equal(blocked.status, 'blocked');
  assert.match(blocked.reason, /tallbird at \(15\.0, 0\.0\)/);
  assert.match(blocked.reason, /choose another route/);
});

test('mining and food gathering reject threats along the approach before equipping tools', () => {
  const state = observation();
  state.threats = [{ prefab: 'spider', x: 15, z: 0, distance: 15 }];
  state.targets = [{ target_id: '1', prefab: 'rock2', products: ['goldnugget'], action: 'MINE', required_tool: 'pickaxe', x: 30, z: 0, distance: 30 }];
  const plan = planSurvival(state, { type: 'gather', product: 'goldnugget', count: 1 });
  assert.equal(plan.status, 'blocked', 'Both endpoints are >10 from the spider, but the path passes through it.');
  assert.equal(plan.command, undefined);
  state.player.hunger.current = 20;
  state.targets = [{ target_id: '2', prefab: 'carrot_planted', product: 'carrot', action: 'PICK', x: 30, z: 0, distance: 30 }];
  assert.match(planSurvival(state, gather).reason, /food has no clear approach/);
});

test('exploration screens entire proposed segments, including endpoints, and clamps to the segment', () => {
  const state = observation();
  state.threats = [{ prefab: 'tallbird', x: 15, z: 0, distance: 15 }];
  state.exploration_points = [{ x: 30, z: 0 }, { x: 0, z: 12 }];
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'move_to', args: { x: 0, z: 12 } });
  state.exploration_points = [{ x: 30, z: 0 }, { x: 12, z: 0 }];
  assert.match(planSurvival(state, gather).reason, /direct approach passes within 10 units/);
  state.threats = [{ prefab: 'tallbird', x: -15, z: 0, distance: 15 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'move_to', args: { x: 12, z: 0 } }, 'A threat behind the segment must not block travel away from it.');
});

test('a threat inside the screening margin permits only outward routes to a clear endpoint', () => {
  const state = observation();
  state.threats = [{ prefab: 'tallbird', x: 9.6, z: 0, distance: 9.6 }];
  state.exploration_points = [{ x: -12, z: 0 }];
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'move_to', args: { x: -12, z: 0 } });
  state.exploration_points = [{ x: 0, z: 12 }];
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'move_to', args: { x: 0, z: 12 } }, 'A perpendicular initial heading also increases distance along the segment.');
  state.exploration_points = [{ x: 24, z: 0 }];
  assert.equal(planSurvival(state, gather).status, 'blocked', 'A clear endpoint cannot justify crossing the threat.');
  state.exploration_points = [{ x: 0, z: 5 }];
  assert.equal(planSurvival(state, gather).status, 'blocked', 'An outward route must reach at least 12 units of clearance.');
  state.exploration_points = [{ x: -12, z: 0 }];
  state.threats.push({ prefab: 'spider', x: -16, z: 0, distance: 16 });
  assert.equal(planSurvival(state, gather).status, 'blocked', 'Moving away from one threat cannot approach another.');
  state.threats = [{ prefab: 'tallbird', x: 8, z: 0, distance: 8 }];
  assert.match(planSurvival(state, gather).reason, /within 8 units/);
  assert.equal(survivalInterrupt(state).terminal, true, 'Close danger still interrupts native walking.');
  state.threats = [{ prefab: 'tallbird', x: 9.6, z: 0, distance: 9.6 }];
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } }, 'Outward route does not bypass night light preparation.');
  state.player.health.current = 30;
  assert.match(planSurvival(state, gather).reason, /Health is too low/);
});

test('science-machine approaches and client-approved build positions still screen observed threats', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { cutgrass: 8, twigs: 8 });
  state.structures = [{ target_id: '90', prefab: 'researchlab', x: 30, z: 0 }];
  state.threats = [{ prefab: 'spider', x: 15, z: 0, distance: 15 }];
  assert.match(planSurvival(state, { type: 'science_and_backpack' }).reason, /direct approach passes within 10 units/);
  state.structures = [];
  Object.assign(state.inventory.counts, { goldnugget: 1, log: 4, rocks: 4 });
  state.threats = [{ prefab: 'spider', x: 11, z: 0, distance: 11 }];
  assert.equal(planSurvival(state, { type: 'craft', recipe: 'researchlab' }).status, 'blocked');
});

test('failed routes and repeated native craft failures stop bounded retries', () => {
  const state = observation();
  state.exploration_points = [{ x: 12, z: 0 }];
  let memory = createSurvivalMemory(state);
  const route = planSurvival(state, gather, memory).command;
  memory = recordSurvivalResult(memory, { ...route, status: 'failed' }, state);
  assert.equal(planSurvival(state, gather, memory).status, 'blocked');
  state.inventory.counts.twigs = 5;
  state.inventory.counts.flint = 1;
  const goal = { type: 'craft', recipe: 'axe' };
  const craft = planSurvival(state, goal, memory).command;
  memory = recordSurvivalResult(memory, { ...craft, status: 'failed' }, state);
  assert.equal(planSurvival(state, goal, memory).command.verb, 'craft');
  memory = recordSurvivalResult(memory, { ...craft, status: 'failed' }, state);
  assert.match(planSurvival(state, goal, memory).reason, /Repeated craft failure/);
});

test('full inventory, busy animation, unavailable recipes, and missing observations fail explicitly', () => {
  const state = observation();
  state.inventory.full = true;
  assert.match(planSurvival(state, gather).reason, /Inventory is full/);
  state.player.busy = true;
  assert.equal(planSurvival(state, gather).status, 'waiting');
  state.player.busy = false;
  assert.match(planSurvival(state, { type: 'craft', recipe: 'unknown' }).reason, /not available/);
  state.observation_failed = true;
  assert.equal(planSurvival(state, gather).status, 'blocked');
});

test('travel prepares a usable torch and advances only after matching observed waypoint arrival', () => {
  const state = observation();
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }, { x: 24, z: 0 }] };
  let memory = createSurvivalMemory(state, goal);
  const preparation = planSurvival(state, goal, memory);
  assert.deepEqual(preparation.command, { verb: 'craft', args: { recipe: 'torch' } });
  assert.equal(preparation.waypoint_index, 1);
  assert.equal(preparation.remaining, 2);
  Object.assign(state.inventory.counts, { cutgrass: 2, twigs: 2 });
  addItem(state, 'torch', { percent: 1 });
  const first = planSurvival(state, goal, memory);
  assert.deepEqual(first.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  const accepted = recordSurvivalResult(memory, { ...first.command, status: 'running' }, state);
  assert.equal(accepted.travel.cursor, 0);
  state.player.x = 12;
  const unrelated = recordSurvivalResult(memory, { verb: 'harvest', args: { target_id: '1' }, status: 'succeeded' }, state);
  assert.equal(unrelated.travel.cursor, 0, 'Inventory results cannot complete a travel waypoint.');
  const otherMove = recordSurvivalResult(memory, { verb: 'move_to', args: { x: 9, z: 0 }, status: 'succeeded' }, state);
  assert.equal(otherMove.travel.cursor, 0, 'An arbitrary visited position is not the planned move.');
  memory = recordSurvivalResult(memory, { ...first.command, status: 'succeeded' }, state);
  assert.equal(memory.travel.cursor, 1);
  assert.equal(planSurvival(state, goal, memory).waypoint_index, 2);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 24, z: 0 } });
});

test('travel handles darkness between waypoints and food at the destination before success', () => {
  const state = observation();
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }, { x: 24, z: 0 }] };
  const torch = addItem(state, 'torch', { percent: 1 });
  let memory = createSurvivalMemory(state, goal);
  const first = planSurvival(state, goal, memory).command;
  state.player.x = 12;
  memory = recordSurvivalResult(memory, { ...first, status: 'succeeded' }, state);
  state.world.phase = 'dusk';
  state.world.time_to_night = 6;
  assert.equal(survivalInterrupt(state).kind, 'light');
  const light = planSurvival(state, goal, memory);
  assert.deepEqual(light.command, { verb: 'equip', args: { item_id: torch.item_id } });
  assert.equal(light.waypoint_index, 2);
  state.inventory.equipped.hands = torch;
  torch.location = 'equipped';
  torch.equipped = 'hands';
  memory = recordSurvivalResult(memory, { ...light.command, status: 'succeeded' }, state);
  assert.equal(memory.travel.cursor, 1);
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  const second = planSurvival(state, goal, memory).command;
  assert.deepEqual(second, { verb: 'move_to', args: { x: 24, z: 0 } });
  state.player.x = 24;
  memory = recordSurvivalResult(memory, { ...second, status: 'succeeded' }, state);
  const carrot = addItem(state, 'carrot', { can_eat: true });
  state.player.hunger.current = 20;
  const food = planSurvival(state, goal, memory);
  assert.equal(food.remaining, 0);
  assert.deepEqual(food.command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.player.hunger.current = 40;
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  assert.equal(planSurvival(state, goal, memory).waypoint_index, null);
});

test('failed travel waypoints and unconfirmed arrivals block; cancellations preserve the cursor', () => {
  const state = observation();
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }] };
  addItem(state, 'torch', { percent: 1 });
  const memory = createSurvivalMemory(state, goal);
  const move = planSurvival(state, goal, memory).command;
  const cancelled = recordSurvivalResult(memory, { ...move, status: 'cancelled' }, state);
  assert.equal(cancelled.travel.cursor, 0);
  assert.deepEqual(planSurvival(state, goal, cancelled).command, move);
  const failed = recordSurvivalResult(memory, { ...move, status: 'failed' }, state);
  assert.equal(planSurvival(state, goal, failed).status, 'blocked');
  assert.match(planSurvival(state, goal, failed).reason, /Waypoint 1 failed/);
  const falseArrival = recordSurvivalResult(memory, { ...move, status: 'succeeded' }, state);
  assert.equal(falseArrival.travel.cursor, 0);
  assert.match(planSurvival(state, goal, falseArrival).reason, /no observed arrival/);
});

test('travel seeds already reached initial waypoints and rechecks the final location after safety detours', () => {
  const state = observation();
  const goal = { type: 'travel', waypoints: [{ x: 0, z: 0 }, { x: 0, z: 0 }, { x: 12, z: 0 }] };
  addItem(state, 'torch', { percent: 1 });
  let memory = createSurvivalMemory(state, goal);
  assert.equal(memory.travel.cursor, 2);
  const plan = planSurvival(state, goal, memory);
  assert.equal(plan.waypoint_index, 3);
  assert.equal(plan.remaining, 1);
  state.player.x = 12;
  memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded' }, state);
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  state.player.x = 17;
  const returnTrip = planSurvival(state, goal, memory);
  assert.deepEqual(returnTrip.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  assert.equal(returnTrip.remaining, 1);
  assert.equal(returnTrip.waypoint_index, 3);
});

test('travel rejects long or invalid supplied routes and screens observed threats', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  assert.match(planSurvival(state, { type: 'travel', waypoints: [{ x: 65, z: 0 }] }).reason, /more than 64 units from the player/);
  assert.match(planSurvival(state, { type: 'travel', waypoints: [{ x: 12, z: 0 }, { x: 77, z: 0 }] }).reason, /more than 64 units from the previous/);
  for (const waypoints of [[], [{ x: Infinity, z: 0 }], Array.from({ length: 17 }, (_, x) => ({ x, z: 0 }))]) {
    assert.equal(planSurvival(state, { type: 'travel', waypoints }).status, 'blocked');
  }
  state.threats = [{ prefab: 'tallbird', x: 15, z: 0, distance: 15 }];
  const unsafe = planSurvival(state, { type: 'travel', waypoints: [{ x: 30, z: 0 }] });
  assert.equal(unsafe.status, 'blocked');
  assert.match(unsafe.reason, /observed tallbird/);
});

test('travel prepares replacement light before departure and refuses completion in unlit darkness', () => {
  const state = observation();
  state.inventory.counts = { cutgrass: 2, twigs: 2 };
  state.targets = [{ target_id: '1', prefab: 'grass', product: 'cutgrass', action: 'PICK', x: 2, z: 0, distance: 2 }];
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }] };
  const prepare = planSurvival(state, goal, createSurvivalMemory(state, goal));
  assert.deepEqual(prepare.command, { verb: 'harvest', args: { target_id: '1' } });
  assert.equal(prepare.waypoint_index, 1);
  state.player.x = 12;
  const arrived = createSurvivalMemory(state, goal);
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  state.player.in_light = false;
  state.inventory.counts = {};
  assert.equal(planSurvival(state, goal, arrived).status, 'blocked');
  assert.match(planSurvival(state, goal, arrived).reason, /immediate player intervention/);
  const torch = addItem(state, 'torch', { percent: 1 });
  state.world.phase = 'dusk';
  state.world.time_to_night = 6;
  const finalLight = planSurvival(state, goal, arrived);
  assert.equal(finalLight.status, 'running', 'Being at the destination cannot bypass imminent night lighting.');
  assert.deepEqual(finalLight.command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.equal(planSurvival(state, goal, arrived).status, 'succeeded');
});

function rememberedGold(state) {
  const target = { target_id: 'old-rock', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], required_tool: 'pickaxe', x: -20, z: 0 };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [target] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 40;
  return createSurvivalMemory(state, undefined, navigation);
}

test('gold search returns with light, reacquires a current ID, and preserves food/night priorities', () => {
  const state = observation();
  const pickaxe = addItem(state, 'pickaxe');
  const memory = rememberedGold(state);
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'torch' } });
  const torch = addItem(state, 'torch', { percent: 1 });
  const route = planSurvival(state, goal, memory);
  assert.deepEqual(route.command, { verb: 'move_to', args: { x: 36, z: 0 } });
  assert.match(route.reason, /last-seen goldnugget/);
  const severed = { ...memory, navigation: blockNavigationEdge(memory.navigation, route.navigation) };
  assert.equal(planSurvival(state, goal, severed).status, 'blocked');
  state.player.hunger.current = 20;
  const berries = addItem(state, 'berries');
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'eat', args: { item_id: berries.item_id } });
  state.player.hunger.current = 100;
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.world.phase = 'day';
  state.world.time_to_night = 300;
  state.targets = [{ target_id: 'fresh-rock', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], required_tool: 'pickaxe', x: 36, z: 0 }];
  state.inventory.equipped.hands = pickaxe;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'work', args: { target_id: 'fresh-rock' } });
});

test('distant science prototyping follows the witnessed return path and checks threats', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { cutgrass: 8, twigs: 8 });
  addItem(state, 'torch', { percent: 1 });
  const structure = { target_id: 'lab', prefab: 'researchlab', x: 0, z: 2 };
  let navigation = observeNavigation(createNavigation(), { ...state, structures: [structure] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation,
    { ...state, player: { ...state.player, x }, structures: x < 35 ? [structure] : [] });
  state.player.x = 40;
  const memory = createSurvivalMemory(state, undefined, navigation);
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 36, z: 0 } });
  state.threats = [{ prefab: 'spider', x: 28, z: 0, distance: 12 }];
  assert.match(planSurvival(state, goal, memory).reason, /direct approach passes/);
});

test('local exploration exhaustion returns to a remembered frontier and then rechecks visible directions', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  let navigation = observeNavigation(createNavigation(), { ...state, exploration_points: [{ x: 0, z: 12 }] });
  for (let x = 4; x <= 20; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 20;
  const memory = createSurvivalMemory(state, undefined, navigation);
  const plan = planSurvival(state, gather, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 16, z: 0 } });
  assert.match(plan.reason, /unexplored direction/);
  const severed = { ...memory, navigation: blockNavigationEdge(navigation, plan.navigation) };
  assert.equal(planSurvival(state, gather, severed).status, 'blocked');
  state.player.x = 0;
  memory.navigation = observeNavigation(navigation, state);
  assert.equal(planSurvival(state, gather, memory).status, 'blocked', 'A stale frontier is never directly dispatched.');
  state.exploration_points = [{ x: 0, z: 12 }];
  memory.navigation = observeNavigation(memory.navigation, state);
  assert.deepEqual(planSurvival(state, gather, memory).command, { verb: 'move_to', args: { x: 0, z: 12 } });
});

test('hunger returns to remembered safe food before unexplored terrain and still prepares light', () => {
  const state = observation();
  const berrybush = { target_id: 'old-berries', prefab: 'berrybush', product: 'berries', action: 'PICK', x: -20, z: 0 };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [berrybush] });
  for (let x = 4; x <= 20; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 20;
  state.player.hunger.current = 20;
  state.exploration_points = [{ x: 32, z: 0 }];
  const memory = createSurvivalMemory(state, undefined, navigation);
  const preparation = planSurvival(state, gather, memory);
  assert.deepEqual(preparation.command, { verb: 'craft', args: { recipe: 'torch' } });
  assert.equal(preparation.safety, 'light');
  addItem(state, 'torch', { percent: 1 });
  const route = planSurvival(state, gather, memory);
  assert.deepEqual(route.command, { verb: 'move_to', args: { x: 16, z: 0 } });
  assert.equal(route.safety, 'food');
  state.targets = [{ ...berrybush, target_id: 'new-berries', x: 16, distance: 4 }];
  assert.deepEqual(planSurvival(state, gather, memory).command, { verb: 'harvest', args: { target_id: 'new-berries' } });
});

test('spider scout explores under survival guards and completes only for a current attackable ordinary spider', () => {
  const state = observation();
  const goal = { type: 'scout', prefab: 'spider' };
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  const spider = { target_id: 'spider-now', prefab: 'spider', attackable: true, x: 20, z: 0, distance: 20 };
  state.threats = [{ ...spider, prefab: 'spider_warrior' }];
  assert.notEqual(planSurvival(state, goal).status, 'succeeded');
  state.threats = [{ ...spider, attackable: false }];
  assert.notEqual(planSurvival(state, goal).status, 'succeeded');
  state.threats = [spider];
  const found = planSurvival(state, goal);
  assert.equal(found.status, 'succeeded');
  assert.equal(found.target.target_id, 'spider-now');
  assert.equal(found.command, undefined, 'Scouting never initiates combat.');
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  state.world.phase = 'day';
  state.world.time_to_night = 300;
  state.threats = [{ ...spider, x: 6, distance: 6 }];
  assert.equal(planSurvival(state, goal).status, 'blocked', 'Nearby danger still stops scouting.');
});

test('spider scout approaches only a current den and waits under food and light guards', () => {
  const state = observation();
  const goal = { type: 'scout', prefab: 'spider' };
  state.structures = [{ target_id: 'den', prefab: 'spiderden', x: 20, z: 0 }];
  state.threats = [{ ...state.structures[0], distance: 20, hazard: 'hostile_tag', attackable: false }];
  const approach = planSurvival(state, goal);
  assert.deepEqual(approach.command, { verb: 'move_to', args: { x: 8, z: 0 } });
  assert.equal(approach.scout_den, 'den');
  state.player.x = 8;
  state.threats[0].distance = 12;
  assert.equal(planSurvival(state, goal).status, 'waiting');
  assert.match(planSurvival(state, goal).reason, /until dusk/);
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  addItem(state, 'torch', { percent: 1, location: 'equipped', equipped: 'hands' });
  assert.equal(planSurvival(state, goal).status, 'waiting');
  state.player.hunger.current = 20;
  const food = addItem(state, 'berries');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: food.item_id } });
  state.player.hunger.current = 100;
  state.structures = [];
  state.threats = [];
  state.exploration_points = [{ x: 8, z: 12 }];
  assert.equal(planSurvival(state, goal, { structures: [{ target_id: 'den', prefab: 'spiderden', x: 20, z: 0 }] }).command.verb, 'move_to',
    'A remembered or disappeared den cannot keep a scout waiting.');
});

test('spider scout skips failed den approaches and preserves threat screening', () => {
  const state = observation();
  const goal = { type: 'scout', prefab: 'spider' };
  state.structures = [{ target_id: 'den', prefab: 'spiderden', x: 20, z: 0 }];
  state.exploration_points = [{ x: 0, z: 12 }];
  assert.deepEqual(planSurvival(state, goal, { failed_scout_dens: ['den'] }).command.args, { x: 0, z: 12 });
  assert.deepEqual(planSurvival(state, goal, { failed_moves: [{ x: 8, z: 0 }] }).command.args, { x: 0, z: 12 });
  state.threats = [{ target_id: 'warrior', prefab: 'spider_warrior', x: 14, z: 0, distance: 14 }];
  assert.deepEqual(planSurvival(state, goal).command.args, { x: 0, z: 12 });
});

test('explicit retreat leaves proximity danger on observed outward exits while ordinary goals stop', () => {
  const state = observation();
  state.threats = [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }];
  state.exploration_points = [{ x: 12, z: 0 }, { x: -12, z: 0 }, { x: 0, z: 12 }];
  state.player.hunger.current = 10;
  addItem(state, 'berries');
  const goal = { type: 'retreat' };
  const plan = planSurvival(state, goal);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -12, z: 0 } });
  assert.equal(plan.safety, 'retreat');
  assert.equal(planSurvival(state, gather).status, 'blocked');
  assert.equal(survivalInterrupt(state).terminal, true);
  assert.equal(survivalInterrupt(state, { retreat: true }), null, 'A nearby chaser and optional food must not cancel escape.');
  state.threats.push({ prefab: 'spider', x: -12, z: 0, distance: 12 });
  assert.deepEqual(planSurvival(state, goal).command.args, { x: 0, z: 12 }, 'Other threats still screen the whole corridor.');
  state.threats.push({ prefab: 'spider', x: 0, z: 12, distance: 12 });
  assert.equal(planSurvival(state, goal).status, 'blocked');
});

test('retreat prepares immediate light, permits living low-health escape, and requires observed clearance', () => {
  const state = observation();
  const goal = { type: 'retreat' };
  state.threats = [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }];
  state.exploration_points = [{ x: -12, z: 0 }];
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  const torch = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  state.player.health.current = 30;
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  assert.equal(survivalInterrupt(state, { retreat: true }), null);
  assert.equal(planSurvival(state, gather).status, 'blocked');
  state.player.health.current = 0;
  assert.equal(planSurvival(state, goal).status, 'blocked');
  state.player.health.current = 150;
  state.player.x = -16;
  assert.notEqual(planSurvival(state, goal).status, 'succeeded');
  state.player.x = -18;
  assert.notEqual(planSurvival(state, goal).status, 'succeeded');
  state.player.x = -32;
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('retreat keeps distancing observed warriors at 21 and 27 units until the full 35-unit clearance', () => {
  const state = observation();
  const goal = { type: 'retreat' };
  state.exploration_points = [{ x: -12, z: 0 }];
  for (const separation of [21, 27, 34.9]) {
    state.threats = [{ target_id: 'warrior', prefab: 'spider_warrior', x: separation, z: 0, distance: separation }];
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: -12, z: 0 } });
  }
  state.threats[0] = { ...state.threats[0], x: 35, distance: 35 };
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('surrounded retreat uses the widest witnessed gap from the live spider encounter', () => {
  const state = observation();
  Object.assign(state.player, { x: 529.40142822266, z: 74.820045471191 });
  state.player.health.current = 95;
  // Sanitized client-visible positions from the failed native retreat. No
  // 12-unit sampled endpoint is 12 units from every member of this group.
  state.threats = [
    ['108139', 'spider', 530.39758300781, 74.889152526855],
    ['108086', 'spider', 529.07080078125, 75.782760620117],
    ['108087', 'spider', 530.07580566406, 73.923477172852],
    ['108140', 'spider', 530.07574462891, 75.849243164063],
    ['108142', 'spider_warrior', 531.11462402344, 75.617080688477],
    ['108141', 'spider_warrior', 532.26519775391, 74.341796875],
    ['106516', 'spiderden', 533.41998291016, 73.860000610352],
  ].map(([target_id, prefab, x, z]) => ({ target_id, prefab, x, z,
    distance: Math.hypot(x - state.player.x, z - state.player.z) }));
  state.exploration_points = [
    [541.40142822266, 74.820045471191], [537.88670959689, 83.30532684543],
    [520.91614684842, 83.30532684543], [517.40142822266, 74.820045471191],
    [520.91614684842, 66.334764096953], [529.40142822266, 62.820045471191],
    [537.88670959689, 66.334764096953],
  ].map(([x, z]) => ({ x, z }));
  const goal = { type: 'retreat' };
  const plan = planSurvival(state, goal);
  assert.equal(plan.retreat_route.kind, 'gap');
  assert.deepEqual(plan.command.args, state.exploration_points[4]);
  assert.equal(plan.retreat_route.close_threats.length, 7);
  assert.equal(survivalInterrupt(state, { retreat: true, destination: plan.command.args,
    retreatRoute: plan.retreat_route }), null, 'Revalidation must retain the selected gap exception.');
  assert.equal(planSurvival(state, gather).status, 'blocked', 'Ordinary movement keeps the proximity guard.');
  const clearExit = state.exploration_points[4];
  state.exploration_points = [state.exploration_points[0], state.exploration_points[1], state.exploration_points[6]];
  assert.equal(planSurvival(state, goal).status, 'blocked', 'No sampled safe gap must still fail.');
  state.exploration_points = [clearExit];
  state.threats.push({ target_id: 'distant', prefab: 'tallbird',
    x: clearExit.x + (clearExit.x - state.player.x) * 0.75,
    z: clearExit.z + (clearExit.z - state.player.z) * 0.75, distance: 21 });
  assert.equal(planSurvival(state, goal).status, 'blocked', 'A distant hazard still screens the whole corridor.');
});

test('native busy rejection is not evidence of failed ground, targets, or repeated work', () => {
  const state = observation();
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }] };
  const memory = createSurvivalMemory(state, goal);
  const error = '[string "../mods/dst_mcp/modmain.lua"]:335: Player is busy; wait for the current animation';
  let next = recordSurvivalResult(memory, { status: 'failed', verb: 'move_to', args: { x: 12, z: 0 }, error }, state);
  assert.deepEqual(next.failed_moves, []);
  assert.deepEqual(next.failures, {});
  assert.equal(next.travel.error, undefined);
  next = recordSurvivalResult(next, { status: 'failed', verb: 'work', args: { target_id: 'tree' }, error }, state);
  assert.deepEqual(next.failed_targets, []);
  assert.deepEqual(next.failures, {});
  next = recordSurvivalResult(next, { status: 'failed', verb: 'move_to', args: { x: 12, z: 0 }, error: 'Movement timed out' }, state);
  assert.deepEqual(next.failed_moves, [{ x: 12, z: 0 }]);
  assert.ok(next.travel.error);
});

test('recovery hunts only current butterflies by daylight and requires health evidence for completion', () => {
  const state = observation();
  state.player.health.current = 60;
  const goal = { type: 'recover', target_health: 100 };
  const axe = addItem(state, 'axe');
  state.targets = [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: axe.item_id } });
  state.inventory.equipped.hands = axe;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'butterfly' } });
  state.targets = [{ target_id: 'wings', prefab: 'butterflywings', product: 'butterflywings', action: 'PICKUP', x: 4, z: 0, distance: 4 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'wings' } });
  const wings = addItem(state, 'butterflywings', { can_eat: true });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: wings.item_id } });
  state.player.health.current = 68;
  assert.notEqual(planSurvival(state, goal).status, 'succeeded');
  state.player.health.current = 100;
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('recovery permits healing food at low health and preserves night lighting', () => {
  const state = observation();
  state.player.health.current = 30;
  const goal = { type: 'recover', target_health: 100 };
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  const wings = addItem(state, 'butterflywings', { can_eat: true });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: wings.item_id } });
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  state.player.health.current = 60;
  state.inventory.items = state.inventory.items.filter(item => item.prefab !== 'butterflywings');
  addItem(state, 'torch', { percent: 1, location: 'equipped', equipped: 'hands' });
  state.targets = [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  assert.equal(planSurvival(state, goal).status, 'waiting');
  assert.match(planSurvival(state, goal).reason, /daylight/);
});

test('seven-health recovery hunts only neutral butterflies and retains light and threat guards', () => {
  const state = observation();
  state.player.health = { current: 7, percent: 7 / 150 };
  const goal = { type: 'recover', target_health: 100 };
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.targets = [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'butterfly' } });
  assert.equal(survivalInterrupt(state, { recovery: true }), null);
  assert.equal(planSurvival(state, gather).status, 'blocked');
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  assert.equal(survivalInterrupt(state, { recovery: true }).kind, 'light');
  state.world = { day: 1, phase: 'day', time_to_night: 300 };
  state.threats = [{ target_id: 'spider', prefab: 'spider', x: 4, z: 0, distance: 4, attackable: true }];
  assert.equal(planSurvival(state, goal).status, 'blocked');
  assert.equal(survivalInterrupt(state, { recovery: true }).kind, 'danger');
  state.threats = [];
  state.targets = [{ target_id: 'spider', prefab: 'spider', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.equal(planSurvival(state, goal).command.verb, 'move_to', 'Recovery must never automatically attack a hostile creature.');
  state.player.health.current = 0;
  assert.equal(planSurvival(state, goal).status, 'blocked');
});

test('recovery does not consume zero-healing berries just because health is low', () => {
  const state = observation();
  state.player.health.current = 60;
  state.player.hunger.current = 100;
  addItem(state, 'berries', { can_eat: true });
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.targets = [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  const goal = { type: 'recover', target_health: 100 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'butterfly' } });
  state.player.hunger.current = 20;
  assert.equal(planSurvival(state, goal).command.verb, 'eat', 'Berries remain ordinary hunger food.');
});

test('a chosen frontier stays latched when another lookout becomes closer during return', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  let navigation = observeNavigation(createNavigation(), state);
  for (let x = 4; x <= 16; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  navigation.frontiers = [{ x: 0, z: 12, anchor: 1 }, { x: 8, z: -12, anchor: 3 }];
  state.player.x = 12;
  const held = { kind: 'frontier', x: 0, z: 12, anchor: 1 };
  const memory = { ...createSurvivalMemory(state, undefined, navigation), return_target: held };
  state.exploration_points = [{ x: 12, z: 12 }];
  let plan = planSurvival(state, gather, memory);
  assert.deepEqual(plan.command.args, { x: 8, z: 0 }, 'Do not change to a new local direction mid-return.');
  assert.deepEqual(plan.return_target, held);
  state.player.x = 8;
  plan = planSurvival(state, gather, memory);
  assert.deepEqual(plan.command.args, { x: 4, z: 0 }, 'A closer competing lookout cannot reverse the committed route.');
  assert.deepEqual(plan.return_target, held);
  const food = addItem(state, 'berries');
  state.player.hunger.current = 20;
  assert.deepEqual(planSurvival(state, gather, memory).command, { verb: 'eat', args: { item_id: food.item_id } });
});

test('scout returns to a remembered den after food travel but requires fresh den visibility', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  const den = { target_id: 'den-memory', prefab: 'spiderden', x: -20, z: 0 };
  let navigation = observeNavigation(createNavigation(), { ...state, structures: [den] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 40;
  state.exploration_points = [{ x: 52, z: 0 }];
  const memory = createSurvivalMemory(state, undefined, navigation);
  const goal = { type: 'scout', prefab: 'spider' };
  const plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command.args, { x: 36, z: 0 });
  assert.equal(plan.return_target.target_id, 'den-memory');
  state.player.x = 0;
  memory.navigation = observeNavigation(navigation, state);
  assert.equal(memory.navigation.structures.length, 0, 'An unsuccessful lookout suppresses the missing den hint.');
  state.exploration_points = [{ x: 0, z: 12 }];
  assert.deepEqual(planSurvival(state, goal, memory).command.args, { x: 0, z: 12 });
  state.structures = [den];
  state.threats = [{ ...den, distance: 20, attackable: false, hazard: 'hostile_tag' }];
  assert.deepEqual(planSurvival(state, goal, memory).command.args, { x: -8, z: 0 });
});

test('the two live oscillation lookouts cannot attract repeated return trips once inspected', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  const a = { x: 535.21624755859, z: 87.341827392578 };
  const b = { x: 538.11737060547, z: 84.440582275391 };
  const fa = { x: a.x, z: a.z - 12, anchor: 1 };
  const fb = { x: b.x, z: b.z + 12, anchor: 2 };
  state.player = { ...state.player, ...a };
  const navigation = { ...createNavigation(), nodes: [{ ...a, id: 1 }, { ...b, id: 2 }],
    edges: [{ a: 1, b: 2, key: '1:2' }], frontiers: [fa, fb] };
  const memory = createSurvivalMemory(state, undefined, navigation);
  assert.deepEqual(planSurvival(state, gather, memory).command.args, b);
  state.player = { ...state.player, x: 537.45550537109, z: 85.102508544922 };
  memory.inspected_frontiers = [fb];
  assert.deepEqual(planSurvival(state, gather, memory).command.args, a);
  state.player = { ...state.player, ...a };
  memory.inspected_frontiers.push(fa);
  assert.equal(planSurvival(state, gather, memory).status, 'blocked', 'Both looked-at directions are exhausted; do not replay the live 4u/3u oscillation.');
});
