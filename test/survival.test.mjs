import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt } from '../src/survival.mjs';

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
  assert.equal(planSurvival(state, gather, { ...moved, exploration_steps: 40 }).status, 'blocked');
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
