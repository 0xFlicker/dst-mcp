import { test } from 'node:test';
import assert from 'node:assert/strict';
import { carriedFoodHunger, createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt } from '../src/survival.mjs';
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

test('night work without stationary light never replaces an equipped torch with a tool', () => {
  const state = observation();
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  addItem(state, 'torch', { percent: 0.8, equipped: 'hands', location: 'equipped' });
  addItem(state, 'pickaxe');
  state.targets = [{ target_id: '5', prefab: 'rock1', products: ['rocks', 'flint'], action: 'MINE', required_tool: 'pickaxe', x: 1, z: 0, distance: 1 }];
  const plan = planSurvival(state, gather);
  assert.equal(plan.status, 'waiting');
  assert.match(plan.reason, /torch equipped/);
  assert.equal(planSurvival(state, { type: 'craft', recipe: 'axe' }).status, 'waiting');
  state.world.phase = 'dusk';
  state.world.time_to_night = 14;
  assert.equal(planSurvival(state, gather).command.verb, 'unequip', 'Dusk stows a held torch instead of consuming its fuel.');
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
  assert.match(planSurvival(state, gather).reason, /no positive-fuel torch/);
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

function emergencyCampfireState() {
  const state = observation();
  state.world = { day: 6, phase: 'night', time_to_night: 0, time_to_day: 60 };
  Object.assign(state.inventory.counts, { cutgrass: 12, twigs: 0, log: 8 });
  addItem(state, 'torch', { percent: 0.1 });
  addItem(state, 'torch', { percent: 0.2 });
  state.recipes.campfire = recipe('campfire', { cutgrass: 3, log: 2 },
    { structure: true, placement: { x: 1, z: 0 } });
  state.exploration_points = [{ x: 12, z: 0 }];
  return state;
}

test('partial torches establish one emergency campfire, maintain food inside its light, and resume at dawn', () => {
  const state = emergencyCampfireState();
  const goal = { type: 'survive', until_day: 7 };
  let memory = { ...createSurvivalMemory(state, goal), observed_at: 1000 };
  const finish = (plan, result = {}) => { memory = recordSurvivalResult(memory,
    { ...plan.command, status: 'succeeded', finished_at: memory.observed_at, result }, state); };
  let plan = planSurvival(state, goal, memory);
  const stronger = state.inventory.items.find(item => item.percent === 0.2);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: stronger.item_id } });
  state.inventory.equipped.hands = stronger;
  stronger.location = 'equipped';
  stronger.equipped = 'hands';
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'campfire', x: 1, z: 0 } });
  state.inventory.counts.cutgrass -= 3;
  state.inventory.counts.log -= 2;
  state.structures = [{ target_id: 'emergency-fire', prefab: 'campfire', x: 1, z: 0 }];
  finish(plan, { built: true, product: 'campfire', target_id: 'emergency-fire' });
  assert.equal(planSurvival(state, goal, memory).status, 'waiting', 'A built structure alone is not light and cannot trigger another craft.');
  state.lights = [{ target_id: 'emergency-fire', prefab: 'campfire', x: 1, z: 0, radius: 5 }];
  state.player.hunger.current = 30;
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5 });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'unequip', args: { item_id: stronger.item_id } });
  state.inventory.equipped = {};
  stronger.location = 'inventory';
  delete stronger.equipped;
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item !== carrot);
  state.inventory.counts.carrot = 0;
  state.player.hunger.current = 42.5;
  finish(plan);
  state.targets = [
    { target_id: 'distant-food', prefab: 'carrot_planted', product: 'carrot', action: 'PICK', x: 12, z: 0, distance: 12 },
    { target_id: 'tree', prefab: 'evergreen', products: ['log'], action: 'CHOP', x: 2, z: 0, distance: 2 },
  ];
  for (let frame = 0; frame < 3; frame++) {
    memory.observed_at += 1000;
    plan = planSurvival(state, goal, memory);
    assert.equal(plan.status, 'waiting');
    assert.equal(plan.command, undefined, 'No partial-fuel swap, wandering, work, toss or repeated campfire craft.');
  }
  assert.equal(state.inventory.counts.torch, 2);
  assert.deepEqual(state.inventory.items.filter(item => item.prefab === 'torch').map(item => [item.location, item.percent]),
    [['inventory', 0.1], ['inventory', 0.2]], 'Both partial torches stay retained and stowed beside the campfire.');
  state.world = { day: 7, phase: 'day', time_to_night: 300 };
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
});

test('emergency shelter can collect visible torch inputs within light and regain fresh portable light', () => {
  const state = emergencyCampfireState();
  state.lights = [{ target_id: 'fire', prefab: 'campfire', x: 1, z: 0, radius: 4 }];
  state.targets = [{ target_id: 'twigs', prefab: 'twigs', product: 'twigs', action: 'PICKUP', x: 2, z: 0, distance: 2 }];
  const held = state.inventory.items[0];
  held.location = 'equipped';
  held.equipped = 'hands';
  state.inventory.equipped.hands = held;
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }] };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'unequip', args: { item_id: held.item_id } });
  state.inventory.equipped = {};
  held.location = 'inventory';
  delete held.equipped;
  const pickup = planSurvival(state, goal);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'twigs' } });
  assert.deepEqual(pickup.workspace, { x: 2, z: 0 });
  assert.equal(survivalInterrupt(state, { workspace: pickup.workspace }), null);
  state.lights[0].radius = 0.5;
  assert.equal(survivalInterrupt(state, { workspace: pickup.workspace }).kind, 'light');
  assert.notEqual(pickup.safety, 'light', 'Lost coverage must cancel this harvest rather than suppress its interruption.');
  state.lights[0].radius = 4;
  state.inventory.counts.twigs = 2;
  state.targets = [];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  const fresh = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: fresh.item_id } },
    'Departure equips the fresh torch rather than walking on the held ten-percent torch.');
});

test('a campfire whose light never appears fails after a bounded wait rather than crafting every frame', () => {
  const state = emergencyCampfireState();
  const held = state.inventory.items[0];
  state.inventory.equipped.hands = held;
  held.location = 'equipped';
  held.equipped = 'hands';
  const goal = { type: 'gather', product: 'flint', count: 1 };
  const memory = recordSurvivalResult({ ...createSurvivalMemory(state, goal), observed_at: 1000 },
    { verb: 'craft', args: { recipe: 'campfire' }, status: 'succeeded', finished_at: 1000,
      result: { built: true, product: 'campfire', target_id: 'unlit-fire' } }, state);
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  memory.observed_at = 4000;
  const failed = planSurvival(state, goal, memory);
  assert.equal(failed.status, 'blocked');
  assert.match(failed.reason, /no longer provides verified covering light/);
  assert.equal(failed.command, undefined);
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
  assert.equal(planSurvival(state, goal).command.verb, 'harvest', 'Once light is reserved, survival keeps gathering useful nearby supplies.');
  state.world.phase = 'dusk';
  state.world.time_to_night = 10;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  Object.assign(state.inventory.counts, { cutgrass: 2, twigs: 2 });
  const torch = addItem(state, 'torch', { percent: 1, equipped: 'hands', location: 'equipped' });
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.equal(planSurvival(state, goal).command.verb, 'harvest', 'Hand-free gathering may continue with the torch equipped.');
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
  assert.equal(planSurvival(state, goal, memory).command.verb, 'unequip', 'Stow night lighting before ending the dawn task.');
  state.inventory.equipped = {};
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  state.lifecycle = 'ghost';
  assert.equal(planSurvival(state, goal, memory).status, 'blocked');
});

test('danger and hunger interrupts are actionable and light has priority', () => {
  const state = observation();
  assert.equal(survivalInterrupt(state), null);
  state.world.time_to_night = 14;
  assert.equal(survivalInterrupt(state), null, 'Approaching night does not burn torch fuel during daylight.');
  state.world.phase = 'night';
  assert.equal(survivalInterrupt(state).kind, 'light');
  state.world.phase = 'day';
  state.world.time_to_night = 300;
  state.player.hunger.current = 10;
  assert.equal(survivalInterrupt(state), null, 'Do not repeatedly cancel a food harvest when there is nothing yet to eat.');
  addItem(state, 'carrot', { can_eat: true });
  assert.equal(survivalInterrupt(state).kind, 'food');
  state.threats = [{ prefab: 'leif', distance: 5 }];
  assert.equal(survivalInterrupt(state).terminal, true);
  assert.equal(planSurvival(state, gather).status, 'blocked');
  state.threats = [];
  state.player.health.current = 20;
  assert.equal(survivalInterrupt(state).kind, 'food', 'Positive low health does not terminate otherwise useful activity.');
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
  assert.match(planSurvival(state, gather).reason, /direct approach passes/);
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
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } });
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
  assert.equal(survivalInterrupt(state), null, 'Keep the torch in inventory throughout dusk.');
  state.world.phase = 'night';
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
  assert.match(planSurvival(state, goal, arrived).reason, /no positive-fuel torch/);
  const torch = addItem(state, 'torch', { percent: 1 });
  state.world.phase = 'dusk';
  state.world.time_to_night = 6;
  assert.equal(planSurvival(state, goal, arrived).status, 'succeeded', 'Dusk completion keeps the prepared torch in inventory.');
  state.world.phase = 'night';
  const finalLight = planSurvival(state, goal, arrived);
  assert.equal(finalLight.status, 'running', 'Being at the destination cannot bypass actual night lighting.');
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
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: pickaxe.item_id } });
  state.inventory.equipped.hands = pickaxe;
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

test('seven-health recovery preserves useful activity and can clear a threatening ordinary spider', () => {
  const state = observation();
  state.player.health = { current: 7, percent: 7 / 150 };
  const goal = { type: 'recover', target_health: 100 };
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.targets = [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'butterfly' } });
  assert.equal(survivalInterrupt(state, { recovery: true }), null);
  assert.equal(planSurvival(state, gather).status, 'running');
  state.world.phase = 'night';
  state.world.time_to_night = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  assert.equal(survivalInterrupt(state, { recovery: true }).kind, 'light');
  state.world = { day: 1, phase: 'day', time_to_night: 300 };
  state.threats = [{ target_id: 'spider', prefab: 'spider', x: 4, z: 0, distance: 4, attackable: true }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'spider' } });
  assert.equal(survivalInterrupt(state, { recovery: true }).kind, 'combat');
  state.threats = [];
  state.targets = [{ target_id: 'spider', prefab: 'spider', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.equal(planSurvival(state, goal).command.verb, 'move_to', 'A non-threatening unrelated spider is not a healing target.');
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

test('nearby useful flint is collected before completing distant light and backpack reserves', () => {
  const state = observation();
  state.targets = [
    { target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 1, z: 0, distance: 1 },
    { target_id: 'grass', prefab: 'grass', product: 'cutgrass', action: 'PICK', x: 15, z: 0, distance: 15 },
    { target_id: 'gold', prefab: 'rock2', products: ['rocks', 'flint', 'goldnugget'], action: 'MINE', required_tool: 'pickaxe', x: 20, z: 0, distance: 20 },
  ];
  const plan = planSurvival(state, { type: 'science_and_backpack' });
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'flint' } });
  assert.equal(plan.opportunistic, true);
  state.targets[0].x = state.targets[0].distance = 12;
  assert.deepEqual(planSurvival(state, { type: 'science_and_backpack' }).command.args, { target_id: 'grass' },
    'Optional pickups remain a bounded detour rather than another distant priority.');
});

test('day and dusk searches for usable torch inputs still collect cheap needed pickups without work or hunting', () => {
  for (const phase of ['day', 'dusk']) {
    const state = observation();
    state.world.phase = phase;
    state.inventory.counts.twigs = 0;
    addItem(state, 'torch', { percent: 0.1 });
    addItem(state, 'torch', { percent: 0.2 });
    addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
    const flint = { target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 1, z: 0, distance: 1 };
    state.targets = [flint,
      { target_id: 'gold', prefab: 'rock2', products: ['rocks', 'goldnugget'], action: 'MINE', required_tool: 'pickaxe', x: 20, z: 0, distance: 20 },
      { target_id: 'tree', prefab: 'evergreen', products: ['log'], action: 'CHOP', required_tool: 'axe', x: 2, z: 0, distance: 2 },
      { target_id: 'butterfly', prefab: 'butterfly', attackable: true, x: 3, z: 0, distance: 3 }];
    state.exploration_points = [{ x: 12, z: 0 }];
    const goal = { type: 'science_and_backpack' };
    const pickup = planSurvival(state, goal);
    assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'flint' } });
    state.inventory.counts.flint = 1;
    state.targets = state.targets.filter(target => target.target_id !== 'flint');
    const search = planSurvival(state, goal);
    assert.equal(search.command.verb, 'move_to', 'Torch-input search does not turn into chopping or butterfly hunting.');
    assert.equal(search.safety, 'light');
    state.targets.push(flint, { target_id: 'twig', prefab: 'sapling', product: 'twigs', action: 'PICK', x: 2, z: 0, distance: 2 });
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'twig' } },
      'An actual missing light-input pickup remains ahead of optional flint.');
  }
});

test('shopping list includes refined recipe inputs without harvesting finished ingredients again', () => {
  const state = observation();
  state.inventory.counts.cutgrass = 4;
  state.inventory.counts.log = 8;
  state.inventory.counts.rope = 1;
  state.targets = [
    { target_id: 'near-grass', prefab: 'grass', product: 'cutgrass', action: 'PICK', distance: 1, x: 1, z: 0 },
  ];
  const plan = planSurvival(state, { type: 'craft', recipe: 'armorwood' });
  assert.equal(plan.command.verb, 'harvest');
  state.inventory.counts.cutgrass = 7;
  assert.deepEqual(planSurvival(state, { type: 'craft', recipe: 'armorwood' }).command, { verb: 'craft', args: { recipe: 'rope' } });
});

test('food reserves use effective hunger values and acquire food while comfortably fed', () => {
  const state = observation();
  const food = addItem(state, 'seeds', { count: 3, can_eat: true, hunger_value: 4.6875 });
  state.targets = [
    { target_id: 'berry', prefab: 'berrybush', product: 'berries', action: 'PICK', distance: 3, x: 3, z: 0 },
    { target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 5, x: 5, z: 0 },
  ];
  assert.equal(carriedFoodHunger(state), 14.0625, 'Three seeds are not a complete food reserve.');
  const plan = planSurvival(state, gather);
  assert.deepEqual(plan.command.args, { target_id: 'berry' });
  assert.match(plan.reason, /food reserve/);
  assert.equal(plan.command.verb, 'harvest', 'Acquiring food is separate from deciding to eat.');
  food.hunger_value = 25;
  assert.deepEqual(planSurvival(state, gather).command.args, { target_id: 'flint' }, 'Stop optional food detours when 75 hunger is carried.');
});

test('food replenishment searches before hunger reaches the eating threshold', () => {
  const state = observation();
  state.player.hunger.current = 70;
  state.targets = [{ target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 1, x: 1, z: 0 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  const pickup = planSurvival(state, gather);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'flint' } });
  state.targets = [];
  state.inventory.counts.flint = 1;
  const plan = planSurvival(state, gather);
  assert.equal(plan.command.verb, 'move_to');
  assert.equal(plan.safety, 'food');
  assert.match(plan.reason, /food reserve/);
});

test('a food outing collects nearby needed flint, hunts useful wings, and resumes its craft after food pickup', () => {
  const state = observation();
  state.player.hunger.current = 37;
  Object.assign(state.inventory.counts, { twigs: 8, cutgrass: 8, rope: 1, flint: 0 });
  addItem(state, 'torch');
  addItem(state, 'torch');
  addItem(state, 'pickaxe', { percent: 0.1, location: 'equipped', equipped: 'hands' });
  addItem(state, 'seeds', { count: 10, hunger_value: 4.6875, can_eat: true });
  state.recipes.spear = recipe('spear', { twigs: 2, rope: 1, flint: 2 });
  state.targets = [0.335, 1.827, 3.379].map((x, index) => ({ target_id: `flint-${index}`, prefab: 'flint', product: 'flint', action: 'PICKUP', x, z: 0, distance: x }));
  state.targets.push({ target_id: 'butterfly', prefab: 'butterfly', attackable: true, x: 7.53, z: 0, distance: 7.53 });
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'craft', recipe: 'spear' };
  let memory = createSurvivalMemory(state, goal);
  for (let index = 0; index < 2; index++) {
    const plan = planSurvival(state, goal, memory);
    assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: `flint-${index}` } });
    state.inventory.counts.flint += 1;
    state.targets = state.targets.filter(target => target.target_id !== `flint-${index}`);
    memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result: { gained: 1 } }, state);
  }
  const hunt = planSurvival(state, goal, memory);
  assert.deepEqual(hunt.command, { verb: 'attack', args: { target_id: 'butterfly' } }, 'Food search can use the observed butterfly after collecting only the required flint.');
  assert.equal(hunt.opportunistic_hunt, true);
  state.targets = state.targets.filter(target => target.target_id !== 'butterfly');
  state.targets.push({ target_id: 'wings', prefab: 'butterflywings', product: 'butterflywings', action: 'PICKUP', x: 7, z: 0, distance: 1 });
  state.player.x = 6;
  memory = recordSurvivalResult(memory, { ...hunt.command, opportunistic_hunt: true, status: 'succeeded', result: { prefab: 'butterfly', killed: true } }, state);
  const pickup = planSurvival(state, goal, memory);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'wings' } });
  addItem(state, 'butterflywings', { hunger_value: 9.375, can_eat: true });
  state.targets = state.targets.filter(target => target.target_id !== 'wings');
  memory = recordSurvivalResult(memory, { ...pickup.command, status: 'succeeded', result: { gained: 1 } }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'spear' } });
  assert.equal(state.inventory.counts.flint, 2, 'The nearby third flint was not required by this shopping list.');
});

test('food outing detours retain actual food, eating, and urgent light priority and never start tool work', () => {
  const state = observation();
  state.player.hunger.current = 30;
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  const flint = { target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 1, z: 0, distance: 1 };
  const butterfly = { target_id: 'butterfly', prefab: 'butterfly', attackable: true, x: 3, z: 0, distance: 3 };
  const tree = { target_id: 'tree', prefab: 'evergreen', products: ['log'], action: 'CHOP', required_tool: 'axe', x: 2, z: 0, distance: 2 };
  const goal = { type: 'science_and_backpack' };
  state.targets = [flint, butterfly, tree,
    { target_id: 'food', prefab: 'carrot_planted', product: 'carrot', action: 'PICK', x: 4, z: 0, distance: 4 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'food' } });
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item !== carrot);
  state.inventory.counts.carrot = 0;
  state.targets = [tree, butterfly];
  assert.equal(planSurvival(state, goal, { butterfly_hunts: 2 }).command.verb, 'move_to', 'No CHOP or further butterfly detour during a food search after the hunt budget.');
  state.world.phase = 'night';
  const urgent = planSurvival(state, goal);
  assert.equal(urgent.command.verb, 'equip');
  assert.equal(urgent.safety, 'light');
});

test('food choice eats the soonest-spoiling safe food and leaves unsafe foods untouched', () => {
  const state = observation();
  state.player.hunger.current = 30;
  addItem(state, 'carrot', { hunger_value: 12.5, perish_percent: 0.9, can_eat: true });
  const berries = addItem(state, 'berries', { hunger_value: 6.25, perish_percent: 0.2, can_eat: true });
  addItem(state, 'monstermeat', { hunger_value: 18.75, perish_percent: 0.1, can_eat: true });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'eat', args: { item_id: berries.item_id } });
});

test('full inventory skips optional food that cannot stack and allows a partial safe-food stack', () => {
  const state = observation();
  state.inventory.full = true;
  state.inventory.free_slots = 0;
  const flint = addItem(state, 'flint', { count: 1, max_stack: 40 });
  state.targets = [
    { target_id: 'berry', prefab: 'berrybush', product: 'berries', action: 'PICK', distance: 1, x: 1, z: 0 },
    { target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', distance: 2, x: 2, z: 0 },
  ];
  assert.deepEqual(planSurvival(state, gather).command.args, { target_id: 'flint' });
  addItem(state, 'berries', { count: 1, max_stack: 40, hunger_value: 9.375, can_eat: true });
  assert.deepEqual(planSurvival(state, gather).command.args, { target_id: 'berry' });
  flint.count = 40;
  assert.match(planSurvival({ ...state, targets: [] }, { type: 'gather', product: 'flint', count: 41 }).reason, /Inventory is full/);
});

function nightWorkspace() {
  const state = observation();
  state.world = { day: 1, phase: 'night', time_to_night: 0 };
  addItem(state, 'torch', { percent: 0.8 });
  addItem(state, 'pickaxe', { equipped: 'hands', location: 'equipped' });
  state.targets = [{ target_id: 'rock', prefab: 'rock1', products: ['flint', 'rocks'], action: 'MINE', required_tool: 'pickaxe', x: 1, z: 0, distance: 1 }];
  state.lights = [{ target_id: 'fire', prefab: 'campfire', x: 0, z: 0, radius: 3 }];
  return state;
}

test('verified stationary light permits productive night work and crafting with a spare torch', () => {
  const state = nightWorkspace();
  const plan = planSurvival(state, gather);
  assert.deepEqual(plan.command, { verb: 'work', args: { target_id: 'rock' } });
  assert.deepEqual(plan.workspace, { x: 1, z: 0 });
  assert.equal(survivalInterrupt(state, { workspace: plan.workspace }), null);
  Object.assign(state.inventory.counts, { twigs: 6, cutgrass: 6, flint: 2 });
  const craft = planSurvival(state, { type: 'craft', recipe: 'axe' });
  assert.deepEqual(craft.command, { verb: 'craft', args: { recipe: 'axe' } });
  assert.deepEqual(craft.workspace, { x: 0, z: 0 });
});

test('stationary light must cover the target, and shrinking light interrupts work before darkness', () => {
  const state = nightWorkspace();
  const workspace = { x: 1, z: 0 };
  state.lights[0].radius = 0.5;
  assert.equal(survivalInterrupt(state, { workspace }).kind, 'light');
  const plan = planSurvival(state, gather);
  assert.equal(plan.command.verb, 'equip');
  assert.equal(plan.safety, 'light');
  state.lights = [];
  assert.equal(survivalInterrupt(state, { workspace }).kind, 'light');
  state.player.in_light = true;
  assert.notEqual(planSurvival(state, gather).command?.verb, 'work', 'A lit player does not prove a stationary worksite.');
});

test('Wilson torch toss requires the active skill and keeps a usable spare', () => {
  const state = nightWorkspace();
  state.lights = [];
  state.player.skills = ['wilson_torch_7'];
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  torch.location = 'equipped';
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'craft', args: { recipe: 'torch' } });
  addItem(state, 'torch', { percent: 0.7 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'toss_torch', args: { x: 0, z: 0 } });
  state.player.skills = [];
  assert.equal(planSurvival(state, gather).status, 'waiting');
});

test('isolated-tree ignition is chosen at actual night and never burns the resource being worked', () => {
  const state = nightWorkspace();
  state.lights = [];
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  state.targets.push({ target_id: 'tree', prefab: 'evergreen', action: 'CHOP', products: ['log'], ignitable: true, x: 0, z: 5, distance: 5 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'ignite', args: { target_id: 'tree' } });
  state.world.phase = 'dusk';
  assert.equal(planSurvival(state, gather).command.verb, 'unequip');
  state.world.phase = 'night';
  state.targets.shift();
  assert.notEqual(planSurvival(state, { type: 'gather', product: 'log', count: 1 }).command?.verb, 'ignite');
});

test('a campfire supplies the no-skill productive-night path without inventing light after dispatch', () => {
  const state = nightWorkspace();
  state.lights = [];
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  state.inventory.counts.log = 2;
  state.recipes.campfire = recipe('campfire', { cutgrass: 3, log: 2 }, { structure: true, placement: { x: 1, z: 0 } });
  const plan = planSurvival(state, gather);
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'campfire', x: 1, z: 0 } });
  assert.equal(plan.safety, 'light');
  state.inventory.counts.log = 0;
  state.structures = [{ target_id: 'new-fire', prefab: 'campfire', x: 1, z: 0 }];
  assert.equal(planSurvival(state, gather).status, 'waiting', 'A structure record cannot replace rendered light evidence.');
  state.lights = [{ target_id: 'new-fire', prefab: 'campfire', x: 1, z: 0, radius: 3 }];
  assert.equal(planSurvival(state, gather).command.verb, 'equip');
});

test('survive uses available lit nighttime work after food and light have been secured', () => {
  const state = nightWorkspace();
  addItem(state, 'carrot', { count: 6, hunger_value: 12.5, can_eat: true });
  const plan = planSurvival(state, { type: 'survive' });
  assert.deepEqual(plan.command, { verb: 'work', args: { target_id: 'rock' } });
  assert.deepEqual(plan.workspace, { x: 1, z: 0 });
});

test('burning-tree light excludes the hot inner ring and paths that cross it', () => {
  const state = nightWorkspace();
  state.lights = [{ target_id: 'tree-fire', prefab: 'evergreen', x: 0, z: 0, radius: 6, min_radius: 3.5 }];
  assert.equal(survivalInterrupt(state, { workspace: { x: 4, z: 0 } }).kind, 'light', 'Standing beside the burning trunk is unsafe.');
  state.player.x = -4;
  assert.equal(survivalInterrupt(state, { workspace: { x: 4, z: 0 } }).kind, 'light', 'Two lit endpoints do not authorize walking through fire.');
  assert.equal(survivalInterrupt(state, { workspace: { x: -4, z: 1 } }), null);
});

test('a full inventory does not end survival just because optional work supplies are missing', () => {
  const state = nightWorkspace();
  state.inventory.full = true;
  state.inventory.free_slots = 0;
  addItem(state, 'carrot', { count: 6, hunger_value: 12.5, max_stack: 6, can_eat: true });
  assert.equal(planSurvival(state, { type: 'survive' }).status, 'waiting');
});

test('daylight work continues when no stationary-light method is yet affordable', () => {
  const state = nightWorkspace();
  state.lights = [];
  state.world = { day: 1, phase: 'dusk', time_to_night: 45 };
  addItem(state, 'torch', { percent: 1 });
  assert.equal(planSurvival(state, gather).command.verb, 'work', 'No torch/tool toggling when no stationary light can be prepared yet.');
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  assert.equal(planSurvival(state, gather).command.verb, 'unequip', 'Dusk never leaves a torch burning.');
  state.inventory.equipped.hands = state.inventory.items.find(item => item.prefab === 'pickaxe');
  assert.equal(planSurvival(state, gather).command.verb, 'work');
});

test('no-skill night-work supplies are retained across ordinary crafting', () => {
  const state = observation();
  state.recipes.campfire = recipe('campfire', { cutgrass: 3, log: 2 }, { structure: true, placement: { x: 1, z: 0 } });
  Object.assign(state.inventory.counts, { cutgrass: 7, twigs: 4, log: 4, rocks: 4, goldnugget: 1 });
  state.targets = [{ target_id: 'logs', prefab: 'log', product: 'log', action: 'PICKUP', x: 1, z: 0, distance: 1 }];
  const plan = planSurvival(state, { type: 'craft', recipe: 'researchlab' });
  assert.deepEqual(plan.command.args, { target_id: 'logs' });
  state.inventory.counts.log = 6;
  assert.equal(planSurvival(state, { type: 'craft', recipe: 'researchlab' }).command.verb, 'craft');
});

test('night backpack pickup carries the same verified workspace metadata as other harvesting', () => {
  const state = nightWorkspace();
  state.targets = [{ target_id: 'pack', prefab: 'backpack', product: 'backpack', action: 'PICKUP', x: 1, z: 0, distance: 1 }];
  const plan = planSurvival(state, { type: 'craft', recipe: 'backpack' });
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'pack' } });
  assert.deepEqual(plan.workspace, { x: 1, z: 0 });
  assert.equal(survivalInterrupt(state, { workspace: plan.workspace }), null);
});

test('crafted torches are stowed during day and dusk before a craft goal completes', () => {
  for (const phase of ['day', 'dusk']) {
    const state = observation();
    state.world.phase = phase;
    state.world.time_to_night = phase === 'dusk' ? 1 : 300;
    const torch = addItem(state, 'torch', { equipped: 'hands', location: 'equipped', percent: 1 });
    const goal = { type: 'craft', recipe: 'torch' };
    const stow = planSurvival(state, goal);
    assert.deepEqual(stow.command, { verb: 'unequip', args: { item_id: torch.item_id } });
    assert.equal(stow.safety, 'stow_light');
    assert.equal(survivalInterrupt(state).kind, 'stow_light');
    state.inventory.equipped = {};
    torch.location = 'inventory';
    delete torch.equipped;
    assert.equal(planSurvival(state, goal).status, 'succeeded');
    assert.equal(survivalInterrupt(state), null);
  }
});

test('day and dusk tool work keeps torch reserves stowed until actual night begins', () => {
  const state = nightWorkspace();
  state.lights = [];
  addItem(state, 'torch', { percent: 1 });
  state.player.skills = ['wilson_torch_7'];
  for (const phase of ['day', 'dusk']) {
    state.world.phase = phase;
    state.world.time_to_night = 1;
    const plan = planSurvival(state, gather);
    assert.equal(plan.command.verb, 'work');
    assert.equal(survivalInterrupt(state, { workspace: plan.workspace }), null);
  }
  state.world.phase = 'night';
  assert.equal(survivalInterrupt(state).kind, 'light');
  assert.equal(planSurvival(state, gather).command.verb, 'equip');
});

test('dusk prepares two usable torches without asking to equip either', () => {
  const state = observation();
  state.world = { day: 1, phase: 'dusk', time_to_night: 10 };
  const goal = { type: 'survive' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  addItem(state, 'torch', { percent: 1 });
  assert.equal(planSurvival(state, goal).status, 'waiting');
});

test('optional remembered grass does not replace goal exploration when immediate light is secured', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { cutgrass: 5, twigs: 6 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 6, hunger_value: 12.5, can_eat: true });
  const grass = { target_id: 'old-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass', x: -20, z: 0, distance: 20 };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [grass] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 40;
  state.exploration_points = [{ x: 52, z: 0 }];
  const memory = createSurvivalMemory(state, undefined, navigation);
  const goal = { type: 'science_and_backpack' };
  const plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 52, z: 0 } });
  assert.match(plan.reason, /goldnugget.*Explore/);
  assert.equal(plan.return_target, undefined, 'One optional grass cannot latch a long return while flint/gold remain undiscovered.');

  state.targets = [{ ...grass, target_id: 'near-grass', x: 42, distance: 2 }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'near-grass' } },
    'The same reserve is still collected when encountered on a short detour.');

  state.targets = [{ ...grass, target_id: 'distant-grass', x: 65, distance: 25 }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 52, z: 0 } },
    'A currently visible but distant optional pickup is not a short detour either.');

  state.targets = [];
  state.inventory.items = state.inventory.items.filter(item => item.prefab !== 'torch');
  delete state.inventory.counts.torch;
  state.inventory.counts.cutgrass = 1;
  const emergency = planSurvival(state, goal, memory);
  assert.deepEqual(emergency.command, { verb: 'move_to', args: { x: 36, z: 0 } });
  assert.equal(emergency.safety, 'light', 'Missing the first craftable torch still takes priority over exploration.');
});

test('early science crafts a ready pickaxe first while retaining first-torch materials', () => {
  const state = observation();
  state.inventory.counts.flint = 2;
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
  const pickaxe = addItem(state, 'pickaxe', { equipped: 'hands', location: 'equipped' });
  state.inventory.counts.flint = 0;
  state.inventory.counts.twigs = 2;
  state.world = { day: 1, phase: 'dusk', time_to_night: 30 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  assert.equal(state.inventory.equipped.hands, pickaxe, 'The planned torch craft keeps the real tool in hand.');
});

test('pickaxe-before-torch preference neither seeks missing flint nor spends first-light ingredients', () => {
  const state = observation();
  state.inventory.counts.flint = 1;
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'science_and_backpack' };
  const noFlint = planSurvival(state, goal);
  assert.notEqual(noFlint.command?.args?.recipe, 'pickaxe');
  state.inventory.counts.flint = 2;
  state.inventory.counts.twigs = 2;
  const noSpareTwigs = planSurvival(state, goal);
  assert.notEqual(noSpareTwigs.command?.args?.recipe, 'pickaxe');
  state.world.phase = 'dusk';
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  state.world.phase = 'night';
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
});

test('nonurgent torch crafting equips an owned usable tool first without creating a tool dependency', () => {
  for (const phase of ['day', 'dusk']) {
    const state = observation();
    state.world.phase = phase;
    const pickaxe = addItem(state, 'pickaxe', { percent: 0.8 });
    const goal = { type: 'craft', recipe: 'torch' };
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: pickaxe.item_id } });
    state.inventory.equipped.hands = pickaxe;
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
    state.inventory.equipped = {};
    pickaxe.percent = 0;
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } }, 'An exhausted tool does not add an equip loop.');
    state.inventory.items = [];
    state.inventory.counts.pickaxe = 0;
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } }, 'Missing tools never block torch preparation.');
  }
});

test('actual night lighting skips the tool-first preference even when a pickaxe is available', () => {
  const state = observation();
  state.world = { day: 1, phase: 'night', time_to_night: 0 };
  addItem(state, 'pickaxe');
  assert.deepEqual(planSurvival(state, { type: 'science_and_backpack' }).command,
    { verb: 'craft', args: { recipe: 'torch' } });
});

function nightTorchTravel() {
  const state = observation();
  state.world = { day: 1, phase: 'night', time_to_night: 0 };
  state.player.skills = ['wilson_torch_7'];
  addItem(state, 'torch', { percent: 0.9, equipped: 'hands', location: 'equipped' });
  addItem(state, 'torch', { percent: 1 });
  state.exploration_points = [{ x: 12, z: 0 }];
  return state;
}

test('night food outings finish before optional torch placement, then mining and recovery make progress', () => {
  const state = nightTorchTravel();
  state.player.hunger.current = 80;
  const pickaxe = addItem(state, 'pickaxe');
  const rock = { target_id: 'rock', prefab: 'rock1', products: ['rocks', 'flint'], action: 'MINE', required_tool: 'pickaxe', x: 1, z: 0, distance: 1 };
  const berry = { target_id: 'berry', prefab: 'berrybush', product: 'berries', action: 'PICK', x: 12, z: 0, distance: 12 };
  state.targets = [rock, berry];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  let memory = createSurvivalMemory(state, goal);
  const finish = (plan, result = {}) => {
    memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result }, state);
  };
  const hands = item => {
    for (const owned of state.inventory.items) {
      owned.location = 'inventory';
      delete owned.equipped;
    }
    state.inventory.equipped = item ? { hands: item } : {};
    if (item) { item.location = 'equipped'; item.equipped = 'hands'; }
  };
  let plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'berry' } }, 'Food comes before any worksite toss.');
  state.player.x = 11;
  rock.distance = 10;
  state.targets = [rock, { ...berry, target_id: 'next-berry', x: 14, distance: 3 }];
  const food = addItem(state, 'berries', { hunger_value: 9.375, can_eat: true });
  finish(plan, { gained: 1 });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'next-berry' } });
  state.player.x = 13;
  rock.distance = 12;
  state.targets = [rock];
  food.count = 2;
  state.inventory.counts.berries = 2;
  finish(plan, { gained: 1 });
  plan = planSurvival(state, goal, memory);
  assert.equal(plan.command.verb, 'move_to', 'After enough outing food is carried, return to actual work.');
  Object.assign(state.player, plan.command.args);
  rock.distance = Math.abs(rock.x - state.player.x);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.equal(plan.command.verb, 'toss_torch');
  const placed = state.inventory.equipped.hands;
  const spare = state.inventory.items.find(item => item.prefab === 'torch' && item !== placed);
  state.inventory.items = state.inventory.items.filter(item => item !== placed);
  state.inventory.counts.torch = 1;
  hands(null);
  const ground = { target_id: placed.item_id, prefab: 'torch', product: 'torch', action: 'PICKUP', ...plan.command.args, distance: 0 };
  state.targets.push(ground);
  state.lights = [{ ...ground, radius: 8.6 }];
  finish(plan, { target_id: placed.item_id, ...plan.command.args, lit: true });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: pickaxe.item_id } });
  hands(pickaxe);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'work', args: { target_id: 'rock' } });
  state.targets = [ground, { target_id: 'rock-loot', prefab: 'rocks', product: 'rocks', action: 'PICKUP', x: rock.x, z: rock.z, distance: rock.distance }];
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'rock-loot' } });
  state.inventory.counts.rocks = 1;
  state.targets = [ground];
  finish(plan, { gained: 1 });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: spare.item_id } });
  hands(spare);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: placed.item_id } });
  addItem(state, 'torch', { ...placed, location: 'inventory', equipped: undefined });
  state.targets = [];
  state.lights = [];
  finish(plan, { gained: 1 });
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
});

test('a food outing recovers an existing worksite torch once and then reaches food without tossing again', () => {
  const { state, memory: initial } = completedTorchWorkspace();
  state.player.hunger.current = 80;
  state.player.skills = ['wilson_torch_7'];
  state.inventory.counts.rocks = 0;
  const rock = { target_id: 'rock', prefab: 'rock1', products: ['rocks'], action: 'MINE', required_tool: 'pickaxe', x: 2, z: 0, distance: 2 };
  state.targets.push(rock, { target_id: 'berry', prefab: 'berrybush', product: 'berries', action: 'PICK', x: 12, z: 0, distance: 12 });
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  let memory = initial;
  let plan = planSurvival(state, goal, memory);
  const spare = state.inventory.items.find(item => item.prefab === 'torch');
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: spare.item_id } });
  state.inventory.equipped.hands.location = 'inventory';
  delete state.inventory.equipped.hands.equipped;
  state.inventory.equipped.hands = spare;
  spare.location = 'equipped';
  spare.equipped = 'hands';
  memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded' }, state);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'owned-torch' } });
  addItem(state, 'torch', { item_id: 'owned-torch', percent: 0.7 });
  state.targets = state.targets.filter(target => target.target_id !== 'owned-torch');
  state.lights = [];
  memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result: { gained: 1 } }, state);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'berry' } });
  assert.deepEqual(memory.placed_torches, []);
});

test('immediate darkness still equips a carried torch before a proactive food outing', () => {
  const state = nightTorchTravel();
  state.player.hunger.current = 80;
  const torch = state.inventory.equipped.hands;
  torch.location = 'inventory';
  delete torch.equipped;
  state.inventory.equipped = {};
  state.player.in_light = false;
  state.targets = [{ target_id: 'berry', prefab: 'berrybush', product: 'berries', action: 'PICK', x: 12, z: 0, distance: 12 }];
  assert.deepEqual(planSurvival(state, { type: 'gather', product: 'rocks', count: 1 }).command,
    { verb: 'equip', args: { item_id: torch.item_id } });
});

test('night science search carries its torch and only establishes light when crafting becomes ready', () => {
  const state = nightTorchTravel();
  const goal = { type: 'science_and_backpack' };
  let memory = createSurvivalMemory(state, goal);
  const first = planSurvival(state, goal, memory);
  assert.deepEqual(first.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  assert.match(first.reason, /goldnugget/);
  state.player.x = 12;
  state.exploration_points = [{ x: 24, z: 0 }];
  memory = recordSurvivalResult(memory, { ...first.command, status: 'succeeded' }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 24, z: 0 } },
    'Another search waypoint does not consume another tossed torch.');
  Object.assign(state.inventory.counts, { goldnugget: 1, log: 4, rocks: 4 });
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'toss_torch', args: { x: 12, z: 0 } },
    'Stationary light is prepared once the actual science-machine craft is next.');
  state.lights = [{ target_id: 'placed-torch', prefab: 'torch', x: 12, z: 0, radius: 3 }];
  state.inventory.items = state.inventory.items.filter(item => item.location !== 'equipped');
  state.inventory.counts.torch = 1;
  state.inventory.equipped = {};
  assert.equal(planSurvival(state, goal, memory).command.verb, 'craft');
});

test('unavailable technology and prototyper travel do not consume stationary lights', () => {
  const state = nightTorchTravel();
  state.recipes.backpack.can_build = false;
  state.recipes.backpack.needs_prototyper = false;
  const goal = { type: 'craft', recipe: 'backpack' };
  const unavailable = planSurvival(state, goal);
  assert.equal(unavailable.status, 'blocked');
  assert.match(unavailable.reason, /native builder cannot/);
  state.recipes.backpack.needs_prototyper = true;
  state.structures = [{ target_id: 'lab', prefab: 'researchlab', x: 10, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: 8, z: 0 } });
});

test('night resource work resolves a missing tool before establishing its worksite light', () => {
  const state = nightTorchTravel();
  state.targets = [{ target_id: 'rock', prefab: 'rock1', products: ['rocks', 'flint'], action: 'MINE', required_tool: 'pickaxe', x: 1, z: 0, distance: 1 }];
  const plan = planSurvival(state, { type: 'gather', product: 'rocks', count: 1 });
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  assert.match(plan.reason, /Loose flint/);
});

test('a task recovers its placed torch after work and loot before traveling to another resource', () => {
  const state = nightTorchTravel();
  state.inventory.counts.goldnugget = 1;
  const axe = addItem(state, 'axe');
  const tree = { target_id: 'tree', prefab: 'evergreen', product: 'log', action: 'CHOP', required_tool: 'axe', x: 1, z: 0, distance: 1 };
  state.targets = [tree];
  const goal = { type: 'science_and_backpack' };
  let memory = createSurvivalMemory(state, goal);
  const toss = planSurvival(state, goal, memory);
  assert.equal(toss.command.verb, 'toss_torch');
  const placed = state.inventory.equipped.hands;
  const spare = state.inventory.items.find(item => item.prefab === 'torch' && item !== placed);
  state.inventory.items = state.inventory.items.filter(item => item !== placed);
  state.inventory.counts.torch = 1;
  state.inventory.equipped = {};
  const grounded = { target_id: placed.item_id, prefab: 'torch', product: 'torch', action: 'PICKUP', x: 0, z: 0, distance: 0 };
  state.targets.push(grounded);
  state.lights = [{ target_id: placed.item_id, prefab: 'torch', x: 0, z: 0, radius: 4 }];
  memory = recordSurvivalResult(memory, { ...toss.command, status: 'succeeded',
    result: { target_id: placed.item_id, x: 0, z: 0, lit: true } }, state);
  assert.deepEqual(memory.placed_torches, [{ target_id: placed.item_id, x: 0, z: 0 }]);
  const equip = planSurvival(state, goal, memory);
  assert.deepEqual(equip.command, { verb: 'equip', args: { item_id: axe.item_id } });
  state.inventory.equipped.hands = axe;
  memory = recordSurvivalResult(memory, { ...equip.command, status: 'succeeded' }, state);
  const work = planSurvival(state, goal, memory);
  assert.deepEqual(work.command, { verb: 'work', args: { target_id: 'tree' } }, 'Do not pick up light needed for the actual work.');
  state.targets = [grounded, { target_id: 'logs', prefab: 'log', product: 'log', action: 'PICKUP', x: 1, z: 0, distance: 1 }];
  memory = recordSurvivalResult(memory, { ...work.command, status: 'succeeded' }, state);
  const loot = planSurvival(state, goal, memory);
  assert.deepEqual(loot.command, { verb: 'harvest', args: { target_id: 'logs' } }, 'Finish collecting the work output under its light.');
  state.inventory.counts.log = 4;
  state.targets = [grounded];
  memory = recordSurvivalResult(memory, { ...loot.command, status: 'succeeded' }, state);
  const light = planSurvival(state, goal, memory);
  assert.deepEqual(light.command, { verb: 'equip', args: { item_id: spare.item_id } });
  state.inventory.equipped.hands = spare;
  memory = recordSurvivalResult(memory, { ...light.command, status: 'succeeded' }, state);
  const recovery = planSurvival(state, goal, memory);
  assert.deepEqual(recovery.command, { verb: 'harvest', args: { target_id: placed.item_id } });
  assert.equal(recovery.recovering_torch, placed.item_id);
  assert.equal(survivalInterrupt(state, { workspace: recovery.workspace }), null, 'The spare remains lit while the placed source disappears.');
  state.inventory.items.push({ ...placed, location: 'inventory', equipped: undefined });
  state.inventory.counts.torch = 2;
  state.targets = [];
  state.lights = [];
  memory = recordSurvivalResult(memory, { ...recovery.command, status: 'succeeded', result: { gained: 1 } }, state);
  assert.deepEqual(memory.placed_torches, []);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 12, z: 0 } });
});

function completedTorchWorkspace(phase = 'night') {
  const state = nightWorkspace();
  state.world.phase = phase;
  state.inventory.counts.rocks = 1;
  state.targets = [{ target_id: 'owned-torch', prefab: 'torch', product: 'torch', action: 'PICKUP', x: 1, z: 0, distance: 1 }];
  state.lights = [{ target_id: 'owned-torch', prefab: 'torch', x: 1, z: 0, radius: 4 }];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  const memory = recordSurvivalResult(createSurvivalMemory(state, goal), { verb: 'toss_torch', args: { x: 1, z: 0 }, status: 'succeeded',
    result: { target_id: 'owned-torch', x: 1, z: 0, lit: true } }, state);
  return { state, goal, memory };
}

test('goal completion equips a spare before recovering its nearby placed torch at night', () => {
  const { state, goal, memory } = completedTorchWorkspace();
  const spare = state.inventory.items.find(item => item.prefab === 'torch');
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: spare.item_id } });
  state.inventory.equipped.hands = spare;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'owned-torch' } });
  const torch = addItem(state, 'torch', { item_id: 'owned-torch', percent: 0.7 });
  const next = recordSurvivalResult(memory, { verb: 'harvest', args: { target_id: torch.item_id }, status: 'succeeded' }, state);
  assert.equal(planSurvival(state, goal, next).status, 'succeeded');
});

test('recover a placed torch before harvesting a resource beyond the finished workspace', () => {
  const { state, memory } = completedTorchWorkspace();
  const spare = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = spare;
  state.targets.push({ target_id: 'loose-flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 12, z: 0, distance: 12 });
  const goal = { type: 'gather', product: 'flint', count: 1 };
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'owned-torch' } },
    'Native harvest approaches the resource, so it must recover the torch before that departure.');
  addItem(state, 'torch', { item_id: 'owned-torch', percent: 0.7 });
  const next = recordSurvivalResult(memory, { verb: 'harvest', args: { target_id: 'owned-torch' }, status: 'succeeded' }, state);
  state.targets = state.targets.filter(target => target.target_id !== 'owned-torch');
  state.lights = [];
  assert.deepEqual(planSurvival(state, goal, next).command, { verb: 'harvest', args: { target_id: 'loose-flint' } });
});

test('recover before moving beyond the pickup bound even if a wide torch light reaches the destination', () => {
  const { state, memory } = completedTorchWorkspace();
  state.inventory.equipped.hands = state.inventory.items.find(item => item.prefab === 'torch');
  state.targets[0].x = 0;
  state.lights[0].x = 0;
  state.lights[0].radius = 8.6;
  const goal = { type: 'travel', waypoints: [{ x: 8.5, z: 0 }] };
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'owned-torch' } });
});

test('prototyper startup grace requires verified construction, current nearby visibility, and matching technology', () => {
  const state = observation();
  state.inventory.counts.cutgrass = 8;
  state.inventory.counts.twigs = 8;
  addItem(state, 'torch');
  state.structures = [{ target_id: 'new-lab', prefab: 'researchlab', x: 1, z: 0 }];
  state.recipes.backpack.technology = { SCIENCE: 1 };
  const goal = { type: 'craft', recipe: 'backpack' };
  const initial = { ...createSurvivalMemory(state, goal), observed_at: 1000 };
  const action = { verb: 'craft', args: { recipe: 'researchlab' }, status: 'succeeded', finished_at: 1000,
    result: { product: 'researchlab', built: true, target_id: 'new-lab' } };
  const memory = recordSurvivalResult(initial, action, state);
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  assert.equal(planSurvival(state, goal, initial).status, 'blocked', 'An old nearby machine does not create a retry window.');
  const unverified = recordSurvivalResult(initial, { ...action, result: { product: 'researchlab' } }, state);
  assert.equal(planSurvival(state, goal, unverified).status, 'blocked');
  state.structures = [];
  assert.equal(planSurvival(state, goal, memory).status, 'blocked', 'Remembered structures cannot justify waiting for current technology.');
  state.structures = initial.structures;
  state.recipes.backpack.technology = { SCIENCE: 2 };
  assert.equal(planSurvival(state, goal, memory).status, 'blocked', 'A science machine cannot unlock a higher technology.');
});

test('daylight recovers a nearby owned torch without equipping another or chasing foreign lights', () => {
  const { state, goal, memory } = completedTorchWorkspace('day');
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'owned-torch' } });
  state.player.busy = true;
  assert.equal(planSurvival(state, goal, memory).status, 'waiting', 'Cleanup waits for native animation completion.');
  state.player.busy = false;
  state.targets[0].x = 9;
  state.targets[0].distance = 9;
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded', 'No cleanup travel beyond the eight-unit bound.');
  state.targets[0].x = 1;
  state.targets[0].target_id = 'someone-elses-torch';
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded', 'Only a verified toss by this task creates ownership for recovery.');
});

test('full inventory and failed torch recovery block clearly without repeating pickups', () => {
  const { state, goal, memory } = completedTorchWorkspace('day');
  state.inventory.full = true;
  state.inventory.free_slots = 0;
  const full = planSurvival(state, goal, memory);
  assert.equal(full.status, 'blocked');
  assert.match(full.reason, /Inventory is full/);
  state.inventory.full = false;
  const pickup = planSurvival(state, goal, memory);
  const failed = recordSurvivalResult(memory, { ...pickup.command, status: 'failed', error: 'Pickup failed' }, state);
  const retry = planSurvival(state, goal, failed);
  assert.equal(retry.status, 'blocked');
  assert.match(retry.reason, /could not be recovered/);
  assert.equal(retry.command, undefined);
});

test('a dispatched or failed toss alone cannot create a recoverable torch claim', () => {
  const { state, goal } = completedTorchWorkspace('day');
  const initial = createSurvivalMemory(state, goal);
  const failed = recordSurvivalResult(initial, { verb: 'toss_torch', args: { x: 1, z: 0 }, status: 'failed' }, state);
  assert.deepEqual(failed.placed_torches, []);
  const unverified = recordSurvivalResult(initial, { verb: 'toss_torch', args: { x: 1, z: 0 }, status: 'succeeded', result: { target_id: 'owned-torch' } }, state);
  assert.deepEqual(unverified.placed_torches, []);
  assert.equal(planSurvival(state, goal, unverified).status, 'succeeded');
});

test('a blocked resource route detours around ordinary spiders before choosing combat', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.targets = [{ target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 30, z: 0, distance: 30 }];
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, x: 15, z: 0, distance: 15 }];
  state.exploration_points = [{ x: 12, z: 12 }];
  const detour = planSurvival(state, gather);
  assert.deepEqual(detour.command, { verb: 'move_to', args: { x: 12, z: 12 } });
  assert.equal(detour.detour, true);
  state.exploration_points = [];
  const attack = planSurvival(state, gather);
  assert.deepEqual(attack.command, { verb: 'attack', args: { target_id: 'spider' } });
  assert.equal(attack.combat_target, 'spider');
  state.threats[0].z = 20;
  state.threats[0].distance = 25;
  assert.equal(planSurvival(state, gather).command.verb, 'harvest', 'An irrelevant spider does not provoke combat.');
});

test('ordinary spider group engagement does not recursively switch between blocking spiders', () => {
  const state = observation();
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.threats = [2, 4].map((x, index) => ({ target_id: `spider-${index}`, prefab: 'spider', attackable: true,
    targeting_player: true, x, z: 0, distance: x }));
  const plan = planSurvival(state, gather);
  assert.deepEqual(plan.command, { verb: 'attack', args: { target_id: 'spider-0' } });
  assert.equal(survivalInterrupt(state, { combatTarget: plan.combat_target }), null);
});

test('a previously absent failed opponent gets only a bounded retry when freshly observed attacking', () => {
  const state = observation();
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  const action = { verb: 'attack', args: { target_id: 'spider' }, status: 'failed', error: 'Target left observed area' };
  let memory = recordSurvivalResult(createSurvivalMemory(state, gather), action, state);
  assert.deepEqual(memory.failed_targets, ['spider']);
  const unrelated = { target_id: 'different', prefab: 'tallbird', attackable: true, x: 20, z: 0, distance: 20 };
  state.targets = [unrelated];
  state.exploration_points = [{ x: -12, z: 0 }];
  assert.notEqual(planSurvival(state, gather, memory).command?.verb, 'attack', 'An old failure never authorizes attacking a different animal.');
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }];
  const retry = planSurvival(state, gather, memory);
  assert.deepEqual(retry.command, { verb: 'attack', args: { target_id: 'spider' } });
  memory = recordSurvivalResult(memory, action, state);
  assert.equal(planSurvival(state, gather, memory).command.verb, 'move_to', 'The second failure escapes rather than issuing a third attack.');
});

test('combat escape cannot declare clearance when another observed threat replaced the original target', () => {
  const state = observation();
  state.threats = [{ target_id: 'new-bird', prefab: 'tallbird', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }];
  state.exploration_points = [{ x: -12, z: 0 }];
  const memory = { ...createSurvivalMemory(state), combat_recovery: { target_id: 'old-bird', error: 'Dodge failed' } };
  const plan = planSurvival(state, { type: 'retreat' }, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -12, z: 0 } });
  assert.equal(plan.emergency_escape, true);
});

test('an engaged prey retry takes priority over idle emergency shelter and a second failure escapes with partial light', () => {
  const state = emergencyCampfireState();
  const axe = addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.inventory.equipped.hands = axe;
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 };
  state.targets = [bird];
  state.threats = [bird];
  state.exploration_points = [{ x: -12, z: 0 }];
  state.lights = [{ target_id: 'fire', prefab: 'campfire', x: 0, z: 0, radius: 5 }];
  const goal = { type: 'hunt', product: 'meat', count: 2 };
  const failed = { verb: 'attack', args: { target_id: 'bird' }, status: 'failed', error: 'Dodge failed' };
  let memory = recordSurvivalResult(createSurvivalMemory(state, goal), failed, state);
  const retry = planSurvival(state, goal, memory);
  assert.deepEqual(retry.command, { verb: 'attack', args: { target_id: 'bird' } });
  assert.deepEqual(retry.workspace, { x: 2, z: 0 });
  memory = recordSurvivalResult(memory, failed, state);
  const equip = planSurvival(state, goal, memory);
  const partial = state.inventory.items.find(item => item.prefab === 'torch' && item.percent === 0.2);
  assert.deepEqual(equip.command, { verb: 'equip', args: { item_id: partial.item_id } });
  state.inventory.equipped.hands = partial;
  partial.percent = 0.08;
  const escape = planSurvival(state, { type: 'retreat' }, memory);
  assert.deepEqual(escape.command, { verb: 'move_to', args: { x: -12, z: 0 } });
  assert.equal(survivalInterrupt(state, { retreat: true, emergencyEscape: true, destination: escape.command.args }), null,
    'Positive partial fuel can finish the observed escape without an equip interruption loop.');
});

test('neutral pigs remain unrelated to gathering and current combat takes priority over daylight torch cleanup', () => {
  const { state, memory } = completedTorchWorkspace('day');
  const axe = addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.inventory.equipped.hands = axe;
  state.inventory.counts.rocks = 0;
  const pig = { target_id: 'pig', prefab: 'pigman', attackable: true, targeting_player: false, x: 3, z: 0, distance: 3 };
  state.targets.push(pig);
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  assert.equal(planSurvival(state, goal, memory).command.verb, 'harvest', 'A neutral pig is ignored while the nearby owned torch is cleaned up.');
  state.threats = [{ ...pig, targeting_player: true }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'attack', args: { target_id: 'pig' } },
    'An actual targeting mob is handled before optional torch cleanup.');
});

test('night spider defense can establish its light without recursively treating its opponent as a setup obstruction', () => {
  const state = nightTorchTravel();
  const axe = addItem(state, 'axe');
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }];
  const toss = planSurvival(state, gather);
  assert.deepEqual(toss.command, { verb: 'toss_torch', args: { x: 0, z: 0 } });
  assert.equal(toss.combat_target, 'spider');
  const placed = state.inventory.equipped.hands;
  state.inventory.items = state.inventory.items.filter(item => item !== placed);
  state.inventory.counts.torch = 1;
  state.inventory.equipped = {};
  state.lights = [{ target_id: placed.item_id, prefab: 'torch', x: 0, z: 0, radius: 8.6 }];
  const equip = planSurvival(state, gather);
  assert.deepEqual(equip.command, { verb: 'equip', args: { item_id: axe.item_id } });
  state.inventory.equipped.hands = axe;
  const attack = planSurvival(state, gather);
  assert.deepEqual(attack.command, { verb: 'attack', args: { target_id: 'spider' } });
  assert.equal(survivalInterrupt(state, { combatTarget: attack.combat_target, workspace: attack.workspace }), null);
  state.lights[0].radius = 1;
  assert.equal(survivalInterrupt(state, { combatTarget: attack.combat_target, workspace: attack.workspace }).kind, 'light');
});

test('night recovery and travel keep the weapon equipped while resolving an actual lit encounter', () => {
  const state = nightWorkspace();
  state.player.health.current = 80;
  state.lights[0].radius = 12;
  state.targets = [];
  const attacker = { target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 3, z: 0, distance: 3 };
  state.threats = [attacker];
  const recovery = { type: 'recover', target_health: 100 };
  assert.deepEqual(planSurvival(state, recovery).command, { verb: 'attack', args: { target_id: 'spider' } },
    'Recovery must not force torch equipment between weapon equipment and a safe stationary-light attack.');
  state.player.health.current = 150;
  state.threats = [{ ...attacker, targeting_player: false, x: 11, distance: 11 }];
  const travel = { type: 'travel', waypoints: [{ x: 20, z: 0 }] };
  assert.deepEqual(planSurvival(state, travel).command, { verb: 'attack', args: { target_id: 'spider' } },
    'A blocked route is resolved before equipping a travel torch, so weapon/torch equipment cannot alternate.');
  state.threats = [];
  assert.equal(planSurvival(state, travel).command.verb, 'equip', 'After the encounter, actual travel still equips carried light.');
});

test('meat hunting selects an isolated observed animal and completes only after actual meat pickup', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'spear', { location: 'equipped', equipped: 'hands' });
  const herd = [10, 12].map((x, index) => ({ target_id: `beefalo-${index}`, prefab: 'beefalo', attackable: true, x, z: 0, distance: x }));
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, x: 0, z: 25, distance: 25 };
  state.targets = [...herd, bird];
  state.threats = [bird];
  const goal = { type: 'hunt', product: 'meat', count: 2 };
  let memory = createSurvivalMemory(state, goal);
  const attack = planSurvival(state, goal, memory);
  assert.deepEqual(attack.command, { verb: 'attack', args: { target_id: 'bird' } });
  state.targets = [{ target_id: 'meat', prefab: 'meat', product: 'meat', action: 'PICKUP', x: 0, z: 25, distance: 2 }];
  state.threats = [];
  state.player.z = 23;
  memory = recordSurvivalResult(memory, { ...attack.command, status: 'succeeded', result: { killed: true, prefab: 'tallbird' } }, state);
  const pickup = planSurvival(state, goal, memory);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'meat' } });
  assert.equal(pickup.status, 'running', 'A death animation cannot invent meat inventory.');
  state.inventory.counts.meat = 2;
  memory = recordSurvivalResult(memory, { ...pickup.command, status: 'succeeded', result: { gained: 2 } }, state);
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
});

test('an explicit meat hunt uses a ready animal instead of generic food-search movement while hungry', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'spear', { location: 'equipped', equipped: 'hands' });
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, x: 20, z: 0, distance: 20 };
  state.targets = [bird];
  state.threats = [bird];
  state.exploration_points = [{ x: 0, z: 12 }];
  const goal = { type: 'hunt', product: 'meat', count: 2 };
  for (const hunger of [30, 50]) {
    state.player.hunger.current = hunger;
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'bird' } },
      'Both low hunger and proactive reserve search can use the explicit ready meat target.');
  }
  state.player.hunger.current = 30;
  assert.equal(planSurvival(state, gather).command.verb, 'move_to', 'Generic hungry gathering does not become a tallbird hunt.');
  state.targets.push({ target_id: 'carrot', prefab: 'carrot_planted', product: 'carrot', action: 'PICK', x: 0, z: 4, distance: 4 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'carrot' } });
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item !== carrot);
  state.inventory.counts.carrot = 0;
  state.targets = [];
  state.threats = [];
  state.inventory.counts.meat = 2;
  assert.equal(planSurvival(state, goal).status, 'succeeded', 'After actual meat acquisition, food-search walking cannot hide completion.');
});

test('hambat missing meat hunts its actual ingredient while unrelated animals are left alone', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  Object.assign(state.inventory.counts, { pigskin: 1, twigs: 8 });
  state.recipes.hambat = recipe('hambat', { pigskin: 1, twigs: 2, meat: 2 });
  const cow = { target_id: 'beefalo', prefab: 'beefalo', attackable: true, x: 12, z: 0, distance: 12 };
  state.targets = [cow];
  assert.deepEqual(planSurvival(state, { type: 'craft', recipe: 'hambat' }).command, { verb: 'attack', args: { target_id: 'beefalo' } });
  state.exploration_points = [{ x: 0, z: 12 }];
  assert.equal(planSurvival(state, gather).command.verb, 'move_to');
});

test('pigskin work builds the hammer and uses normal HAMMER then observed pickup', () => {
  const state = observation();
  addItem(state, 'torch');
  Object.assign(state.inventory.counts, { twigs: 8, cutgrass: 8, rocks: 3 });
  state.recipes.hammer = recipe('hammer', { twigs: 3, rocks: 3, cutgrass: 6 });
  state.targets = [{ target_id: 'pighead', prefab: 'pighead', products: ['pigskin', 'twigs'], action: 'HAMMER', required_tool: 'hammer', x: 2, z: 0, distance: 2 }];
  const goal = { type: 'gather', product: 'pigskin', count: 1 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'hammer' } });
  const hammer = addItem(state, 'hammer');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: hammer.item_id } });
  state.inventory.equipped.hands = hammer;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: 'pighead' } });
  state.targets = [{ target_id: 'skin', prefab: 'pigskin', product: 'pigskin', action: 'PICKUP', x: 2, z: 0, distance: 2 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'skin' } });
});

test('almost-spent work tools are replaced when affordable and the fresh owned tool is equipped', () => {
  const state = observation();
  addItem(state, 'torch');
  const worn = addItem(state, 'pickaxe', { percent: 0.02, location: 'equipped', equipped: 'hands' });
  Object.assign(state.inventory.counts, { twigs: 8, flint: 2 });
  state.targets = [{ target_id: 'rock', prefab: 'rock1', products: ['rocks'], action: 'MINE', x: 1, z: 0, distance: 1 }];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
  const fresh = addItem(state, 'pickaxe', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: fresh.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item !== fresh);
  state.inventory.counts.pickaxe = 1;
  state.inventory.counts.flint = 0;
  state.inventory.equipped.hands = worn;
  assert.equal(planSurvival(state, goal).command.verb, 'work', 'A usable worn tool is retained when replacement materials are unavailable.');
  state.targets.push({ target_id: 'spare-flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 3, z: 0, distance: 3 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'spare-flint' } },
    'Nearby replacement-tool ingredients are collected before the worn tool breaks.');
});

test('alchemy dependencies refine normally, approach science, then enable level-two recipes', () => {
  const state = observation();
  addItem(state, 'torch');
  Object.assign(state.inventory.counts, { log: 16, rocks: 12, goldnugget: 4 });
  state.recipes.boards = recipe('boards', { log: 4 }, { technology: { SCIENCE: 1 } });
  state.recipes.cutstone = recipe('cutstone', { rocks: 3 }, { technology: { SCIENCE: 1 } });
  state.recipes.transistor = recipe('transistor', { goldnugget: 2, cutstone: 1 }, { technology: { SCIENCE: 1 } });
  state.recipes.researchlab2 = recipe('researchlab2', { boards: 4, cutstone: 2, transistor: 2 },
    { structure: true, technology: { SCIENCE: 1 }, needs_prototyper: true, can_build: false, placement: { x: 1, z: 0 } });
  state.structures = [{ target_id: 'lab', prefab: 'researchlab', x: 10, z: 0 }];
  const goal = { type: 'craft', recipe: 'alchemy_engine' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'boards' } });
  Object.assign(state.inventory.counts, { boards: 4, cutstone: 2, transistor: 2 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: 8, z: 0 } });
  state.player.x = 8;
  state.recipes.researchlab2.can_build = true;
  assert.equal(planSurvival(state, goal).command.args.recipe, 'researchlab2');
  state.structures.push({ target_id: 'engine', prefab: 'researchlab2', x: 9, z: 0 });
  state.recipes.footballhat = recipe('footballhat', { pigskin: 1, rope: 1 }, { technology: { SCIENCE: 2 }, needs_prototyper: true, can_build: false });
  Object.assign(state.inventory.counts, { pigskin: 1, rope: 1 });
  const nextGoal = { type: 'craft', recipe: 'footballhat' };
  const memory = recordSurvivalResult({ ...createSurvivalMemory(state, nextGoal), observed_at: 1000 },
    { verb: 'craft', args: { recipe: 'researchlab2' }, status: 'succeeded', finished_at: 1000,
      result: { product: 'researchlab2', built: true, target_id: 'engine' } }, state);
  assert.equal(planSurvival(state, nextGoal, memory).status, 'waiting');
  state.recipes.footballhat.can_build = true;
  state.recipes.footballhat.needs_prototyper = false;
  assert.deepEqual(planSurvival(state, nextGoal, memory).command, { verb: 'craft', args: { recipe: 'footballhat' } });
});

test('nearby useful butterflies have a bounded two-attempt budget and wounds use collected wings', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'gather', product: 'flint', count: 2 };
  let memory = createSurvivalMemory(state, goal);
  for (let i = 0; i < 2; i++) {
    state.targets = [{ target_id: `butterfly-${i}`, prefab: 'butterfly', attackable: true, x: 3, z: 0, distance: 3 }];
    const plan = planSurvival(state, goal, memory);
    assert.equal(plan.command.verb, 'attack');
    memory = recordSurvivalResult(memory, { ...plan.command, opportunistic_hunt: plan.opportunistic_hunt,
      status: i ? 'failed' : 'succeeded', result: { prefab: 'butterfly' } }, state);
  }
  state.targets = [{ target_id: 'third', prefab: 'butterfly', attackable: true, x: 3, z: 0, distance: 3 }];
  assert.equal(planSurvival(state, goal, memory).command.verb, 'move_to');
  const wings = addItem(state, 'butterflywings', { can_eat: true, hunger_value: 9.375 });
  state.player.health.current = 100;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'eat', args: { item_id: wings.item_id } });
});

test('gold exploration uses ready nearby log work through tool craft, night lighting, loot, and exact torch recovery', () => {
  const state = observation();
  state.world.phase = 'dusk';
  state.player.skills = ['wilson_torch_7'];
  Object.assign(state.inventory.counts, { twigs: 7, cutgrass: 4, flint: 1 });
  const firstTorch = addItem(state, 'torch', { percent: 1 });
  const spare = addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 6, hunger_value: 12.5, can_eat: true });
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', products: ['log'], required_tool: 'axe', action: 'CHOP', x: 1, z: 0, distance: 1 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'science_and_backpack' };
  let memory = createSurvivalMemory(state, goal);
  const finish = (plan, result = {}) => { memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result }, state); };
  const equip = item => {
    for (const owned of state.inventory.items) { owned.location = 'inventory'; delete owned.equipped; }
    state.inventory.equipped = item ? { hands: item } : {};
    if (item) { item.location = 'equipped'; item.equipped = 'hands'; }
  };
  let plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'axe' } });
  assert.equal(plan.opportunistic_work, 'tree');
  const axe = addItem(state, 'axe');
  equip(axe);
  state.inventory.counts.twigs -= 1;
  state.inventory.counts.flint = 0;
  finish(plan);
  state.world.phase = 'night';
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: firstTorch.item_id } });
  equip(firstTorch);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.equal(plan.command.verb, 'toss_torch');
  state.inventory.items = state.inventory.items.filter(item => item !== firstTorch);
  state.inventory.counts.torch = 1;
  equip(null);
  const ground = { target_id: firstTorch.item_id, prefab: 'torch', product: 'torch', action: 'PICKUP', x: 0, z: 0, distance: 0 };
  state.targets.push(ground);
  state.lights = [{ ...ground, radius: 8.6 }];
  finish(plan, { target_id: firstTorch.item_id, x: 0, z: 0, lit: true });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: axe.item_id } });
  equip(axe);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'work', args: { target_id: 'tree' } }, 'Exploration torch preflight cannot replace ready lit work.');
  state.targets = [ground, { target_id: 'logs', prefab: 'log', product: 'log', action: 'PICKUP', x: 1, z: 0, distance: 1 }];
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'logs' } });
  state.inventory.counts.log = 4;
  state.targets = [ground];
  finish(plan, { gained: 4 });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'equip', args: { item_id: spare.item_id } });
  equip(spare);
  finish(plan);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: firstTorch.item_id } });
  addItem(state, 'torch', { ...firstTorch, location: 'inventory', equipped: undefined });
  state.targets = [];
  state.lights = [];
  finish(plan, { gained: 1 });
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  assert.match(plan.reason, /goldnugget/);
});

test('optional required work never searches for setup materials or redirects a ready craft', () => {
  const state = nightTorchTravel();
  state.world.phase = 'day';
  state.inventory.equipped = {};
  for (const item of state.inventory.items) { item.location = 'inventory'; delete item.equipped; }
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', products: ['log'], action: 'CHOP', required_tool: 'axe', x: 2, z: 0, distance: 2 }];
  const goal = { type: 'science_and_backpack' };
  assert.equal(planSurvival(state, goal).command.verb, 'move_to', 'A missing axe and flint do not start an optional tool-material search.');
  state.inventory.counts.flint = 1;
  state.inventory.counts.twigs = 7;
  state.targets[0].x = 9;
  state.targets[0].distance = 9;
  assert.equal(planSurvival(state, goal).command.verb, 'move_to', 'Required work detours remain within eight current units.');
  state.targets[0].x = 2;
  state.targets[0].distance = 2;
  state.world.phase = 'night';
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  torch.location = 'equipped';
  torch.equipped = 'hands';
  assert.equal(planSurvival(state, goal).command.verb, 'move_to', 'No work light is placed just to craft an optional missing tool at night.');
  state.world.phase = 'day';
  state.inventory.equipped = {};
  torch.location = 'inventory';
  delete torch.equipped;
  Object.assign(state.inventory.counts, { goldnugget: 1, log: 4, rocks: 4 });
  assert.equal(planSurvival(state, goal).command.args.recipe, 'researchlab', 'A ready primary craft retains priority.');
});
