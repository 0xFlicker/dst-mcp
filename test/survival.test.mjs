import { test } from 'node:test';
import assert from 'node:assert/strict';
import { rankShopping } from '../src/play.mjs';
import { recordEdgeLanding } from '../src/navigation.mjs';
import { GameBridge } from '../src/bridge.mjs';
import { carriedFoodHunger, neutralFoodHunger, createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt } from '../src/survival.mjs';
import { createNavigation, observeNavigation, blockNavigationEdge, commitNavigationPlan, snapshotNavigation, restoreNavigation, guardSiteOnApproach, rememberWormhole } from '../src/navigation.mjs';
import { lichenSearchInterest } from '../src/cave-forage.mjs';

function recipe(product, ingredients, extra = {}) {
  return { product, ingredients: Object.entries(ingredients).map(([prefab, amount]) => ({ prefab, amount })), can_build: true, known: true, ...extra };
}

test('Wilson trades near-spoiling meat for morsels only when a complete refresh is possible', () => {
  const state = observation(), goal = { type: 'survive', until_day: 2 };
  state.player.prefab = 'wilson';
  const meat = addItem(state, 'meat', { count: 2, perish_percent: 0.2 });
  state.recipes.transmute_meat = recipe('meat', { smallmeat: 3 }, { can_build: false });
  state.recipes.transmute_smallmeat = recipe('smallmeat', { meat: 1 }, { amount: 2 });
  const planned = () => planSurvival(state, goal).command?.args?.recipe;
  assert.equal(planned(), 'transmute_smallmeat');
  state.inventory.counts.meat = 1;
  meat.count = 1;
  assert.notEqual(planned(), 'transmute_smallmeat');
  addItem(state, 'smallmeat', { count: 4 });
  state.recipes.transmute_meat.can_build = true;
  assert.equal(planned(), 'transmute_meat');
  meat.perish_percent = 1;
  assert.notEqual(planned(), 'transmute_meat');
});

test('a hunt keeps fresh regular meat and only transmutes morsels already in inventory', () => {
  const state = observation(), goal = { type: 'hunt', product: 'meat', count: 4 };
  state.player.prefab = 'wilson';
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  addItem(state, 'meat', { count: 2, perish_percent: 1, can_eat: true, hunger_value: 25 });
  state.recipes.transmute_meat = recipe('meat', { smallmeat: 3 }, { can_build: false });
  state.recipes.transmute_smallmeat = recipe('smallmeat', { meat: 1 }, { amount: 2 });
  state.targets = [{ target_id: 'second', prefab: 'tallbird', attackable: true, x: 29, z: 0, distance: 29 }];
  for (let n = 0; n < 3; n++) {
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'second' } });
    addItem(state, 'smallmeat');
  }
  state.recipes.transmute_meat.can_build = true;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'transmute_meat' } });
});

test('a big meat hunt funds an axe before combat without spending the replacement torch', () => {
  const goal = { type: 'hunt', product: 'meat', count: 4 };
  for (const [prefab, tool] of [['tallbird', 'hammer'], ['beefalo', 'pickaxe']]) {
    const state = observation();
    addItem(state, 'torch');
    addItem(state, 'flint');
    addItem(state, tool, { location: 'equipped', equipped: 'hands' });
    const prey = { prefab, target_id: 'prey', attackable: true, x: 20, z: 0, distance: 20 };
    state.targets = [prey];
    state.inventory.counts.twigs = 3;
    const prep = planSurvival(state, goal);
    assert.deepEqual(prep.command, { verb: 'craft', args: { recipe: 'axe' } });
    assert.equal(prep.combat_target, 'prey');
    state.inventory.counts.twigs = 2;
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'prey' } });
    state.inventory.counts.twigs = 3;
    state.threats = [{ ...prey, targeting_player: true }];
    assert.equal(planSurvival(state, goal).command.verb, 'attack');
    state.threats = [];
    const axe = addItem(state, 'axe');
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: axe.item_id } });
  }
});

test('first science outing keeps harvesting grass for queued rope recipes after the backpack is funded', () => {
  const state = observation(), goal = {type:'science_and_backpack'};
  for (const [prefab, amount] of Object.entries({torch:1, cutgrass:6, twigs:12, log:16, rocks:6, goldnugget:2}))
    addItem(state, prefab, {count:amount, percent:1});
  addItem(state,'carrot',{count:8, hunger_value:12.5, can_eat:true});
  state.recipes.researchlab = recipe('researchlab',{log:4,rocks:4,goldnugget:1},{structure:true});
  const science = {known:false,technology:{SCIENCE:1}};
  state.recipes.backpack = recipe('backpack',{cutgrass:4,twigs:4},science);
  state.recipes.armorwood = recipe('armorwood',{log:8,rope:2},science);
  state.recipes.rope = recipe('rope',{cutgrass:3});
  state.targets = [{target_id:'grass',prefab:'grass',product:'cutgrass',action:'PICK',x:3,z:0,distance:3,approach:{reachable:true}}];
  const memory = {...createSurvivalMemory(state,goal),autumn_progression:true,pending_crafts:[{recipe:'armorwood',count:1}]};
  assert.deepEqual(planSurvival(state,goal,memory).command,{verb:'harvest',args:{target_id:'grass'}});

  // Backpack (4), suit (6), spear (3) and one replacement torch (2).
  addItem(state, 'flint');
  state.recipes.spear = recipe('spear',{twigs:2,flint:1,rope:1},science);
  memory.pending_crafts.push({recipe:'spear',count:1});
  const grass = state.inventory.items.find(item => item.prefab === 'cutgrass');
  function next(amount, distance, reachable = true) {
    state.inventory.counts.cutgrass = grass.count = amount;
    Object.assign(state.targets[0], { x:distance, distance, approach:{reachable} });
    return planSurvival(state,goal,memory).command;
  }
  assert.equal(next(11,24).verb,'harvest');
  assert.equal(next(14,25).verb,'harvest');
  assert.notEqual(next(14,25,false)?.args.recipe,'researchlab');
  assert.equal(next(14,30).verb,'harvest');
  assert.equal(next(15,4).args.recipe,'researchlab');
  addItem(state,'rope',{count:1});
  assert.equal(next(12,4).args.recipe,'researchlab');
});

function engineOpening() {
  const state = observation(), goal = { type: 'science_and_backpack' };
  state.world.shard = 'surface';
  state.player.skills = ['wilson_torch_7'];
  state.inventory.counts = {};
  for (const [prefab, count] of Object.entries({ torch:1, hammer:1, axe:1, pickaxe:1, cutgrass:12, twigs:10,
    log:4, rocks:10, goldnugget:5, boards:4, cutstone:2, pigskin:2, flint:3 }))
    addItem(state, prefab, { count, percent:1 });
  addItem(state, 'carrot', { count:8, hunger_value:12.5, can_eat:true });
  const science = { known:false, needs_prototyper:true, can_build:false, technology:{ SCIENCE:1 } };
  Object.assign(state.recipes, {
    shovel: recipe('shovel', { twigs:2, flint:2 }, science),
    spear: recipe('spear', { twigs:2, flint:1, rope:1 }, science),
    boards: recipe('boards', { log:4 }, science),
    cutstone: recipe('cutstone', { rocks:3 }, science),
    transistor: recipe('transistor', { goldnugget:2, cutstone:1 }, science),
    researchlab2: recipe('researchlab2', { boards:4, cutstone:2, transistor:2 }, { ...science, structure:true }),
    footballhat: recipe('footballhat', { pigskin:1, rope:1 }, { ...science, technology:{ SCIENCE:2 } }),
  });
  state.map_samples = [[2,0],[14,0],[-12,0],[0,14],[0,-14]].map(([x,z]) => ({ x,z,terrain_class:'grassland' }));
  state.targets = ['berries', 'twigs'].map((product, i) => ({ product, target_id:String(i), prefab:i ? 'sapling' : 'berrybush',
    distance:12+i, action:'PICK', x:12+i, z:0, approach:{ reachable:true } }));
  const memory = { ...createSurvivalMemory(state,goal), autumn_progression:true, sources:{ pighouse:true },
    pending_crafts:['shovel','spear','researchlab2','footballhat'].map(recipe => ({ recipe, count:1 })) };
  return { state, goal, memory, next: () => planSurvival(state,goal,memory) };
}

test('one stop funds the pack, shovel, spear, engine and helmet while reserving a torch', () => {
  const { state, next } = engineOpening();
  const place = { verb:'craft', args:{ recipe:'researchlab', temporary:true, x:2, z:0 } };
  assert.deepEqual(next().command, place);
  state.inventory.counts.cutgrass = 11;
  state.targets.unshift({ target_id:'more', action:'PICK', prefab:'grass', product:'cutgrass', distance:30, x:30, z:0, approach:{ reachable:true } });
  assert.deepEqual(next().command, { verb:'harvest', args:{ target_id:'more' } });
  state.inventory.free_slots = 2;
  assert.equal(next().command.verb, 'precraft');
  state.recipes.researchlab.buffered = true;
  state.inventory.counts.log = 0;
  state.inventory.counts.rocks -= 4;
  state.inventory.counts.goldnugget--;
  assert.deepEqual(next().command, { verb:'harvest', args:{ target_id:'more' } });
  state.inventory.counts.cutgrass++;
  assert.deepEqual(next().command, place);
});

test('a missing engine board comes from a house even with spare logs', () => {
  const { state, next } = engineOpening();
  state.inventory.counts.boards--;
  state.inventory.counts.log = 20;
  const { house } = pigskinLookout();
  house.approach = { reachable:true };
  state.targets.unshift(house);
  const tool = state.inventory.items.find(i => i.prefab === 'hammer');
  tool.location = 'equipped';
  tool.equipped = 'hands';
  state.inventory.equipped.hands = tool;
  assert.deepEqual(next().command, { verb:'work', args:{ target_id:house.target_id } });
  state.targets.shift();
  assert.deepEqual(next().deficits, [{ prefab:'boards', amount:1 }]);
});

test('a fully funded machine stays packed at a shoreline or stripped site', () => {
  const { state, next } = engineOpening();
  state.map_samples.push({ x:8, z:0, terrain_class:'water', passable:false });
  assert.match(next().reason, /shoreline/);
  assert.equal(next().command.verb, 'precraft');
  state.map_samples.pop();
  state.targets = [];
  assert.match(next().reason, /remaining supplies/);
  assert.equal(next().command.verb, 'precraft');
});

test('surface exploration travels an untried wormhole, walks out from its partner and counts only occupied regions', () => {
  const state = observation();
  state.world.shard = 'surface';
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5, health_value: 1 });
  const goal = { type: 'explore', regions: 3 };
  const mouth = (id, x) => ({ target_id: id, prefab: 'wormhole', x, z: 0, travel_available: true, approach: { reachable: true } });
  const entry = mouth('1', 3), exit = mouth('2', 250);
  state.structures = [entry];
  let navigation = observeNavigation(createNavigation(), state);
  const plan = () => planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan().command, { verb: 'wormhole_travel', args: { target_id: '1' } });
  const webbed = {
    ...mouth('3', 20), map_visible: true, approach: { reachable: false, reason: 'webbed ground' },
  };
  state.structures = [webbed, { ...entry, x: 24 }];
  state.exploration_points = [{ x: 10, z: 5, passable: true, web: false }];
  assert.deepEqual(plan().command, { verb: 'wormhole_travel', args: { target_id: '1' } });
  state.exploration_points = [];
  navigation = rememberWormhole(navigation, entry, exit);
  state.player.x = exit.x;
  state.structures = [exit];
  state.fog_frontiers = [{ x: 290, z: 0, approach_x: 278, approach_z: 0 }];
  navigation = observeNavigation(navigation, state);
  assert.equal(navigation.edges.length, 0);
  assert.equal(navigation.surveyed.length, 2);
  assert.deepEqual(plan().command, { verb: 'move_to', args: { x: 278, z: 0, native_route: true } });
  state.player.x = 290;
  navigation = observeNavigation(navigation, state);
  assert.equal(plan().status, 'succeeded');
});

function observation() {
  return {
    lifecycle: 'in_game', player: { x: 0, z: 0, busy: false, controls_enabled: true,
      health: { current: 150, percent: 1 }, hunger: { current: 150, max: 150 }, in_light: true },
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

function eatPlannedMeals(state, goal, memory) {
  let servings = 0;
  for (let plan = planSurvival(state, goal, memory); plan.command?.verb === 'eat'; plan = planSurvival(state, goal, memory)) {
    const food = state.inventory.items.find(item => item.item_id === plan.command.args.item_id);
    assert.ok(food?.count > 0 && food.hunger_value > 0);
    state.player.hunger.current += food.hunger_value;
    assert.ok(state.player.hunger.current <= state.player.hunger.max);
    state.inventory.counts[food.prefab] -= 1;
    if (--food.count === 0) state.inventory.items = state.inventory.items.filter(item => item !== food);
    servings++;
  }
  return servings;
}

const gather = { type: 'gather', product: 'flint', count: 2 };

test('surface forage and cave forage click the far bank and reacquire the resource after arrival', () => {
  for (const [shard, prefab, product, reason] of [['surface', 'berrybush', 'berries', 'water'], ['caves', 'lichen', 'cutlichen', 'blocked']]) {
    const state = observation(), goal = { type: 'provision', hunger: 75 };
    state.world.shard = shard;
    addItem(state, 'torch', { percent: 1, ...(shard === 'caves' && { equipped:'hands', location:'equipped' }) });
    const landing = { x:32, z:0 };
    state.targets = [{ target_id:'bank', prefab, product, action:'PICK', ...landing, distance:32,
      approach:{ reachable:false, reason, x:4, z:0 }, route_landing:landing }];
    const memory = createSurvivalMemory(state, goal);
    const walk = planSurvival(state, goal, memory);
    assert.deepEqual(walk.command, { verb:'move_to', args:{ ...landing, native_route:true } });
    const failure = recordSurvivalResult(memory, { ...walk.command, status:'failed', error:'Movement stalled' }, state);
    assert.notDeepEqual(planSurvival(state, goal, failure).command, walk.command);
    state.player.x = 32;
    state.targets = [{ ...state.targets[0], target_id:'fresh', distance:0, approach:{ reachable:true } }];
    assert.deepEqual(planSurvival(state, goal, memory).command, { verb:'harvest', args:{ target_id:'fresh' } });
  }
});

test('the shoreline berry harvest survives a distant frog, and native detours screen the actual next steps', () => {
  const state = observation();
  state.world.shard = 'surface';
  Object.assign(state.player, { x:-106.9, z:-300.5 });
  state.threats = [{ prefab:'frog', x:-86.8, z:-273, targeting_player:false }];
  assert.equal(survivalInterrupt(state, { destination:{x:-93.08,z:-294.58} }), null);
  Object.assign(state.player, { x:0, z:0 });
  state.threats = [{ prefab:'frog', x:15, z:0, targeting_player:false }];
  const destination = { x:35,z:0,native_route:true };
  assert.equal(survivalInterrupt(state, { destination, walking:true, previousPosition:{x:0,z:-1} }), null);
  state.threats[0].z = 11;
  state.threats[0].x = 0;
  assert.equal(survivalInterrupt(state, { destination, walking:true, previousPosition:{x:0,z:-1} }), null);
  state.threats[0].z = 7.5;
  assert.equal(survivalInterrupt(state, { destination, walking:true, previousPosition:{x:0,z:-1} }).kind, 'detour');
});

test('a native detour only stops for a safe, in-reach pickup that Wilson needs and can carry', () => {
  const state = observation(), destination = { x: 35, z: 0, native_route: true };
  const loot = (target, options = {}) => {
    state.targets = [target];
    return survivalInterrupt(state, { destination, walking: true, opportunisticLoot: true, ...options })?.kind;
  };
  const grass = { ...looseDrop('cutgrass', 2), prefab: 'grass', action: 'PICK' };
  assert.equal(loot(grass), 'loot');
  assert.equal(loot({ ...grass, x: 3 }), undefined);
  assert.equal(loot({ ...grass, approach: { reachable: false, reason: 'water' } }), undefined);
  assert.equal(loot({ ...grass, approach: { reachable: false, reason: 'webbed ground' } }), undefined);
  assert.equal(loot({ ...grass, action: 'DIG' }), undefined);
  assert.equal(loot(grass, { destination: { ...destination, avoid_webs: true } }), undefined);
  assert.equal(loot(grass, { orders: { last_route_pickup: { x: -2, z: 0 } } }), undefined);
  assert.equal(loot(grass, { orders: { last_route_pickup: { x: -6, z: 0 } } }), 'loot');
  assert.equal(loot(grass, { orders: { standing_orders: { cutgrass: 4 } } }), undefined);
  const berry = { ...grass, prefab: 'berrybush', product: 'berries' };
  assert.equal(loot(berry), 'loot');
  assert.equal(loot(berry, { orders: { standing_orders: { berries: 0 } } }), undefined);
  state.targets = [looseDrop('flint', 1), berry];
  const passing = { destination, walking: true, opportunisticLoot: true };
  assert.equal(survivalInterrupt(state, passing).pickup.product, 'berries');
  assert.equal(survivalInterrupt(state, { ...passing, orders: { pending_gathers: [gather] } }).pickup.product, 'flint');
  addItem(state, 'carrot', { count: 6, can_eat: true, hunger_value: 12.5 });
  assert.equal(loot(berry), undefined);
  assert.equal(loot(berry, { orders: createSurvivalMemory(state, { type: 'provision', hunger: 150 }) }), 'loot');
  assert.equal(loot(berry, { orders: { pending_gathers: [{ product: 'berries', count: 3 }] } }), 'loot');
  state.inventory.full = true;
  assert.equal(loot(looseDrop('pigskin', 1)), undefined);
});

test('a pending detour pickup yields to darkness and a completed goal, and a vanished item cannot stall travel', () => {
  const state = observation(), waypoint = { x: 30, z: 0 }, goal = { type: 'travel', waypoints: [waypoint] };
  const torch = addItem(state, 'torch', { percent: 1 });
  const command = { verb: 'move_to', args: { ...waypoint, native_route: true } };
  const pickup = looseDrop('flint', 1);
  const memory = { ...createSurvivalMemory(state, goal), interrupted_walk: { plan: { status: 'running', command }, pickup } };
  state.targets = [{ ...looseDrop('flint', 1, 'other'), z: 1.5 }];
  assert.deepEqual(planSurvival(state, goal, memory).command, command);
  state.targets = [pickup];
  state.world.phase = 'night';
  state.player.in_light = false;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.world.phase = 'day';
  state.player.in_light = true;
  state.inventory.counts.flint = 2;
  assert.equal(planSurvival(state, gather, memory).status, 'succeeded');
});

test('passing a native bend uses the witnessed direction for lunges and returns to the same landing', () => {
  const state = observation(), point = { x: 30, z: 0 }, destination = { ...point, native_route: true };
  const goal = { type: 'travel', waypoints: [point] };
  const memory = createSurvivalMemory(state, goal);
  addItem(state, 'torch', { percent: 1 });
  state.exploration_points = [{ x: 0, z: 12 }, { x: -9, z: 8 }, { x: 12, z: 0 }];
  state.map_samples = [{ x: 4, z: 0, passable: false }];
  state.targets = [looseDrop('flint', 1)];
  const interrupt = previousPosition => survivalInterrupt(state, { destination, previousPosition, walking: true, opportunisticLoot: true });
  const previous = { x: 0, z: -1 };
  for (const prefab of ['merm', 'spider', 'killerbee']) {
    const mob = { prefab, target_id: '17', x: 3, z: 0, distance: 3, targeting_player: true, attacking: true };
    state.threats = [mob];
    assert.equal(interrupt(undefined), null);
    assert.equal(interrupt({ x: 0, z: -30 }), null);
    assert.equal(interrupt(previous), null, 'A mob on the chord is clear of the actual bend');
    Object.assign(mob, { x: 0, z: 3, attacking: false });
    assert.equal(interrupt(previous), null, 'Walk past an ordinary pursuer and defer the pickup');
    mob.attacking = true;
    if (prefab === 'killerbee') { assert.equal(interrupt(previous), null); continue; }
    const hit = interrupt(previous);
    assert.equal(hit.kind, 'passage');
    const leg = { plan: { status: 'running', command: { verb: 'move_to', args: destination } }, heading: hit.heading };
    const dodge = planSurvival(state, goal, { ...memory, interrupted_walk: leg });
    assert.deepEqual(dodge.command, { verb: 'move_to', args: { x: -9, z: 8 } });
    const atFlank = { ...state, player: { ...state.player, ...dodge.command.args }, threats: [], targets: [] };
    assert.deepEqual(planSurvival(atFlank, goal, { ...memory, interrupted_walk: { plan: leg.plan } }).command, leg.plan.command);
  }
});

test('the task reacquires passing loot, verifies the gain, and resumes the original exploration click', () => {
  const bridge = new GameBridge(), state = observation();
  state.world.shard = 'surface';
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5 });
  state.fog_frontiers = [{ x: 48, z: 0, approach_x: 36, approach_z: 0 }];
  let seq = 0;
  const frame = (results = []) => bridge.exchange({ session: 'bend', seq: ++seq, lifecycle: 'in_game', observation: state, results });
  frame();
  const task = bridge.tasks.start({ type: 'explore', regions: 8 });
  const leg = frame().command;
  assert.deepEqual(leg.args, { x: 36, z: 0, native_route: true });
  Object.assign(state.player, { x: 0, z: 8 });
  state.targets = [{ ...looseDrop('flint', 1, 'old'), z: 8 }];
  state.viewer_map = { visible: true };
  assert.equal(frame().viewer_map_enabled, false, 'The HUD view does not hide supplies or delay changing course');
  const stop = frame().command;
  assert.equal(stop.verb, 'stop');
  assert.equal(bridge.action(leg.id).status, 'cancelled');
  state.targets[0].target_id = 'fresh';
  state.fog_frontiers = [{ x: -48, z: 8, approach_x: -36, approach_z: 8 }];
  const pick = frame([{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(pick.verb, 'harvest');
  assert.equal(pick.args.target_id, 'fresh');
  assert.equal(frame().command.id, pick.id);
  state.targets = [looseDrop('pigskin', 1)];
  addItem(state, 'flint');
  const resume = frame([{ id: pick.id, status: 'succeeded', result: { product: 'flint', before: 0, after: 1, gained: 1 } }]).command;
  assert.deepEqual(resume.args, leg.args);
  assert.equal(resume.verb, 'move_to');
  assert.notEqual(resume.id, leg.id);
  state.targets[0].z = 8;
  assert.equal(frame().command.id, resume.id, 'Remaining in one patch cannot cause another stop');
  assert.equal(bridge.tasks.status(task.id).recent_actions.at(-1).result.gained, 1);
});

test('critical hunger interrupts a native food trip to eat the food already in inventory', () => {
  const bridge = new GameBridge(), state = observation(), landing = { x: 32, z: 0 };
  addItem(state, 'torch', { percent: 1 });
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5 });
  state.targets = [{ ...landing, target_id: 'far-bush', prefab: 'berrybush', product: 'berries', action: 'PICK', distance: 32,
    approach: { reachable: false, reason: 'water' }, route_landing: landing }];
  let seq = 0;
  const frame = (results = []) => bridge.exchange({ session: 'food', seq: ++seq, lifecycle: 'in_game', observation: state, results });
  frame();
  const task = bridge.tasks.start({ type: 'provision', hunger: 75 });
  const leg = frame().command;
  assert.equal(leg.args.native_route, true);
  assert.equal(bridge.tasks.status(task.id).plan.safety, 'food');
  state.player.hunger.current = 12;
  frame();
  const stop = frame().command;
  assert.equal(stop.verb, 'stop');
  const eat = frame([{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(eat.verb, 'eat');
  assert.equal(eat.args.item_id, carrot.item_id);
});

test('cave packing leaves the shovel and redundant log suit at a witnessed surface entrance', () => {
  const state = observation(), goal = { type: 'prepare_cave_entry' };
  state.world.shard = 'surface';
  addItem(state,'torch',{percent:1});
  const shovel = addItem(state,'shovel'), suit = addItem(state,'armorwood',{location:'backpack'});
  addItem(state,'backpack',{location:'equipped',equipped:'body'});
  assert.equal(planSurvival(state,goal).status,'blocked');
  state.structures = [{prefab:'cave_entrance_open',x:1,z:0,travel_available:true}];
  assert.deepEqual(planSurvival(state,goal).command,{verb:'drop_item',args:{item_id:shovel.item_id}});
  addItem(state,'footballhat',{location:'equipped',equipped:'head',percent:0.9});
  assert.deepEqual(planSurvival(state,goal).command,{verb:'drop_item',args:{item_id:suit.item_id}});
  state.inventory.items = state.inventory.items.filter(i=>i!==shovel && i!==suit);
  assert.equal(planSurvival(state,goal).status,'succeeded');
});

test('a packed torch stays stowed on a bulb-lit cave walk and a dark route needs portable light', () => {
  const state=observation(), goal={type:'travel',waypoints:[{x:13,z:0}]};
  state.world.shard='caves';
  const torch=addItem(state,'torch',{percent:0.6});
  state.lights=[{prefab:'flower_cave_triple',x:3,z:0,radius:11,min_radius:0}];
  assert.equal(planSurvival(state,goal).command.verb,'move_to');
  assert.equal(survivalInterrupt(state,{walking:true,destination:goal.waypoints[0]}),null);
  state.lights=[];
  assert.deepEqual(planSurvival(state,goal).command,{verb:'equip',args:{item_id:torch.item_id}});
  assert.equal(survivalInterrupt(state,{walking:true,destination:goal.waypoints[0]}).kind,'light');
  torch.equipped='hands';torch.location='equipped';torch.percent=0.10;state.inventory.equipped.hands=torch;
  assert.deepEqual(planSurvival(state,goal).command,{verb:'craft',args:{recipe:'torch'}});
});

test('managed travel keeps the backup spear and switches before dropping a weaker Ham Bat', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  const bat = addItem(state, 'hambat', { perish_percent: 0.9, weapon_damage: 56.5, location: 'equipped' });
  const spear = addItem(state, 'spear', { location: 'backpack', weapon_damage: 34, percent: 0.75 });
  const trip = { type: 'travel', waypoints: [{ x: 8, z: 0 }] };
  assert.equal(planSurvival(state, trip, { autumn_progression: true }).command.verb, 'move_to');
  bat.weapon_damage = 32;
  assert.deepEqual(planSurvival(state, trip, { autumn_progression: true }).command, { verb: 'equip', args: { item_id: spear.item_id } });
  bat.location = 'backpack';
  spear.location = 'equipped';
  assert.deepEqual(planSurvival(state, trip, { autumn_progression: true }).command, { verb: 'drop_item', args: { item_id: bat.item_id } });
  assert.equal(planSurvival(state, trip).command.verb, 'move_to');
});

test('a dry daytime hunt can revisit an untried wormhole via a witnessed pair using only live IDs', () => {
  const state = observation(), goal = { type:'hunt', product:'meat', count:2 };
  state.world.shard = 'surface';
  state.player.sanity = { current:120, percent:0.6 };
  addItem(state, 'torch', {percent:1});
  addItem(state, 'carrot', {count:10,can_eat:true,hunger_value:12.5});
  const entry = { target_id:'live', prefab:'wormhole',x:6,z:0, travel_available:true, approach:{reachable:true} };
  const other = {x:740,z:0};
  state.structures = [entry];
  state.fog_frontiers = [{x:36,z:0,approach_x:28,approach_z:0}];
  const nav = rememberWormhole(observeNavigation(createNavigation(),state),entry,other);
  const mouth = { ...entry, x:850,target_id:'stale' };
  nav.structures.push(mouth);
  nav.searched = [1,2,3].map(i=>({need:'food',visits:1,x:-i*16,z:0,sector:-i+':0'}));
  const plan = () => planSurvival(state,goal,createSurvivalMemory(state,goal,nav)).command;
  assert.deepEqual(plan(), { verb:'wormhole_travel', args:{target_id:'live'} });
  state.player.sanity.current = 45;
  assert.notEqual(plan()?.verb,'wormhole_travel');
  state.player.sanity.current = 120;
  state.world.phase = 'dusk';
  assert.notEqual(plan()?.verb,'wormhole_travel');
  state.world.phase = 'day';
  nav.searched.pop();
  assert.notEqual(plan()?.verb,'wormhole_travel');
});

test('a mapped wormhole behind a web gets a forward walking leg on the clear side', () => {
  const state = observation();
  state.world.shard = 'surface';
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 9, can_eat: true, hunger_value: 12.5, health_value: 1 });
  addItem(state, 'goldnugget', { count: 2 });
  addItem(state, 'twigs', { count: 8 });
  state.recipes.goldenpickaxe = recipe('goldenpickaxe', { twigs: 4, goldnugget: 2 },
    { known: false, can_build: false, needs_prototyper: true, technology: { SCIENCE: 2 } });
  state.structures = [];
  state.exploration_points = [{ x: 10, z: 0, passable: true, web: true }, { x: 8, z: 8, passable: true, web: false },
    { x: -10, z: 0, passable: true, web: false }];
  const nav = rememberWormhole(createNavigation(), { x: 38, z: 0 }, { x: 400, z: 0 });
  nav.structures = [{ prefab: 'researchlab2', x: 410, z: 0 }];
  const goal = { type: 'craft', recipe: 'goldenpickaxe', count: 1 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, nav));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 8, z: 8, avoid_webs: true } }, plan.reason);
});

test('finish a nearby living stump and pick up its third log when two are already packed', () => {
  const state = observation();
  addItem(state, 'livinglog', { count: 2 });
  addItem(state, 'shovel', { location: 'equipped', equipped: 'hands' });
  const goal = { type: 'gather', product: 'livinglog', count: 2 };
  state.targets = [{ target_id: '42', prefab: 'livingtree_halloween', action: 'DIG', products: ['livinglog'], x: 5, z: 0, approach: { reachable: false, reason: 'collider' } }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: '42', action: 'DIG' } });
  state.targets = [{ target_id: '43', prefab: 'livinglog', action: 'PICKUP', product: 'livinglog', x: 1, z: 0 }];
  const memory = recordSurvivalResult({}, { verb: 'work', status: 'succeeded', args: { target_id: '42', action: 'DIG' },
    result: { action: 'DIG', drops: [{ prefab: 'livinglog', target_id: '43' }] } }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: '43' } });
  state.targets = [];
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('a charged lantern replaces the torch reserve and supplies a recoverable light for night spider combat', () => {
  const state = observation();
  state.inventory.counts = {};
  const lantern = addItem(state, 'lantern', { percent: 0.85 });
  const axe = addItem(state, 'axe');
  const travel = { type: 'travel', waypoints: [{ x: 8, z: 0 }] };
  state.world.phase = 'dusk';
  assert.equal(planSurvival(state, travel).command.verb, 'move_to');
  state.inventory.equipped.hands = lantern;
  assert.equal(planSurvival(state, travel).command.verb, 'unequip');
  state.world.phase = 'night';
  const goal = { type: 'gather', product: 'monstermeat', count: 1 };
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, x: 2, z: 0 }];
  let memory = createSurvivalMemory(state, goal);
  const place = planSurvival(state, goal, memory);
  assert.deepEqual(place.command, { verb: 'drop_light', args: { item_id: lantern.item_id } });
  delete state.inventory.equipped.hands;
  state.inventory.items.shift();
  state.inventory.counts.lantern = 0;
  const ground = { target_id: lantern.item_id, prefab: 'lantern', x: 0, z: 0 };
  state.targets = [{ ...ground, product: 'lantern', action: 'PICKUP' }];
  state.lights = [{ ...ground, radius: 6 }];
  memory = recordSurvivalResult(memory, { ...place.command, status: 'succeeded', result: { ...ground, lit: true, dropped: true } }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: axe.item_id } });
  state.inventory.equipped.hands = axe;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'attack', args: { target_id: 'spider' } });
  state.threats = [];
  state.targets.push({ target_id: 'drop', x: 1, z: 0, prefab: 'monstermeat', product: 'monstermeat', action: 'PICKUP' });
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'drop' } });
  state.inventory.counts.monstermeat = 1;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: lantern.item_id } });
});

test('bounded bulb forage equips a light even at lit plants and returns to its own witnessed stairs', () => {
  const state = observation();
  state.world = { id: 'world', shard: 'caves', phase: 'day' };
  const stairs = { prefab: 'cave_exit', target_id: '31', x: 0, z: 0, map_visible: true, travel_available: true };
  state.structures = [stairs];
  const goal = { type: 'forage_near_stairs', product: 'lightbulb', count: 2, radius: 24 };
  const navigation = { ...createNavigation(), cave_links: [{ caves: { ...stairs, world_key: '["world","caves"]' } }] };
  const memory = createSurvivalMemory(state, goal, navigation);
  const light = addItem(state, 'torch', { percent: 0.8 });
  state.lights = [{ x: 2, z: 0, radius: 5 }];
  const plant = { target_id: '32', prefab: 'flower_cave_double', product: 'lightbulb', action: 'PICK', x: 3, z: 0, approach: { reachable: true } };
  state.targets = [{ ...plant, target_id: 'far', x: 26 }, plant];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: light.item_id } });
  state.inventory.equipped.hands = light;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: plant.target_id } });
  assert.equal(planSurvival(state, goal, createSurvivalMemory(state, goal)).status, 'blocked');
  state.inventory.counts.lightbulb = 2;
  state.player.x = 12;
  state.exploration_points = [{ x: 0, z: 0 }];
  state.structures = [{ ...stairs, x: 12, target_id: 'other-stairs' }];
  const back = planSurvival(state, goal, memory);
  assert.deepEqual(back.command, { verb: 'move_to', args: { x: 0, z: 0 } });
  assert.equal(back.returning_to_stairs, true);
  light.percent = 0.17;
  state.inventory.counts = { torch: 1, lightbulb: 1 };
  assert.deepEqual(planSurvival(state, goal, memory).command, back.command, 'The final partial torch should cover retreat to the known stair.');
  light.percent = 0.8;
  state.inventory.counts.lightbulb = 2;
  state.player.x = 0;
  state.structures = [stairs];
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  state.inventory.counts.lightbulb = 1;
  state.targets = [{ ...plant, x: 26 }];
  state.exploration_points = [{ x: 28, z: 0 }];
  assert.equal(planSurvival(state, goal, memory).status, 'blocked', 'Exhaustion at the marked exit must report an actual inventory shortfall.');
});

const lichenScout = { type: 'scout', prefab: 'lichen' };

function caveScoutState() {
  const state = observation();
  state.world = { id: 'cavern', shard: 'caves', day: 5, phase: 'day' };
  addItem(state, 'lantern', { equipped: 'hands', percent: 0.85 });
  state.exploration_points = [{ x: 12, z: 0, passable: true }, { x: 0, z: 12, passable: true }];
  return state;
}

test('lichen scout completes only for a rooted plant seen now in the caves', () => {
  const state = caveScoutState();
  const plant = { prefab: 'lichen', target_id: 'plant', x: 7, z: 1 };
  const memory = createSurvivalMemory(state, lichenScout, { ...createNavigation(), structures: [plant] });
  state.targets = [{ prefab: 'cutlichen', action: 'PICKUP', product: 'cutlichen', target_id: 'cut', x: 4, z: 0 }];
  state.structures = [{ prefab: 'daywalker_pillar', target_id: 'chain', x: 0, z: 22 }, { ...plant, x: 80 }];
  assert.deepEqual(planSurvival(state, lichenScout, memory).command, { verb: 'move_to', args: { x: 0, z: 12 } });
  state.structures.push(plant);
  assert.deepEqual(planSurvival(state, lichenScout, memory).target, plant);
  assert.equal(planSurvival(state, lichenScout, memory).status, 'succeeded');
  state.world.shard = 'surface';
  assert.equal(planSurvival(state, lichenScout, memory).status, 'blocked');
});

test('lichen scout follows the light flower and stalagmite boundary in either direction far from stairs', () => {
  for (const sign of [1, -1]) {
    const state = caveScoutState();
    state.player.x = 160;
    state.structures = [{ prefab: 'cave_exit', x: 0, z: 0 }, { prefab: 'flower_cave_double', x: 150, z: 0 }];
    const memory = createSurvivalMemory(state, lichenScout, {
      ...createNavigation(), structures: [{ prefab: 'stalagmite_tall_low', x: 170, z: 0 }],
    });
    state.exploration_points = [{ x: 172, z: 0, passable: true }, { x: 160, z: sign * 12, passable: true }];
    const step = planSurvival(state, lichenScout, memory);
    assert.deepEqual(step.command, { verb: 'move_to', args: { x: 160, z: sign * 12 } });
    assert.equal(step.exploration.need, 'lichen');
  }
});

test('a sighting across a chasm leads to a native landing click and a failed landing is not repeated', () => {
  const state = caveScoutState(), goal = {type: 'scout', prefab: 'monkeybarrel'};
  const landing = {x: 29, z: 3};
  state.structures = [{prefab: 'lichen', x: 31, z: 3, target_id: 'plant', route_landing: landing}];
  const memory = createSurvivalMemory(state, goal);
  const step = planSurvival(state, goal, memory);
  assert.deepEqual(step.command, {verb: 'move_to', args: {...landing, native_route: true}});
  assert.equal(step.status, 'running');
  memory.failed_moves.push(landing);
  assert.notDeepEqual(planSurvival(state, goal, memory).command, step.command);
});

test('a deep search collects reachable food or turns for its own stairs with a reserve still in hand', () => {
  const state = caveScoutState();
  state.player.hunger.current = 136;
  const stairs = {x: -20, z: 0, world_key: '["cavern","caves"]'};
  const memory = createSurvivalMemory(state, lichenScout, {...createNavigation(), cave_links: [{caves: stairs}]});
  addItem(state, 'carrot', {can_eat: true, hunger_value: 12.5});
  const forage = {target_id: '64', prefab: 'lichen', product: 'cutlichen', action: 'PICK', x: 14, z: 0, distance: 14, approach: {reachable: true}};
  const goal = {type: 'scout', prefab: 'dropperweb'};
  state.targets = [forage];
  assert.deepEqual(planSurvival(state, goal, memory).command, {verb: 'harvest', args: {target_id: '64'}});
  state.targets = [];
  const back = planSurvival(state, goal, memory);
  assert.equal(back.returning_to_stairs, true);
  assert.equal(back.command.args.x, stairs.x);
  state.player.x = stairs.x;
  state.structures = [{...stairs, prefab: 'cave_exit', travel_available: true}];
  assert.match(planSurvival(state, goal, memory).reason, /Restock food/);
});

test('expedition provisions count mixed food in the pack and exclude a full belly and reserved raw meat', () => {
  const state = observation(), goal = {type: 'provision', hunger: 300};
  state.player.hunger.current = 150;
  addItem(state, 'torch', {percent: 1});
  addItem(state, 'meatballs', {count: 4, can_eat: true, hunger_value: 62.5});
  addItem(state, 'meat', {count: 2, can_eat: true, hunger_value: 25});
  state.targets = [looseDrop('carrot', 2)];
  assert.deepEqual(planSurvival(state, goal).command, {verb: 'harvest', args: {target_id:'carrot'}});
  addItem(state, 'carrot', {count: 4, can_eat: true, hunger_value: 12.5});
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('a full-health Wilson eats ordinary rations before fresh healing wings and still eats his last food', () => {
  const state = observation();
  state.player.hunger.current = 28;
  const wings = addItem(state, 'butterflywings', {can_eat: true, hunger_value: 9.375, health_value: 8, perish_percent: 0.6});
  const carrot = addItem(state, 'carrot', {can_eat: true, hunger_value: 12.5, health_value: 1, perish_percent: 0.9});
  assert.equal(planSurvival(state, gather).command.args.item_id, carrot.item_id);
  state.inventory.items = [wings];
  assert.equal(planSurvival(state, gather).command.args.item_id, wings.item_id);
});

test('meals use the actual hunger capacity and one full serving, leaving oversized food in the pack', () => {
  const state = observation();
  const large = addItem(state, 'meatballs', { count: 3, hunger_value: 62.5, can_eat: true });
  const carrot = addItem(state, 'carrot', { count: 3, hunger_value: 12.5, can_eat: true });
  state.player.hunger = { current: 165, max: 200 };
  assert.equal(eatPlannedMeals(state, gather), 2);
  assert.equal(state.player.hunger.current, 190);
  assert.equal(large.count, 3);
  assert.equal(carrot.count, 1);
  state.inventory.items = [large];
  state.player.hunger = { current: 100, percent: 2 / 3 };
  assert.notEqual(planSurvival(state, gather).command?.verb, 'eat');
  state.player.hunger = { current: 87.5, max: 150 };
  assert.equal(eatPlannedMeals(state, gather), 1);
  assert.equal(state.player.hunger.current, 150);
  assert.equal(large.count, 2);
});

test('use the earliest safe expiry above the fullness target, accounting for stale calories and shelf life', () => {
  const state = observation();
  state.player.hunger.current = 144;
  state.player.sanity = { current: 180, percent: 0.9 };
  const seeds = addItem(state, 'seeds', { hunger_value: 4.6875, perish_percent: 0.05, perish_days: 2 });
  const berries = addItem(state, 'berries_juicy', { hunger_value: 5, sanity_value: -10, perish_percent: 0.15, perish_days: 0.3 });
  const another = addItem(state, 'berries', { hunger_value: 5, perish_percent: 0.1, perish_days: 0.6 });
  assert.equal(planSurvival(state, gather).command.args.item_id, berries.item_id);
  state.player.sanity = { current: 62, percent: 0.31 };
  assert.equal(planSurvival(state, gather).command.args.item_id, another.item_id);
  state.player.sanity = { current: 180, percent: 0.9 };
  assert.equal(eatPlannedMeals(state, gather), 1);
  assert.equal(state.player.hunger.current, 149);
  assert.equal(seeds.count, 1);
  assert.equal(another.count, 1);
});

test('keep space for a perishing large meal and use healing rations before reserved ham-bat ingredients', () => {
  const state = observation();
  addItem(state, 'seeds', { hunger_value: 4.6875, perish_days: 30 });
  const dish = addItem(state, 'meatballs', { hunger_value: 41.5, perish_days: 0.8 });
  state.player.hunger.current = 120;
  assert.notEqual(planSurvival(state, gather).command?.verb, 'eat');
  state.player.hunger.current = 108;
  assert.equal(planSurvival(state, gather).command.args.item_id, dish.item_id);
  state.inventory.items = [];
  const wings = addItem(state, 'butterflywings', { hunger_value: 9.375, health_value: 8, perish_days: 4 });
  addItem(state, 'meat', { hunger_value: 25, health_value: 0, sanity_value: 0, can_eat: true, perish_days: 0.1 });
  assert.equal(planSurvival(state, gather).command.args.item_id, wings.item_id);
  const corn = addItem(state, 'corn', { hunger_value: 25, health_value: 3, sanity_value: 0, can_eat: true, perish_days: 6 });
  assert.equal(planSurvival(state, gather).command.args.item_id, corn.item_id);
  wings.perish_days = 0.5;
  assert.equal(planSurvival(state, gather).command.args.item_id, wings.item_id);
});

test('fully spoiled caps are excluded while stale edible caps can be used at critical hunger', () => {
  const state = observation();
  state.world.shard = 'caves';
  state.player.hunger.current = 10;
  const lantern = addItem(state, 'lantern', { percent: 0.8, location: 'equipped' });
  state.inventory.equipped.hands = lantern;
  const cap = addItem(state, 'blue_cap', { can_eat: true, hunger_value: 6.25, health_value: 0, sanity_value: -15, perish_percent: 0 });
  assert.notEqual(planSurvival(state, gather).command?.verb, 'eat');
  cap.perish_percent = 0.18;
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'eat', args: { item_id: cap.item_id } });
});

test('a perishing snack can interrupt quiet native travel and resume the exact click after verified eating', () => {
  const bridge = new GameBridge(), state = observation(), point = { x: 32, z: 0 };
  const goal = { type: 'travel', waypoints: [point] };
  state.map_samples = [{ x: 12, z: 0, passable: false }];
  state.player.hunger.current = 144;
  addItem(state, 'torch', { percent: 1 });
  const snack = addItem(state, 'berries', { hunger_value: 5, perish_days: 1.1, can_eat: true });
  let seq = 0;
  const frame = (results = []) => bridge.exchange({ session: 'snack', seq: ++seq, lifecycle: 'in_game', observation: state, results });
  frame();
  const task = bridge.tasks.start(goal);
  const walk = frame().command;
  assert.equal(walk.args.native_route, true);
  snack.perish_days = 0.9;
  state.threats = [{ prefab: 'killerbee', x: 2, z: 0, targeting_player: true }];
  assert.equal(frame().command.id, walk.id);
  state.threats = [];
  frame();
  const stop = frame().command;
  assert.equal(stop.verb, 'stop');
  const meal = frame([{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(meal.verb, 'eat');
  assert.equal(meal.args.item_id, snack.item_id);
  assert.equal(frame().command.id, meal.id);
  state.inventory.items = state.inventory.items.filter(item => item !== snack);
  state.inventory.counts.berries = 0;
  state.player.hunger.current = 149;
  const resume = frame([{ id: meal.id, status: 'succeeded', result: { product: 'berries', consumed: 1, hunger_before: 144, hunger_after: 149 } }]).command;
  assert.deepEqual(resume.args, walk.args);
  assert.equal(bridge.tasks.status(task.id).recent_actions.at(-1).result.hunger_after, 149);
});

test('a pursuing cave mob keeps the walk through a perishing meal and a routine lantern top-up', () => {
  const state = observation(), destination = { x: 14, z: 0 };
  const goal = { type: 'travel', waypoints: [destination] };
  state.world.shard = 'caves';
  state.local_control = { passage: { maneuver: 'continue' } };
  state.mobs = [{ prefab: 'rook_nightmare', targeting_player: true, disposition: 'ignore', distance: 14, x: -14, z: 0 }];
  state.player.hunger.current = 141;
  state.player.sanity = { current: 125, percent: 0.625 };
  const lamp = addItem(state, 'lantern', { equipped: 'hands', location: 'equipped', percent: 0.58 });
  addItem(state, 'lightbulb', { count: 12 });
  addItem(state, 'cutlichen', { count: 2, hunger_value: 8.3375, perish_days: 0.935, health_value: 0.999, sanity_value: -5, can_eat: true });
  const interrupt = () => survivalInterrupt(state, { walking: true, destination, opportunisticLoot: true });
  const next = () => planSurvival(state, goal).command?.verb;
  assert.equal(interrupt(), null);
  assert.equal(next(), 'move_to');
  lamp.percent = 0.13;
  assert.equal(next(), 'refuel_lantern', 'retain urgent light replacement');
  lamp.percent = 0.8;
  assert.equal(next(), 'move_to', 'do not turn a waypoint receipt into a food stop');
  state.player.hunger.current = 11;
  assert.equal(interrupt()?.kind, 'food');
  assert.equal(next(), 'eat');
  state.player.hunger.current = 141;
  state.mobs[0].targeting_player = false;
  assert.equal(interrupt()?.kind, 'food');
  assert.equal(next(), 'eat');
  lamp.percent = 0.58;
  assert.equal(next(), 'refuel_lantern');
});

test('arrival protection defers a meal until its hunger gain can take effect', () => {
  const state = observation(), snack = addItem(state, 'berries', { hunger_value: 9.375, perish_days: 0.5, can_eat: true });
  state.player.hunger.current = 98;
  state.player.spawn_protected = true;
  assert.equal(planSurvival(state, gather).status, 'waiting');
  assert.equal(survivalInterrupt(state, { walking: true, destination: { x: 25, z: 0 } }), null);
  state.player.spawn_protected = false;
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'eat', args: { item_id: snack.item_id } });
});

test('lichen boundary confidence requires distinct, separated patches on both sides', () => {
  const flowers = [-6, 0, 6].map(z => ({ prefab: 'flower_cave_triple', x: -10, z }));
  const rocks = [-6, 0, 6].map(z => ({ prefab: 'stalagmite_med', x: 10, z }));
  const interest = (sites, remembered = []) => lichenSearchInterest({ player: { x: 0, z: 0 }, structures: sites },
    { structures: remembered })({ x: 0, z: 12 });
  const lonePair = [flowers[1], rocks[1]];
  const fromLonePair = interest(lonePair);
  const fromPatches = interest([...flowers, ...rocks]);
  const fromOverlap = interest([...flowers, ...rocks,
    { prefab: 'flower_cave', x: 9, z: 0 }, { prefab: 'stalagmite_full', x: -9, z: 0 }]);
  assert.ok(fromPatches > fromLonePair && fromPatches > fromOverlap);
  assert.equal(interest(lonePair, lonePair), fromLonePair);
  assert.ok(Math.abs(interest(lonePair, lonePair.map(p => ({ ...p, x: p.x + 0.1 }))) - fromLonePair) < 0.1);
});

test('lichen scout prefers observed mud to fungi and rejects blocked segments', () => {
  const state = caveScoutState();
  state.exploration_points = [
    { x: -12, z: 0, terrain_type: 'MUD', passable: false },
    { x: 12, z: 0, terrain_class: 'fungus', passable: true },
    { x: 0, z: 12, terrain_type: 'MUD', passable: true },
  ];
  assert.deepEqual(planSurvival(state, lichenScout).command.args, { x: 0, z: 12 });
  state.obstacles = [{ x: 0, z: 5, clearance: 2 }];
  assert.deepEqual(planSurvival(state, lichenScout).command.args, { x: 12, z: 0 });
});

test('lichen scout refuels an exhausted lantern and maintains its bulb and food reserve while travelling', () => {
  const state = caveScoutState();
  const lantern = state.inventory.items[0];
  const bulb = addItem(state, 'lightbulb');
  lantern.percent = 0;
  assert.deepEqual(planSurvival(state, lichenScout).command,
    { verb: 'refuel_lantern', args: { item_id: lantern.item_id, fuel_id: bulb.item_id } });
  lantern.percent = 0.9;
  const flower = { prefab: 'flower_cave', action: 'PICK', product: 'lightbulb', target_id: 'flower', x: 4, z: 0,
    distance: 4, approach: { reachable: true } };
  state.targets = [{ ...flower, target_id: 'blocked', x: 1, distance: 1, approach: { reachable: false } }, flower];
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'flower' } });
  state.targets.push({ ...flower, prefab: 'flower_cave_triple', target_id: 'triple', x: 8, distance: 8 });
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'triple' } });
  delete state.inventory.equipped.hands;
  delete lantern.equipped;
  lantern.location = 'inventory';
  state.lights = [{ x: 4, z: 0, radius: 5, prefab: 'flower_cave_triple' }];
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'triple' } });
  state.inventory.items = state.inventory.items.filter(item => item !== bulb);
  state.inventory.counts.lightbulb = 0;
  state.targets = [{ ...flower, prefab: 'wormlight_lesser', product: 'wormlight_lesser', target_id: 'dry', action: 'PICKUP' }];
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'dry' } });
  state.targets = [{ ...state.targets[0], prefab: 'wormlight_plant', action: 'PICK' }];
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'dry' } });
  state.targets = [flower];
  state.inventory.counts.lightbulb = 20;
  assert.equal(planSurvival(state, lichenScout).command.verb, 'move_to');
  state.targets = [{ ...flower, prefab: 'cave_banana_tree', product: 'cave_banana', target_id: 'banana' }];
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'harvest', args: { target_id: 'banana' } });
  const snack = addItem(state, 'cave_banana', { hunger_value: 12.5, can_eat: true });
  state.player.hunger.current = 22;
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'eat', args: { item_id: snack.item_id } });
});

test('cave travel preserves the next day of sanity when a carrot can cover the meal', () => {
  const state = caveScoutState();
  const goal = { type: 'travel', waypoints: [{ x: 0, z: 12 }] };
  const lichen = addItem(state, 'cutlichen', { can_eat: true, count: 7, hunger_value: 12.5, health_value: 3, sanity_value: -5, perish_days: 0.9 });
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5, health_value: 1, sanity_value: 0 });
  state.player.hunger.current = 132;
  state.player.sanity = { current: 99, percent: 0.495 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  lichen.perish_days = 1.1;
  state.targets = [{ prefab: 'lichen', action: 'PICK', product: 'cutlichen', target_id: 'plant', x: 4, z: 0,
    distance: 4, approach: { reachable: true } }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  state.player.sanity = { current: 150, percent: 0.75 };
  assert.equal(planSurvival(state, goal).command.verb, 'harvest');
});

test('a day of cave rations lets Wilson pass lichen without spending healing, light or sanity', () => {
  const state = caveScoutState();
  const goal = { type: 'travel', waypoints: [{ x: 0, z: 12 }] };
  state.player.hunger.current = 135;
  state.player.sanity = { current: 112, percent: 0.56 };
  const food = { can_eat: true, hunger_value: 12.5, health_value: 1, sanity_value: 0 };
  const carrot = addItem(state, 'carrot', { ...food, count: 6 });
  addItem(state, 'blue_cap', { ...food, count: 8, health_value: 20, sanity_value: -15 });
  addItem(state, 'wormlight_lesser', { ...food, count: 2, sanity_value: -10 });
  addItem(state, 'butterflywings', { ...food, count: 2, health_value: 8, hunger_value: 9.375 });
  addItem(state, 'meat', { ...food, count: 2, hunger_value: 25 });
  state.targets = [{ prefab: 'lichen', action: 'PICK', product: 'cutlichen', target_id: 'patch',
    x: 4, z: 0, distance: 4, approach: { reachable: true } }];
  assert.equal(neutralFoodHunger(state), 75);
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'eat', args: { item_id: carrot.item_id } });
  assert.equal(planSurvival(state, { type: 'gather', product: 'cutlichen', count: 10 }).command.verb, 'harvest');
  state.inventory.counts.carrot = carrot.count = 5;
  assert.equal(neutralFoodHunger(state), 62.5);
  assert.equal(planSurvival(state, goal).command.verb, 'harvest');
});

test('near-full travel waits for carrot space instead of topping up on stale lichen', () => {
  const state = caveScoutState();
  const goal = { type: 'travel', waypoints: [{ x: 0, z: 12 }] };
  const plant = addItem(state, 'cutlichen', { can_eat: true, count: 6, hunger_value: 8.3375,
    health_value: 0.999, sanity_value: -5, perish_days: 0.77 });
  const carrot = addItem(state, 'carrot', { count: 10, can_eat: true, hunger_value: 12.5, health_value: 1, sanity_value: 0 });
  state.player.sanity = { current: 74, percent: 0.37 };
  state.player.hunger.current = 139;
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  addItem(state, 'seeds', { can_eat: true, hunger_value: 4.6875, health_value: 0, sanity_value: 0 });
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  state.player.hunger.current = 133;
  assert.equal(planSurvival(state, goal).command.args.item_id, carrot.item_id);
  state.inventory.items = state.inventory.items.filter(i => !['carrot', 'seeds'].includes(i.prefab));
  assert.equal(planSurvival(state, goal).command.args.item_id, plant.item_id);
});

test('a nearly full Wilson protects his remaining sanity even when lichen is the only ration', () => {
  const state = caveScoutState();
  const goal = { type: 'travel', waypoints: [{ x: 12, z: 0 }] };
  state.world.nightmare_phase = 'calm';
  state.local_control = { passage: { maneuver: 'idle', defense_owns_movement: false } };
  state.player.hunger.current = 126;
  state.player.sanity = { current: 8, percent: 0.04 };
  const plant = addItem(state, 'cutlichen', { can_eat: true, count: 5, hunger_value: 12.5,
    health_value: 3, sanity_value: -5, perish_days: 1.52 });
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
  const memory = recordSurvivalResult({}, { verb: 'eat', lichen_meal: true, status: 'succeeded',
    result: { product: 'cutlichen', hunger_after: 126 } }, state);
  assert.equal(planSurvival(state, goal, memory).command.verb, 'move_to');
  state.player.sanity = { current: 64, percent: 0.32 };
  assert.equal(planSurvival(state, goal, memory).command.verb, 'move_to');
  state.player.sanity = { current: 65, percent: 0.325 };
  assert.equal(planSurvival(state, goal, memory).command.args.item_id, plant.item_id);
  state.player.sanity = { current: 8, percent: 0.04 };
  state.player.hunger.current = 33;
  assert.equal(planSurvival(state, goal, memory).command.args.item_id, plant.item_id);
  const carrot = addItem(state, 'carrot', { can_eat: true, count: 3, hunger_value: 12.5,
    health_value: 1, sanity_value: 0 });
  assert.equal(planSurvival(state, goal, memory).command.args.item_id, carrot.item_id);
});

test('cave travel continues a lichen meal across verified bites at zero sanity', () => {
  const state = caveScoutState();
  const goal = { type: 'travel', waypoints: [{ x: 0, z: 12 }] };
  const lichen = addItem(state, 'cutlichen', { can_eat: true, count: 10, hunger_value: 12.5, health_value: 3, sanity_value: -5 });
  state.inventory.counts.cutlichen = 10;
  state.player.hunger.current = 40;
  state.player.sanity = { current: 3, percent: 0.015 };
  const meal = planSurvival(state, goal);
  assert.equal(meal.lichen_meal, true);
  assert.equal(meal.command.args.item_id, lichen.item_id);
  state.inventory.counts.cutlichen = lichen.count = 9;
  state.player.hunger.current = 52.5;
  state.player.sanity = { current: 0, percent: 0 };
  const memory = recordSurvivalResult({}, { ...meal.command, lichen_meal: true, status: 'succeeded',
    result: { product: 'cutlichen', hunger_after: 52.5 } }, state);
  assert.equal(planSurvival(state, goal, memory).lichen_meal, true);
});

test('urgent cave gathering eats its small carried lichen batch before looking for more', () => {
  const state = caveScoutState();
  const goal = { type: 'gather', product: 'cutlichen', count: 8 };
  const lichen = addItem(state, 'cutlichen', { can_eat: true, count: 4, hunger_value: 12.5, health_value: 3, sanity_value: -5 });
  state.inventory.counts.cutlichen = 4;
  state.player.hunger.current = 27;
  state.player.sanity = { current: 0, percent: 0 };
  state.targets = [{ prefab: 'lichen', action: 'PICK', product: 'cutlichen', target_id: 'patch', x: 4, z: 0,
    distance: 4, approach: { reachable: true } }];
  const meal = planSurvival(state, goal);
  assert.deepEqual(meal.command, { verb: 'eat', args: { item_id: lichen.item_id } });
  assert.equal(meal.lichen_meal, true);
});

test('cave nutrition weighs the actual sanity cost against healing, safer calories, and starvation', () => {
  const state = caveScoutState();
  state.player.health.current = 105;
  state.player.sanity = { current: 90, percent: 0.45 };
  const cap = addItem(state, 'blue_cap', { can_eat: true, hunger_value: 12.5, health_value: 20, sanity_value: -15 });
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'eat', args: { item_id: cap.item_id } });
  state.player.sanity = { current: 62, percent: 0.31 };
  assert.equal(planSurvival(state, lichenScout).command.verb, 'move_to');
  assert.equal(carriedFoodHunger(state), 0);
  state.player.hunger.current = 10;
  const raw = addItem(state, 'cutlichen', { can_eat: true, hunger_value: 12.5, health_value: 3, sanity_value: -5 });
  addItem(state, 'monstermeat', { can_eat: true, hunger_value: 18.75, health_value: -20, sanity_value: -15 });
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'eat', args: { item_id: raw.item_id } });
  assert.equal(carriedFoodHunger(state), 25);
  const banana = addItem(state, 'cave_banana', { can_eat: true, hunger_value: 12.5, health_value: 1, sanity_value: 0 });
  assert.deepEqual(planSurvival(state, lichenScout).command, { verb: 'eat', args: { item_id: banana.item_id } });
});

test('cave travel can heal at a safe stop without eating through pursuit or exhausting sanity', () => {
  const state = caveScoutState(), goal = { type:'travel', waypoints:[{x:15,z:0}] };
  const cap = addItem(state,'blue_cap',{can_eat:true, hunger_value:12.5, health_value:20, sanity_value:-15});
  state.local_control = {passage:{defense_owns_movement:false}};
  state.player.health.current = 61;
  state.player.sanity = {current:60,percent:0.3};
  const plan = () => planSurvival(state,goal).command;
  assert.deepEqual(plan(),{verb:'eat',args:{item_id:cap.item_id}});
  state.player.health.current = 110;
  assert.equal(plan().verb,'move_to');
  state.player.health.current = 50;
  state.player.sanity = {current:54,percent:0.27};
  assert.equal(plan().verb,'move_to');
  state.player.sanity = {current:98,percent:0.49};
  state.mobs = [{prefab:'bishop',target_id:'b',targeting_player:true,x:14,z:0,distance:14}];
  assert.notEqual(plan()?.verb,'eat');
  state.mobs=[];
  state.local_control.passage.defense_owns_movement=true;
  assert.notEqual(plan()?.verb,'eat');
  state.local_control.passage.defense_owns_movement=false;
  cap.health_value=0;
  assert.notEqual(plan()?.verb,'eat');
});

test('charcoal gathering retrieves the base torch, lights only a surveyed isolated tree, then waits, chops and picks up', () => {
  const state = observation();
  addItem(state, 'lantern', { percent: 1 });
  const axe = addItem(state, 'axe');
  const tree = { target_id: 'tree', prefab: 'evergreen', x: 6, z: 0, action: 'CHOP', products: ['log'], ignitable: true };
  const goal = { type: 'gather', product: 'charcoal', count: 1 };
  state.targets = [tree, { target_id: 'torch', prefab: 'torch', product: 'torch', action: 'PICKUP', x: 2, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'torch' } });
  state.targets = [tree];
  const torch = addItem(state, 'torch', { percent: 0.6 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'ignite', args: { target_id: tree.target_id } });
  tree.ignitable = false;
  assert.equal(planSurvival(state, goal).command.verb, 'unequip');
  state.inventory.equipped.hands = axe;
  state.targets = [{ ...tree, action: undefined, products: undefined, burning: true }];
  assert.equal(planSurvival(state, goal).status, 'waiting');
  state.targets = [{ ...tree, burnt: true, products: ['charcoal'], required_tool: 'axe' }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: tree.target_id } });
  state.targets = [{ target_id: 'charcoal', prefab: 'charcoal', product: 'charcoal', action: 'PICKUP' }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'charcoal' } });
  state.inventory.counts.charcoal = 1;
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('the charcoal outing collects its deposited torch before departing and approaches a solitary unsurveyed tree without igniting it', () => {
  const state = observation();
  addItem(state, 'lantern', { percent: 0.85 });
  const tree = { target_id: '50', prefab: 'evergreen', action: 'CHOP', products: ['log'], x: 20, z: 0, ignitable: false };
  const goal = { type: 'gather', product: 'charcoal', count: 1 };
  state.targets = [tree, { target_id: '51', prefab: 'torch', product: 'torch', action: 'PICKUP', x: 1, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: '51' } });
  state.targets = [tree];
  addItem(state, 'torch', { percent: 0.7 });
  state.exploration_points = [{ x: 0, z: 12 }, { x: 12, z: 0 }];
  const look = planSurvival(state, goal);
  assert.deepEqual(look.command, { verb: 'move_to', args: { x: 12, z: 0 } });
  assert.match(look.reason, /Inspect a solitary tree/);
});

test('independently surveyed charcoal trees can burn concurrently up to the outstanding piece count', () => {
  const state = observation();
  const torch = addItem(state, 'torch', { percent: 0.9 });
  const tree = { target_id: '2', prefab: 'evergreen', action: 'CHOP', products: ['log'], x: 8, z: 0, ignitable: true };
  state.targets = [{ target_id: '1', prefab: 'evergreen', x: -8, z: 0, burning: true }, tree];
  const goal = { type: 'gather', product: 'charcoal', count: 2 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: torch.item_id } });
  state.inventory.equipped.hands = torch;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'ignite', args: { target_id: tree.target_id } });
  state.inventory.counts.charcoal = 1;
  assert.equal(planSurvival(state, goal).command.verb, 'unequip');
  delete state.inventory.equipped.hands;
  assert.equal(planSurvival(state, goal).status, 'waiting');
});

test('charcoal lookout memory survives leaving a surveyed tree and is revalidated from close range', () => {
  const state = observation();
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', action: 'CHOP', products: ['log'],
    x: 8, z: 0, ignitable: true, approach: { reachable: true } }];
  let nav = observeNavigation(createNavigation(), state);
  const anchor = nav.last;
  assert.equal(nav.resources[0].charcoal_lookout, anchor);
  state.player.x = -12;
  state.targets[0].ignitable = false;
  nav = observeNavigation(nav, state);
  assert.equal(restoreNavigation(snapshotNavigation(nav)).resources[0].charcoal_lookout, anchor);
  state.player.x = 0;
  nav = observeNavigation(nav, state);
  assert.equal(nav.resources[0].charcoal_lookout, undefined, 'A close daylight survey that no longer qualifies retires the hint.');
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', x: 8, z: 0, burning: true }];
  nav = observeNavigation(nav, state);
  assert.equal(nav.resources[0].action, 'OBSERVE');
  assert.equal(restoreNavigation(snapshotNavigation(nav)).resources[0].charcoal_lookout, nav.last);
});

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

test('gold tools perform the same native work without crafting replacement flint tools', () => {
  for (const [gold, tool, action, prefab, product] of [
    ['goldenaxe', 'axe', 'CHOP', 'evergreen', 'log'], ['goldenpickaxe', 'pickaxe', 'MINE', 'rock2', 'goldnugget'],
  ]) {
    const state = observation();
    const item = addItem(state, gold, { percent: 0.8 });
    state.targets = [{ target_id: 'work-site', prefab, products: [product], action, required_tool: tool, distance: 2, x: 2, z: 0 }];
    const goal = { type: 'gather', product, count: 1 };
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: item.item_id } });
    state.inventory.equipped.hands = item;
    assert.equal(planSurvival(state, goal).command.verb, 'work');
  }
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

test('day-one science uses available twigs for an axe, then chops the reachable twiggy tree to replenish them', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { twigs: 5, flint: 1, cutgrass: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 2, hunger_value: 12.5, can_eat: true });
  state.player.hunger.current = 140;
  const tree = { target_id: 'twiggy', prefab: 'twiggytree', action: 'CHOP', products: ['log', 'twigs'],
    required_tool: 'axe', x: 9.62, z: 0, distance: 9.62, approach: { reachable: true } };
  state.exploration_points = [{ x: 12, z: 0 }];
  state.targets = [tree];
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'axe' } });
  const axe = addItem(state, 'axe');
  state.inventory.counts.twigs -= 1;
  state.inventory.counts.flint = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: axe.item_id } });
  state.inventory.equipped.hands = axe;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: tree.target_id } });
  state.targets = [looseDrop('twigs', 2, 'actual-yield')];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'actual-yield' } });
});

test('a first harvesting tool can consume spare-torch materials, but it preserves the first usable night light', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { twigs: 2, cutgrass: 2, flint: 1 });
  state.world.phase = 'dusk';
  const tree = { target_id: 'tree', prefab: 'twiggytree', products: ['twigs', 'log'], action: 'CHOP',
    required_tool: 'axe', x: 3, z: 0, distance: 3, approach: { reachable: true } };
  state.targets = [tree];
  const goal = { type: 'gather', product: 'log', count: 4 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'axe' } });
  state.world.phase = 'day';
  state.inventory.counts.torch = 0;
  state.inventory.items = [];
  state.exploration_points = [{ x: 12, z: 0 }];
  assert.notEqual(planSurvival(state, goal).command?.args.recipe, 'axe');
});

test('the opening gathers visible twigs before leaving grassland and uses one twig to bootstrap an axe beside a twiggy tree', () => {
  const state = observation();
  state.world.shard = 'surface';
  const goal = { type: 'gather', product: 'twigs', count: 4 };
  Object.assign(state.inventory.counts, { twigs: 0, cutgrass: 0, flint: 0 });
  state.targets = [looseDrop('twigs', 19, 'twig'), looseDrop('cutgrass', 1, 'grass')];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'twig' } });
  const tree = { target_id: 'tree', prefab: 'twiggytree', products: ['twigs', 'log'], action: 'CHOP',
    required_tool: 'axe', distance: 5, x: 5, z: 0, approach: { reachable: true } };
  state.targets = [looseDrop('flint', 3, 'flint'), tree];
  Object.assign(state.inventory.counts, { twigs: 1, cutgrass: 4 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'flint' } });
  state.targets = [tree];
  state.inventory.counts.flint++;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'axe' } });
  state.world.phase = 'dusk';
  assert.notEqual(planSurvival(state, goal).command?.args.recipe, 'axe');
});

test('a first pickaxe can start with two twigs and a nearby twiggy tree in daylight', () => {
  const state = observation(), goal = { type: 'craft', recipe: 'pickaxe', count: 1 };
  state.world.shard = 'surface';
  Object.assign(state.inventory.counts, { twigs: 2, cutgrass: 3, flint: 2 });
  const tree = { target_id: 'tree', prefab: 'twiggytree', action: 'CHOP', products: ['log', 'twigs'],
    required_tool: 'axe', distance: 11.4, x: 11.4, z: 0, approach: { reachable: true } };
  state.targets = [tree];
  state.exploration_points = [{ x: 0, z: 15, passable: true }];
  const next = () => planSurvival(state, goal).command;
  assert.deepEqual(next(), { verb: 'craft', args: { recipe: 'axe' } });
  state.world.phase = 'dusk';
  assert.equal(next().args.recipe, 'torch');
  state.world.phase = 'day';
  state.world.time_to_night = 60;
  assert.notEqual(next()?.args.recipe, 'axe');
  state.world.time_to_night = 300;
  tree.distance = tree.x = 22;
  assert.notEqual(next()?.args.recipe, 'axe');
  tree.distance = tree.x = 11.4;
  tree.approach.reachable = false;
  assert.notEqual(next()?.args.recipe, 'axe');
  tree.approach.reachable = true;
  state.targets.push(looseDrop('twigs', 5, 'nearby'));
  assert.deepEqual(next(), { verb: 'harvest', args: { target_id: 'nearby' } });
  state.targets.pop();
  state.inventory.counts.twigs = 4;
  assert.equal(next().args.recipe, 'pickaxe');
  Object.assign(state.inventory.counts, { twigs: 1, flint: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  assert.deepEqual(next(), { verb: 'work', args: { target_id: 'tree' } });
});

test('catalog recipes respect non-science technology and native purchases with no inventory ingredients', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5, health_value: 1 });
  state.recipes.nightmare_timepiece = recipe('nightmare_timepiece', { thulecite: 1 },
    { known: false, can_build: false, needs_prototyper: true, technology: { ANCIENT: 2 } });
  state.inventory.counts.thulecite = 1;
  const ancient = planSurvival(state, { type: 'craft', recipe: 'nightmare_timepiece' });
  assert.equal(ancient.status, 'blocked');
  assert.match(ancient.reason, /ANCIENT 2/);
  state.recipes.test_purchase = recipe('test_purchase', {}, { character_ingredients: [{ prefab: 'health', amount: 10 }] });
  assert.equal(planSurvival(state, { type: 'craft', recipe: 'test_purchase' }).command.args.recipe, 'test_purchase');
});

test('remove an attached cave creature before replacing the helmet, even when no spare remains', () => {
  const state = observation();
  state.world.shard = 'caves';
  const goal = { type: 'scout', prefab: 'lichen' };
  for (const prefab of ['slurper', 'bat_boss', 'bat_boss_shadow']) {
    state.inventory.equipped.head = { prefab, item_id: '70' };
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'unequip', args: { item_id: '70' } });
  }
  delete state.inventory.equipped.head;
  const helmet = addItem(state, 'footballhat', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: helmet.item_id } });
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
  state.structures = [{ target_id: '90', prefab: 'researchlab', x: 10, z: 0, approach: { reachable: true, x: 8, z: 0 } }];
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

test('one working torch lasts until empty before the reserved replacement is crafted', () => {
  const state = observation();
  state.world.phase = 'night';
  const goal = { type: 'travel', waypoints: [{ x: 8, z: 0 }] };
  const first = addItem(state, 'torch', { percent: 0.1, equipped: 'hands', location: 'equipped' });
  for (const fuel of [0.2, 0.1, 0.01]) {
    first.percent = fuel;
    assert.equal(planSurvival(state, goal).command?.verb, 'move_to');
    assert.equal(survivalInterrupt(state, { destination: goal.waypoints[0] }), null);
  }
  state.inventory.equipped = {};
  state.inventory.items = [];
  state.inventory.counts.torch = 0;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  const fresh = addItem(state, 'torch', { percent: 1 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: fresh.item_id } });
  state.inventory.items = [];
  state.inventory.counts = {};
  state.player.in_light = false;
  assert.match(planSurvival(state, goal).reason, /no positive-fuel torch/);
});

test('existing partial torches are used without crafting or bouncing between equipped copies', () => {
  const state = observation();
  state.world.phase = 'night';
  const first = addItem(state, 'torch', { percent: 0.1, equipped: 'hands', location: 'equipped' });
  const partial = addItem(state, 'torch', { percent: 0.15 });
  addItem(state, 'torch', { percent: 0.8 });
  const goal = { type: 'travel', waypoints: [{ x: 8, z: 0 }] };
  assert.equal(planSurvival(state, goal).command?.verb, 'move_to');
  first.percent = 0;
  state.inventory.equipped = {};
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: partial.item_id } });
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

test('a prepaid fire needs an observed nearby placement and no second payment', () => {
  const state = emergencyCampfireState(), goal = { type: 'survive', until_day: 7 };
  const torch = state.inventory.items.find(item => item.percent === 0.2);
  state.inventory.equipped.hands = torch;
  torch.location = 'equipped';
  torch.equipped = 'hands';
  state.inventory.counts.log = state.inventory.counts.cutgrass = 0;
  assert.notEqual(planSurvival(state, goal).command?.args?.recipe, 'campfire');
  state.recipes.campfire.buffered = true;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'campfire', x: 1, z: 0 } });
  state.recipes.campfire.placement.x = 5;
  assert.notEqual(planSurvival(state, goal).command?.args?.recipe, 'campfire');
});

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
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: held.item_id } },
    'Once replacement materials are ready, use the existing partial torch to depart.');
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
  assert.equal(planSurvival(state, goal).command.verb, 'harvest', 'Nineteen percent is still usable fuel.');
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
  state.structures = [{ target_id: '90', prefab: 'researchlab', x: 30, z: 0, approach: { reachable: true, x: 28, z: 0 } }];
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
  const target = { target_id: 'old-rock', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], required_tool: 'pickaxe', x: -20, z: 0 , approach: { reachable: true, reason: 'clear' } };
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
  let navigation = observeNavigation(createNavigation(), { ...state, fog_frontiers: [{ x: 0, z: 12 }] });
  for (let x = 4; x <= 60; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 60;
  const memory = createSurvivalMemory(state, undefined, navigation);
  const plan = planSurvival(state, gather, memory);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 56, z: 0 } });
  assert.match(plan.reason, /unexplored direction/);
  const severed = { ...memory, navigation: blockNavigationEdge(navigation, plan.navigation) };
  assert.equal(planSurvival(state, gather, severed).status, 'blocked');
  state.player.x = 0;
  memory.navigation = observeNavigation(navigation, state);
  assert.equal(planSurvival(state, gather, memory).status, 'blocked', 'A stale frontier is never directly dispatched.');
  state.fog_frontiers = [{ x: 0, z: 12 }];
  memory.navigation = observeNavigation(memory.navigation, state);
  assert.deepEqual(planSurvival(state, gather, memory).command, { verb: 'move_to', args: { x: 0, z: 12 } });
});

test('hunger returns to remembered safe food before unexplored terrain and still prepares light', () => {
  const state = observation();
  const berrybush = { target_id: 'old-berries', prefab: 'berrybush', product: 'berries', action: 'PICK', x: -20, z: 0 , approach: { reachable: true, reason: 'clear' } };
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

test('sinkhole scout needs a reachable plugged mine on the surface', () => {
  const state = observation(), goal = { type: 'scout', prefab: 'cave_entrance' };
  addItem(state, 'pickaxe');
  state.exploration_points = [{ x: 12, z: 0 }];
  state.structures = [{ prefab: 'cave_entrance_open', target_id: 'open', x: 2, z: 0 }];
  const search = planSurvival(state, goal);
  assert.equal(search.command.verb, 'move_to');
  assert.equal(search.exploration.need, 'cave_entrance');
  const mine = { prefab: 'cave_entrance', target_id: 'plug', x: 3, z: 4, action: 'MINE' };
  state.targets = [{ ...mine, approach: { reachable: false } }];
  assert.equal(planSurvival(state, goal).status, 'running');
  state.targets = [mine];
  assert.deepEqual(planSurvival(state, goal).target, { target_id: 'plug', prefab: 'cave_entrance', x: 3, z: 4 });
  state.world.shard = 'caves';
  addItem(state, 'torch', { equipped: 'hands' });
  assert.equal(planSurvival(state, goal).status, 'blocked');
});

test('gather flanks a visible loose drop blocked by the sinkhole before seeking more rock', () => {
  const state = observation();
  state.obstacles = [{ target_id: 'mouth', x: 2, z: 0, clearance: 1.5 }];
  state.exploration_points = [{ x: 0, z: 12, passable: true }];
  state.targets = [{ prefab: 'rocks', product: 'rocks', target_id: 'drop', x: 4, z: 0,
    action: 'PICKUP', approach: { reachable: false, reason: 'collider', blocked_by: 'mouth' } }];
  const action = planSurvival(state, { type: 'gather', product: 'rocks', count: 1 });
  assert.equal(action.command.verb, 'move_to');
  assert.equal(action.command.args.x, 0);
  assert.ok(action.command.args.z > 0 && action.command.args.z <= 6);
  assert.match(action.reason, /obstruction/);
});

test('a surface daylight clock cannot extinguish the torch on an underground travel leg', () => {
  const state = observation(), goal = { type: 'travel', waypoints: [{ x: 5, z: 0 }] };
  const torch = addItem(state, 'torch', { equipped: 'hands', percent: 1 });
  for (const phase of ['day', 'dusk']) {
    state.world = { day: 1, phase, shard: 'caves' };
    assert.equal(planSurvival(state, goal).command.verb, 'move_to');
    assert.equal(survivalInterrupt(state), null);
    state.inventory.equipped = {};
    assert.equal(planSurvival(state, goal).command.verb, 'equip');
    state.inventory.equipped = { hands: torch };
    state.world.shard = 'surface';
    assert.equal(planSurvival(state, goal).command.verb, 'unequip');
    assert.equal(survivalInterrupt(state).kind, 'stow_light');
  }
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

test('recovery walks to safe flower ground once and only attacks within the native eight units', () => {
  const state = observation(), goal = { type: 'recover', target_health: 120 };
  state.player.health.current = 66;
  addItem(state, 'axe', { equipped: 'hands' });
  addItem(state, 'torch');
  const far = { target_id: 'far', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 18, z: 0, distance: 18 };
  state.targets = [far];
  state.exploration_points = [{ x: -12, z: 0, passable: true }];
  state.map_samples = [{ x: 17, z: 0, passable: false }, { x: 19, z: 0, passable: true, web: true },
    { x: 16, z: 2, passable: true }];
  let memory = createSurvivalMemory(state, goal);
  const plan = () => planSurvival(state, goal, memory);
  const step = plan();
  assert.deepEqual(step.command, { verb: 'move_to', args: { x: 16, z: 2, native_route: true } });
  assert.equal(step.butterfly_approach, 'far');
  memory = recordSurvivalResult(memory, { ...step.command, status: 'succeeded', butterfly_approach: step.butterfly_approach }, state);
  assert.notEqual(plan().butterfly_approach, 'far', 'A circling target cannot keep the recovery task chasing it.');
  far.x = far.distance = 8;
  const hunt = plan();
  assert.deepEqual(hunt.command, { verb: 'attack', args: { target_id: 'far' } });
  memory = recordSurvivalResult(memory, { ...hunt.command, status: 'failed', opportunistic_hunt: hunt.opportunistic_hunt,
    error: 'Butterfly hunt ended outside its short hostile opportunity' }, state);
  assert.notEqual(plan().command?.verb, 'attack');
  state.targets.push({ ...far, target_id: 'second' });
  assert.equal(plan().command.args.target_id, 'second');
  memory.mob_policy = { prefabs: { butterfly: 'ignore' } };
  assert.notEqual(plan().command?.verb, 'attack');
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
  assert.equal(survivalInterrupt(state, { recovery: true }), null, 'Native defense handles ordinary targeting mobs without a Node cancel.');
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
  navigation.frontiers = [{ x: -44, z: 12, anchor: 1 }, { x: 8, z: -44, anchor: 3 }];
  state.player.x = 12;
  const held = { kind: 'frontier', x: -44, z: 12, anchor: 1 };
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
  assert.equal(planSurvival(state, gather, memory).status, 'blocked', 'Unsupported local fog hints never justify returning to an old observer.');
  state.player = { ...state.player, x: 537.45550537109, z: 85.102508544922 };
  memory.inspected_frontiers = [fb];
  assert.equal(planSurvival(state, gather, memory).status, 'blocked');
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
  assert.equal(eatPlannedMeals(state, goal, memory), 10);
  for (let index = 0; index < 2; index++) {
    const plan = planSurvival(state, goal, memory);
    assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: `flint-${index}` } });
    state.inventory.counts.flint += 1;
    state.targets = state.targets.filter(target => target.target_id !== `flint-${index}`);
    memory = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result: { gained: 1 } }, state);
  }
  const hunt = planSurvival(state, goal, memory);
  assert.deepEqual(hunt.command, { verb: 'attack', args: { target_id: 'butterfly', short_hunt: true } }, 'Food search can use the observed butterfly after collecting only the required flint.');
  assert.equal(hunt.opportunistic_hunt, true);
  state.targets = state.targets.filter(target => target.target_id !== 'butterfly');
  state.targets.push({ target_id: 'wings', prefab: 'butterflywings', product: 'butterflywings', action: 'PICKUP', x: 7, z: 0, distance: 1 });
  state.player.x = 6;
  memory = recordSurvivalResult(memory, { ...hunt.command, opportunistic_hunt: true, status: 'succeeded', result: { prefab: 'butterfly', killed: true } }, state);
  const pickup = planSurvival(state, goal, memory);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: 'wings' } });
  addItem(state, 'butterflywings', { hunger_value: 9.375, health_value: 8, can_eat: true });
  state.targets = state.targets.filter(target => target.target_id !== 'wings');
  memory = recordSurvivalResult(memory, { ...pickup.command, status: 'succeeded', result: { gained: 1 } }, state);
  assert.equal(eatPlannedMeals(state, goal, memory), 1);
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

test('a blocked cave dig resolves the landing before switching between lantern and shovel', () => {
  const state = nightWorkspace();
  state.world.shard = 'caves';
  state.player.in_light = true;
  const shovel = addItem(state, 'shovel', { equipped: 'hands', location: 'equipped', percent: 1 });
  const lantern = addItem(state, 'lantern', { percent: 0.85 });
  const landing = { x: 3, z: 1 };
  state.targets = [{ target_id: 'mushroom', prefab: 'green_mushroom', product: 'green_cap', products: ['green_cap'],
    action: 'DIG', required_tool: 'shovel', x: 6, z: 0, distance: 6,
    approach: { reachable: false, reason: 'collider', blocked_by: 'fire' }, route_landing: landing }];
  const goal = { type: 'gather', product: 'green_cap', count: 2 };
  const policy = { sources: { green_mushroom: 'dig' } };
  const move = { verb: 'move_to', args: { ...landing, native_route: true } };
  state.lights[0].radius = 10;
  assert.deepEqual(planSurvival(state, goal, policy).command, move, 'Keep the shovel during a fully lit detour.');
  state.lights[0].radius = 2;
  assert.deepEqual(planSurvival(state, goal, policy).command, { verb: 'equip', args: { item_id: lantern.item_id } });
  state.inventory.equipped.hands = lantern;
  lantern.location = 'equipped';
  shovel.location = 'inventory';
  assert.deepEqual(planSurvival(state, goal, policy).command, move, 'Follow the clear landing after equipping the lantern.');
  Object.assign(state.player, landing);
  state.lights[0].radius = 10;
  state.targets[0].approach.reachable = true;
  assert.deepEqual(planSurvival(state, goal, policy).command, { verb: 'equip', args: { item_id: shovel.item_id } });
});

test('Wilson can toss one funded torch for ready work when the skill is active', () => {
  const state = nightWorkspace();
  state.lights = [];
  state.player.skills = ['wilson_torch_7'];
  const torch = state.inventory.items.find(item => item.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  torch.location = 'equipped';
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'toss_torch', args: { x: 0, z: 0 } });
  addItem(state, 'torch', { percent: 0.7 });
  assert.deepEqual(planSurvival(state, gather).command, { verb: 'toss_torch', args: { x: 0, z: 0 } });
  state.player.skills = [];
  assert.equal(planSurvival(state, gather).status, 'waiting');
});

test('one night torch commits to the spare ingredients even as the rock leaves sight, then funds real mining', () => {
  const state = nightWorkspace();
  state.lights = [];
  state.player.skills = ['wilson_torch_7'];
  state.inventory.counts.cutgrass = 1;
  const torch = state.inventory.items.find(i => i.prefab === 'torch');
  state.inventory.equipped.hands = torch;
  const rock = { ...state.targets[0], x: 6, distance: 6, approach: { reachable: true } };
  const grass = { target_id: 'old-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass',
    x: -120, z: 0, approach: { reachable: true } };
  let navigation = createNavigation();
  for (let x = -120; x <= 8; x += 4) {
    navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x },
      targets: x <= -88 ? [grass] : x >= -24 ? [rock] : [] });
  }
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  let memory = { ...createSurvivalMemory(state, goal, navigation) };
  state.targets = [rock];
  for (const x of [4, 0, -4, -12, -44]) {
    state.player.x = x;
    if (x === -44) state.targets = [];
    const plan = planSurvival(state, goal, memory);
    assert.equal(plan.work_light_materials_day, 1);
    assert.equal(plan.return_target?.target_id, 'old-grass', `x=${x}: ${plan.reason}`);
    assert.ok(plan.command.args.x < x, `Continue toward witnessed grass from x=${x}.`);
    memory = { ...memory, work_light_materials_day: plan.work_light_materials_day, return_target: plan.return_target };
  }
  state.player.x = -117;
  state.targets = [{ ...grass, target_id: 'current-grass', distance: 3 }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'current-grass' } });
  state.inventory.counts.cutgrass = 2;
  state.targets = [];
  assert.equal(planSurvival(state, goal, memory).return_target?.target_id, rock.target_id);
  state.player.x = 0;
  state.targets = [{ ...rock, target_id: 'current-rock' }];
  const approach = planSurvival(state, goal, memory);
  assert.deepEqual(approach.command, { verb: 'move_to', args: { x: 5, z: 0 } });
  state.player.x = 5;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'toss_torch', args: { x: 5, z: 0 } });
  state.lights = [{ target_id: torch.item_id, prefab: 'torch', x: 5, z: 0, radius: 4 }];
  state.inventory.items = state.inventory.items.filter(i => i !== torch);
  state.inventory.counts.torch = 0;
  state.inventory.equipped.hands = state.inventory.items.find(i => i.prefab === 'pickaxe');
  memory = recordSurvivalResult(memory, { verb: 'toss_torch', args: { x: 5, z: 0 }, status: 'succeeded',
    result: { target_id: torch.item_id, x: 5, z: 0, lit: true } }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'work', args: { target_id: 'current-rock' } });
});

test('a dark twiggy tree cannot recursively supply its own work light and dawn retires the spare outing', () => {
  const state = nightWorkspace();
  state.player.skills = ['wilson_torch_7'];
  state.lights = [];
  state.inventory.equipped.hands = state.inventory.items.find(i => i.prefab === 'torch');
  state.inventory.counts.twigs = 1;
  addItem(state, 'axe');
  state.targets.push({ target_id: 'tree', prefab: 'twiggytree', action: 'CHOP', products: ['log', 'twigs'],
    required_tool: 'axe', x: 1, z: 0, distance: 1, approach: { reachable: true } });
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  const plan = planSurvival(state, goal);
  assert.equal(plan.work_light_materials_day, 1);
  assert.match(plan.reason, /No collectable twigs/);
  state.world = { day: 2, phase: 'day', time_to_night: 300 };
  assert.equal(planSurvival(state, goal, { work_light_materials_day: 1 }).safety, 'stow_light');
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

test('a full inventory swaps the daylight torch with an owned tool before travel', () => {
  const state = observation();
  state.inventory.full = true;
  state.inventory.free_slots = 0;
  addItem(state, 'torch', { equipped: 'hands', location: 'equipped', percent: 0.3 });
  const axe = addItem(state, 'axe', { location: 'inventory', percent: 1 });
  const goal = { type: 'travel', waypoints: [{ x: 10, z: 0 }] };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: axe.item_id } });
  assert.equal(survivalInterrupt(state).kind, 'stow_light');
  state.inventory.items = state.inventory.items.filter(item => item !== axe);
  assert.equal(survivalInterrupt(state), null);
  assert.equal(planSurvival(state, goal).command.verb, 'move_to');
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
  Object.assign(state.world, { shard: 'surface', full_moon: true });
  state.player.in_light = true;
  assert.equal(planSurvival(state, gather).command.verb, 'work', 'A lit full-moon surface needs no portable torch.');
  state.world.shard = 'caves';
  assert.equal(planSurvival(state, gather).command.verb, 'equip', 'Cave work still needs its own light.');
});

test('dusk prepares one stowed torch and leaves its replacement as ingredients', () => {
  const state = observation();
  state.world = { day: 1, phase: 'dusk', time_to_night: 10 };
  const goal = { type: 'survive' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'torch' } });
  const torch = addItem(state, 'torch');
  for (const fuel of [1, 0.19, 0.01]) {
    torch.percent = fuel;
    assert.equal(planSurvival(state, goal).status, 'waiting');
  }
});

test('optional remembered grass does not replace goal exploration when immediate light is secured', () => {
  const state = observation();
  Object.assign(state.inventory.counts, { cutgrass: 5, twigs: 6 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'carrot', { count: 6, hunger_value: 12.5, can_eat: true });
  const grass = { target_id: 'old-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass', x: -20, z: 0, distance: 20 , approach: { reachable: true, reason: 'clear' } };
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

test('opening science gathers the second flint for a pickaxe instead of crafting an optional twiggy-tree axe', () => {
  const state = observation();
  state.world.shard = 'surface';
  Object.assign(state.inventory.counts, { twigs: 8, flint: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.targets = [{ target_id: 'tree', prefab: 'twiggytree', action: 'CHOP', required_tool: 'axe',
    products: ['log', 'twigs'], distance: 3, x: 3, z: 0, approach: { reachable: true } },
  { ...looseDrop('flint', 6, 'second-flint'), approach: { reachable: true } }];
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'second-flint' } });
  state.inventory.counts.flint = 2;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
});

test('an explicit first pickaxe search protects the last flint from incidental logging', () => {
  const state = observation();
  state.world.shard = 'surface';
  Object.assign(state.inventory.counts, {twigs:8, cutgrass:11, flint:1});
  state.recipes.pickaxe.can_build=false;
  addItem(state,'torch',{percent:1});
  addItem(state,'carrot',{count:5, hunger_value:12.5});
  state.targets = [{target_id:'tree', prefab:'evergreen', action:'CHOP', required_tool:'axe',
    products:['log'], distance:5.7, x:5.7,z:0, approach:{reachable:true}}];
  state.exploration_points=[{x:0,z:15,passable:true}];
  const goal={type:'craft',recipe:'pickaxe',count:1};
  const memory={standing_orders:{log:16, flint:10}, pending_crafts:[goal,{type:'craft',recipe:'armorwood',count:1}]};
  assert.equal(planSurvival(state,goal,memory).command.verb,'move_to');
  assert.equal(planSurvival(state,{type:'craft',recipe:'axe'},memory).command.args.recipe,'axe');
  state.inventory.counts.flint=2;
  state.recipes.pickaxe.can_build=true;
  assert.equal(planSurvival(state,goal,memory).command.args.recipe,'pickaxe');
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
  addItem(state, 'berries', { hunger_value: 9.375, can_eat: true });
  finish(plan, { gained: 1 });
  assert.equal(eatPlannedMeals(state, goal, memory), 1);
  plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'next-berry' } });
  state.player.x = 13;
  rock.distance = 12;
  state.targets = [rock];
  addItem(state, 'berries', { hunger_value: 9.375, can_eat: true });
  finish(plan, { gained: 1 });
  assert.equal(eatPlannedMeals(state, goal, memory), 1);
  plan = planSurvival(state, goal, memory);
  assert.equal(plan.command.verb, 'move_to', 'After eating the outing food, return to actual work.');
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
  assert.deepEqual(memory.placed_lights, []);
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
  assert.equal(first.preparing_workspace, undefined, 'Ordinary exploration is not ready worksite preparation.');
  state.player.x = 12;
  state.exploration_points = [{ x: 24, z: 0 }];
  memory = recordSurvivalResult(memory, { ...first.command, status: 'succeeded' }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: { x: 24, z: 0 } },
    'Another search waypoint does not consume another tossed torch.');
  Object.assign(state.inventory.counts, { goldnugget: 1, log: 4, rocks: 4 });
  const readyLight = planSurvival(state, goal, memory);
  assert.deepEqual(readyLight.preparing_workspace, { x: 12, z: 0 });
  assert.deepEqual(readyLight.command, { verb: 'toss_torch', args: { x: 12, z: 0 } },
    'Stationary light is prepared once the actual science-machine craft is next.');
  state.lights = [{ target_id: 'placed-torch', prefab: 'torch', x: 12, z: 0, radius: 3 }];
  state.inventory.items = state.inventory.items.filter(item => item.location !== 'equipped');
  state.inventory.counts.torch = 1;
  state.inventory.equipped = {};
  assert.equal(planSurvival(state, goal, memory).command.verb, 'craft');
});

test('a single tossed torch stays on the ground while Wilson does the nearby shopping-list work', () => {
  const state = nightTorchTravel();
  state.inventory.items.pop();
  state.inventory.counts.torch = 1;
  const torch = state.inventory.equipped.hands;
  const axe = addItem(state, 'axe');
  addItem(state, 'carrot', {count: 4, can_eat: true, hunger_value: 12.5, health_value: 1});
  state.player.hunger.current = 41;
  state.recipes.spear = recipe('spear', {rope: 1, twigs: 2, flint: 1});
  state.targets = [{target_id: 'tree', prefab: 'evergreen', action: 'CHOP', products: ['log'], required_tool: 'axe', x: 1, z: 0, distance: 1}];
  const goal = {type: 'craft', recipe: 'spear'};
  let memory = createSurvivalMemory(state, goal);
  assert.equal(eatPlannedMeals(state, goal, memory), 4);
  memory.pending_gathers = [{type: 'gather', product: 'log', count: 16}];
  const placed = planSurvival(state, goal, memory);
  assert.equal(placed.command.verb, 'toss_torch');
  state.player.hunger.current -= 1;
  state.inventory.items = state.inventory.items.filter(i => i !== torch);
  state.inventory.equipped = {};
  state.inventory.counts.torch = 0;
  state.lights = [{target_id: torch.item_id, prefab: 'torch', x: 0, z: 0, radius: 8}];
  state.targets.push({target_id: torch.item_id, prefab: 'torch', product: 'torch', action: 'PICKUP', x: 0, z: 0, distance: 0});
  memory = recordSurvivalResult(memory, {...placed.command, status: 'succeeded', result: {...state.lights[0], lit: true}}, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, {verb:'equip', args:{item_id: axe.item_id}});
  state.inventory.equipped.hands = axe;
  assert.equal(planSurvival(state, goal, memory).command.verb, 'work');
});

test('grass collection startles a visible Gekko once, then counts only collected drops', () => {
  const state = observation();
  state.exploration_points = [{x: 12, z: 0, passable: true}];
  state.mobs = [{target_id: 'g', prefab: 'grassgekko', x: 10, z: 2, dead: false}];
  const goal = {type:'gather', product:'cutgrass', count:5};
  const memory = createSurvivalMemory(state, goal);
  const approach = planSurvival(state, goal, memory);
  assert.deepEqual(approach.command, {verb:'move_to', args:{x:10,z:0}});
  assert.equal(approach.startle_target, 'g');
  memory.startled_gekkos = {day: state.world.day, ids:['g']};
  assert.equal(planSurvival(state, goal, memory).startle_target, undefined);
  state.targets = [{target_id:'grass', prefab:'cutgrass', product:'cutgrass', action:'PICKUP', x:8,z:1,distance:8,approach:{reachable:true}}];
  assert.deepEqual(planSurvival(state, goal, memory).command, {verb:'harvest', args:{target_id:'grass'}});
  state.inventory.counts.cutgrass = 5;
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
  state.inventory.counts.cutgrass = 4;
  state.targets = [{target_id:'weed', prefab:'tumbleweed', action:'OPEN', products:['twigs','cutgrass'],x:5,z:0,distance:5,approach:{reachable:true}}];
  assert.deepEqual(planSurvival(state, goal, memory).command, {verb:'open_tumbleweed',args:{target_id:'weed'}});
  state.targets[0].approach.reachable = false;
  assert.notEqual(planSurvival(state, goal, memory).command?.verb, 'open_tumbleweed');
});

test('killer bees on a clear walking leg defer stops without forcing a detour', () => {
  const state = observation(), destination = {x: 18, z: 0};
  addItem(state, 'torch', {percent: 1});
  state.threats = [{target_id: 'bee', prefab: 'killerbee', x: 5, z: 0, distance: 5, targeting_player: true}];
  state.exploration_points = [{...destination, passable: true}];
  state.targets = [looseDrop('flint', 1)];
  const travel = planSurvival(state, {type: 'travel', waypoints: [destination]});
  assert.deepEqual(travel.command, {verb: 'move_to', args: destination});
  assert.equal(survivalInterrupt(state, {destination, walking: true, opportunisticLoot: true}), null);
  const gatherPlan = planSurvival(state, gather);
  assert.deepEqual(gatherPlan.command, {verb: 'move_to', args: destination});
  assert.equal(survivalInterrupt(state, {destination: state.targets[0]})?.kind, 'route');
  state.threats = [];
  assert.equal(planSurvival(state, gather).command.verb, 'harvest');
});

test('Wilson baits a head-on merm swing, takes a forward flank and resumes the original waypoint', () => {
  const state = observation(), destination = {x: 20, z: 0};
  addItem(state, 'torch', {percent: 1});
  const merm = {target_id: '17', prefab: 'merm', x: 3, z: 0, distance: 3, targeting_player: true, attacking: false};
  state.threats = [merm];
  state.exploration_points = [{x: -12,z: 0}, {x: 12,z: 0}, {x: 8.5,z: 8.5}];
  const goal = {type: 'travel', waypoints: [destination]};
  const memory = createSurvivalMemory(state, goal);
  assert.deepEqual(planSurvival(state, goal, memory).command, {verb: 'move_to', args: destination});
  assert.equal(survivalInterrupt(state, {destination, walking: true}), null);
  merm.attacking = true;
  assert.equal(survivalInterrupt(state, {destination, walking: true}).kind, 'passage');
  const dodge = planSurvival(state, goal, memory);
  assert.deepEqual(dodge.command, {verb: 'move_to', args: {x: 8.5, z: 8.5}});
  Object.assign(state.player, dodge.command.args);
  merm.attacking = false;
  const after = recordSurvivalResult(memory, {...dodge.command, status:'succeeded'}, state);
  assert.equal(after.travel.cursor, 0);
  assert.deepEqual(planSurvival(state, goal, after).command, {verb: 'move_to', args: destination});
});

test('Wilson carries his torch past a chasing cave spider and flanks only a head-on lunge', () => {
  const state = observation(), destination = {x: 22, z: 0};
  state.world.shard = 'caves';
  addItem(state, 'torch', {percent: 0.8, location: 'equipped', equipped: 'hands'});
  addItem(state, 'axe', {percent: 0.1});
  const spider = {target_id: '19', prefab: 'spider', x: -2, z: 0, distance: 2, targeting_player: true, attackable: true};
  state.threats = [spider];
  state.exploration_points = [{x:12,z:0}, {x:8.5,z:8.5}, {x:-12,z:0}];
  const travel = {type:'travel',waypoints:[destination]};
  const memory = createSurvivalMemory(state, travel);
  assert.deepEqual(planSurvival(state,travel,memory).command,{verb:'move_to',args:destination});
  state.targets = [looseDrop('flint', 1)];
  assert.equal(survivalInterrupt(state,{destination:{x:3,z:0},walking:true,opportunisticLoot:true}),null);
  const gatherMemory = {...createSurvivalMemory(state,gather),autumn_progression:true};
  assert.equal(planSurvival(state,gather,gatherMemory).command?.verb,'move_to');
  state.targets = [];
  spider.x=3; spider.attacking=false;
  assert.deepEqual(planSurvival(state,travel,memory).command,{verb:'move_to',args:destination});
  spider.attacking=true;
  assert.equal(survivalInterrupt(state,{destination,walking:true}).kind,'passage');
  const flank=planSurvival(state,travel,memory);
  assert.deepEqual(flank.command,{verb:'move_to',args:{x:8.5,z:8.5}});
  Object.assign(state.player,flank.command.args);
  spider.attacking=false;
  const after=recordSurvivalResult(memory,{...flank.command,status:'succeeded'},state);
  assert.deepEqual(planSurvival(state,travel,after).command,{verb:'move_to',args:destination});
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
  state.structures = [{ target_id: 'lab', prefab: 'researchlab', x: 10, z: 0, approach: { reachable: true, x: 8, z: 0 } }];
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
  assert.deepEqual(memory.placed_lights, [{ target_id: placed.item_id, x: 0, z: 0 }]);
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
  assert.equal(recovery.recovering_light, placed.item_id);
  assert.equal(survivalInterrupt(state, { workspace: recovery.workspace }), null, 'The spare remains lit while the placed source disappears.');
  state.inventory.items.push({ ...placed, location: 'inventory', equipped: undefined });
  state.inventory.counts.torch = 2;
  state.targets = [];
  state.lights = [];
  memory = recordSurvivalResult(memory, { ...recovery.command, status: 'succeeded', result: { gained: 1 } }, state);
  assert.deepEqual(memory.placed_lights, []);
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

test('recover the sole worksite torch before travel and use reserved materials only if the light is lost', () => {
  const { state, memory } = completedTorchWorkspace();
  const goal = { type: 'travel', waypoints: [{ x: 16, z: 0 }] };
  state.inventory.items = state.inventory.items.filter(item => item.prefab !== 'torch');
  state.inventory.counts.torch = 0;
  let plan = planSurvival(state, goal, memory);
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'owned-torch' } });
  assert.equal(plan.safety, 'light');
  assert.deepEqual(plan.workspace, { x: 1, z: 0 });
  const held = addItem(state, 'torch', { item_id: 'owned-torch', percent: 0.09, location: 'equipped', equipped: 'hands' });
  state.targets = [];
  state.lights = [];
  const recovered = recordSurvivalResult(memory, { ...plan.command, status: 'succeeded', result: { product: 'torch', gained: 1 } }, state);
  assert.deepEqual(recovered.placed_lights, []);
  assert.equal(planSurvival(state, goal, recovered).command?.verb, 'move_to');
  held.percent = 0;
  plan = planSurvival(state, goal, recovered);
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'torch' } });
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
  state.inventory.free_slots = 1;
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
  assert.deepEqual(failed.placed_lights, []);
  const unverified = recordSurvivalResult(initial, { verb: 'toss_torch', args: { x: 1, z: 0 }, status: 'succeeded', result: { target_id: 'owned-torch' } }, state);
  assert.deepEqual(unverified.placed_lights, []);
  assert.equal(planSurvival(state, goal, unverified).status, 'succeeded');
});

test('a surface trip reroutes around known dens at dusk and permits walking out', () => {
  const state = observation();
  state.world.shard = 'surface';
  const route = { destination: { x: 30, z: 0 }, walking: true, navigation: { structures: [{ prefab: 'spiderden', x: 23, z: 8 }] } };
  assert.equal(survivalInterrupt(state, route), null);
  state.world.phase = 'dusk';
  assert.match(survivalInterrupt(state, route).reason, /spider den/);
  state.player.x = 15;
  assert.equal(survivalInterrupt(state, { ...route, destination: { x: -18, z: 0 } }), null);
  state.world.shard = 'caves';
  addItem(state, 'torch', { location: 'equipped', equipped: 'hands', percent: 1 });
  assert.equal(survivalInterrupt(state, route), null);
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

test('failed attack evidence never blacklists opponents or authorizes unrelated hunts', () => {
  const state = observation();
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  const action = { verb: 'attack', args: { target_id: 'spider' }, status: 'failed', error: 'Safely disengaged.' };
  let memory = recordSurvivalResult(createSurvivalMemory(state, gather), action, state);
  assert.deepEqual(memory.failed_targets, []);
  const unrelated = { target_id: 'different', prefab: 'tallbird', attackable: true, x: 20, z: 0, distance: 20 };
  state.targets = [unrelated];
  state.exploration_points = [{ x: -12, z: 0 }];
  assert.notEqual(planSurvival(state, gather, memory).command?.verb, 'attack');
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }];
  for (let i = 0; i < 3; i++) {
    memory = recordSurvivalResult(memory, action, state);
    assert.deepEqual(memory.failed_targets, []);
    assert.deepEqual(planSurvival(state, gather, memory).command, { verb: 'attack', args: { target_id: 'spider' } });
  }
  memory = recordSurvivalResult(memory, { verb: 'work', args: { target_id: 'rock' }, status: 'failed', error: 'Unreachable.' }, state);
  assert.deepEqual(memory.failed_targets, ['rock'], 'Failed resource targets retain ordinary avoidance behavior.');
});

test('retreat cannot declare clearance while a current threat remains nearby', () => {
  const state = observation();
  state.threats = [{ target_id: 'new-bird', prefab: 'tallbird', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }];
  state.exploration_points = [{ x: -12, z: 0 }];
  const plan = planSurvival(state, { type: 'retreat' });
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -12, z: 0 } });
  assert.equal(plan.status, 'running');
});

test('active prey defense uses observed workspace light and keeps no Node retry escape state', () => {
  const state = emergencyCampfireState();
  const axe = addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  state.inventory.equipped.hands = axe;
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 };
  state.targets = [bird];
  state.threats = [bird];
  state.exploration_points = [{ x: -12, z: 0 }];
  state.lights = [{ target_id: 'fire', prefab: 'campfire', x: 0, z: 0, radius: 5 }];
  const goal = { type: 'hunt', product: 'meat', count: 2 };
  const failed = { verb: 'attack', args: { target_id: 'bird' }, status: 'failed', error: 'Safe disengagement complete.' };
  let memory = createSurvivalMemory(state, goal);
  for (let i = 0; i < 3; i++) {
    memory = recordSurvivalResult(memory, failed, state);
    const plan = planSurvival(state, goal, memory);
    assert.deepEqual(plan.command, { verb: 'attack', args: { target_id: 'bird' } });
    assert.deepEqual(plan.workspace, { x: 2, z: 0 });
    assert.equal(memory.combat_recovery, undefined);
  }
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
  assert.deepEqual(toss.preparing_workspace, { x: 2, z: 0 });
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

test('stationary night recovery can defend while travel carries light past an ordinary spider', () => {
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
  assert.deepEqual(planSurvival(state, travel).command, { verb: 'equip', args: { item_id: '10' } });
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

test('a neutral catcoon neighbor does not block a hunt on a clear approach', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'spear', { location: 'equipped', equipped: 'hands' });
  const catcoon = { target_id: 'catcoon', prefab: 'catcoon', attackable: true, x: 0, z: 12, distance: 12, approach: { reachable: true } };
  const goal = { type: 'hunt', product: 'meat', count: 1 };
  state.targets = [catcoon];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'catcoon' } });
  catcoon.approach.reachable = false;
  assert.notEqual(planSurvival(state, goal).command?.verb, 'attack');
  catcoon.approach.reachable = true;
  state.targets.push({ ...catcoon, target_id: 'neighbor', z: 15, distance: 15 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'catcoon' } });
  state.targets[1].targeting_player = true;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'neighbor' } });
});

test('an isolated hunt uses the prepared log suit before recovering the exact backpack', () => {
  const state = observation(), goal = { type: 'hunt', product: 'meat', count: 2 };
  addItem(state, 'torch');
  addItem(state, 'spear', { location: 'equipped', equipped: 'hands' });
  const pack = addItem(state, 'backpack', { location: 'equipped', equipped: 'body' });
  const suit = addItem(state, 'armorwood', { location: 'backpack' });
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, x: 0, z: 12, distance: 12 };
  state.targets = [bird];
  const prep = planSurvival(state, goal);
  assert.deepEqual(prep.command, { verb: 'equip', args: { item_id: suit.item_id } });
  assert.equal(prep.park_backpack.target_id, pack.item_id);
  assert.equal(prep.park_backpack.combat_target, bird.target_id);
  state.inventory.items = state.inventory.items.filter(item => item !== pack);
  state.inventory.equipped.body = suit;
  suit.location = 'equipped';
  suit.equipped = 'body';
  state.targets.push(looseDrop('backpack', 1, pack.item_id));
  const memory = { parked_backpack: prep.park_backpack };
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'attack', args: { target_id: 'bird' } });
  state.targets.shift();
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: pack.item_id } });
  delete memory.parked_backpack.combat_target;
  state.targets[0].x = state.targets[0].distance = 30;
  const meat = looseDrop('meat',4,'drops');
  state.targets.push(meat);
  state.inventory.main_free_slots = state.inventory.free_slots = 2;
  assert.equal(planSurvival(state,goal,memory).command.args.target_id,meat.target_id);
  state.inventory.main_free_slots = state.inventory.free_slots = 1;
  assert.equal(planSurvival(state,goal,memory).command.args.target_id,pack.item_id);
  addItem(state,'meat',{count:1,max_stack:20});
  assert.equal(planSurvival(state,goal,memory).command.args.target_id,meat.target_id);
  meat.x = meat.distance = 15;
  assert.equal(planSurvival(state,goal,memory).command.args.target_id,pack.item_id);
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

function looseDrop(product, x, target_id = product) {
  return { target_id, prefab: product, product, action: 'PICKUP', x, z: 0, distance: Math.abs(x),
    approach: { reachable: true, reason: 'clear', x, z: 0 } };
}

test('a fresh loose-meat observation diverts travel, scouting, crafting and early science before the hunt milestone', () => {
  const state = observation();
  addItem(state, 'torch');
  state.targets = [looseDrop('meat', 11), looseDrop('pigskin', 3)];
  for (const goal of [{ type: 'travel', waypoints: [{ x: 36, z: 0 }] }, { type: 'scout', prefab: 'spider' },
    { type: 'craft', recipe: 'pickaxe' }, { type: 'science_and_backpack' }, gather, { type: 'survive', until_day: 8 }]) {
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'meat' } });
  }
  state.inventory.counts.meat = 2;
  assert.equal(planSurvival(state, gather).command.args.target_id, 'meat', 'Collect the observed steak even with enough for a replacement ham bat.');
  state.targets = [looseDrop('meat', 3, 'new-stack')];
  assert.equal(planSurvival(state, gather).command.args.target_id, 'new-stack', 'Keep collecting easy meat even past the recipe reserve.');
  state.targets = [looseDrop('meat', 14)];
  assert.equal(planSurvival(state, { type: 'provision', hunger: 150 }).command?.args.target_id, 'meat');
});

test('ordinary travel keeps nearby supplies after every reserve and considers room in backpack stacks', () => {
  const state = observation(), destination = { x: 18, z: 0 };
  addItem(state, 'torch');
  Object.assign(state.inventory.counts, { footballhat: 1, hambat: 1, meat: 8, pigskin: 8, twigs: 23, cutgrass: 25 });
  const goal = { type: 'travel', waypoints: [destination] };
  const walking = { destination, opportunisticLoot: true };
  for (const product of ['twigs', 'cutgrass', 'meat', 'pigskin']) {
    state.targets = [looseDrop(product, 6)];
    assert.equal(survivalInterrupt(state, walking)?.kind, 'loot');
    assert.equal(planSurvival(state, goal).command.args.target_id, product);
  }
  const plant = { ...looseDrop('cutgrass', 7, 'tuft'), action: 'PICK', prefab: 'grass' };
  state.targets = [plant, looseDrop('twigs', 8)];
  assert.equal(planSurvival(state, goal).command.args.target_id, 'twigs', 'Loose items take precedence over plants.');
  state.targets = [plant];
  assert.equal(planSurvival(state, goal).command.args.target_id, 'tuft');
  plant.x = 0; plant.z = 7;
  assert.equal(survivalInterrupt(state, walking), null, 'A patch off the route cannot repeatedly redirect the walk.');
  plant.z = 3; plant.distance = 3;
  state.inventory.full = true; state.inventory.free_slots = 0; state.inventory.main_free_slots = 0;
  assert.equal(survivalInterrupt(state, walking), null);
  state.inventory.counts.cutgrass = 0;
  addItem(state, 'cutgrass', { location: 'backpack', count: 25, max_stack: 40 });
  assert.equal(survivalInterrupt(state, walking)?.kind, 'loot');
  plant.approach.reachable = false;
  assert.equal(survivalInterrupt(state, walking), null);
  state.targets = [{...looseDrop('pigskin', 3), action: 'HAMMER'}, { ...looseDrop('meat', 3), action: 'ATTACK' }];
  assert.equal(survivalInterrupt(state, walking), null);
});

test('the observed night pass at 0.85u interrupts ordinary walking and replans against a fresh pickup ID', () => {
  const state = observation();
  state.world.phase = 'night';
  state.player.hunger.current = 40;
  state.player.health.current = 147;
  state.inventory.free_slots = 4;
  addItem(state, 'torch', { equipped: 'hands', location: 'equipped', percent: 0.91 });
  state.targets = [looseDrop('meat', 0.85, 'seen-while-walking')];
  const goal = { type: 'travel', waypoints: [{ x: 36, z: 0 }] };
  const walk = { destination: goal.waypoints[0], opportunisticLoot: true };
  assert.equal(survivalInterrupt(state, walk)?.kind, 'loot');
  state.targets = [looseDrop('meat', 0.9, 'current-ground-stack')];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'current-ground-stack' } });
  assert.equal(survivalInterrupt(state, { ...walk, failedTargets: ['current-ground-stack'] }), null);
  state.targets = [];
  state.inventory.counts.meat = 2;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: goal.waypoints[0] });
});

test('loose meat yields to food, darkness, active defense and routes blocked by water or a guard', () => {
  const state = observation();
  const drop = looseDrop('meat', 3);
  state.targets = [drop];
  const goal = { type: 'travel', waypoints: [{ x: 18, z: 0 }] };
  const walk = { destination: goal.waypoints[0], opportunisticLoot: true };
  const torch = addItem(state, 'torch');
  state.inventory.full = true;
  state.inventory.free_slots = 0;
  assert.equal(survivalInterrupt(state, walk), null);
  assert.notEqual(planSurvival(state, goal).command?.args.target_id, 'meat');
  addItem(state, 'meat', { count: 1, max_stack: 20 });
  assert.equal(survivalInterrupt(state, walk)?.kind, 'loot', 'Stack capacity can accept loose meat even with no free slots.');
  drop.approach.reachable = false;
  assert.equal(survivalInterrupt(state, walk), null);
  assert.notEqual(planSurvival(state, goal).command?.args.target_id, 'meat');
  drop.approach.reachable = true;
  state.threats = [{ target_id: 'guard', prefab: 'pigguard', x: 4, z: 1, distance: 4.2 }];
  assert.notEqual(survivalInterrupt(state, walk)?.kind, 'loot');
  assert.notEqual(planSurvival(state, goal).command?.args.target_id, 'meat');
  state.threats = [];
  assert.equal(survivalInterrupt(state, { ...walk, combatTarget: 'spider' }), null);
  state.player.hunger.current = 12;
  const carrot = addItem(state, 'carrot', { can_eat: true, hunger_value: 12.5 });
  assert.equal(survivalInterrupt(state, walk)?.kind, 'food');
  assert.equal(planSurvival(state, goal).command.args.item_id, carrot.item_id);
  state.player.hunger.current = 90;
  state.world.phase = 'night';
  assert.equal(survivalInterrupt(state, walk)?.kind, 'light');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: torch.item_id } });
});

test('a tallbird blocked by water stays ineligible when the same ID also appears in threats; unattackable herd mates count', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  const goal = { type: 'hunt', product: 'meat', count: 2 };
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, x: 20, z: 0, distance: 20 };
  state.targets = [{ ...bird, approach: { reachable: false, reason: 'ocean' } }];
  state.threats = [bird];
  state.exploration_points = [{ x: -12, z: 0 }];
  assert.notEqual(planSurvival(state, goal).command?.verb, 'attack');
  state.targets = [{ ...bird, target_id: 'cow', prefab: 'beefalo', approach: { reachable: true } }];
  state.threats = [];
  state.mobs = [{ target_id: 'other-cow', prefab: 'beefalo', attackable: false, x: 23, z: 0, dead: false }];
  assert.notEqual(planSurvival(state, goal).command?.verb, 'attack');
  state.mobs = [];
  assert.equal(planSurvival(state, goal).command?.args.target_id, 'cow');
});

test('pigskin work builds the hammer and uses normal HAMMER then observed pickup', () => {
  const state = observation();
  addItem(state, 'torch');
  Object.assign(state.inventory.counts, { twigs: 8, cutgrass: 8, rocks: 3 });
  state.recipes.hammer = recipe('hammer', { twigs: 3, rocks: 3, cutgrass: 6 });
  state.targets = [{ target_id: 'pighead', prefab: 'pighead', products: ['pigskin', 'twigs'], action: 'HAMMER', required_tool: 'hammer',
    x: 2, z: 0, distance: 2, approach: { reachable: true, reason: 'clear' } }];
  const goal = { type: 'gather', product: 'pigskin', count: 1 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'hammer' } });
  const hammer = addItem(state, 'hammer');
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: hammer.item_id } });
  state.inventory.equipped.hands = hammer;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: 'pighead' } });
  state.targets = [{ target_id: 'skin', prefab: 'pigskin', product: 'pigskin', action: 'PICKUP', x: 2, z: 0, distance: 2 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'skin' } });
});

function pigskinLookout() {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'hammer', { location: 'equipped', equipped: 'hands' });
  const house = { target_id: 'first-sighting', prefab: 'pighouse', products: ['pigskin', 'boards', 'cutstone'],
    x: 28, z: 0, distance: 28, action: 'HAMMER', required_tool: 'hammer',
    approach: { reachable: false, reason: 'unrevealed', x: 26, z: 0 } };
  state.targets = [house];
  state.structures = [house];
  return { state, house, goal: { type: 'gather', product: 'pigskin', count: 2 } };
}

test('the first pig house reveals a safe scouting direction and only a fresh usable HAMMER target permits work', () => {
  const { state, house, goal } = pigskinLookout();
  const initial = planSurvival(state, goal, { sources: { pighouse: true } });
  assert.deepEqual(initial.command, { verb: 'move_to', args: { x: 12, z: 0 } },
    'The native probe verified 26u before fog; only the first short land segment becomes a scouting waypoint.');
  assert.equal(initial.return_target?.target_id, house.target_id);
  assert.equal(initial.exploration?.need, 'station:pighouse:28:0');
  state.player.x = 12;
  state.targets = [{ ...house, target_id: 'current-workable', distance: 16, approach: { reachable: true, reason: 'clear' } }];
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'work', args: { target_id: 'current-workable' } });
  state.targets = [looseDrop('pigskin', 14, 'actual-drop')];
  state.structures = [];
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'harvest', args: { target_id: 'actual-drop' } });
});

test('a pig-house harvest collects both pigskins before its closer boards and cut stone', () => {
  const { state, goal } = pigskinLookout();
  const firstSkin = looseDrop('pigskin', 4, 'house-skin-1');
  const secondSkin = looseDrop('pigskin', 5, 'house-skin-2');
  const boards = looseDrop('boards', 2, 'house-boards');
  const stone = looseDrop('cutstone', 3, 'house-stone');
  const unrelated = looseDrop('boards', 1, 'unrelated-boards');
  state.targets = [unrelated, boards, stone, firstSkin, secondSkin];
  state.structures = [];
  let memory = recordSurvivalResult(createSurvivalMemory(state, goal), {
    verb: 'work', status: 'succeeded', result: { action: 'HAMMER', drops: [boards, stone, secondSkin, firstSkin] },
  }, state);
  function harvest(drop, gained) {
    assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: drop.target_id } });
    addItem(state, drop.product, { count: gained });
    state.targets = state.targets.filter(target => target !== drop);
    memory = recordSurvivalResult(memory, { verb: 'harvest', status: 'succeeded',
      args: { target_id: drop.target_id }, result: { product: drop.product, gained } }, state);
  }
  harvest(firstSkin, 1);
  harvest(secondSkin, 1);
  harvest(boards, 1);
  harvest(stone, 1);
  assert.equal(planSurvival(state, goal, memory).status, 'succeeded');
});

test('food gathering gives a recently damaging merm site room, then can return after it expires', () => {
  const state = observation();
  state.world = { ...state.world, shard: 'surface', time: 0.4 };
  addItem(state, 'torch', { percent: 1 });
  const goal = { type: 'gather', product: 'carrot', count: 1 };
  const carrot = looseDrop('carrot', 32, 'east-carrot');
  state.targets = [carrot];
  const merm = { prefab: 'merm', target_id: 'merm', x: 31, z: 0, distance: 31,
    targeting_player: false, attacking: false, attackable: true };
  let navigation = observeNavigation(createNavigation(), state);
  const plan = () => planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command;
  assert.deepEqual(plan(), { verb: 'harvest', args: { target_id: carrot.target_id } });

  state.player = { ...state.player, x: 30, health: { current: 120, percent: 0.8 } };
  state.threats = [{ ...merm, distance: 1, targeting_player: true, attacking: true }];
  navigation = observeNavigation(navigation, state);
  state.player.x = 0;
  state.threats = [];
  navigation = observeNavigation(navigation, state);
  assert.notEqual(plan()?.args?.target_id, carrot.target_id, 'Do not retry the same work after observed damage');

  state.world.time = 0.74;
  navigation = observeNavigation(navigation, state);
  assert.deepEqual(plan(), { verb: 'harvest', args: { target_id: carrot.target_id } });
});

test('idle frogs leave a safe walk alone and a hop into the corridor causes a local detour', () => {
  const state = observation();
  state.world.shard = 'surface';
  addItem(state, 'torch', { percent: 1 });
  const waypoint = { x: 24, z: 0 };
  const flank = { x: 8, z: -6 };
  const frog = { prefab: 'frog', target_id: 'frog', x: 4, z: 6, targeting_player: false, attacking: false };
  state.threats = [frog];
  state.exploration_points = [flank];
  const goal = { type: 'travel', waypoints: [waypoint] };
  const memory = createSurvivalMemory(state, goal);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: waypoint });
  assert.equal(survivalInterrupt(state, { destination: waypoint, walking: true }), null);

  frog.z = 4.5;
  assert.equal(survivalInterrupt(state, { destination: waypoint, walking: true }).kind, 'detour');
  const detour = planSurvival(state, goal, memory);
  assert.deepEqual(detour.command, { verb: 'move_to', args: flank });
  assert.equal(detour.emergency_escape, undefined);
  Object.assign(state.player, flank);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'move_to', args: waypoint });
});

test('an idle resident permits the hammer swap and work, while an actual pursuit, strike, transformation or guard interrupts it', () => {
  const { state, house, goal } = pigskinLookout();
  house.x = house.distance = 18.31;
  house.approach = { reachable: true, reason: 'clear', x: house.x, z: 0 };
  const hammer = state.inventory.equipped.hands;
  delete hammer.equipped;
  hammer.location = 'inventory';
  const axe = addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  const resident = { target_id: 'resident', prefab: 'pigman', x: 19.89, z: 0, distance: 19.89,
    attackable: true, targeting_player: false, attacking: false, hazard: 'hostile_tag' };
  state.threats = [resident];
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'equip', args: { item_id: hammer.item_id } });
  state.inventory.equipped.hands = hammer;
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'work', args: { target_id: house.target_id } });
  assert.equal(survivalInterrupt(state, { destination: house }), null);
  // Closing to hammer range must not cause an unprovoked attack on the pig.
  state.player.x = 17;
  assert.equal(planSurvival(state, goal, { sources: { pighouse: true } }).command.verb, 'work');
  state.inventory.equipped.hands = axe;
  for (const pig of [{ ...resident, targeting_player: true }, { ...resident, attacking: true }]) {
    state.threats = [pig];
    assert.equal(survivalInterrupt(state, { destination: house })?.kind, 'route');
    assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'attack', args: { target_id: 'resident' } });
  }
  state.player.x = 0;
  for (const pig of [{ ...resident, werepig: true }, { ...resident, prefab: 'pigguard' }]) {
    state.threats = [pig];
    assert.equal(survivalInterrupt(state, { destination: house })?.kind, 'route');
    assert.notEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command?.verb, 'work');
  }
});

test('ordinary houses keep the backpack on; an observed event pig warrants protection and exact pack recovery', () => {
  const { state, house, goal } = pigskinLookout();
  house.x = 34;
  const pack = addItem(state, 'backpack', { location: 'equipped', equipped: 'body' });
  const suit = addItem(state, 'armorwood', { percent: 1 });
  const spear = addItem(state, 'spear');
  house.approach = { reachable: false, reason: 'water' };
  house.route_landing = { x: 32, z: 2 };
  const approach = planSurvival(state, goal, { sources: { pighouse: true } });
  assert.deepEqual(approach.command, { verb: 'move_to', args: { ...house.route_landing, native_route: true } });
  assert.equal(approach.park_backpack, undefined);
  house.approach = { reachable: true, reason: 'clear', x: 34, z: 0 };
  const normal = () => planSurvival(state, goal, { sources: { pighouse: true } });
  assert.deepEqual(normal().command, { verb: 'work', args: { target_id: house.target_id } });
  state.mobs = [{ prefab: 'pigman', target_id: 'resident', x: 34, z: 0, distance: 34 }];
  assert.deepEqual(normal().command, { verb: 'work', args: { target_id: house.target_id } });
  state.mobs[0].frankenpig = true;
  const protect = planSurvival(state, goal, { sources: { pighouse: true } });
  assert.deepEqual(protect.command, { verb: 'equip', args: { item_id: suit.item_id } });
  assert.equal(protect.park_backpack.target_id, pack.item_id);
  const memory = { sources: { pighouse: true }, parked_backpack: protect.park_backpack };
  state.inventory.equipped.body = suit;
  suit.location = 'equipped';
  suit.equipped = 'body';
  state.inventory.items = state.inventory.items.filter(t => t !== pack);
  state.inventory.counts.backpack = 0;
  state.inventory.free_slots = 3;
  const own = looseDrop('backpack', 0, pack.item_id);
  const other = looseDrop('backpack', 31, 'unrelated-bag');
  state.targets = [house, own, other];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'work', args: { target_id: house.target_id } });
  state.player.x = 33;
  state.structures = [];
  state.targets = [other, own, looseDrop('pigskin', 34, 'two-pigskin'), looseDrop('meat', 33, 'other-loot')];
  state.threats = [{ prefab: 'pigman', target_id: 'resident', x: 34, z: 0, distance: 1,
    hazard: 'attacking_player', targeting_player: true, attackable: true }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: spear.item_id } },
    'Defend in the suit before exposing Wilson to pick up a bag.');
  state.threats = [];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'two-pigskin' } });
  state.inventory.counts.pigskin = 2;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: pack.item_id } });
  state.inventory.equipped.body = pack;
  state.inventory.counts.backpack = 1;
  const done = planSurvival(state, goal, memory);
  assert.deepEqual(done.command, { verb: 'harvest', args: { target_id: 'other-loot' } });
  assert.equal(done.backpack_resolved, 'equipped');
});

test('helmet protects without a body swap; overflow hammer and suit are staged before risking the pack', () => {
  const { state, house, goal } = pigskinLookout();
  house.approach = { reachable: true, reason: 'clear' };
  state.mobs = [{ prefab: 'pigman', frankenpig: true, target_id: 'resident', x: 28, z: 0, distance: 28 }];
  addItem(state, 'backpack', { location: 'equipped', equipped: 'body' });
  const suit = addItem(state, 'armorwood', { location: 'backpack' });
  const helmet = addItem(state, 'footballhat', { location: 'backpack' });
  const hammer = state.inventory.equipped.hands;
  hammer.location = 'backpack';
  delete hammer.equipped;
  delete state.inventory.equipped.hands;
  const head = planSurvival(state, goal, { sources: { pighouse: true } });
  assert.deepEqual(head.command, { verb: 'equip', args: { item_id: helmet.item_id } });
  assert.equal(head.park_backpack, undefined);
  state.inventory.equipped.head = helmet;
  assert.equal(planSurvival(state, goal, { sources: { pighouse: true } }).command.args.item_id, hammer.item_id, 'Keep the backpack equipped with a proven helmet.');
  delete state.inventory.equipped.head;
  state.inventory.items = state.inventory.items.filter(i => i !== helmet);
  state.inventory.counts.footballhat = 0;
  state.inventory.main_free_slots = 2;
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'equip', args: { item_id: hammer.item_id } });
  hammer.location = 'equipped';
  state.inventory.equipped.hands = hammer;
  state.inventory.main_free_slots = 0;
  assert.equal(planSurvival(state, goal, { sources: { pighouse: true } }).status, 'blocked', 'Dropping the pack here would leave no ordinary slot to recover the suit.');
  state.inventory.main_free_slots = 1;
  assert.deepEqual(planSurvival(state, goal, { sources: { pighouse: true } }).command, { verb: 'equip', args: { item_id: suit.item_id } });
});

test('recover the parked bag before using the last ordinary slot for newly released pigskin', () => {
  const { state, goal } = pigskinLookout();
  addItem(state, 'armorwood', { location: 'equipped', equipped: 'body' });
  const parked = { target_id: 'my-pack', x: 0, z: 0, site: { x: 4, z: 0 } };
  state.structures = [];
  state.targets = [looseDrop('pigskin', 4), looseDrop('backpack', 0, 'my-pack')];
  state.inventory.free_slots = 1;
  assert.deepEqual(planSurvival(state, goal, { parked_backpack: parked }).command,
    { verb: 'harvest', args: { target_id: 'my-pack' } });
  state.targets = [looseDrop('pigskin', 4), looseDrop('backpack', 1, 'other-pack')];
  const absent = planSurvival(state, goal, { parked_backpack: parked });
  assert.equal(absent.backpack_resolved, 'missing_on_close_inspection');
  assert.deepEqual(absent.command, { verb: 'harvest', args: { target_id: 'pigskin' } });
});

test('a prior pig house sighting survives loss of its native ID and guides the pigskin task back along revealed land', () => {
  const { state, house, goal } = pigskinLookout();
  let navigation = observeNavigation(createNavigation(), state);
  state.targets = [];
  state.structures = [];
  for (let x = -4; x >= -80; x -= 4) {
    state.player.x = x;
    navigation = observeNavigation(navigation, state);
  }
  navigation = restoreNavigation(snapshotNavigation(navigation));
  navigation.resources = []; // The loose-resource cache no longer contains a HAMMER record.
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation, { sources: { pighouse: true } }));
  assert.equal(plan.command.verb, 'move_to');
  assert.ok(plan.command.args.x > state.player.x && plan.command.args.x <= 0);
  assert.match(plan.reason, /pighouse/);
  assert.notEqual(plan.return_target?.target_id, house.target_id);
});

test('water, guarded pig houses and exhausted inspections do not reactivate an unchanged hammer approach', () => {
  const { state, house, goal } = pigskinLookout();
  state.exploration_points = [{ x: -12, z: 0 }];
  const planWith = nav => planSurvival(state, goal, createSurvivalMemory(state, goal, nav, { sources: { pighouse: true } }));
  const assertNotPursued = plan => {
    assert.notEqual(plan.command?.verb, 'work');
    assert.notEqual(plan.return_target?.target_id, house.target_id);
    assert.ok(!plan.command?.args?.x || plan.command.args.x < 0);
  };
  house.approach.reason = 'water';
  assertNotPursued(planWith(observeNavigation(createNavigation(), state)));
  house.approach.reason = 'unrevealed';
  const navigation = observeNavigation(createNavigation(), state);
  assertNotPursued(planWith({ ...navigation, resources: [{ target_id: 'guard', prefab: 'pigguard', x: 28, z: 0,
    guard_site: { x: 28, z: 0 } }] }));
  const inspected = [{ x: 8, z: 0 }, { x: 20, z: 0 }, { x: 32, z: 0 }].map((p, i) => ({
    ...p, need: 'station:pighouse:28:0', sector: i + ':0', visits: 1 }));
  assertNotPursued(planWith({ ...navigation, searched: inspected }));
  house.approach = { reachable: true, reason: 'clear' };
  assert.equal(planWith({ ...navigation, searched: inspected }).command.verb, 'work',
    'A new positive native approach supersedes the completed inspection budget.');
});

test('a visible rare worksite behind a pond is approached from a different witnessed angle', () => {
  for (const reason of ['water', 'blocked', 'collider']) {
    const state = observation();
    addItem(state, 'torch');
    addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
    const tree = { target_id: 'blocked-tree', prefab: 'livingtree', action: 'CHOP', required_tool: 'axe',
      products: ['livinglog'], x: 24, z: 0, distance: 24, approach: { reachable: false, reason } };
    state.targets = [tree];
    state.structures = [tree];
    // Even a cheaper straight lookout on our bank cannot reveal another angle.
    state.exploration_points = [{ x: 12, z: 0 }, { x: 0, z: 12 }];
    state.obstacles = [{ target_id: 'pond', x: 16, z: 0, clearance: 2.5 }];
    const goal = { type: 'gather', product: 'livinglog', count: 3 };
    const flank = planSurvival(state, goal);
    assert.deepEqual(flank.command, { verb: 'move_to', args: { x: 0, z: 12 } });
    assert.equal(flank.return_target.target_id, tree.target_id);
    let memory = createSurvivalMemory(state, goal);
    const sameBank = { ...state, player: { ...state.player, z: 12 } };
    const landing = { ...flank.command, work_landmark: flank.work_landmark, status: 'succeeded' };
    memory = recordSurvivalResult(memory, landing, sameBank);
    memory = recordSurvivalResult(memory, landing, sameBank);
    assert.notEqual(planSurvival(state, goal, memory).return_target?.target_id, tree.target_id,
      'A second completed visit to the same bank must end that lookout cycle.');
    state.player.z = 12;
    state.targets = [{ ...tree, target_id: 'tree-after-approach', approach: { reachable: true } }];
    const work = planSurvival(state, goal);
    assert.equal(work.command.verb, 'work');
    assert.equal(work.command.args.target_id, 'tree-after-approach');
  }
});

test('work uses the most worn usable tool, resumes a partially worked rock, and replaces the last broken tool', () => {
  const state = observation();
  addItem(state, 'torch');
  const worn = addItem(state, 'pickaxe', { percent: 0.02, location: 'equipped', equipped: 'hands' });
  Object.assign(state.inventory.counts, { twigs: 8, flint: 2 });
  state.targets = [{ target_id: 'rock', prefab: 'rock1', products: ['rocks'], action: 'MINE', x: 1, z: 0, distance: 1 }];
  const goal = { type: 'gather', product: 'rocks', count: 1 };
  const mine = { verb: 'work', args: { target_id: 'rock' } };
  assert.deepEqual(planSurvival(state, goal).command, mine);
  const fresh = addItem(state, 'pickaxe', { percent: 1 });
  state.inventory.equipped.hands = fresh;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: worn.item_id } });
  state.inventory.items = state.inventory.items.filter(item => item !== worn);
  state.inventory.counts.pickaxe = 1;
  const memory = recordSurvivalResult(createSurvivalMemory(state, goal), { ...mine, status: 'failed',
    error: 'Work tool broke or was unequipped; controls released' }, state);
  assert.deepEqual(planSurvival(state, goal, memory).command, mine);
  state.inventory.items = state.inventory.items.filter(item => item !== fresh);
  state.inventory.counts.pickaxe = 0;
  delete state.inventory.equipped.hands;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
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
  state.structures = [{ target_id: 'lab', prefab: 'researchlab', x: 10, z: 0, approach: { reachable: true, x: 8, z: 0 } }];
  const goal = { type: 'craft', recipe: 'alchemy_engine' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: 8, z: 0 } });
  state.player.x = 8;
  state.recipes.researchlab2.needs_prototyper = false;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'boards' } });
  Object.assign(state.inventory.counts, { boards: 4, cutstone: 2, transistor: 2 });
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
  addItem(state, 'backpack', { location: 'equipped', equipped: 'body' });
  addItem(state, 'armorwood', { percent: 1 });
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

test('urgent surface provisioning uses a close butterfly before searching the frontier', () => {
  const state = observation();
  state.player.hunger.current = 5;
  addItem(state, 'torch');
  addItem(state, 'hambat', { location: 'equipped', equipped: 'hands' });
  state.exploration_points = [{ x: 12, z: 0 }];
  const butterfly = { target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 4, z: 0, distance: 4 };
  state.targets = [butterfly];
  const goal = { type: 'provision', hunger: 200 };
  const hunt = planSurvival(state, goal);
  assert.deepEqual(hunt.command, { verb: 'attack', args: { target_id: 'butterfly', short_hunt: true } });
  assert.equal(hunt.safety, 'food');
  assert.equal(planSurvival(state, goal, { butterfly_hunts: 2 }).command.verb, 'move_to');

  state.targets.push({ target_id: 'seeds', prefab: 'seeds', product: 'seeds', action: 'PICKUP', x: 6, z: 0, distance: 6 });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'seeds' } });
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
  assert.deepEqual(plan.preparing_workspace, { x: 1, z: 0 });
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

test('a flint outing recovers the exact tossed torch before leaving and keeps the axe stowed at night', () => {
  const state = nightTorchTravel();
  addItem(state, 'axe');
  addItem(state, 'carrot', { count: 8, hunger_value: 12.5, can_eat: true });
  state.inventory.counts.twigs = 10;
  state.targets = [{ target_id: 'tree', prefab: 'deciduoustree', products: ['log'], action: 'CHOP',
    required_tool: 'axe', x: 1, z: 0, distance: 1, approach: { reachable: true } }];
  const goal = { type: 'craft', recipe: 'pickaxe' };
  const memory = { ...createSurvivalMemory(state, goal), pending_crafts: [{ recipe: 'researchlab', count: 1 }] };
  assert.equal(planSurvival(state, goal, memory).command.verb, 'move_to');
  state.targets.push({ target_id: 'tossed', prefab: 'torch', product: 'torch', action: 'PICKUP',
    x: 1, z: 1, distance: Math.SQRT2, approach: { reachable: true } });
  memory.placed_lights = [{ target_id: 'tossed', x: 1, z: 1, prefab: 'torch' }];
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'harvest', args: { target_id: 'tossed' } });
});

test('a food deficit exits witnessed rocky ground while a gold deficit favors its rocky frontier', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  const origin = { ...state, terrain: { x: 0, z: 0, terrain_class: 'grassland' }, fog_frontiers: [{ x: 0, z: 20, terrain_class: 'grassland', road: true }] };
  let navigation = observeNavigation(createNavigation(), origin);
  for (let x = 4; x <= 20; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 20;
  state.terrain = { x: 20, z: 0, terrain_class: 'rocky' };
  state.exploration_points = [{ x: 32, z: 0, terrain_class: 'rocky' }];
  state.fog_frontiers = [{ x: 40, z: 0, approach_x: 32, approach_z: 0, terrain_class: 'rocky' }];
  navigation = observeNavigation(navigation, state);
  state.player.hunger.current = 50;
  const food = planSurvival(state, { type: 'gather', product: 'goldnugget', count: 1 }, createSurvivalMemory(state, undefined, navigation));
  assert.deepEqual(food.command.args, { x: 16, z: 0 }, 'Food search returns toward the witnessed grassland exit.');
  assert.equal(food.exploration.need, 'food');
  state.player.hunger.current = 150;
  const goldPlan = planSurvival(state, { type: 'gather', product: 'goldnugget', count: 1 }, createSurvivalMemory(state, undefined, navigation));
  assert.deepEqual(goldPlan.command.args, { x: 32, z: 0 });
  assert.equal(goldPlan.exploration.need, 'goldnugget');
  assert.equal(goldPlan.exploration.destination.x, 40, 'The safe short approach is distinct from the real fog boundary.');
});

test('new survival tasks cannot reset a locally exhausted need search', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  let navigation = observeNavigation(createNavigation(), { ...state, fog_frontiers: [{ x: 0, z: 20 }] });
  for (let x = 4; x <= 60; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 60;
  state.exploration_points = [{ x: 72, z: 0, terrain_class: 'rocky' }];
  navigation.searched = [{ need: 'goldnugget', sector: '3:0', x: 48, z: 0, visits: 3 }];
  const first = createSurvivalMemory(state, undefined, navigation);
  const restarted = createSurvivalMemory(state, undefined, navigation);
  for (const memory of [first, restarted]) {
    const plan = planSurvival(state, { type: 'gather', product: 'goldnugget', count: 1 }, memory);
    assert.deepEqual(plan.command.args, { x: 56, z: 0 });
    assert.equal(plan.exploration.returning, true);
  }
  navigation.frontiers = [];
  assert.equal(planSurvival(state, { type: 'gather', product: 'goldnugget', count: 1 }, restarted).status, 'blocked');
});

test('a committed search survives a food detour and resumes its chosen need direction', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  state.exploration_points = [{ x: 12, z: 0, terrain_class: 'rocky' }, { x: 0, z: 12, terrain_class: 'grassland' }];
  let navigation = observeNavigation(createNavigation(), state);
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  const goldPlan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  navigation = commitNavigationPlan(navigation, goldPlan);
  assert.deepEqual(goldPlan.command.args, { x: 12, z: 0 });
  state.player.hunger.current = 50;
  const foodPlan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  navigation = commitNavigationPlan(navigation, foodPlan);
  assert.deepEqual(foodPlan.command.args, { x: 0, z: 12 });
  assert.equal(navigation.destinations.length, 2);
  state.player.hunger.current = 150;
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command.args, { x: 12, z: 0 });
});

test('remembered hammer sources and meat animals are lookouts requiring fresh native target IDs', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  const hammer = addItem(state, 'hammer', { equipped: 'hands', percent: 1 });
  state.player.hunger.current = 150;
  const head = { target_id: 'old-pig-head', prefab: 'pighead', action: 'HAMMER', required_tool: 'hammer',
    products: ['pigskin'], x: -20, z: 0 , approach: { reachable: true, reason: 'clear' } };
  const bird = { target_id: 'old-bird', prefab: 'tallbird', attackable: true, x: -22, z: 0, distance: 22 , approach: { reachable: true, reason: 'clear' } };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [head], threats: [bird] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 40;
  navigation = restoreNavigation(snapshotNavigation(navigation));
  for (const product of ['pigskin', 'meat']) {
    const plan = planSurvival(state, { type: 'gather', product, count: 1 }, createSurvivalMemory(state, undefined, navigation));
    assert.equal(plan.command.verb, 'move_to');
    assert.deepEqual(plan.command.args, { x: 36, z: 0 });
    assert.ok(!JSON.stringify(plan.command).includes('old-'));
  }
  state.player.x = 0;
  state.targets = [{ ...head, target_id: 'fresh-pig-head' }];
  navigation = observeNavigation(navigation, state);
  const fresh = planSurvival(state, { type: 'gather', product: 'pigskin', count: 1 }, createSurvivalMemory(state, undefined, navigation));
  assert.equal(hammer.item_id, state.inventory.equipped.hands.item_id);
  assert.deepEqual(fresh.command, { verb: 'work', args: { target_id: 'fresh-pig-head' } });
});

test('exhausted rocky food search returns to a witnessed grassland lookout without repeating an empty inspection', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 50;
  let navigation = observeNavigation(createNavigation(), { ...state, terrain: { x: 0, z: 0, terrain_class: 'grassland' } });
  for (let x = 4; x <= 80; x += 4) navigation = observeNavigation(navigation,
    { ...state, player: { ...state.player, x }, terrain: { x, z: 0, terrain_class: 'rocky' } });
  navigation.searched = [{ need: 'food', sector: '5:0', x: 80, z: 0, visits: 3 }];
  state.player.x = 80;
  state.exploration_points = [{ x: 92, z: 0, terrain_class: 'rocky' }];
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  let plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command.args, { x: 76, z: 0 });
  assert.equal(plan.exploration.destination.kind, 'terrain');
  assert.equal(plan.exploration.destination.x, 0);
  navigation = commitNavigationPlan(navigation, plan);
  state.player.x = 0;
  navigation = observeNavigation(navigation, { ...state, terrain: { x: 0, z: 0, terrain_class: 'grassland' } });
  assert.ok(navigation.searched.some(entry => entry.need === 'food' && entry.sector === '0:0'));
  assert.deepEqual(navigation.destinations, [], 'Fresh empty lookout inspection retires the commitment.');
  state.player.x = 80;
  plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.equal(plan.status, 'blocked', 'The same empty grassland lookout cannot cause another 80u return.');
});

test('moving fog boundaries rebase the committed forward search instead of returning to its old observer', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  const old = { x: 331.23876335311, z: 255.43261601241, approach_x: 331.23876335311, approach_z: 255.43261601241,
    heading_x: 0.92387953251129, heading_z: -0.38268343236509, unknown_x: 333.08652241813, unknown_z: 254.66724914768 };
  const fresh = { x: 346.82852172852, z: 256.02828979492, approach_x: 346.82852172852, approach_z: 256.02828979492,
    heading_x: 1, heading_z: 0, unknown_x: 348.82852172852, unknown_z: 256.02828979492 };
  state.player = { ...state.player, x: 307.21789550781, z: 265.38238525391 };
  state.fog_frontiers = [old];
  let navigation = observeNavigation(createNavigation(), state);
  let plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  navigation = commitNavigationPlan(navigation, plan);
  for (const [x, z] of [[311.03790283203, 262.30477905273], [314.73620605469, 259.32528686523],
    [318.82852172852, 256.02828979492]]) {
    state.player = { ...state.player, x, z };
    state.fog_frontiers = x > 318 ? [fresh] : [old];
    navigation = observeNavigation(navigation, state);
  }
  assert.ok(!navigation.frontiers.some(candidate => Math.hypot(candidate.x - old.x, candidate.z - old.z) < 3),
    'A fresh forward sector supersedes the old local boundary even without an exact unknown-point sample.');
  assert.equal(navigation.destinations[0].x, fresh.x);
  plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command.args, { x: fresh.approach_x, z: fresh.approach_z });
  assert.equal(plan.exploration.returning, false);
  navigation = commitNavigationPlan(navigation, plan);
  state.player = { ...state.player, x: state.player.x + 4 };
  state.fog_frontiers = [{ ...fresh, x: fresh.x + 4, approach_x: fresh.approach_x + 4, unknown_x: fresh.unknown_x + 4 }];
  navigation = observeNavigation(navigation, state);
  plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command.args, { x: fresh.approach_x + 4, z: fresh.approach_z });
  assert.equal(navigation.edges.length, 4, 'Only the four actual short walked segments enter the graph.');
  assert.ok(navigation.nodes.every(node => node.x <= state.player.x), 'Rebased fog coordinates never become walked nodes.');
});

test('coastal grass beyond a known water gap prompts land exploration and fresh opposite-side reacquisition', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player = { ...state.player, x: 360.50003051758, z: 294.75451660156 };
  state.player.hunger.current = 150;
  const positions = [[373.9700012207, 294.98001098633], [370.25, 282.41000366211],
    [393.82998657227, 290.42999267578], [394.32000732422, 297.4700012207], [389.0299987793, 313.54000854492]];
  state.targets = positions.map(([x, z], index) => ({ target_id: `grass-${index}`, prefab: 'grass', action: 'PICK',
    product: 'cutgrass', x, z, distance: Math.hypot(x - state.player.x, z - state.player.z),
    approach: { reachable: false, reason: 'water', x: 364, z: 295 } }));
  state.exploration_points = [{ x: 348.50003051758, z: 294.75451660156, passable: true, terrain_class: 'grassland' }];
  let navigation = observeNavigation(createNavigation(), state);
  const goal = { type: 'gather', product: 'cutgrass', count: 20 };
  let plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 348.50003051758, z: 294.75451660156 } });
  assert.equal(navigation.resources.length, 5, 'The resource locations remain ordinary map hints.');
  assert.ok(navigation.resources.every(target => target.approach_reachable === false));
  state.player = { ...state.player, x: 380, z: 295 };
  state.targets = [{ ...state.targets[0], target_id: 'fresh-opposite-shore-grass', distance: 6,
    approach: { reachable: true, reason: 'clear', x: positions[0][0], z: positions[0][1] } }];
  navigation = observeNavigation(navigation, state);
  plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'harvest', args: { target_id: 'fresh-opposite-shore-grass' } });
});

test('food and useful work selection skip fresh resource approaches blocked by land or visibility', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 50;
  state.targets = [
    { target_id: 'water-berries', prefab: 'berrybush', action: 'PICK', product: 'berries', x: 8, z: 0, distance: 8,
      approach: { reachable: false, reason: 'water', x: 4, z: 0 } },
    { target_id: 'land-carrot', prefab: 'carrot_planted', action: 'PICK', product: 'carrot', x: 0, z: 10, distance: 10,
      approach: { reachable: true, reason: 'clear', x: 0, z: 10 } },
  ];
  const goal = { type: 'gather', product: 'rocks', count: 20 };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'land-carrot' } });
  state.player.hunger.current = 150;
  state.targets = [{ target_id: 'unreachable-boulder', prefab: 'rock1', action: 'MINE', products: ['rocks'], x: 12, z: 0,
    distance: 12, approach: { reachable: false, reason: 'unrevealed', x: 4, z: 0 } }];
  state.exploration_points = [{ x: 0, z: 12 }];
  const plan = planSurvival(state, goal);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 0, z: 12 } });
});

test('a blocked fresh resource approach can return over walked land to its earlier usable lookout', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  const source = { target_id: 'original-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass',
    x: 12, z: 0, distance: 12, approach: { reachable: true, reason: 'clear', x: 12, z: 0 } };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [source] });
  for (const [x, z] of [[0, 4], [0, 8], [4, 8], [8, 8], [12, 8], [16, 8], [16, 4], [16, 0]]) {
    navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x, z },
      targets: [{ ...source, approach: { reachable: false, reason: 'water', x, z } }] });
  }
  state.player = { ...state.player, x: 16, z: 0 };
  state.targets = [{ ...source, target_id: 'original-grass', distance: 4,
    approach: { reachable: false, reason: 'water', x: 15, z: 0 } }];
  navigation = observeNavigation(navigation, state);
  const goal = { type: 'gather', product: 'cutgrass', count: 20 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 16, z: 4 } }, 'Return along the U-shaped walked path, without issuing harvest across the gap.');
  assert.equal(plan.return_target.target_id, 'original-grass');
  state.player = { ...state.player, x: 0, z: 0 };
  state.targets = [source];
  navigation = observeNavigation(navigation, state);
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command,
    { verb: 'harvest', args: { target_id: 'original-grass' } }, 'The same native GUID becomes actionable only after a fresh clear approach.');
});

test('unverified resource sightings stay in memory without being treated as usable return lookouts', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  const source = { target_id: 'unverified-grass', prefab: 'grass', action: 'PICK', product: 'cutgrass', x: -20, z: 0 };
  let navigation = observeNavigation(createNavigation(), { ...state, targets: [source] });
  for (let x = 4; x <= 40; x += 4) navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x } });
  state.player.x = 40;
  state.exploration_points = [{ x: 52, z: 0 }];
  const goal = { type: 'gather', product: 'cutgrass', count: 20 };
  assert.equal(navigation.resources.length, 1);
  assert.equal(navigation.resources[0].approach_reachable, undefined);
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command,
    { verb: 'move_to', args: { x: 52, z: 0 } });
  navigation.resources[0].approach_reachable = true;
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command,
    { verb: 'move_to', args: { x: 36, z: 0 } }, 'Only a previously verified usable lookout can draw the return.');
});

test('saved inland endpoint can return to a grassland lookout for cutgrass without a fog cue', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player = { ...state.player, x: 348.05212402344, z: 274.64123535156 };
  state.player.hunger.current = 150;
  const positions = [
    [111, 342.83334350586, 284.64981079102], [112, 347.21963500977, 286.49179077148],
    [113, 351.27584838867, 288.20108032227], [114, 355.39196777344, 286.9446105957],
    [115, 356.5, 283.04531860352], [164, 354.58706665039, 279.23968505859], [165, 350.66116333008, 276.35433959961],
  ];
  const navigation = { ...createNavigation(), next_id: 166,
    nodes: positions.map(([id, x, z]) => ({ id, x, z, terrain_class: 'grassland' })),
    edges: positions.slice(1).map(([id], index) => ({ a: positions[index][0], b: id, key: `${positions[index][0]}:${id}` })),
    searched: [{ need: 'cutgrass', sector: '22:18', x: 360, z: 294, visits: 3 }] };
  const goal = { type: 'gather', product: 'cutgrass', count: 20 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 350.66116333008, z: 276.35433959961 } });
  assert.equal(plan.exploration.destination.anchor, 111);
  assert.equal(plan.exploration.returning, true);
  assert.equal(navigation.edges.length, 6);
});

test('a held optional frontier beside a frog group yields to a clear fresh fog direction', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  state.player.hunger.current = 150;
  state.threats = Array.from({ length: 8 }, (_, index) => ({ target_id: `frog-${index}`, prefab: 'frog', attackable: true,
    x: 15 + index % 3, z: Math.floor(index / 3), distance: Math.hypot(15 + index % 3, Math.floor(index / 3)) }));
  state.fog_frontiers = [{ x: 30, z: 0, approach_x: 30, approach_z: 0, terrain_class: 'rocky' },
    { x: -24, z: 0, approach_x: -24, approach_z: 0, terrain_class: 'grassland' }];
  let navigation = observeNavigation(createNavigation(), state);
  navigation.destinations = [{ need: 'goldnugget', kind: 'frontier', x: 30, z: 0, anchor: 1 }];
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -24, z: 0 } });
  assert.equal(plan.combat_target, undefined);
  navigation = commitNavigationPlan(navigation, plan);
  assert.deepEqual(navigation.destinations.find(entry => entry.need === 'goldnugget'),
    { need: 'goldnugget', kind: 'frontier', x: -24, z: 0, anchor: 1 });
  assert.deepEqual(navigation.blocked, []);
});

test('a threatened optional return waypoint cannot beat an alternative clear frontier by escalating to combat', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  state.player.hunger.current = 150;
  state.threats = [{ target_id: 'frog', prefab: 'frog', attackable: true, x: 12, z: 0, distance: 12 }];
  state.fog_frontiers = [{ x: 0, z: 24, approach_x: 0, approach_z: 24 }];
  const navigation = { ...createNavigation(), next_id: 4, last: 3,
    nodes: [{ id: 1, x: 8, z: 0 }, { id: 2, x: 4, z: 0 }, { id: 3, x: 0, z: 0 }],
    edges: [{ key: '1:2', a: 1, b: 2 }, { key: '2:3', a: 2, b: 3 }],
    frontiers: [{ x: 0, z: 24, anchor: 3 }],
    destinations: [{ need: 'goldnugget', kind: 'terrain', x: 8, z: 0, anchor: 1 }] };
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command,
    { verb: 'move_to', args: { x: 0, z: 24 } });
});

test('an actual required resource blocker still permits purposeful combat', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  state.player.hunger.current = 150;
  state.targets = [{ target_id: 'needed-flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 30, z: 0, distance: 30,
    approach: { reachable: true, reason: 'clear' } }];
  state.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, x: 15, z: 0, distance: 15 }];
  state.fog_frontiers = [{ x: 0, z: 24, approach_x: 0, approach_z: 24 }];
  const plan = planSurvival(state, { type: 'gather', product: 'flint', count: 1 });
  assert.deepEqual(plan.command, { verb: 'attack', args: { target_id: 'spider' } });
  assert.equal(plan.combat_target, 'spider');
});

test('an unsupported nearby coastal frontier cannot cause a return to its old observer', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player = { ...state.player, x: 541.084, z: 322.200 };
  state.player.hunger.current = 150;
  state.map_samples = [{ x: 538.51623535156, z: 339.26351928711, passable: true, terrain_class: 'forest' },
    { x: 538.51623535156, z: 341.26351928711, passable: false, terrain_class: 'water' }];
  state.fog_frontiers = [{ x: 538.51623535156, z: 293.26351928711, approach_x: 538.51623535156, approach_z: 295.26351928711 },
    { x: 559.72943878716, z: 302.05031585151, approach_x: 558.31522522479, approach_z: 303.46452941389 }];
  const old = { x: 538.617, z: 340.060, anchor: 1 };
  const navigation = { ...createNavigation(), next_id: 3, last: 2,
    nodes: [{ id: 1, x: 536.769, z: 323.987 }, { id: 2, x: state.player.x, z: state.player.z }],
    edges: [{ key: '1:2', a: 1, b: 2 }], frontiers: [old, ...state.fog_frontiers.map(point => ({ ...point, anchor: 2 }))],
    destinations: [{ ...old, need: 'goldnugget', kind: 'frontier' }] };
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.equal(plan.command.verb, 'move_to');
  assert.ok(plan.command.args.z < state.player.z, 'Fresh southward fog replaces the unsupported northward local hint.');
  assert.equal(plan.exploration.returning, false);
  state.fog_frontiers = [];
  navigation.frontiers = [old];
  assert.equal(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).status, 'blocked',
    'No local fresh fog means skip the old hint, without inventing revealed coverage or returning to its observer.');
  assert.deepEqual(navigation.searched, []);
});

test('a remote frontier still returns along witnessed ground beyond the local survey radius', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  const navigation = { ...createNavigation(), next_id: 6, last: 5,
    nodes: [16, 12, 8, 4, 0].map((x, index) => ({ id: index + 1, x, z: 0 })),
    edges: [1, 2, 3, 4].map(id => ({ key: `${id}:${id + 1}`, a: id, b: id + 1 })),
    frontiers: [{ x: 61.45, z: 0, anchor: 1 }] };
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 4, z: 0 } });
  assert.equal(plan.exploration.returning, true);
});

test('active Wilson gold transmutation chains nitre gathering and mining into native crafting', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  Object.assign(state.inventory.counts, { cutgrass: 12, twigs: 12, flint: 2, log: 4, rocks: 4 });
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { supported: true, technology: {}, can_build: false });
  state.targets = [{ target_id: 'loose-nitre', prefab: 'nitre', product: 'nitre', action: 'PICKUP', distance: 2, x: 2, z: 0 }];
  const goal = { type: 'science_and_backpack' };
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'pickaxe' } });
  const pickaxe = addItem(state, 'pickaxe');
  state.inventory.counts.flint = 0;
  state.inventory.counts.twigs -= 2;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'loose-nitre' } });
  state.inventory.counts.nitre = 1;
  state.targets = [{ target_id: 'nitre-rock', prefab: 'rock1', products: ['rocks', 'flint', 'nitre'], action: 'MINE',
    required_tool: 'pickaxe', distance: 5, x: 5, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: pickaxe.item_id } });
  state.inventory.equipped.hands = pickaxe;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: 'nitre-rock' } });
  state.targets = [{ target_id: 'nitre-drop', prefab: 'nitre', product: 'nitre', action: 'PICKUP', distance: 5, x: 5, z: 0 }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'nitre-drop' } });
  state.inventory.counts.nitre = 3;
  state.targets = [];
  state.recipes.transmute_goldnugget.can_build = true;
  const craft = { verb: 'craft', args: { recipe: 'transmute_goldnugget' } };
  assert.deepEqual(planSurvival(state, goal).command, craft);
  assert.deepEqual(planSurvival(state, goal).command, craft, 'A submitted craft is not observed gold output.');
  state.inventory.counts.nitre = 0;
  state.inventory.counts.goldnugget = 1;
  state.recipes.transmute_goldnugget.can_build = false;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'researchlab', x: 2, z: 0 } });
});

test('direct gold pickups and gold-bearing rocks retain priority over transmutation inputs', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'pickaxe', { equipped: 'hands', location: 'equipped' });
  state.player.hunger.current = 150;
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { supported: true, technology: {}, can_build: false });
  const nitre = { target_id: 'nitre', prefab: 'nitre', product: 'nitre', action: 'PICKUP', distance: 1, x: 1, z: 0 };
  const rock = { target_id: 'gold-rock', prefab: 'rock2', products: ['rocks', 'flint', 'goldnugget'], action: 'MINE',
    required_tool: 'pickaxe', distance: 5, x: 5, z: 0 };
  const gold = { target_id: 'gold', prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP', distance: 3, x: 3, z: 0 };
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  state.targets = [nitre, gold, rock];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'gold' } });
  state.targets = [nitre, rock];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: 'gold-rock' } });
  delete state.recipes.transmute_goldnugget;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'work', args: { target_id: 'gold-rock' } }, 'Inactive skill omission preserves normal mining.');
  state.targets = [];
  state.inventory.counts.nitre = 3;
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { supported: true, technology: {} });
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'craft', args: { recipe: 'transmute_goldnugget' } });
});

test('active transmutation adds nitre to opportunistic science shopping before its immediate prerequisite', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player.hunger.current = 150;
  Object.assign(state.inventory.counts, { cutgrass: 12, twigs: 12, rocks: 4, flint: 0 });
  state.recipes.researchlab.ingredients = [ { prefab: 'log', amount: 4 }, { prefab: 'rocks', amount: 4 }, { prefab: 'goldnugget', amount: 1 } ];
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { supported: true, technology: {}, can_build: false });
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', products: ['log'], action: 'CHOP', required_tool: 'axe', distance: 20, x: 20, z: 0 },
    { target_id: 'nitre', prefab: 'nitre', product: 'nitre', action: 'PICKUP', distance: 2, x: 2, z: 0 }];
  state.exploration_points = [{ x: 12, z: 0 }];
  const goal = { type: 'science_and_backpack' };
  const active = planSurvival(state, goal);
  assert.deepEqual(active.command, { verb: 'harvest', args: { target_id: 'nitre' } });
  assert.equal(active.opportunistic, true);
  delete state.recipes.transmute_goldnugget;
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'move_to', args: { x: 12, z: 0 } }, 'Inactive skill does not create a nitre shopping requirement.');
});

test('Wilson can finish a rock shortage with spare flint before setting out on another search', () => {
  const state = observation(), goal = {type: 'gather', product: 'rocks', count: 12};
  addItem(state, 'torch', {percent: 1});
  addItem(state, 'pickaxe', {percent: 0.73});
  Object.assign(state.inventory.counts, {rocks: 11, flint: 11});
  state.recipes.transmute_rocks = recipe('rocks', {flint: 2});
  assert.deepEqual(planSurvival(state, goal).command, {verb:'craft', args:{recipe:'transmute_rocks'}});
  state.inventory.items = state.inventory.items.filter(i => i.prefab !== 'pickaxe');
  Object.assign(state.inventory.counts, {pickaxe: 0, flint: 2});
  assert.notEqual(planSurvival(state, goal).command?.args.recipe, 'transmute_rocks');
});

test('a nonattacking unsupported food-route creature yields to clear alternate food exploration', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  state.player = { ...state.player, x: 493.993, z: 341.705 };
  state.player.hunger.current = 50;
  state.threats = [{ target_id: 'otter', prefab: 'otter', attackable: false, x: 482.9, z: 348, distance: 12.7 }];
  const food = { target_id: 'food', prefab: 'carrot_planted', product: 'carrot', action: 'PICK', x: 475, z: 350, distance: 21 };
  state.targets = [food];
  state.fog_frontiers = [{ x: 512, z: 320, approach_x: 512, approach_z: 320 }];
  let navigation = observeNavigation(createNavigation(), state);
  const goal = { type: 'gather', product: 'goldnugget', count: 1 };
  let plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 512, z: 320 } });
  assert.equal(plan.safety, 'food');
  state.targets = [];
  navigation = { ...createNavigation(), next_id: 4, last: 3,
    nodes: [{ id: 1, x: 485.5, z: 347 }, { id: 2, x: 489.5, z: 344.5 }, { id: 3, x: state.player.x, z: state.player.z }],
    edges: [{ key: '1:2', a: 1, b: 2 }, { key: '2:3', a: 2, b: 3 }],
    resources: [{ ...food, products: ['carrot'], anchor: 1, approach_reachable: true }],
    frontiers: [{ ...state.fog_frontiers[0], anchor: 3 }] };
  plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: 512, z: 320 } }, 'A blocked remembered food return also yields to the clear observed alternative.');
  state.threats[0].targeting_player = true;
  assert.equal(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).status, 'blocked', 'An active unsupported attacker remains a real blocker.');
  state.threats[0].targeting_player = false;
  state.fog_frontiers = [];
  navigation.frontiers = [];
  assert.equal(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).status, 'blocked', 'No alternate route is still a genuine no-path failure.');
  state.targets = [food];
  state.threats = [{ ...state.threats[0], target_id: 'spider', prefab: 'spider', attackable: true }];
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'attack', args: { target_id: 'spider' } }, 'Purposeful manageable-mob food clearing is preserved.');
});

test('passive frogs never justify resource clearing and distant observed frogs cannot lure a return', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'axe', { equipped: 'hands', location: 'equipped' });
  state.player.hunger.current = 150;
  state.targets = [{ target_id: 'flint', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 30, z: 0, distance: 30 }];
  state.fog_frontiers = [{ x: -24, z: 0, approach_x: -24, approach_z: 0 }];
  state.threats = [{ target_id: 'frog', prefab: 'frog', attackable: true, targeting_player: false, x: 35, z: 0, distance: 35 }];
  const goal = { type: 'gather', product: 'flint', count: 1 };
  const navigation = observeNavigation(createNavigation(), state);
  const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -24, z: 0 } });
  assert.equal(plan.combat_target, undefined);
  assert.deepEqual(navigation.blocked, []);
  state.threats[0].x = 15;
  state.threats[0].distance = 15;
  assert.deepEqual(planSurvival(state, goal, createSurvivalMemory(state, goal, navigation)).command,
    { verb: 'move_to', args: { x: -24, z: 0 } });
});

test('six planning steps route around an unseen remembered pigguard area without erasing witnessed edges', () => {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  state.player = { ...state.player, x: -40, z: 0 };
  state.player.hunger.current = 150;
  const direct = Array.from({ length: 11 }, (_, index) => ({ id: index + 1, x: -40 + index * 8, z: 0 }));
  const around = [];
  for (let z = 8; z <= 40; z += 8) around.push({ x: -40, z });
  for (let x = -32; x <= 40; x += 8) around.push({ x, z: 40 });
  for (let z = 32; z >= 8; z -= 8) around.push({ x: 40, z });
  const nodes = [...direct, ...around.map((point, index) => ({ ...point, id: 12 + index }))];
  const path = [1, ...around.map((_, index) => 12 + index), 11];
  const edge = (a, b) => ({ a, b, key: [a, b].sort((x, y) => x - y).join(':') });
  const edges = [...direct.slice(1).map((point, index) => edge(index + 1, point.id)),
    ...path.slice(1).map((id, index) => edge(path[index], id))];
  const navigation = { ...createNavigation(), nodes, edges, next_id: nodes.length + 1, resources: [
    { target_id: 'guard-site', prefab: 'pigguard', action: 'OBSERVE', products: [], x: 0, z: 0, guard_site: { x: 0, z: 0 }, anchor: 1 },
    { target_id: 'last-seen-grass', prefab: 'grass', action: 'PICK', products: ['cutgrass'], x: 40, z: 0, anchor: 11, approach_reachable: true },
  ] };
  const goal = { type: 'gather', product: 'cutgrass', count: 20 }, visited = [];
  for (let step = 0; step < 6; step += 1) {
    const plan = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
    assert.equal(plan.command.verb, 'move_to');
    assert.equal(guardSiteOnApproach(navigation, state.player, plan.command.args), null);
    visited.push(plan.command.args);
    state.player = { ...state.player, ...plan.command.args };
  }
  assert.deepEqual(visited, [{ x: -40, z: 8 }, { x: -40, z: 16 }, { x: -40, z: 24 },
    { x: -40, z: 32 }, { x: -40, z: 40 }, { x: -32, z: 40 }]);
  assert.equal(navigation.edges.length, edges.length, 'Hazard filtering preserves the walked graph facts.');
  state.player = { ...state.player, x: 0, z: 0 };
  const outward = planSurvival(state, goal, createSurvivalMemory(state, goal, navigation));
  assert.deepEqual(outward.command, { verb: 'move_to', args: { x: 8, z: 0 } }, 'Directed graph filtering allows an outward exit from inside.');
});

function stationDecisionFixture() {
  const state = observation();
  addItem(state, 'torch', { count: 2, percent: 1 });
  Object.assign(state.inventory.counts, { log: 8, rocks: 8, rope: 1, twigs: 6, cutgrass: 8, flint: 1 });
  state.recipes.spear = recipe('spear', { rope: 1, twigs: 2, flint: 1 },
    { known: false, can_build: false, needs_prototyper: true, technology: { SCIENCE: 1 } });
  const station = { prefab: 'researchlab', x: 0, z: 0, target_id: '100' };
  let navigation = createNavigation();
  for (let x = 0; x <= 100; x += 4) {
    navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x }, structures: x <= 32 ? [station] : [] });
  }
  state.player.x = 100;
  state.recipes.researchlab.placement = { x: 102, z: 0 };
  const goal = { type: 'craft', recipe: 'spear' };
  return { state, goal, memory: { ...createSurvivalMemory(state, goal, navigation), autumn_progression: true } };
}

function prototypeTripFixture() {
  const state = observation();
  addItem(state, 'torch', { percent: 1 });
  addItem(state, 'pickaxe', { percent: 0.85 });
  addItem(state, 'axe', { percent: 0.85 });
  const atEngine = { known: false, can_build: true, needs_prototyper: false, technology: { SCIENCE: 2 } };
  for (const name of ['goldenpickaxe', 'goldenaxe']) state.recipes[name] = recipe(name, { goldnugget: 2, twigs: 4 }, atEngine);
  state.recipes.footballhat = recipe('footballhat', { pigskin: 1, rope: 1 }, atEngine);
  state.structures = [{ prefab: 'researchlab2', target_id: 'lab', x: 2, z: 0 }];
  Object.assign(state.inventory.counts, { pigskin: 1, rope: 1, goldnugget: 2, twigs: 10 });
  const craft = (recipe, count = 1) => ({ type: 'craft', recipe, count });
  return { state, craft };
}

test('ready armor can be made before the next gold outing and does not split a half-funded pair', () => {
  const { state, craft } = prototypeTripFixture();
  const armor = craft('footballhat'), pick = craft('goldenpickaxe'), axe = craft('goldenaxe');
  const memory = { pending_crafts: [armor, pick, axe] };
  state.targets = [{ target_id: 'vein', prefab: 'rock2', products: ['goldnugget'], action: 'MINE', distance: 8, x: 8, z: 0 }];
  const onlyArmor = planSurvival(state, armor, memory);
  assert.deepEqual(onlyArmor.command, { verb: 'craft', args: { recipe: 'footballhat' } });
  assert.equal(onlyArmor.crafting_trip, undefined);
  state.inventory.counts.goldnugget = 4;
  assert.deepEqual(planSurvival(state, armor, memory).crafting_trip.goals.map(g => g.recipe), ['footballhat', 'goldenpickaxe', 'goldenaxe']);
});

test('shared raw inputs keep a distant ore search open after a single upgrade is affordable', () => {
  const { state, craft } = prototypeTripFixture();
  const pick = craft('goldenpickaxe'), axe = craft('goldenaxe', 2);
  const memory = { pending_crafts: [pick, axe], standing_orders: { goldnugget: 0 } };
  state.structures = [];
  state.exploration_points = [{ x: 10, z: 0, passable: true, terrain_class: 'rocky' }];
  for (const goal of [pick, axe]) Object.assign(state.recipes[goal.recipe], { can_build: false, needs_prototyper: true });
  const plan = planSurvival(state, pick, memory);
  assert.equal(plan.command.verb, 'move_to');
  assert.equal(plan.exploration.need, 'goldnugget');
  assert.deepEqual(plan.crafting_trip.missing, [{ prefab: 'goldnugget', amount: 4 }, { prefab: 'twigs', amount: 4 }]);
  assert.deepEqual(plan.crafting_trip.goals.map(g => g.count), [1, 2]);
});

test('current station trip excludes known field crafts and distant unrelated resource requirements', () => {
  const { state, craft } = prototypeTripFixture();
  const pick = craft('goldenpickaxe'), axe = craft('goldenaxe'), armor = craft('footballhat');
  state.recipes.goldenaxe.known = true;
  state.inventory.counts.pigskin = 0;
  const plan = planSurvival(state, pick, { pending_crafts: [pick, axe, armor] });
  assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'goldenpickaxe' } });
  assert.equal(plan.crafting_trip, undefined);
});

test('a first functional mining tool can unlock the unfinished pair when gold is visible', () => {
  const { state, craft } = prototypeTripFixture(), pick = craft('goldenpickaxe'), axe = craft('goldenaxe');
  delete state.inventory.counts.pickaxe;
  state.inventory.items = state.inventory.items.filter(i => i.prefab !== 'pickaxe');
  state.targets = [{ target_id: 'vein', prefab: 'rock2', products: ['goldnugget'], action: 'MINE', distance: 4, x: 4, z: 0 }];
  const plan = planSurvival(state, pick, { pending_crafts: [pick, axe] });
  assert.equal(plan.command.args.recipe, 'goldenpickaxe');
  state.inventory.counts.flint = 2;
  const tool = planSurvival(state, pick, { pending_crafts: [pick, axe] });
  assert.equal(tool.command.args.recipe, 'pickaxe', 'A field-craftable pickaxe can mine the rest of the bill.');
});

test('a funded trip refines all rope before making the helmet and spear at the same station', () => {
  const { state, craft } = prototypeTripFixture(), helmet = craft('footballhat'), spear = craft('spear');
  state.recipes.spear = recipe('spear', { twigs: 2, rope: 1, flint: 1 }, { known: false, can_build: false, technology: { SCIENCE: 1 } });
  state.recipes.footballhat.can_build = false;
  Object.assign(state.inventory.counts, { cutgrass: 8, rope: 0, flint: 1 });
  const memory = { pending_crafts: [helmet, spear] };
  for (let i = 0; i < 2; i++) {
    const refine = planSurvival(state, helmet, memory);
    assert.equal(refine.command.args.recipe, 'rope');
    assert.deepEqual(refine.crafting_trip.goals.map(g => g.recipe), ['footballhat', 'spear']);
    state.inventory.counts.cutgrass -= 3;
    state.inventory.counts.rope++;
    state.recipes.spear.can_build = state.recipes.footballhat.can_build = true;
  }
  const initial = planSurvival(state, helmet, memory);
  assert.equal(initial.command.args.recipe, 'footballhat');
  state.inventory.counts.rope--;
  state.inventory.counts.footballhat = 1;
  memory.crafting_trip = initial.crafting_trip.goals;
  assert.equal(planSurvival(state, helmet, memory).command.args.recipe, 'spear');
  state.inventory.counts.spear = 1;
  assert.equal(planSurvival(state, helmet, memory).status, 'succeeded');
});

test('native daytime work beside a passive den does not cancel and retry the same chop', () => {
  const state = observation();
  state.world.shard = 'surface';
  state.local_control = { passage: { maneuver: 'idle', defense_owns_movement: false } };
  const den = { target_id: 'den', prefab: 'spiderden', disposition: 'ignore', x: 4, z: 6, distance: 7.2 };
  state.structures = [den];
  state.threats = [den];
  const destination = { x: 0, z: 1.7 };
  const work = () => survivalInterrupt(state, { destination, working: true, passSpiders: true });
  assert.equal(work(), null);
  den.disposition = 'safe';
  assert.equal(work().kind, 'route');
  den.disposition = 'ignore';
  state.world.phase = 'dusk';
  assert.equal(work().kind, 'route');
});

test('a passive Slurtle Mound cannot repeatedly interrupt a light flower pickup', () => {
  const state = observation();
  state.world.shard = 'caves';
  state.player.in_light = true;
  state.inventory.equipped.hands = addItem(state, 'lantern', { location: 'equipped', percent: 0.8 });
  state.local_control = { passage: { maneuver: 'idle', defense_owns_movement: false } };
  const mound = { prefab: 'slurtlehole', disposition: 'ignore', x: -4.4, z: -3.2, distance: 5.46 };
  state.threats = [mound];
  const pick = () => survivalInterrupt(state, { destination: { x: 0.15, z: 0.5 } });
  assert.equal(pick(), null);
  mound.disposition = 'safe';
  assert.equal(pick().kind, 'route');
  mound.disposition = 'ignore';
  state.threats.push({ ...mound, prefab: 'slurtle', targeting_player: true });
  assert.equal(pick().kind, 'route');
});

test('an optional drop inside a roaming den corridor cannot interrupt a safe departure', () => {
  const state = observation(), goal = { type: 'travel', waypoints: [{ x: -12, z: 0 }] };
  Object.assign(state.world, { phase: 'dusk', shard: 'surface', time_to_night: 120 });
  state.local_control = { passage: { maneuver: 'idle', defense_owns_movement: false } };
  state.structures = [{ target_id: 'den', prefab: 'spiderden', x: 21, z: 0 }];
  state.targets = [looseDrop('log', 3)];
  addItem(state, 'torch');
  const memory = createSurvivalMemory(state, goal);
  const step = planSurvival(state, goal, memory);
  assert.equal(step.command?.verb, 'move_to', step.reason);
  assert.equal(step.command.args.x, -12);
  const interrupt = () => survivalInterrupt(state, { walking: true, passSpiders: true, opportunisticLoot: true,
    destination: step.command.args, orders: memory });
  assert.equal(interrupt(), null);
  state.world.phase = 'day';
  assert.equal(interrupt()?.kind, 'loot');
});

test('a planned pig house trip defers incidental engine lumber without assuming any salvage', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { equipped: 'hands' });
  addItem(state, 'log', { count: 12 });
  state.recipes.boards = recipe('boards', { log: 4 });
  state.recipes.researchlab2 = recipe('researchlab2', { boards: 4 }, { structure: true, can_build: false });
  state.exploration_points = [{ x: 12, z: 0, passable: true }];
  state.targets = [{ target_id: 'tree', prefab: 'evergreen', product: 'log', action: 'CHOP',
    required_tool: 'axe', x: 3, z: 0, distance: 3, approach: { reachable: true } }];
  const gold = { type: 'gather', product: 'goldnugget', count: 4 };
  const memory = { sources: { pighouse: true }, standing_orders: { log: 12 },
    pending_gathers: [{ type: 'gather', product: 'pigskin', count: 4 }],
    pending_crafts: [{ type: 'craft', recipe: 'researchlab2', count: 1 }] };
  assert.equal(planSurvival(state, gold, memory).command.verb, 'move_to');
  assert.equal(planSurvival(state, { type: 'gather', product: 'log', count: 16 }, memory).command.verb, 'work');
  assert.equal(planSurvival(state, gold, { ...memory, sources: { pighouse: false } }).command.verb, 'work');
  addItem(state, 'pigskin', { count: 4 });
  assert.equal(planSurvival(state, gold, memory).command.verb, 'work');
});

test('an unrelated gathering goal mines ore on its route for future craft orders', () => {
  const { state, craft } = prototypeTripFixture();
  state.exploration_points = [{ x: 10, z: 0, passable: true }];
  state.targets = [{ target_id: 'vein', prefab: 'rock2', products: ['goldnugget'], action: 'MINE', distance: 4, x: 4, z: 0 }];
  const gather = { type: 'gather', product: 'livinglog', count: 3 };
  const mem = { standing_orders: { goldnugget: 0 } };
  assert.equal(planSurvival(state, gather, mem).command.verb, 'move_to');
  const pending_crafts = [craft('goldenpickaxe'), craft('goldenaxe')];
  assert.equal(planSurvival(state, gather, { ...mem, pending_crafts }).opportunistic_work, 'vein');
  state.targets = [];
  assert.equal(planSurvival(state, gather, { ...mem, pending_crafts }).exploration.need, 'livinglog');
});

test('funded search trips respect active supplies, actionable sightings, witnessed stations and actual pack space', () => {
  const { state, craft } = prototypeTripFixture();
  const goal = { type: 'gather', product: 'pigskin', count: 2 };
  const pending = [craft('goldenpickaxe'), craft('goldenaxe')];
  const memory = { pending_crafts: pending, crafting_trip: pending };
  state.exploration_points = [{ x: 8, z: 0, passable: true }];
  state.inventory.counts.goldnugget = 4;
  state.targets = [{ prefab: 'pigskin', product: 'pigskin', target_id: 'skin', action: 'PICKUP', distance: 5 }];
  assert.deepEqual(planSurvival(state, goal, memory).command.args, { target_id: 'skin' });
  state.targets = [];
  assert.equal(planSurvival(state, { type: 'gather', product: 'goldnugget', count: 5 }, memory).exploration.need, 'goldnugget');
  state.inventory.counts.twigs = 9;
  assert.equal(planSurvival(state, goal, memory).exploration.need, 'pigskin', 'Replacement torch materials stay reserved.');
  state.inventory.counts.twigs = 10;
  state.inventory.free_slots = 1;
  assert.equal(planSurvival(state, goal, memory).exploration.need, 'pigskin');
  state.inventory.items.push({ prefab: 'goldnugget', count: 4, location: 'backpack', item_id: 'gold' });
  assert.equal(planSurvival(state, goal, memory).command.args.recipe, 'goldenpickaxe', 'The second craft frees the gold stack slot.');
  state.structures = [];
  state.recipes.researchlab2 = recipe('researchlab2', { boards: 4 }, { can_build: true, structure: true });
  assert.equal(planSurvival(state, goal, memory).exploration.need, 'pigskin', 'A hypothetical local station cannot start this visit.');
});

test('a last-seen productive gather source takes precedence over a funded trip', () => {
  const { state, craft } = prototypeTripFixture();
  state.inventory.counts.goldnugget = 4;
  let navigation = createNavigation();
  const goal = { type: 'gather', product: 'pigskin', count: 2 };
  for (let x = -40; x <= 0; x += 4) {
    const source = { target_id: 'skin', prefab: 'pigskin', product: 'pigskin', x: -40, z: 0, distance: 40 + x,
      action: 'PICKUP', approach: { reachable: true } };
    navigation = observeNavigation(navigation, { ...state, player: { ...state.player, x }, targets: x < -4 ? [source] : [] });
  }
  const plan = planSurvival(state, goal, { navigation, pending_crafts: [craft('goldenpickaxe'), craft('goldenaxe')] });
  assert.equal(plan.return_target?.kind, 'resource');
  assert.equal(plan.return_target?.target_id, 'skin');
  assert.equal(plan.crafting_trip, undefined);
});

test('a distant science machine competes with a locally affordable field replacement and its ready buffer', () => {
  const { state, goal, memory } = stationDecisionFixture();
  const route = planSurvival(state, goal, memory);
  assert.equal(route.command.verb, 'move_to');
  assert.equal(route.station_decision.choice, 'return');
  state.inventory.counts.goldnugget = 1;
  const replacement = planSurvival(state, goal, memory);
  assert.equal(replacement.station_decision.choice, 'build_local');
  assert.deepEqual(replacement.command, { verb: 'craft', args: { recipe: 'researchlab', x: 102, z: 0, temporary: true } });
  state.inventory.counts.goldnugget = 0;
  state.recipes.researchlab.buffered = true;
  assert.equal(planSurvival(state, goal, memory).command.args.recipe, 'researchlab');
  state.structures = [{ prefab: 'researchlab', target_id: 'local', x: 106, z: 0, approach: { reachable: true, x: 104, z: 0 } }];
  const nearby = planSurvival(state, goal, memory);
  assert.equal(nearby.command.verb, 'move_to', 'A nearby existing station preserves a buffered field machine.');
  assert.equal(nearby.command.args.x, 104);
});

test('only usable local gold or Wilson nitre makes a second science machine cheaper', () => {
  const { state, goal, memory } = stationDecisionFixture();
  state.recipes.researchlab.can_build = false;
  const gold = { prefab: 'goldnugget', product: 'goldnugget', action: 'PICKUP', target_id: '50',
    x: 110, z: 0, distance: 10, approach: { reachable: false, reason: 'water' } };
  state.targets = [gold];
  assert.equal(planSurvival(state, goal, memory).station_decision.choice, 'return');
  gold.approach.reachable = true;
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, '50');
  state.targets = [];
  state.inventory.counts.nitre = 3;
  assert.equal(planSurvival(state, goal, memory).station_decision.choice, 'return');
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 });
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'transmute_goldnugget' } });
});

test('packing a temporary lab verifies the departure, finishes affordable prototypes, and recovers real drops', () => {
  const { state } = stationDecisionFixture();
  state.player.x = 0;
  const station = { prefab: 'researchlab', target_id: '30', x: 1, z: 0,
    packable: true, approach: { reachable: true, x: 0, z: 0 } };
  state.structures = [station];
  state.targets = [{ prefab: 'sapling', product: 'twigs', action: 'PICK', target_id: '40',
    x: 23, z: 0, distance: 23, approach: { reachable: true } }];
  const goal = { type: 'gather', product: 'twigs', count: 8 };
  const memory = { ...createSurvivalMemory(state, goal), autumn_progression: true,
    pending_crafts: ['spear', 'researchlab2'].map(recipe => ({ type: 'craft', recipe, count: 1 })) };
  state.recipes.spear.can_build = true;
  state.recipes.spear.needs_prototyper = false;
  state.recipes.researchlab2 = recipe('researchlab2', { boards: 4, cutstone: 2, transistor: 2 }, { structure: true, known: false, can_build: false });
  assert.equal(planSurvival(state, goal, memory).command.args.recipe, 'spear');
  state.recipes.spear.known = true;
  Object.assign(state.inventory.counts, { boards: 4, cutstone: 2, transistor: 2 });
  state.recipes.researchlab2.can_build = true;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'precraft', args: { recipe: 'researchlab2' } });
  state.recipes.researchlab2.buffered = true;
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, '40');
  state.recipes.researchlab2.buffered = false;
  state.recipes.researchlab2.can_build = false;
  const hammer = addItem(state, 'hammer', { percent: 1 });
  station.packable = false;
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, '40');
  station.packable = true;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'equip', args: { item_id: hammer.item_id } });
  state.inventory.equipped.hands = hammer;
  const work = planSurvival(state, goal, memory).command;
  assert.deepEqual(work, { verb: 'work', args: { target_id: '30', pack_station: true } });
  state.structures = [];
  const recovered = recordSurvivalResult(memory, { ...work, status: 'succeeded', result: {
    action: 'HAMMER', packed_station: true, product: 'researchlab', target_id: '30', x: 1, z: 0,
    drops: [{ target_id: '60', prefab: 'goldnugget' }] } }, state);
  state.targets.push({ action: 'PICKUP', product: 'goldnugget', target_id: '60', x: 2, z: 0, distance: 2, approach: { reachable: true } });
  assert.equal(planSurvival(state, goal, recovered).command.args.target_id, '60');
  state.targets.pop(); state.inventory.counts.goldnugget = 1;
  assert.deepEqual(planSurvival(state, goal, recovered).command, { verb: 'precraft', args: { recipe: 'researchlab' } });
  state.recipes.researchlab.buffered = true;
  const packed = recordSurvivalResult(recovered, { verb: 'precraft', status: 'succeeded', result: { buffered: true } }, state);
  assert.equal(packed.station_salvage, null);
  assert.equal(planSurvival(state, goal, packed).command.args.target_id, '40');
});

test('a replacement science machine does not spend the gold already needed by the prototype when a route exists', () => {
  const { state, memory } = stationDecisionFixture();
  state.inventory.counts.goldnugget = 2;
  state.inventory.counts.cutstone = 1;
  state.recipes.transistor = recipe('transistor', { goldnugget: 2, cutstone: 1 },
    { known: false, can_build: false, needs_prototyper: true, technology: { SCIENCE: 1 } });
  const plan = planSurvival(state, { type: 'craft', recipe: 'transistor' }, memory);
  assert.equal(plan.station_decision.choice, 'return');
  assert.equal(plan.station_decision.local_cost, null);
});

test('a field lab stays standing when salvage would displace supplies, the hammer would break, or the next work is nearby', () => {
  const { state } = stationDecisionFixture();
  state.player.x = 0;
  const hammer = addItem(state, 'hammer', { equipped: 'hands', percent: 0.03 });
  state.structures = [{ prefab: 'researchlab', target_id: '25', x: 1, z: 0,
    approach: {reachable: true, x: 0, z: 0}, packable: true }];
  state.targets = [{ action: 'PICK', prefab: 'sapling', product: 'twigs', target_id: '26',
    x: 22, z: 0, distance: 22, approach: {reachable: true} }];
  const goal = { type: 'gather', product: 'twigs', count: 8 };
  const memory = { ...createSurvivalMemory(state, goal), autumn_progression: true };
  const gathering = { verb: 'harvest', args: { target_id: '26' } };
  assert.deepEqual(planSurvival(state, goal, memory).command, gathering);
  hammer.percent = 1;
  state.inventory.free_slots = 1;
  assert.deepEqual(planSurvival(state, goal, memory).command, gathering,
    'A single free slot cannot hold three new salvage stacks.');
  state.inventory.free_slots = 8;
  state.targets[0].x = state.targets[0].distance = 6;
  assert.deepEqual(planSurvival(state, goal, memory).command, gathering);
});

test('a previous field lab packed into a native buffer leaves the equipped backpack opening goal complete', () => {
  const state = observation();
  addItem(state, 'backpack', { equipped: 'body' });
  state.recipes.researchlab.buffered = true;
  const plan = planSurvival(state, { type: 'science_and_backpack' });
  assert.equal(plan.status, 'succeeded');
  assert.equal(plan.command, undefined);
});

test('dusk packing yields to a pursuing frog and survives a cancelled hammer swing without inventing salvage', () => {
  const { state } = stationDecisionFixture();
  state.player.x = 0;
  state.world.phase = 'dusk';
  state.structures = [{ prefab: 'researchlab', target_id: '30', x: 1, z: 0, packable: true,
    approach: { reachable: true, x: 0, z: 0 } }];
  state.targets = [{ action: 'PICK', prefab: 'sapling', product: 'twigs', target_id: '40',
    x: 22, z: 0, distance: 22, approach: {reachable: true} }];
  addItem(state, 'hammer', { equipped: 'hands', percent: 1 });
  const goal = { type: 'gather', product: 'twigs', count: 8 };
  let memory = { ...createSurvivalMemory(state, goal), autumn_progression: true };
  const hammer = planSurvival(state, goal, memory).command;
  assert.equal(hammer.args.pack_station, true);
  memory = recordSurvivalResult(memory, { ...hammer, status: 'cancelled', result: { avoidance_escape: true } }, state);
  assert.equal(memory.station_salvage, undefined);
  state.threats = [{ prefab: 'frog', target_id: '105', x: 5, z: 0, distance: 5, targeting_player: true }];
  state.exploration_points = [{ x: -12, z: 0, passable: true }];
  const escape = planSurvival(state, goal, memory);
  assert.equal(escape.emergency_escape, true);
  assert.deepEqual(escape.command, { verb: 'move_to', args: { x: -12, z: 0 } });
  state.threats = [];
  state.world.phase = 'night';
  state.inventory.equipped.hands = state.inventory.items.find(i => i.prefab === 'torch');
  const night = planSurvival(state, goal, memory);
  assert.notEqual(night.command?.args.pack_station, true);
  assert.notEqual(night.command?.verb, 'precraft');
});

test('a lost connection to a known station can start a local replacement from a visible nugget through the craft goal', () => {
  const { state, memory, goal } = stationDecisionFixture();
  memory.navigation = { ...createNavigation(), structures: memory.navigation.structures };
  state.recipes.researchlab.can_build = false;
  state.targets = [{ action: 'PICKUP', prefab: 'goldnugget', product: 'goldnugget', target_id: '91',
    x: 104, z: 0, distance: 4, approach: { reachable: true } }];
  const pickup = planSurvival(state, goal, memory);
  assert.deepEqual(pickup.command, { verb: 'harvest', args: { target_id: '91' } });
  assert.equal(pickup.station_decision.choice, 'build_local');
  state.targets = [];
  state.inventory.counts.goldnugget = 1;
  state.recipes.researchlab.can_build = true;
  const construct = planSurvival(state, goal, recordSurvivalResult(memory, {
    ...pickup.command, status: 'succeeded', result: { product: 'goldnugget', count: 1, gained: 1 } }, state));
  assert.equal(construct.command.args.recipe, 'researchlab');
  assert.equal(construct.command.args.temporary, true);
  state.structures = [{ target_id: '95', prefab: 'researchlab', x: 102, z: 0, packable: true,
    approach: {reachable: true, x: 100, z: 0} }];
  state.recipes.spear.can_build = true;
  state.recipes.spear.needs_prototyper = false;
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'craft', args: { recipe: 'spear' } });
});

test('losing a field station handoff never creates authority to dismantle a reacquired machine', () => {
  const { state } = stationDecisionFixture();
  state.player.x = 0;
  state.structures = [{ prefab: 'researchlab', target_id: 'reloaded', x: 1, z: 0, approach: { reachable: true, x: 0, z: 0 } }];
  state.targets = [{ action: 'PICK', prefab: 'sapling', product: 'twigs', target_id: '40',
    x: 24, z: 0, distance: 24, approach: {reachable: true} }];
  addItem(state, 'hammer', { equipped: 'hands', percent: 1 });
  const goal = {type: 'gather', product: 'twigs', count: 8};
  assert.deepEqual(planSurvival(state, goal, { ...createSurvivalMemory(state, goal), autumn_progression: true }).command,
    { verb: 'harvest', args: { target_id: '40' } });
});

test('a short directed scout costs less than collecting a distant nugget to duplicate the science machine', () => {
  const { state, memory, goal } = stationDecisionFixture();
  memory.navigation = { ...createNavigation(), structures: [{ prefab: 'researchlab', target_id: 'old', x: 60, z: 0, anchor: null }] };
  state.exploration_points = [{x: 88, z: 0, passable: true}];
  state.targets = [{ action: 'PICKUP', prefab: 'goldnugget', product: 'goldnugget', target_id: '90',
    x: 130, z: 0, distance: 30, approach: {reachable: true} }];
  state.recipes.researchlab.can_build = false;
  const plan = planSurvival(state, goal, memory);
  assert.equal(plan.station_decision.choice, 'scout');
  assert.equal(plan.station_decision.route_cost, 40);
  assert.equal(plan.station_decision.local_cost, 95);
  assert.deepEqual(plan.command, {verb: 'move_to', args: {x: 88, z: 0}});
});

function salvagedGoldFixture() {
  const { state } = stationDecisionFixture();
  state.player.x = 0;
  state.recipes.researchlab.can_build = false;
  const goal = { type: 'gather', product: 'twigs', count: 3 };
  let navigation = observeNavigation(createNavigation(), state);
  let memory = { ...createSurvivalMemory(state, goal, navigation), autumn_progression: true };
  memory = recordSurvivalResult(memory, { verb: 'work', args: { target_id: '30', pack_station: true }, status: 'succeeded',
    result: { packed_station: true, target_id: '30', product: 'researchlab', x: 1, z: 0,
      drops: [{ target_id: '50', prefab: 'goldnugget' }, { target_id: '51', prefab: 'log' }, { target_id: '52', prefab: 'log' }] } }, state);
  for (let x = 4; x <= 20; x += 4) {
    state.player.x = x;
    navigation = observeNavigation(navigation, state);
  }
  memory.navigation = navigation;
  return { state, goal, memory };
}

test('after a forced departure Wilson takes a witnessed route back and reclaims merged salvage using fresh IDs', () => {
  let { state, goal, memory } = salvagedGoldFixture();
  const route = planSurvival(state, goal, memory);
  assert.deepEqual(route.command, {verb: 'move_to', args: {x: 16, z: 0}});
  assert.match(route.reason, /inspect.*salvage/);
  state.player.x = 3;
  state.targets = [{ action: 'PICKUP', prefab: 'log', product: 'log', target_id: 'merged', x: 2, z: 0, distance: 1, approach: { reachable: true } },
    { action: 'PICKUP', prefab: 'goldnugget', product: 'goldnugget', target_id: '50', x: 3, z: 0, distance: 0, approach: { reachable: true } }];
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, '50', 'Original matching loot ID takes precedence.');
  state.targets.pop();
  state.inventory.counts.goldnugget = 1;
  state.recipes.researchlab.can_build = true;
  memory = recordSurvivalResult(memory, {verb:'harvest',args:{target_id:'50'},status:'succeeded',
    result:{product:'goldnugget',gained:1,count:1}}, state);
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, 'merged');
  state.targets = [];
  state.inventory.counts.log += 2;
  memory = recordSurvivalResult(memory, {verb:'harvest',args:{target_id:'merged'},status:'succeeded',
    result:{product:'log',gained:2,count:state.inventory.counts.log}}, state);
  assert.deepEqual(memory.station_salvage.drops, []);
  assert.deepEqual(planSurvival(state, goal, memory).command, { verb: 'precraft', args: { recipe: 'researchlab' } });
});

test('a close inspection retires stolen or unreachable loot and a guarded site is not pursued', () => {
  const { state, goal, memory } = salvagedGoldFixture();
  state.player.x = 1;
  for (const targets of [[], [{action:'PICKUP',prefab:'goldnugget',product:'goldnugget',target_id:'50',
    x:4,z:0,distance:3,approach:{reachable:false,reason:'water'}}]]) {
    state.targets = targets;
    const result = planSurvival(state, goal, memory);
    assert.equal(result.status, 'succeeded', 'Resume the original gather goal after checking the worksite.');
    assert.equal(result.station_salvage_outcome.status, 'incomplete');
    assert.match(result.station_salvage_outcome.reason, /absent or inaccessible/);
  }
  state.player.x = 20;
  state.targets = [];
  memory.navigation.resources.push({prefab:'pigguard',x:0,z:5,guard_site:{x:0,z:5}});
  const guarded = planSurvival(state, goal, memory);
  assert.equal(guarded.command, undefined);
  assert.match(guarded.station_salvage_outcome.reason, /pig guard/);
});

test('spare torch ingredients behind a spider yield to a clear night search', () => {
  const state = nightTorchTravel();
  state.inventory.items.find(item => !item.equipped && item.prefab === 'torch').percent = 0.18;
  state.inventory.counts.twigs = 0;
  addItem(state, 'spear');
  state.threats = [{ target_id: 'spider', prefab: 'spider', x: 8, z: 0, distance: 8,
    targeting_player: false, attackable: true }];
  state.targets = [{ target_id: 'twig', prefab: 'sapling', product: 'twigs', action: 'PICK', x: 18, z: 0, distance: 18 }];
  state.exploration_points = [{ x: -15, z: 0 }];
  const goal = { type: 'craft', recipe: 'torch', count: 3 };
  const plan = planSurvival(state, goal);
  assert.deepEqual(plan.command, { verb: 'move_to', args: { x: -15, z: 0 } });
  assert.equal(plan.exploration.need, 'twigs');
  state.exploration_points = [];
  const sheltered = planSurvival(state, goal);
  assert.equal(sheltered.status, 'waiting');
  assert.match(sheltered.reason, /safe route to twigs/);

  // The live failure started with a remembered route, before the planner
  // finished checking the other recorded sources.
  state.targets = [];
  Object.assign(state.threats[0], { x: 11, distance: 11 });
  const map = { ...createNavigation(), last: 1, next_id: 6,
    nodes: [{ id: 1, x: 0, z: 0 }, { id: 2, x: 7, z: 0 }, { id: 3, x: 14, z: 0 },
      { id: 4, x: -8, z: 0 }, { id: 5, x: -16, z: 0 }],
    edges: [{key:'1:2',a:1,b:2}, {key:'2:3',a:2,b:3}, {key:'1:4',a:1,b:4}, {key:'4:5',a:4,b:5}],
    resources: [ { target_id:'near', products:['twigs'], action:'PICK', x:14, z:0, anchor:3, approach_reachable:true },
      { target_id:'far', products:['twigs'], action:'PICK', x:-16, z:0, anchor:5, approach_reachable:true } ] };
  const alternative = planSurvival(state, goal, createSurvivalMemory(state, goal, map));
  assert.equal(alternative.command?.verb, 'move_to');
  assert.ok(alternative.command.args.x < 0);
  assert.equal(alternative.return_target.target_id, 'far');
});

test('stock ceilings gate planning and active travel interrupts, while active demand can exceed a ceiling', () => {
  const state = observation(), destination = { x: 16, z: 0 };
  addItem(state, 'torch');
  const travel = { type: 'travel', waypoints: [destination] };
  const walking = { destination, opportunisticLoot: true };
  for (const [product, limit] of Object.entries({ twigs: 24, cutgrass: 33, flint: 20, log: 20, rocks: 20 })) {
    state.targets = [{ ...looseDrop(product, 3), count: 2 }];
    state.inventory.counts[product] = limit - 1;
    assert.equal(survivalInterrupt(state, walking), null, 'A two-item pickup would exceed the stock ceiling.');
    assert.equal(planSurvival(state, travel).command.verb, 'move_to');
    state.inventory.counts[product]--;
    assert.equal(planSurvival(state, travel).command.args.target_id, product);
    assert.equal(survivalInterrupt(state, walking)?.kind, 'loot');
    state.inventory.counts[product] = limit;
  }
  state.targets = [looseDrop('flint', 3)];
  const policy = { standing_orders: { flint: 0 } };
  assert.equal(survivalInterrupt(state, { ...walking, orders: policy }), null);
  assert.equal(planSurvival(state, { type: 'gather', product: 'flint', count: 21 }, policy).command.args.target_id, 'flint');
  for (const product of ['meat', 'goldnugget', 'pigskin', 'nightmarefuel']) {
    state.inventory.counts[product] = 90;
    state.targets = [looseDrop(product, 3)];
    assert.equal(planSurvival(state, travel).command.args.target_id, product);
  }
  state.targets = [looseDrop('rocks', 30)];
  state.inventory.counts.rocks = 0;
  assert.equal(planSurvival(state, travel).command.verb, 'move_to');
  assert.equal(planSurvival(state, { type: 'survive' }).status, 'waiting', 'An incidental stock order cannot create a trip.');
});

test('reserve stack space for loose supplies during travel while honoring explicit plant demand', () => {
  const state = observation(), destination = { x:16,z:0 };
  addItem(state,'torch');
  const orders = { standing_orders:{ twigs:'unlimited',cutgrass:'unlimited' } };
  for (const [product,count] of [['twigs',32],['cutgrass',36]]) {
    const walking = {destination,opportunisticLoot:true,orders};
    state.inventory.counts[product] = count;
    const plant = { ...looseDrop(product,3), prefab:product==='twigs'?'sapling':'grass',action:'PICK' };
    state.targets=[plant];
    assert.equal(survivalInterrupt(state,walking),null);
    const goal = { type:'gather',product,count:count+1 };
    assert.equal(planSurvival(state,goal,orders).command.verb,'harvest');
    state.targets=[looseDrop(product,3)];
    assert.equal(survivalInterrupt(state,walking)?.kind,'loot');
  }
});

test('pighead and house permissions independently gate work, remembered return, and protected backpack continuation', () => {
  const { state, house, goal } = pigskinLookout();
  Object.assign(house, { x: 5, distance: 5, approach: { reachable: true } });
  const head = { ...house, target_id: 'head', prefab: 'pighead', x: 7, distance: 7 };
  state.targets = [house, head];
  assert.equal(planSurvival(state, goal).command.args.target_id, 'head');
  const houseOnly = { sources: { pighouse: true, pighead: false } };
  assert.equal(planSurvival(state, goal, houseOnly).command.args.target_id, house.target_id);
  const neither = { sources: { pighouse: false, pighead: false } };
  assert.notEqual(planSurvival(state, goal, neither).command?.verb, 'work');
  state.targets = []; state.structures = [];
  const memory = { navigation: { ...createNavigation(), structures: [house, head] }, ...neither };
  assert.equal(planSurvival(state, goal, memory).return_target, undefined);
  state.targets = [house, looseDrop('backpack', 1, 'my-pack')];
  addItem(state, 'armorwood', { location: 'equipped', equipped: 'body' });
  const parked_backpack = { product: 'boards', desired: 2, target_id: 'my-pack', x: 1, z: 0, site: { x: 5, z: 0 } };
  assert.equal(planSurvival(state, goal, { ...houseOnly, parked_backpack }).command.args.target_id, house.target_id);
  assert.equal(planSurvival(state, goal, { ...neither, parked_backpack }).command.args.target_id, 'my-pack');
  state.targets = [looseDrop('boards', 5), looseDrop('backpack', 1, 'my-pack')];
  assert.equal(planSurvival(state, goal, { ...houseOnly, parked_backpack }).command.args.target_id, 'boards');
});

test('green and blue mushroom orders choose native renewable picks or explicit shovel work even while open', () => {
  for (const [prefab, product] of [['green_mushroom', 'green_cap'], ['blue_mushroom', 'blue_cap']]) {
    const state = observation();
    addItem(state, 'torch');
    addItem(state, 'shovel', { location: 'equipped', equipped: 'hands' });
    const cap = { ...looseDrop(product, 2, 'patch'), prefab, action: 'PICK', work_actions: ['DIG'] };
    const goal = { type: 'gather', product, count: 2 };
    state.targets = [cap];
    assert.deepEqual(planSurvival(state, goal).command, { verb: 'harvest', args: { target_id: 'patch' } });
    const dig = { sources: { [prefab]: 'dig' }, standing_orders: { [product]: 2 } };
    const digCommand = { verb: 'work', args: { target_id: 'patch', action: 'DIG' } };
    assert.deepEqual(planSurvival(state, goal, dig).command, digCommand);
    const travel = { type: 'travel', waypoints: [{ x: 18, z: 0 }] };
    assert.deepEqual(planSurvival(state, travel, dig).command, digCommand);
    state.inventory.counts[product] = 1;
    assert.equal(planSurvival(state, travel, dig).command.verb, 'move_to', 'A two-cap dig would exceed its stock order.');
    state.targets = [{ ...cap, action: 'DIG', products: [product], required_tool: 'shovel' }];
    assert.equal(planSurvival(state, goal).command, undefined, 'Renewable collection must leave a closed patch intact.');
    assert.deepEqual(planSurvival(state, goal, dig).command, digCommand);
    assert.equal(planSurvival(state, goal, { sources: { [prefab]: 'off' } }).command, undefined);
    state.targets = [looseDrop(product, 3)];
    assert.equal(planSurvival(state, goal, { sources: { [prefab]: 'off' } }).command.verb, 'harvest');
  }
});

test('a nearby touchstone pig head supplies twigs or pigskin during travel with a carried hammer', () => {
  const state = observation();
  addItem(state, 'torch');
  const hammer = addItem(state, 'hammer', { equipped: 'hands' });
  state.targets = [{ target_id: 'head', prefab: 'pighead', action: 'HAMMER', required_tool: 'hammer',
    products: ['pigskin', 'twigs'], x: 2, z: 3, approach: { reachable: true } }];
  const goal = { type: 'travel', waypoints: [{ x: 18, z: 0 }] };
  const walking = { destination: goal.waypoints[0], opportunisticLoot: true };
  const twigsOnly = { standing_orders: { pigskin: 0, twigs: 20 } };
  assert.equal(survivalInterrupt(state, { ...walking, orders: twigsOnly })?.kind, 'loot');
  assert.deepEqual(planSurvival(state, goal, twigsOnly).command, { verb: 'work', args: { target_id: 'head' } });
  assert.equal(survivalInterrupt(state, { ...walking, orders: { sources: { pighead: false } } }), null);
  state.inventory.items = state.inventory.items.filter(item => item !== hammer);
  delete state.inventory.equipped.hands;
  assert.equal(survivalInterrupt(state, walking), null);
});

test('living logs remain on the shopping list through chopping, digging the stump and collecting observed drops', () => {
  const state = observation();
  addItem(state, 'torch');
  const axe = addItem(state, 'goldenaxe', { location: 'equipped', equipped: 'hands' });
  const shovel = addItem(state, 'shovel');
  const living = { target_id: 'tree', prefab: 'livingtree', action: 'CHOP', x: 2, z: 0, distance: 2,
    approach: { reachable: true }, products: ['livinglog'], required_tool: 'axe' };
  const goal = { type: 'gather', product: 'livinglog', count: 3 };
  state.targets = [living];
  assert.equal(planSurvival(state, goal).command.verb, 'work');
  const looking = { pending_gathers: [goal] };
  assert.equal(survivalInterrupt(state, { destination: { x: 18, z: 0 }, opportunisticLoot: true, orders: looking })?.kind, 'loot');
  state.exploration_points = [{ x: 18, z: 0, passable: true }];
  assert.deepEqual(planSurvival(state, gather, looking).command, { verb: 'work', args: { target_id: 'tree' } });
  state.targets = [{ ...living, action: 'DIG', required_tool: 'shovel' }, { ...looseDrop('livinglog', 2), count: 2 }];
  assert.equal(planSurvival(state, goal).command.args.target_id, 'livinglog');
  state.inventory.counts.livinglog = 2;
  state.targets.pop();
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'equip', args: { item_id: shovel.item_id } });
  delete axe.equipped;
  state.inventory.equipped.hands = shovel;
  assert.equal(planSurvival(state, goal).command.verb, 'work');
  state.targets = [looseDrop('livinglog', 2)];
  assert.equal(planSurvival(state, goal).command.args.target_id, 'livinglog');
  state.inventory.counts.livinglog++;
  assert.equal(planSurvival(state, goal).status, 'succeeded');
});

test('a ready craft beats an optional drop, and stock detours reserve room for the next essential item', () => {
  const state = observation();
  addItem(state, 'torch');
  state.inventory.counts.flint = 4;
  state.targets = [looseDrop('pigskin', 2)];
  assert.deepEqual(planSurvival(state, { type: 'craft', recipe: 'pickaxe', count: 1 }).command,
    { verb: 'craft', args: { recipe: 'pickaxe' } });
  const travel = { type: 'travel', waypoints: [{ x: 20, z: 0 }] };
  const walking = { destination: travel.waypoints[0], opportunisticLoot: true };
  state.inventory.main_free_slots = 1;
  state.inventory.free_slots = 5;
  assert.equal(planSurvival(state, travel).command.verb, 'move_to');
  assert.equal(survivalInterrupt(state, walking), null);
  assert.equal(planSurvival(state, { type: 'gather', product: 'pigskin', count: 1 }).command.verb, 'harvest');
  state.inventory.free_slots = state.inventory.main_free_slots = 0;
  state.inventory.full = true;
  state.targets[0].count = 3;
  addItem(state, 'pigskin', { count: 39, max_stack: 40 });
  assert.equal(planSurvival(state, travel).command.verb, 'move_to', 'One slot in an existing stack cannot take three items.');
  assert.equal(survivalInterrupt(state, walking), null);
  addItem(state, 'pigskin', { count: 38, max_stack: 40, location: 'backpack' });
  assert.equal(planSurvival(state, travel).command.verb, 'harvest');
  assert.equal(survivalInterrupt(state, walking)?.kind, 'loot');
});

test('preventive food returns respect the full trip cost and preserve the hunt when only distant food is remembered', () => {
  const state = observation(), goal = { type: 'hunt', product: 'meat', count: 2 };
  addItem(state, 'torch');
  addItem(state, 'spear', { location: 'equipped', equipped: 'hands' });
  addItem(state, 'seeds', { count: 10, hunger_value: 4.6875, can_eat: true });
  state.player.hunger.current = 36;
  const food = { ...looseDrop('carrot', -2, 'old-carrot'), products: ['carrot'], anchor: 1, approach_reachable: true };
  const nav = createNavigation();
  for (let x = 0; x <= 400; x += 4) {
    const id = x / 4 + 1;
    nav.nodes.push({ id, x, z: 0 });
    if (id > 1) nav.edges.push({ a: id - 1, b: id, key: `${id - 1}:${id}` });
  }
  nav.resources = [food];
  state.player.x = 400;
  state.exploration_points = [{ x: 412, z: 0, passable: true }];
  assert.equal(eatPlannedMeals(state, goal), 10);
  const fed = state.player.hunger.current;
  const plan = () => planSurvival(state, goal, createSurvivalMemory(state, goal, nav));
  const continuing = plan();
  assert.deepEqual(continuing.command, { verb: 'move_to', args: { x: 412, z: 0 } });
  assert.match(continuing.reason, /isolated tallbird or beefalo/);
  assert.equal(continuing.safety, undefined);
  const provision = { type: 'provision', hunger: 300 };
  const stock = () => planSurvival(state, provision, createSurvivalMemory(state, provision, nav));
  state.player.hunger.current = 145;
  const pantry = addItem(state, 'berries', { count: 8, hunger_value: 9.375, can_eat: true });
  assert.deepEqual(stock().command.args, { x: 412, z: 0 }, 'With a day of rations, continue searching fresh ground.');
  state.player.x = 20;
  assert.equal(stock().return_target.target_id, 'old-carrot', 'A nearby witnessed food patch is still worth visiting.');
  state.player.x = 400;
  state.inventory.items = state.inventory.items.filter(item => item !== pantry);
  state.inventory.counts.berries = 0;
  state.player.hunger.current = fed;
  assert.equal(stock().return_target.target_id, 'old-carrot', 'When short on food, the distant source is available again.');
  state.targets = [looseDrop('carrot', 404, 'fresh-carrot')];
  Object.assign(state.targets[0], { distance: 4 });
  assert.deepEqual(plan().command.args, { target_id: 'fresh-carrot' });
  assert.equal(plan().safety, 'food');
  state.targets = [];
  state.player.x = 24;
  state.exploration_points = [{ x: 24, z: 12, passable: true }];
  const closeReturn = plan();
  assert.equal(closeReturn.return_target.target_id, 'old-carrot');
  assert.equal(closeReturn.safety, 'food');
  assert.equal(closeReturn.navigation.distance, 24);
  // The last leg from the lookout to the food also counts against the budget.
  food.x = -12;
  assert.equal(plan().return_target?.target_id, undefined);
  state.player.x = 400;
  state.inventory.items = state.inventory.items.filter(i => i.prefab !== 'seeds');
  state.inventory.counts.seeds = 0;
  state.player.hunger.current = 20;
  state.exploration_points = [{ x: 412, z: 0, passable: true }];
  assert.equal(plan().return_target.target_id, 'old-carrot');
  assert.equal(plan().safety, 'food');
});

test('map lookouts use the current mushroom phase and source order, then require a fresh native action', () => {
  for (const [prefab, product, opening] of [['green_mushroom', 'green_cap', 'dusk'], ['blue_mushroom', 'blue_cap', 'night']]) {
    const state = observation(), goal = { type: 'gather', product, count: 2 };
    const torch = addItem(state, 'torch', { percent: 1 });
    const shovel = addItem(state, 'shovel');
    const patch = { ...looseDrop(product, -10, 'old-patch'), prefab, product, action: 'DIG', products: [product], required_tool: 'shovel' };
    let nav = observeNavigation(createNavigation(), { ...state, targets: [patch] });
    for (let x = 4; x <= 20; x += 4) {
      state.player.x = x;
      nav = observeNavigation(nav, state);
    }
    nav = restoreNavigation(snapshotNavigation(nav));
    const plan = mode => planSurvival(state, goal, createSurvivalMemory(state, goal, nav, { sources: { [prefab]: mode } }));
    assert.notEqual(plan('pick').return_target?.kind, 'resource', 'Closed-phase hints must wait.');
    state.world.phase = opening;
    if (opening === 'night') state.inventory.equipped.hands = torch;
    assert.equal(plan('pick').command.verb, 'move_to');
    assert.equal(plan('pick').return_target.kind, 'resource');
    assert.equal(plan('off').return_target, undefined);
    state.targets = [{ ...patch, target_id: 'live-patch' }];
    assert.equal(plan('pick').return_target, undefined, 'Current inspection of a closed or picked patch supersedes a seasonal hint.');
    const prior = nav;
    nav = observeNavigation(nav, state);
    state.targets = [];
    state.player.x = 24;
    nav = restoreNavigation(snapshotNavigation(observeNavigation(nav, state)));
    assert.ok(nav.resources.some(r => r.closed_on_day === state.world.day));
    assert.equal(plan('pick').return_target, undefined, 'Do not loop back to a patch already checked in this opening.');
    state.world.day++;
    assert.equal(plan('pick').return_target.kind, 'resource');
    nav = prior;
    state.targets = [{ ...patch, target_id: 'live-patch', action: 'PICK' }];
    assert.deepEqual(plan('pick').command, { verb: 'harvest', args: { target_id: 'live-patch' } });
    // A remembered open patch can be inspected for digging even after its
    // original native ID and transient work_actions are gone.
    Object.assign(nav.resources[0], { action: 'PICK', required_tool: undefined });
    state.world.phase = 'day';
    state.inventory.equipped.hands = shovel;
    state.targets = [];
    assert.equal(plan('dig').return_target.kind, 'resource');
    state.targets = [{ ...patch, action: 'PICK', work_actions: ['DIG'], target_id: 'current-dig' }];
    assert.deepEqual(plan('dig').command, { verb: 'work', args: { target_id: 'current-dig', action: 'DIG' } });
  }
});

test('cave mushroom memory uses the replicated opening cycle while the lighting phase stays night', () => {
  const state = observation(), goal = { type: 'gather', product: 'green_cap', count: 2 };
  Object.assign(state.world, { shard: 'caves', phase: 'night', cave_phase: 'dusk', time_to_night: 0 });
  state.inventory.equipped.hands = addItem(state, 'lantern', { percent: 1 });
  addItem(state, 'torch', { percent: 1 });
  const patch = { ...looseDrop('green_cap', -10, 'old-cap'), prefab: 'green_mushroom',
    action: 'PICK', products: ['green_cap'] };
  let nav = observeNavigation(createNavigation(), { ...state, targets: [patch] });
  for (let x = 4; x <= 20; x += 4) {
    state.player.x = x;
    nav = observeNavigation(nav, state);
  }
  const plan = () => planSurvival(state, goal, createSurvivalMemory(state, goal, nav));
  assert.equal(plan().command.verb, 'move_to');
  assert.equal(plan().return_target?.kind, 'resource');
  state.world.cave_phase = 'night';
  assert.equal(plan().return_target, undefined);
  state.world.cave_phase = 'dusk';
  state.targets = [{ ...patch, target_id: 'fresh-cap' }];
  assert.deepEqual(plan().command, { verb: 'harvest', args: { target_id: 'fresh-cap' } });
  state.targets[0].action = 'DIG';
  nav = observeNavigation(nav, state);
  assert.equal(nav.resources.find(t => t.prefab === 'green_mushroom').closed_on_day, state.world.day);
});

test('day-eight reserve shortfall cannot fail idle maintenance or replace a blocked golden-axe objective', () => {
  const state = observation(), goal = { type: 'craft', recipe: 'goldenaxe', count: 1 };
  state.world.day = 8;
  state.player.hunger.current = 38;
  addItem(state, 'seeds', { count: 8, can_eat: true, hunger_value: 4.6875 });
  addItem(state, 'berries', { count: 1, can_eat: true, hunger_value: 9.375 });
  addItem(state, 'torch');
  state.inventory.counts.twigs = 9;
  state.recipes.goldenaxe = recipe('goldenaxe', { goldnugget: 2, twigs: 4 }, { can_build: false });
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { can_build: false });
  assert.equal(carriedFoodHunger(state), 46.875);
  assert.equal(eatPlannedMeals(state, goal), 9);
  const noRoute = planSurvival(state, goal);
  assert.equal(noRoute.status, 'blocked');
  assert.match(noRoute.reason, /goldnugget/);
  assert.equal(noRoute.safety, undefined);
  const maintenance = { type: 'survive', until_day: 9 };
  assert.equal(planSurvival(state, maintenance).status, 'waiting');
  state.inventory.items = state.inventory.items.filter(i => i.prefab === 'torch');
  state.player.hunger.current = 20;
  const urgent = planSurvival(state, maintenance);
  assert.equal(urgent.safety, 'food');
  assert.equal(urgent.status, 'blocked', 'With no edible reserve and no observed way to obtain food, the failure is real.');
});

test('golden tools use remembered gold before remote conversion inputs and search rocky terrain when neither is known', () => {
  const state = observation(), goal = { type: 'craft', recipe: 'goldenaxe', count: 1 };
  state.player.hunger.current = 38;
  addItem(state, 'seeds', { count: 10, can_eat: true, hunger_value: 4.6875 });
  addItem(state, 'torch');
  addItem(state, 'goldenpickaxe', { location: 'equipped', equipped: 'hands' });
  state.inventory.counts.twigs = 9;
  state.recipes.goldenaxe = recipe('goldenaxe', { goldnugget: 2, twigs: 4 }, { can_build: false });
  state.recipes.transmute_goldnugget = recipe('goldnugget', { nitre: 3 }, { can_build: false });
  const rock = { target_id: 'last-rock', x: -8, z: 0, prefab: 'rock2', action: 'MINE', required_tool: 'pickaxe',
    products: ['goldnugget'], approach: { reachable: true } };
  let nav = observeNavigation(createNavigation(), { ...state, targets: [rock] });
  for (let x = 4; x <= 36; x += 4) {
    state.player.x = x;
    nav = observeNavigation(nav, state);
  }
  const run = () => planSurvival(state, goal, createSurvivalMemory(state, goal, nav));
  assert.equal(eatPlannedMeals(state, goal), 10);
  assert.equal(run().return_target.target_id, 'last-rock');
  nav.resources[0].products = ['nitre'];
  assert.equal(run().return_target.target_id, 'last-rock', 'A verified nitre boulder still supports an active conversion.');
  nav.resources = [];
  state.fog_frontiers = [{ x: 48, z: 0, terrain_class: 'grassland' }, { x: 36, z: 12, terrain_class: 'rocky' }];
  nav = observeNavigation(nav, state);
  const field = run();
  assert.equal(field.exploration.need, 'goldnugget');
  assert.deepEqual(field.command.args, { x: 36, z: 12 });
});

test('lichen scout keeps passive clockworks out of its route without attacking them', () => {
  const state = caveScoutState();
  state.threats = [{prefab:'knight', target_id:'monster', distance:4, x:4, z:0, attackable:true, targeting_player:false}];
  state.exploration_points = [{x:12,z:0,passable:true},{x:-12,z:0,passable:true}];
  const step = planSurvival(state, lichenScout);
  assert.deepEqual(step.command, {verb:'move_to',args:{x:-12,z:0}});
  assert.equal(step.combat_target, undefined);
});

test('lichen scout fights a proven single pursuer only with worn armor, a weapon and verified covering light', () => {
  const state = caveScoutState();
  state.threats = [{prefab:'crawlinghorror', target_id:'shadow', distance:3, x:3, z:0, attackable:true, targeting_player:true}];
  state.targets = state.threats;
  state.exploration_points = [{x:-12,z:0,passable:true}];
  state.lights = [{x:0,z:0,radius:8}];
  addItem(state,'axe',{equipped:'hands',percent:1});
  const suit=addItem(state,'armorwood',{equipped:'body',percent:.9});
  assert.deepEqual(planSurvival(state,lichenScout).command,{verb:'attack',args:{target_id:'shadow'}});
  suit.percent=.08;
  const escape=planSurvival(state,lichenScout);
  assert.equal(escape.safety,'retreat');
  assert.equal(escape.command.verb,'equip');
  suit.percent=.9;
  state.lights=[];
  assert.notEqual(planSurvival(state,lichenScout).command.verb,'attack');
  state.lights=[{x:0,z:0,radius:8}];
  state.threats.push({...state.threats[0],target_id:'second',prefab:'terrorbeak'});
  assert.notEqual(planSurvival(state,lichenScout).command.verb,'attack');
});

test('lichen scout waits through a boxed-in pursuer and takes a newly observed short widening leg', () => {
  const state = caveScoutState();
  state.threats=[{prefab:'rook',target_id:'r',distance:3,x:3,z:0,targeting_player:true,attackable:true}];
  state.exploration_points=[{x:-4,z:0,passable:true}];
  state.obstacles=[{x:-2,z:0,clearance:1}];
  assert.equal(planSurvival(state,lichenScout).status,'waiting');
  state.obstacles=[];
  const widen=planSurvival(state,lichenScout);
  assert.deepEqual(widen.command,{verb:'move_to',args:{x:-4,z:0}});
  assert.equal(widen.safety,'retreat');
});

test('opportunistic shopping waits for the queued helmet before a large hunt', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'axe', { location:'equipped', equipped:'hands' });
  addItem(state, 'carrot', { count:8, can_eat:true, hunger_value:12.5 });
  state.targets = [{ target_id:'bird', prefab:'tallbird', attackable:true, distance:4, x:4, z:0 }];
  const hunt = { type:'hunt', product:'meat', count:4 };
  const choose = goals => rankShopping(state, goals, createSurvivalMemory(state, hunt), { x:12, z:0 });
  assert.equal(choose([hunt]).target_id, 'bird');
  assert.equal(choose([{ type:'craft', recipe:'footballhat', count:1 },hunt]), null);
});

test('shopping compares extra walking and breaks equal scores by list order', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5 });
  const goal = product => ({ type: 'gather', product, count: 4, x: 8, z: 2 });
  const site = (product, x, z) => ({ target_id: product, prefab: product, product, action: 'PICKUP',
    x, z, distance: Math.hypot(x, z), approach: { reachable: true } });
  state.targets = [site('flint', 2, 2), site('rocks', 5, 0)];
  const goals = [goal('flint'), goal('rocks')];
  const choose = () => rankShopping(state, goals, createSurvivalMemory(state, goals[0]), { x: 12, z: 0 });
  assert.equal(choose().target_id, 'rocks');
  assert.equal(choose().extra_distance, 0);
  state.targets[0] = site('flint', 4, 0);
  assert.equal(choose().target_id, 'flint');
  state.targets.reverse();
  assert.equal(choose().target_id, 'flint');
});

test('packed hunger shares the same sanity allowance across whole servings, stacks and beard', () => {
  const state = observation();
  state.player.hunger.current = 110;
  state.player.sanity = { current: 77, percent: 0.385 };
  addItem(state, 'meat', { count: 5, hunger_value: 25, sanity_value: -10, can_eat: true });
  addItem(state, 'carrot', { count: 2, hunger_value: 12.5, sanity_value: 0, can_eat: true });
  addItem(state, 'cutlichen', { count: 1, hunger_value: 12.5, health_value: 3, sanity_value: -5, can_eat: true });
  state.inventory.beard = { items: [{ item_id: 'stored', prefab: 'smallmeat', count: 3,
    hunger_value: 12.5, sanity_value: -10, can_eat: true }] };
  assert.equal(carriedFoodHunger(state), 62.5);
  state.inventory.items.reverse();
  assert.equal(carriedFoodHunger(state), 62.5);
  state.player.sanity = { current: 69, percent: 0.345 };
  assert.equal(carriedFoodHunger(state), 37.5);
  state.player.sanity = { current: 60, percent: 0.30 };
  assert.equal(carriedFoodHunger(state), 25);
  state.player.sanity = { current: 200, percent: 1 };
  assert.equal(carriedFoodHunger(state), 150);
});

test('ration totals protect two meats across beard and pack, and withdrawal precedes eating', () => {
  const state = observation();
  const goal = { type: 'survive', until_day: 8 };
  addItem(state, 'torch');
  const meat = addItem(state, 'meat', { count: 2, hunger_value: 25, can_eat: true, perish_percent: 0.85 });
  state.inventory.beard = { items: [{ item_id: 'beard1', prefab: 'smallmeat', count: 2,
    hunger_value: 10, can_eat: true, perish_percent: 0.3 }] };
  state.player.hunger.current = 31;
  assert.equal(carriedFoodHunger(state), 20);
  assert.deepEqual(planSurvival(state, goal).command, { verb: 'beard_transfer', args: { direction: 'withdraw', item_id: 'beard1' } });
  state.inventory.beard.items = [];
  const morsel = addItem(state, 'smallmeat', { count: 2, hunger_value: 10, can_eat: true });
  state.player.hunger.current = 14;
  assert.equal(planSurvival(state, goal).command.args.item_id, morsel.item_id);
  state.inventory.items = state.inventory.items.filter(item => item !== morsel);
  state.inventory.counts.smallmeat = 0;
  assert.equal(planSurvival(state, goal).command.args.item_id, meat.item_id);
});

test('mole bait is reserved during work, recovered before leaving, and never credited after loss', () => {
  const state = observation();
  addItem(state, 'torch');
  addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5 });
  addItem(state, 'axe', { location: 'equipped', equipped: 'hands' });
  const flint = addItem(state, 'flint', { count: 4 });
  const goal = { type: 'gather', product: 'twigs', count: 10 };
  const twig = { target_id: 'twig', prefab: 'sapling', product: 'twigs', x: 2, z: 0, distance: 2, action: 'PICK' };
  const ground = { target_id: 'split', prefab: 'flint', product: 'flint', x: 0, z: 0, distance: 0, action: 'PICKUP' };
  state.targets = [twig];
  state.mobs = [{ target_id: 'm', prefab: 'mole', distance: 6, attackable: false }];
  let memory = { ...createSurvivalMemory(state, goal), observed_at: 1000 };
  memory = recordSurvivalResult(memory, { verb: 'attack', args: { target_id: 'm' }, opportunistic_hunt: true,
    status: 'failed', error: 'The target is unavailable for this expedition' }, state);
  assert.deepEqual(memory.short_hunts, ['m']);
  const drop = planSurvival(state, goal, memory);
  assert.deepEqual(drop.command, { verb: 'drop_item', args: { item_id: flint.item_id } });
  memory = recordSurvivalResult(memory, { ...drop.command, bait_for: 'm', finished_at: 1000,
    status: 'succeeded', result: { target_id: 'split', x: 0, z: 0, dropped: true } }, state);
  assert.deepEqual(memory.short_hunts, []);
  state.targets = [ground, twig];
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, twig.target_id);
  state.targets = [ground];
  state.inventory.counts.twigs = goal.count;
  memory.observed_at = 10_000;
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  memory.observed_at = 20_999;
  assert.equal(planSurvival(state, goal, memory).status, 'waiting');
  const killed = recordSurvivalResult(memory, {verb:'attack',args:{target_id:'m'}, opportunistic_hunt:true,
    status:'succeeded',result:{prefab:'mole',killed:true}},state);
  assert.equal(planSurvival(state,goal,killed).command.args.target_id,ground.target_id);
  assert.equal(planSurvival(state, goal, { ...memory, observed_at: 21_000 }).command.args.target_id, ground.target_id);
  state.inventory.counts.twigs = 1;
  state.targets = [twig];
  state.mobs[0].attackable = true;
  state.targets.push({ ...state.mobs[0], x: 6, z: 0, action: 'ATTACK' });
  const hunt = planSurvival(state, goal, memory);
  assert.deepEqual(hunt.command, { verb: 'attack', args: { target_id: 'm', short_hunt: true } });
  const pickup = { ...ground, target_id: 'morsel', prefab: 'smallmeat', product: 'smallmeat' };
  state.targets = [twig, pickup];
  state.mobs = [];
  memory.interrupted_walk = { plan: { status: 'running', command: { verb: 'move_to', args: { x: 12, z: 0 } } } };
  memory = recordSurvivalResult(memory, { ...hunt.command, opportunistic_hunt: true,
    status: 'succeeded', result: { prefab: 'mole', killed: true } }, state);
  assert.equal(state.inventory.counts.smallmeat ?? 0, 0);
  assert.equal(planSurvival(state, goal, memory).command.args.target_id, 'morsel');
  state.targets = [twig];
  addItem(state, 'smallmeat', { hunger_value: 12.5, can_eat: true });
  assert.deepEqual(planSurvival(state, goal, memory).command, memory.interrupted_walk.plan.command);
});

test('partial cave-edge receipts distinguish interrupted landings, stalled exits, and sighted banks', () => {
  let map = { ...createNavigation(), last_day: 5 };
  const action = { args: { x: 8, z: 0 }, result: { from: { x: 0, z: 0 },
    landing: { x: 2, z: 0, web: true, passable: true }, end_reason: 'interrupted' } };
  map = recordEdgeLanding(map, action);
  assert.equal(map.edge_landings[0].landing.web, true);
  assert.equal(map.stalls.length, 0);
  action.result.end_reason = 'stalled';
  map = recordEdgeLanding(map, action);
  assert.equal(map.stalls[0].x, 2);
  assert.equal(map.stalls[0].dx, 1);
  assert.equal(map.edges.length, 0);
});

test('short mole hunts keep a carried lantern equipped or strike with empty hands', () => {
  for (const lantern of [false, true]) {
    const state = observation();
    state.targets = [{ target_id: 'mole', prefab: 'mole', distance: 2, x: 2, z: 0, action: 'ATTACK', attackable: true }];
    state.mobs = state.targets;
    addItem(state, 'torch');
    addItem(state, 'carrot', { count: 8, can_eat: true, hunger_value: 12.5 });
    if (lantern) {
      state.world.phase = 'night';
      addItem(state, 'lantern', { percent: 0.8, location: 'equipped', equipped: 'hands' });
    }
    const goal = { type: 'travel', waypoints: [{ x: 8, z: 0 }] };
    const plan = planSurvival(state, goal);
    assert.deepEqual(plan.command, { verb: 'attack', args: { target_id: 'mole', short_hunt: true } });
    assert.equal(survivalInterrupt(state, { walking: true, opportunisticLoot: true, destination: goal.waypoints[0] }).kind, 'short_hunt');
  }
});

test('RL combat planner never proactively engages surface clockworks or unarmored heavy mobs', () => {
  const state = observation();
  state.world.shard = 'surface';
  state.targets = [{ target_id: 'f1', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 10, z: 0, distance: 10, approach: { reachable: true } }];
  state.mobs = [{ target_id: 'b1', prefab: 'bishop', x: 15, z: 0, distance: 15, attackable: true, hostile: true }];
  state.threats = [{ target_id: 'b1', prefab: 'bishop', x: 15, z: 0, distance: 15, attackable: true, hostile: true }];
  state.exploration_points = [{ x: -12, z: 0, passable: true }, { x: 0, z: -12, passable: true }];
  const goal = { type: 'craft', recipe: 'pickaxe', count: 1 };
  const mem = createSurvivalMemory(state, goal, null, { combat_backend: 'lua' });

  // Unarmored Wilson must NEVER attack a surface bishop blocking flint; explore away instead.
  const unarmoredPlan = planSurvival(state, goal, mem);
  assert.notEqual(unarmoredPlan.command?.verb, 'attack', 'Unarmored Wilson must never engage a surface bishop');
  assert.equal(unarmoredPlan.command?.verb, 'move_to');

  // Even armored Wilson must NOT proactively engage a surface bishop (not on shopping list).
  addItem(state, 'footballhat', { percent: 1, location: 'equipped', equipped: 'head' });
  const armoredPlan = planSurvival(state, goal, mem);
  assert.notEqual(armoredPlan.command?.verb, 'attack', 'Armored Wilson must still avoid surface clockworks');

  // If a surface bishop actively targets Wilson, retreat instead of fighting.
  state.threats = [{ target_id: 'b1', prefab: 'bishop', x: 12, z: 0, distance: 12, attackable: true, hostile: true, targeting_player: true }];
  const targetedPlan = planSurvival(state, goal, mem);
  assert.notEqual(targetedPlan.command?.verb, 'attack', 'Targeted surface bishop must trigger retreat, not attack');
  assert.equal(targetedPlan.emergency_escape, true);

  // Unarmored Wilson must NEVER engage a merm blocking a resource or targeting him.
  const mermState = observation();
  mermState.world.shard = 'surface';
  mermState.targets = [{ target_id: 'f2', prefab: 'flint', product: 'flint', action: 'PICKUP', x: 12, z: 0, distance: 12, approach: { reachable: true } }];
  mermState.threats = [{ target_id: 'm1', prefab: 'merm', x: 14, z: 0, distance: 14, attackable: true, hostile: true }];
  mermState.exploration_points = [{ x: -12, z: 0, passable: true }];
  const mermMem = createSurvivalMemory(mermState, goal, null, { combat_backend: 'lua' });
  const mermBlockPlan = planSurvival(mermState, goal, mermMem);
  assert.notEqual(mermBlockPlan.command?.verb, 'attack', 'Unarmored Wilson must not engage a merm blocking flint');
  mermState.threats = [{ target_id: 'm1', prefab: 'merm', x: 7, z: 0, distance: 7, attackable: true, hostile: true, targeting_player: true }];
  const mermAggroPlan = planSurvival(mermState, goal, mermMem);
  assert.notEqual(mermAggroPlan.command?.verb, 'attack', 'Unarmored Wilson targeted by a merm must not engage');
  mermState.threats = [{ target_id: 't1', prefab: 'tallbird', x: 7, z: 0, distance: 7, attackable: true, hostile: true, targeting_player: true }];
  const tallbirdAggroPlan = planSurvival(mermState, goal, mermMem);
  assert.notEqual(tallbirdAggroPlan.command?.verb, 'attack', 'Unarmored Wilson targeted by a tallbird must escape');
  assert.equal(tallbirdAggroPlan.emergency_escape, true);

  // With local_control.passage active, strategicView must keep tallbirds/hazards so
  // planSurvival never repeatedly dispatches work/harvest right next to a tallbird
  // that survivalInterrupt will immediately cancel (pilot-04 regression).
  const passageState = observation();
  passageState.world.shard = 'surface';
  passageState.local_control = { passage: { maneuver: 'idle', defense_owns_movement: false } };
  passageState.targets = [
    { target_id: 's1', prefab: 'seeds', product: 'seeds', action: 'PICKUP', x: 4.4, z: 0, distance: 4.4, approach: { reachable: true } },
    { target_id: 'r1', prefab: 'rock2', products: ['rocks', 'goldnugget'], action: 'MINE', required_tool: 'pickaxe', x: 14, z: 0, distance: 14, approach: { reachable: true } },
  ];
  passageState.threats = [
    { target_id: 'tb1', prefab: 'tallbird', disposition: 'ignore', x: 9.0, z: 0, distance: 9.0, attackable: true, targeting_player: false },
  ];
  passageState.exploration_points = [{ x: -12, z: 0, passable: true }];
  addItem(passageState, 'pickaxe', { location: 'equipped', equipped: 'hands', percent: 1 });
  const passageMem = createSurvivalMemory(passageState, { type: 'gather', product: 'rocks', count: 10 }, null, { combat_backend: 'lua' });
  const passagePlan = planSurvival(passageState, { type: 'gather', product: 'rocks', count: 10 }, passageMem);
  assert.notEqual(passagePlan.command?.verb, 'work', 'strategicView must not blind planSurvival to a tallbird next to rock2');
  assert.notEqual(passagePlan.command?.verb, 'harvest', 'strategicView must not blind planSurvival to a tallbird next to seeds');
});

test('caves find_poi refuels carried lantern and does not stall in a blue_cap food-reserve loop at low sanity', () => {
  const state = caveScoutState();
  const goal = { type: 'find_poi', target: 'the_ruins' };
  const lantern = state.inventory.items[0];
  lantern.percent = 0.30;
  const bulb = addItem(state, 'lightbulb', { count: 12 });
  const refuelPlan = planSurvival(state, goal, createSurvivalMemory(state, goal));
  assert.deepEqual(refuelPlan.command, { verb: 'refuel_lantern', args: { item_id: lantern.item_id, fuel_id: bulb.item_id } },
    'find_poi in caves must auto-refuel the lantern using carried lightbulbs');

  // With lantern fueled, low sanity (35), moderate hunger (60), and nearby blue mushrooms,
  // find_poi must continue exploring rather than hijacking into an infinite blue_cap food-reserve loop.
  lantern.percent = 0.90;
  state.player.hunger.current = 60;
  state.player.sanity = { current: 35, percent: 0.175 };
  addItem(state, 'blue_cap', { count: 10, can_eat: true, hunger_value: 12.5, health_value: 20, sanity_value: -15 });
  state.targets = [
    { target_id: 'bm1', prefab: 'blue_mushroom', product: 'blue_cap', action: 'PICK', x: 3, z: 0, distance: 3, approach: { reachable: true } },
  ];
  state.exploration_points = [{ x: -12, z: 0, passable: true }];
  const movePlan = planSurvival(state, goal, createSurvivalMemory(state, goal));
  assert.equal(movePlan.command?.verb, 'move_to', 'find_poi in caves must not loop picking uncountable blue_caps at low sanity');
  assert.doesNotMatch(movePlan.reason ?? '', /Replenish the food reserve/);

  // Dropped combat lantern >8u away (e.g. 15u after kiting) must still be recovered,
  // even when hunger is <= 35 (pilot-05 attempt-2 regression).
  const dropState = caveScoutState();
  dropState.inventory.items = [];
  dropState.inventory.counts = { torch: 1, meat: 4 };
  dropState.inventory.equipped = {};
  const torch = addItem(dropState, 'torch', { percent: 0.28, location: 'equipped', equipped: 'hands' });
  addItem(dropState, 'meat', { count: 4, can_eat: true, hunger_value: 25, health_value: 1, sanity_value: -10 });
  dropState.player.hunger.current = 29;
  dropState.player.sanity = { current: 44, percent: 0.22 };
  dropState.targets = [
    { target_id: 'lan1', prefab: 'lantern', product: 'lantern', action: 'PICKUP', x: 0, z: -15, distance: 15, approach: { reachable: true } },
  ];
  dropState.lights = [{ target_id: 'lan1', prefab: 'lantern', x: 0, z: -15, radius: 12.5, min_radius: 0 }];
  dropState.exploration_points = [{ x: -12, z: 0, passable: true }];
  const dropMem = createSurvivalMemory(dropState, goal);
  dropMem.placed_lights = [{ target_id: 'lan1', prefab: 'lantern', x: 0, z: -15 }];
  const recoverPlan = planSurvival(dropState, goal, dropMem);
  assert.deepEqual(recoverPlan.command, { verb: 'harvest', args: { target_id: 'lan1' } },
    'Must recover dropped combat lantern at 15u even when hunger is 29');

  // If kiting carried Wilson 42u away (outside target vision), walk back to reacquire the dropped lantern.
  dropState.targets = [];
  dropMem.placed_lights = [{ target_id: 'lan1', prefab: 'lantern', x: 0, z: -42 }];
  const walkBackPlan = planSurvival(dropState, goal, dropMem);
  assert.equal(walkBackPlan.command?.verb, 'move_to');
  assert.equal(walkBackPlan.command?.args?.z, -42);

  // With meat carried in Caves at hunger 29 and sanity 44 (no dropped lantern), find_poi must NOT hijack into aimless food wandering.
  dropMem.placed_lights = [];
  const noHijackPlan = planSurvival(dropState, goal, dropMem);
  assert.equal(noHijackPlan.command?.verb, 'move_to');
  assert.doesNotMatch(noHijackPlan.reason ?? '', /Hunger is low/);
  assert.ok(torch.item_id);

  // Clear-stop cave healing: eat zero-sanity-cost heals or cutlichen at low HP without requiring blue_cap.
  const healState = caveScoutState();
  healState.local_control = { passage: { defense_owns_movement: false } };
  healState.player.health.current = 48;
  healState.player.hunger.current = 140;
  healState.player.sanity = { current: 60, percent: 0.30 };
  const lichen = addItem(healState, 'cutlichen', { count: 5, can_eat: true, hunger_value: 12.5, health_value: 3, sanity_value: -5 });
  assert.deepEqual(planSurvival(healState, goal, createSurvivalMemory(healState, goal)).command,
    { verb: 'eat', args: { item_id: lichen.item_id } }, 'Should eat cutlichen at clear cave stop when HP <= 60');
  const wings = addItem(healState, 'butterflywings', { count: 1, can_eat: true, hunger_value: 9.375, health_value: 8, sanity_value: 0 });
  assert.deepEqual(planSurvival(healState, goal, createSurvivalMemory(healState, goal)).command,
    { verb: 'eat', args: { item_id: wings.item_id } }, 'Should prefer zero-sanity-cost heals over cutlichen');

  // Caves find_poi must not step across visible dropperwebs on non-BRICK turf or spam webbed cone retries.
  const webState = caveScoutState();
  webState.terrain = { terrain_type: 'FUNGUS', passable: true };
  webState.structures = [{ prefab: 'dropperweb', target_id: 'dw1', x: 10, z: 0 }];
  webState.exploration_points = [
    { x: 20, z: 0, passable: true },
    { x: -16, z: 0, passable: true },
  ];
  const webPlan = planSurvival(webState, goal, createSurvivalMemory(webState, goal));
  assert.equal(webPlan.command?.verb, 'move_to');
  assert.equal(webPlan.command?.args?.x, -16, 'Must avoid exploration leg crossing dropperweb at (10, 0)');

  // Caves craft(lantern) must not hijack into low-hunger wandering when Wilson already carries fallback rations (blue_cap/meat).
  const craftState = caveScoutState();
  craftState.inventory.items = craftState.inventory.items.filter(i => i.prefab !== 'lantern');
  craftState.inventory.counts.lantern = 0;
  craftState.inventory.equipped.hands = addItem(craftState, 'torch', { percent: 0.9, location: 'equipped', equipped: 'hands' });
  craftState.lights = [{ target_id: 'fc1', prefab: 'flower_cave', x: 0, z: 0, radius: 8, min_radius: 0 }];
  craftState.player.hunger.current = 26;
  craftState.player.sanity = { current: 24, percent: 0.12 };
  addItem(craftState, 'blue_cap', { count: 7, can_eat: true, hunger_value: 12.5, health_value: 20, sanity_value: -15 });
  addItem(craftState, 'cutgrass', { count: 8 });
  addItem(craftState, 'twigs', { count: 6 });
  addItem(craftState, 'lightbulb', { count: 10 });
  craftState.recipes.rope = recipe('rope', { cutgrass: 3 });
  craftState.recipes.lantern = recipe('lantern', { lightbulb: 2, twigs: 3, rope: 2 }, { can_build: false });
  const craftGoal = { type: 'craft', recipe: 'lantern', count: 1 };
  const craftPlan = planSurvival(craftState, craftGoal, createSurvivalMemory(craftState, craftGoal));
  assert.equal(craftPlan.command?.verb, 'craft', `Should craft rope prerequisite directly instead of food wandering: ${JSON.stringify(craftPlan)}`);
  assert.equal(craftPlan.command?.args?.recipe, 'rope');

  // When Wilson is already within 7.5u of a dropperweb, explore() must still allow stepping AWAY instead of blocking 360 degrees.
  const insideWebState = caveScoutState();
  insideWebState.terrain = { terrain_type: 'FUNGUS', passable: true };
  insideWebState.structures = [{ prefab: 'dropperweb', target_id: 'dw1', x: 4.5, z: 0 }];
  insideWebState.exploration_points = [
    { x: 10, z: 0, passable: true },
    { x: -16, z: 0, passable: true },
  ];
  const awayPlan = planSurvival(insideWebState, goal, createSurvivalMemory(insideWebState, goal));
  assert.equal(awayPlan.command?.verb, 'move_to', 'Must allow stepping away from dropperweb when origin is inside 7.5u halo');
  assert.equal(awayPlan.command?.args?.x, -16);

  // In Caves at low HP + low sanity, Wilson must collect nearby open blue_mushrooms (skipping webbed ones) and eat blue_caps to heal.
  const capForageState = caveScoutState();
  capForageState.terrain = { terrain_type: 'FUNGUS', passable: true };
  capForageState.player.health.current = 45;
  capForageState.player.sanity = { current: 22, percent: 0.11 };
  capForageState.structures = [{ prefab: 'dropperweb', target_id: 'dw2', x: 10, z: 0 }];
  capForageState.targets = [
    { target_id: 'bm_web', prefab: 'blue_mushroom', product: 'blue_cap', action: 'PICK', x: 8, z: 0, distance: 8, approach: { reachable: true } },
    { target_id: 'bm_safe', prefab: 'blue_mushroom', product: 'blue_cap', action: 'PICK', x: -14, z: 0, distance: 14, approach: { reachable: true } },
  ];
  const capForagePlan = planSurvival(capForageState, goal, createSurvivalMemory(capForageState, goal));
  assert.deepEqual(capForagePlan.command, { verb: 'harvest', args: { target_id: 'bm_safe' } }, 'Should harvest safe open blue_mushroom at low HP');
  const carriedCap = addItem(capForageState, 'blue_cap', { count: 1, can_eat: true, hunger_value: 12.5, health_value: 20, sanity_value: -15 });
  capForageState.local_control = { passage: { defense_owns_movement: false } };
  const capHealPlan = planSurvival(capForageState, goal, createSurvivalMemory(capForageState, goal));
  assert.deepEqual(capHealPlan.command, { verb: 'eat', args: { item_id: carriedCap.item_id } }, 'Should eat blue_cap at HP <= 65 when sanity is already <= 35');

  // Loose meat in Caves must be re-stowed into beard_sack_2 when slots are available so Bunnymen do not aggro.
  const beardState = caveScoutState();
  beardState.player.hunger.current = 40;
  beardState.inventory.beard = { slots: 2, items: [] };
  const looseMeat = addItem(beardState, 'meat', { count: 3, can_eat: true, hunger_value: 25, sanity_value: -10, perish_percent: 0.5 });
  const stowPlan = planSurvival(beardState, goal, createSurvivalMemory(beardState, goal));
  assert.deepEqual(stowPlan.command, { verb: 'beard_transfer', args: { direction: 'store', item_id: looseMeat.item_id } });

  // Stale held frontier in find_poi must be overridden when another frontier has >=1.6x MapUNet score (even if held bonus >= 12).
  const heldState = caveScoutState();
  heldState.fog_frontiers = [
    { x: 25, z: 0, native_route: true },
    { x: -25, z: 0, native_route: true },
  ];
  const heldNav = {
    ...createNavigation(),
    last: 1,
    nodes: [{ id: 1, x: 0, z: 0 }, { id: 2, x: 25, z: 0 }, { id: 3, x: -25, z: 0 }],
    edges: [[1, 2], [1, 3]],
    frontiers: [{ x: 25, z: 0, anchor: 1 }, { x: -25, z: 0, anchor: 1 }],
    destinations: [{ need: 'biome_ruins_all', kind: 'frontier', x: -25, z: 0, anchor: 1 }],
  };
  const heldMem = {
    ...createSurvivalMemory(heldState, goal, heldNav),
    map_prediction: {
      need: 'biome_ruins_all',
      prediction: {
        max_fog_prob: 0.80,
        ranked_frontiers: [
          { x: 25, z: 0, score: 0.12 },
          { x: -25, z: 0, score: 0.03 }, // bonus ~14 (>= 12), but 4x weaker than (25, 0)!
        ],
      },
    },
  };
  const overridePlan = planSurvival(heldState, goal, heldMem);
  assert.equal(overridePlan.command?.verb, 'move_to');
  assert.equal(overridePlan.command?.args?.x, 25, 'Should override stale held frontier when new frontier has >=1.6x MapUNet score');

  // Explicit Caves travel at low hunger with no visible food must keep following waypoints instead of wandering blindly.
  const travelState = caveScoutState();
  travelState.player.hunger.current = 12;
  const travelGoal = { type: 'travel', waypoints: [{ x: 20, z: 0 }] };
  const travelPlan = planSurvival(travelState, travelGoal, createSurvivalMemory(travelState, travelGoal));
  assert.equal(travelPlan.command?.verb, 'move_to');
  assert.equal(travelPlan.command?.args?.x, 20, 'Caves travel must not hijack into blind food exploration when no local food is visible');

  // Caves recover must eat carried blue_cap and forage cave heals instead of waiting for surface daylight butterflies.
  const recState = caveScoutState();
  recState.player.health = { current: 39, max: 150, percent: 39 / 150 };
  recState.player.sanity = { current: 0, max: 200, percent: 0 };
  recState.player.moving = true;
  const recCap = addItem(recState, 'blue_cap', { count: 4, can_eat: true, hunger_value: 12.5, health_value: 20, sanity_value: -15 });
  const recGoal = { type: 'recover', target_health: 100 };
  const recEatPlan = planSurvival(recState, recGoal, createSurvivalMemory(recState, recGoal));
  assert.deepEqual(recEatPlan.command, { verb: 'eat', args: { item_id: recCap.item_id } }, 'Caves recover must immediately eat carried blue_cap');
  recState.inventory.items = recState.inventory.items.filter(i => i.prefab !== 'blue_cap');
  recState.inventory.counts.blue_cap = 0;
  recState.targets = [
    { target_id: 'bm_rec', prefab: 'blue_mushroom', product: 'blue_cap', action: 'PICK', x: 10, z: 0, distance: 10, approach: { reachable: true } },
  ];
  const recForagePlan = planSurvival(recState, recGoal, createSurvivalMemory(recState, recGoal));
  assert.deepEqual(recForagePlan.command, { verb: 'harvest', args: { target_id: 'bm_rec' } }, 'Caves recover must forage cave healing food instead of waiting for daylight butterflies');
});
