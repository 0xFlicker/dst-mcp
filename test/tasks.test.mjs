import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

function observed(overrides = {}) {
  return {
    lifecycle: 'in_game', player: { x: 0, z: 0, busy: false, controls_enabled: true, movement_prediction: false,
      health: { current: 150 }, hunger: { current: 100 } },
    world: { day: 1, phase: 'day', time_to_night: 300 },
    inventory: { counts: { torch: 1 }, items: [{ item_id: '10', prefab: 'torch', count: 1, location: 'inventory', percent: 1 }], equipped: {} },
    targets: [{ target_id: '20', prefab: 'grass', action: 'PICK', product: 'cutgrass', distance: 2 }],
    recipes: {}, ...overrides,
  };
}
function harness() {
  let time = 1000, seq = 0;
  const b = new GameBridge({ clock: () => time });
  const exchange = (observation = observed(), results = [], session = 'a') => b.exchange({
    session, seq: ++seq, lifecycle: observation.lifecycle, observation, results,
  });
  exchange();
  return { b, exchange, advance: ms => { time += ms; } };
}
const start = b => b.tasks.start({ type: 'gather', product: 'cutgrass', count: 1 }, 60);

test('a native defense armor swap retains the exact backpack for recovery', () => {
  const { b, exchange } = harness();
  const frame = observed();
  frame.inventory.equipped.body = { prefab: 'backpack', item_id: '51' };
  frame.targets[0] = { ...frame.targets[0], x: 2, z: 0, approach: { reachable: true } };
  exchange(frame);
  const task = start(b);
  const work = exchange(frame).command;
  assert.equal(work.verb, 'harvest');

  frame.inventory.equipped.body = { prefab: 'armorwood', item_id: '61' };
  frame.local_control = { owner_id: task.id, encounter: { active: true, prefab: 'spider' } };
  frame.targets.push(
    { prefab: 'backpack', product: 'backpack', action: 'PICKUP', target_id: '51', x: 1, z: 0, approach: { reachable: true } },
    { prefab: 'backpack', product: 'backpack', action: 'PICKUP', target_id: '52', x: 0, z: 0, approach: { reachable: true } },
  );
  assert.equal(exchange(frame, [{ id: work.id, status: 'cancelled' }]).command, null);

  frame.local_control.encounter = null;
  const recovery = exchange(frame).command;
  assert.deepEqual([recovery.verb, recovery.args], ['harvest', { target_id: '51' }]);
});

test('autonomous play interrupts the old walk after defense to recover its backpack', () => {
  const { b, exchange } = harness();
  const frame = observed({ targets: [], exploration_points: [{ x: 12, z: 0, passable: true, web: false }] });
  frame.player.prefab = 'wilson';
  frame.inventory.equipped.body = { prefab: 'backpack', item_id: '51' };
  exchange(frame);
  const play = b.play.start({ shopping_list: [{ type: 'gather', product: 'cutgrass', count: 1 }] });
  exchange(frame);
  const walk = exchange(frame).command;
  assert.equal(walk.verb, 'move_to');

  frame.inventory.equipped.body = { prefab: 'armorwood', item_id: '61' };
  frame.targets = [{ prefab: 'backpack', product: 'backpack', action: 'PICKUP', target_id: '51', x: 1, z: 0,
    approach: { reachable: true } }];
  frame.local_control = { owner_id: play.id, encounter: { active: true, prefab: 'spider' }, suspended_command_id: walk.id };
  assert.equal(exchange(frame).command?.id, walk.id);

  frame.local_control.encounter = null;
  delete frame.local_control.suspended_command_id;
  assert.equal(exchange(frame).command, null);
  const stop = exchange(frame).command;
  assert.deepEqual([stop.verb, stop.args], ['stop', { action_id: walk.id }]);
  const recovery = exchange(frame, [
    { id: walk.id, status: 'cancelled' },
    { id: stop.id, status: 'succeeded', result: { owner_retained: true } },
  ]).command;
  assert.deepEqual([recovery.verb, recovery.args], ['harvest', { target_id: '51' }]);
});

test('an active night mining task collects replacement ingredients without crafting a second torch', () => {
  const { b, exchange } = harness();
  const state = observed();
  state.world.phase = 'night';
  state.player.skills = ['wilson_torch_7'];
  const torch = state.inventory.items[0];
  torch.location = 'equipped';
  state.inventory.equipped.hands = torch;
  state.inventory.items.push({ item_id: '11', prefab: 'pickaxe', location: 'inventory', percent: 1 });
  Object.assign(state.inventory.counts, { pickaxe: 1, twigs: 6, cutgrass: 1 });
  state.recipes.torch = { product: 'torch', can_build: false, ingredients: [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }] };
  state.targets = [{ target_id: 'rock', prefab: 'rock1', action: 'MINE', products: ['rocks'], x: 12, z: 0, distance: 12 },
    { target_id: 'grass', prefab: 'grass', action: 'PICK', product: 'cutgrass', x: -10, z: 0, distance: 10 }];
  exchange(state);
  b.tasks.start({ type: 'gather', product: 'rocks', count: 1 });
  const pickup = exchange(state).command;
  assert.deepEqual([pickup.verb, pickup.args], ['harvest', { target_id: 'grass' }]);
  state.targets = [];
  state.inventory.counts.cutgrass = 2;
  state.recipes.torch.can_build = true;
  const next = exchange(state, [{ id: pickup.id, status: 'succeeded', result: { product: 'cutgrass', gained: 1 } }]).command;
  assert.notEqual(next?.args?.recipe, 'torch');
  assert.equal(state.inventory.counts.torch, 1);
  assert.equal(state.inventory.counts.cutgrass, 2);
});

function startNewScienceMachine() {
  const runtime = harness();
  const state = observed({ targets: [], structures: [], recipes: {
    researchlab: { product: 'researchlab', structure: true, can_build: true, placement: { x: 1, z: 0 },
      ingredients: [{ prefab: 'goldnugget', amount: 1 }, { prefab: 'log', amount: 4 }, { prefab: 'rocks', amount: 4 }] },
    backpack: { product: 'backpack', can_build: false, needs_prototyper: true, technology: { SCIENCE: 1 },
      ingredients: [{ prefab: 'cutgrass', amount: 4 }, { prefab: 'twigs', amount: 4 }] },
  } });
  Object.assign(state.inventory.counts, { cutgrass: 4, twigs: 4, goldnugget: 1, log: 4, rocks: 4 });
  runtime.exchange(state);
  const task = runtime.b.tasks.start({ type: 'science_and_backpack' }, 60);
  const craft = runtime.exchange(state).command;
  assert.equal(craft.args.recipe, 'researchlab');
  state.structures = [{ target_id: 'new-lab', prefab: 'researchlab', x: 1, z: 0 }];
  Object.assign(state.inventory.counts, { goldnugget: 0, log: 0, rocks: 0 });
  state.recipes.researchlab.can_build = false;
  assert.equal(runtime.exchange(state, [{ id: craft.id, status: 'succeeded',
    result: { recipe: 'researchlab', product: 'researchlab', target_id: 'new-lab', built: true } }]).command, null);
  return { ...runtime, state, task };
}

test('a newly built science machine waits for the next recipe replica then continues crafting', () => {
  const { b, exchange, advance, state, task } = startNewScienceMachine();
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.match(b.tasks.status(task.id).reason, /newly built science machine/);
  advance(211);
  state.recipes.backpack.can_build = true;
  state.recipes.backpack.needs_prototyper = false;
  const craft = exchange(state).command;
  assert.deepEqual({ verb: craft.verb, args: craft.args }, { verb: 'craft', args: { recipe: 'backpack' } });
  const pack = { item_id: 'pack', prefab: 'backpack', count: 1, location: 'equipped', equipped: 'body' };
  state.inventory.items.push(pack);
  state.inventory.equipped.body = pack;
  state.inventory.counts.backpack = 1;
  exchange(state, [{ id: craft.id, status: 'succeeded', result: { gained: 1 } }]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

test('new science machine readiness has a fixed three-second deadline', () => {
  const { b, exchange, advance, state, task } = startNewScienceMachine();
  advance(2999);
  assert.equal(exchange(state).command, null);
  assert.equal(b.tasks.status(task.id).status, 'running');
  advance(1);
  assert.equal(exchange(state).command, null);
  assert.equal(b.tasks.status(task.id).status, 'failed');
  assert.match(b.tasks.status(task.id).reason, /did not enable backpack within 3 seconds/);
});

test('native spider defense suspends gathering and both work budgets, then resumes the same command', () => {
  const { b, exchange, advance } = harness();
  const frame = observed();
  exchange(frame);
  const task = start(b);
  const harvest = exchange(frame).command;
  const actionDeadline = b.active.deadline;
  const taskDeadline = b.tasks.active.deadline;
  frame.threats = [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 4, z: 0, distance: 4 }];
  frame.local_control = { owner_id: task.id, encounter: { active: true, phase: 'counter', prefab: 'spider' }, suspended_command_id: harvest.id };
  advance(95000);
  assert.equal(b.tasks.status(task.id).status, 'running');
  const defending = exchange(frame);
  assert.equal(defending.command.id, harvest.id, 'Deduplicated delivery cannot replace suspended native work.');
  assert.equal(defending.control.intent, 'run');
  assert.equal(b.active.deadline, actionDeadline + 95000);
  assert.equal(b.tasks.active.deadline, taskDeadline + 95000);
  assert.equal(b.action(harvest.id).status, 'running');
  assert.equal(b.tasks.status(task.id).steps, 0);
  assert.deepEqual(b.tasks.active.memory.failed_targets, []);
  frame.player.health.current = 17;
  assert.equal(exchange(frame).command.id, harvest.id);
  frame.threats = [];
  frame.local_control = { owner_id: task.id, encounter: null };
  assert.equal(exchange(frame).command.id, harvest.id);
  frame.inventory.counts.cutgrass = 1;
  exchange(frame, [{ id: harvest.id, status: 'succeeded', result: { gained: 1 } }]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
  assert.equal(b.tasks.status(task.id).recent_actions.length, 1);
  assert.ok([...b.actions.values()].every(action => action.verb !== 'stop'));
});

test('a hunting walk yields to armor preparation and reacquires the bird after stopping', () => {
  for (const present of [true,false]) {
    const { b, exchange } = harness();
    const frame = observed({ targets: [], threats: [], mobs: [], world: { day:3, phase:'day', shard:'surface' },
      exploration_points: [{ x:18, z:0, passable:true }, { x:-10, z:0, passable:true }],
      local_control: { passage: { maneuver:'continue' } } });
    frame.inventory.equipped.body = { prefab: 'backpack', item_id: '51' };
    for (const prefab of ['spear','armorwood']) {
      frame.inventory.items.push({ prefab, item_id:prefab, location:'inventory', count:1, percent:1 });
      frame.inventory.counts[prefab] = 1;
    }
    exchange(frame);
    b.tasks.start({ type:'hunt', product:'meat', count:4 });
    const walk = exchange(frame).command;
    assert.equal(walk.verb,'move_to');
    const bird = { target_id:'bird', prefab:'tallbird', attackable:true, x:24, z:0, distance:24, approach:{reachable:true} };
    frame.targets = [{...bird,approach:{reachable:false}}];
    assert.equal(exchange(frame).command.id, walk.id);
    frame.targets = [bird,{...bird,target_id:'other',x:28,distance:28}];
    assert.equal(exchange(frame).command.id, walk.id);
    frame.targets = [bird];
    assert.equal(exchange(frame).command, null);
    const stop = exchange(frame).command;
    assert.deepEqual([stop.verb,stop.args], ['stop',{action_id:walk.id}]);
    frame.targets = present ? [{...bird,target_id:'fresh'}] : [];
    const reply = exchange(frame,[{id:walk.id,status:'cancelled'},
      {id:stop.id,status:'succeeded',result:{owner_retained:true}}]);
    if (present) {
      assert.equal(reply.native_rl_mode.active, true);
      assert.equal(reply.native_rl_mode.backend, 'lua');
      assert.equal(reply.native_rl_mode.task_mode, 4);
      assert.deepEqual(reply.native_rl_mode.target_ids, ['fresh']);
    } else assert.equal(reply.command.verb, 'move_to');
    assert.deepEqual(b.tasks.active.memory.failed_moves, []);
  }
});

test('tallbird recovery stays inside its native_rl encounter without blacklisting or duplicate re-arming', () => {
  const { b, exchange, advance } = harness();
  const axe = { item_id: 'axe', prefab: 'axe', count: 1, location: 'equipped', equipped: 'hands' };
  const bird = { target_id: 'bird', prefab: 'tallbird', attackable: true, targeting_player: true, x: 0, z: -1.8, distance: 1.8 };
  const frame = observed({ targets: [bird], threats: [bird] });
  frame.inventory.items.push(axe);
  frame.inventory.equipped.hands = axe;
  exchange(frame);
  const task = b.tasks.start({ type: 'hunt', product: 'meat', count: 2 });
  const armed = exchange(frame).native_rl_mode;
  assert.equal(armed.active, true);
  assert.equal(armed.backend, 'lua');
  assert.equal(armed.task_mode, 4);
  assert.deepEqual(armed.target_ids, ['bird']);
  for (let step = 1; step <= 5; step++) {
    advance(1000);
    frame.native_rl = { active: true, backend: 'lua', activation_id: armed.activation_id, step };
    const tick = exchange(frame);
    assert.equal(tick.native_rl_mode.active, true);
    assert.equal(tick.native_rl_mode.activation_id, armed.activation_id);
    assert.equal(b.tasks.status(task.id).steps, 0);
    assert.deepEqual(b.tasks.active.memory.failed_targets, []);
  }
  frame.native_rl = { active: false, backend: 'lua', last_receipt: { seq: 1, activation_id: armed.activation_id, handoff_reason: 'targets_defeated' } };
  frame.threats = [];
  frame.targets = [];
  frame.inventory.counts.meat = 2;
  exchange(frame);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

for (const prefab of ['spider_warrior', 'hound', 'firehound', 'icehound', 'pigman']) {
  test(`a targeting ${prefab} is handled by native_rl combat without abandoning the resource task`, () => {
    const { b, exchange } = harness();
    const frame = observed();
    const spear = { item_id: 'spear', prefab: 'spear', count: 1, location: 'equipped', equipped: 'hands' };
    frame.inventory.items.push(spear);
    frame.inventory.equipped.hands = spear;
    frame.threats = [{ target_id: 'opponent', prefab, attackable: true, targeting_player: true, x: 4, z: 0, distance: 4 }];
    exchange(frame);
    const task = start(b);
    const armed = exchange(frame).native_rl_mode;
    assert.equal(armed.active, true);
    assert.equal(armed.backend, 'lua');
    assert.equal(armed.hz, 10);
    assert.equal(armed.task_mode, 1);
    assert.deepEqual(armed.target_ids, ['opponent']);
    assert.equal(b.tasks.status(task.id).emergency_retreat, false);
    frame.player.health.current = 12;
    frame.native_rl = { active: true, backend: 'lua', activation_id: armed.activation_id, step: 3 };
    assert.equal(exchange(frame).native_rl_mode.activation_id, armed.activation_id);
    frame.threats = [];
    frame.native_rl = { active: false, backend: 'lua', last_receipt: { seq: 1, activation_id: armed.activation_id, handoff_reason: 'threats_cleared' } };
    assert.equal(exchange(frame).command.verb, 'harvest');
    assert.equal(b.tasks.status(task.id).status, 'running');
  });
}

test('play task ownership is exclusive and blocked failures are distinct from lost telemetry', () => {
  const { b, exchange } = harness();
  const play = b.play;
  b.play = { active: { id: 'play-owner' }, expire() {}, update() {}, public: job => ({ id: job.id }) };
  assert.throws(() => b.tasks.start({ type: 'gather', product: 'rocks', count: 1 }), /play session owns/);
  const task = b.tasks.start({ type: 'gather', product: 'rocks', count: 1 }, undefined, { playId: 'play-owner' });
  assert.equal(b.tasks.active.playId, 'play-owner');
  exchange(observed({ targets: [], exploration_points: [] }));
  assert.equal(b.tasks.status(task.id).status, 'failed');
  assert.equal(b.tasks.status(task.id).failure_kind, 'blocked');
  b.play = play;
  const next = start(b);
  b.tasks.finish(b.tasks.active, 'failed', 'Lost telemetry.', 'telemetry');
  assert.equal(b.tasks.status(next.id).failure_kind, 'telemetry');
});

test('delegation only advances on fresh telemetry and requires observed inventory gain', () => {
  const { b, exchange } = harness();
  const task = start(b);
  assert.equal(b.active, null);
  const child = exchange().command;
  assert.equal(child.verb, 'harvest');
  assert.equal(exchange().command.id, child.id, 'Delivery retries retain the same native command');
  exchange(observed(), [{ id: child.id, status: 'succeeded', result: { gained: 1 } }]);
  assert.equal(b.tasks.status(task.id).status, 'running', 'A command claim cannot invent inventory');
  const next = b.active;
  exchange(observed({ inventory: { counts: { cutgrass: 1 }, items: [], equipped: {} } }), [
    { id: next.id, status: 'succeeded', result: { gained: 1 } },
  ]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

test('manual takeover cancels task and releases controls without resuming it', () => {
  const { b, exchange } = harness();
  const task = start(b), child = exchange().command;
  assert.throws(() => b.command('craft', { recipe: 'torch' }), /task is active/);
  const stop = b.command('stop', {});
  assert.equal(b.action(child.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).status, 'cancelled');
  assert.equal(exchange().command.id, stop.id);
  assert.equal(exchange(observed(), [{ id: stop.id, status: 'succeeded' }]).command, null);
});

test('a same-session transport gap preserves a task and reconciles its original child', () => {
  const { b, exchange, advance } = harness();
  const task = start(b), child = exchange().command;
  advance(6000);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.action(child.id).status, 'running');
  assert.equal(exchange(observed({ local_control: { owner_id: task.id, encounter: null } })).command.id, child.id);
  assert.equal(b.pendingStop, null);
});

test('task deadline during explicit combat requests disengagement before terminal failure', () => {
  const { b, exchange, advance } = harness();
  const frame = observed({ threats: [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }] });
  const axe = { item_id: 'axe', prefab: 'axe', count: 1, location: 'equipped', equipped: 'hands' };
  frame.inventory.items.push(axe);
  frame.inventory.equipped.hands = axe;
  exchange(frame);
  const task = b.tasks.start({ type: 'gather', product: 'cutgrass', count: 1 }, 30);
  const armed = exchange(frame).native_rl_mode;
  assert.equal(armed.active, true);
  frame.native_rl = { active: true, backend: 'lua', activation_id: armed.activation_id };
  advance(31000);
  const response = exchange(frame);
  assert.equal(response.control.intent, 'disengage');
  assert.equal(b.tasks.status(task.id).status, 'running');
  frame.native_rl = { active: false, backend: 'lua', last_receipt: { seq: 1, activation_id: armed.activation_id, handoff_reason: 'disengaged' } };
  frame.threats = [];
  const cleared = exchange(frame);
  assert.equal(b.tasks.status(task.id).failure_kind, 'deadline');
  assert.equal(cleared.command.verb, 'stop');
});

test('a native_rl controller fault terminates the task visibly without blacklisting its opponent', () => {
  const { b, exchange } = harness();
  const frame = observed({ threats: [{ target_id: 'spider', prefab: 'spider', attackable: true, targeting_player: true, x: 2, z: 0, distance: 2 }] });
  const axe = { item_id: 'axe', prefab: 'axe', count: 1, location: 'equipped', equipped: 'hands' };
  frame.inventory.items.push(axe);
  frame.inventory.equipped.hands = axe;
  exchange(frame);
  const task = start(b);
  const armed = exchange(frame).native_rl_mode;
  assert.equal(armed.active, true);
  frame.native_rl = { active: false, revoked_activation_id: armed.activation_id, revoked_status: 'failed', revoked_reason: 'Replica unavailable.' };
  exchange(frame);
  assert.equal(b.tasks.status(task.id).failure_kind, 'fatal');
  assert.match(b.tasks.status(task.id).reason, /Replica unavailable/);
  assert.deepEqual(b.tasks.jobs.get(task.id).memory.failed_targets, []);
});

test('map inspection pauses task and action clocks without revoking ownership', () => {
  const { b, exchange, advance } = harness();
  const task = start(b), child = exchange().command;
  advance(95000);
  const frame = observed({ local_control: { owner_id: task.id, paused: true, encounter: null } });
  const response = exchange(frame);
  assert.equal(response.command.id, child.id);
  assert.equal(b.snapshot().autonomy.state, 'paused');
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(response.control.intent, 'run');
  frame.local_control.paused = false;
  assert.equal(exchange(frame).command.id, child.id);
});

test('session replacement never delivers old task actions or stops to the new world', () => {
  const { b, exchange } = harness();
  const task = start(b);
  exchange();
  assert.equal(exchange(observed(), [], 'b').command, null);
  assert.equal(b.tasks.status(task.id).status, 'failed');
});

test('night lighting interrupts work with a native stop before any replacement action', () => {
  const { b, exchange } = harness();
  const task = start(b), child = exchange().command;
  const dark = observed({ world: { day: 1, phase: 'night', time_to_night: 0 } });
  assert.equal(exchange(dark).command, null);
  assert.equal(b.action(child.id).status, 'cancelled');
  const stop = exchange(dark).command;
  assert.equal(stop.verb, 'stop');
  const resumed = exchange(dark, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(resumed.verb, 'equip');
  assert.equal(b.tasks.status(task.id).status, 'running');
});

test('task budget expiry cancels the active child and queues native stop', () => {
  const { b, exchange, advance } = harness();
  const task = start(b);
  exchange();
  // Keep the client alive without completing the action, then pass task budget.
  for (let i = 0; i < 12; i++) { advance(4900); exchange(); }
  advance(2000);
  assert.equal(b.tasks.status(task.id).status, 'failed');
  assert.match(b.tasks.status(task.id).reason, /time budget/);
  assert.equal(exchange().command.verb, 'stop');
});

test('Wilson picks up loose raw meat appearing mid-walk and then resumes the same waypoint', () => {
  const { b, exchange } = harness();
  const frame = observed({ targets: [] });
  exchange(frame);
  const waypoint = { x: 12, z: 0 };
  const task = b.tasks.start({ type: 'travel', waypoints: [waypoint] }, 60);
  const walk = exchange(frame).command;
  assert.equal(walk.verb, 'move_to');
  frame.player.x = 4;
  frame.targets = [{ target_id: '106045', prefab: 'meat', product: 'meat', action: 'PICKUP',
    x: 4.85, z: 0, distance: 0.85, approach: { reachable: true } }];
  assert.equal(exchange(frame).command, null);
  assert.equal(b.action(walk.id).status, 'cancelled');
  const stop = exchange(frame).command;
  assert.equal(stop.verb, 'stop');
  const pickup = exchange(frame, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(pickup.verb, 'harvest');
  assert.equal(pickup.args.target_id, '106045');
  frame.targets = [];
  frame.inventory.counts.meat = 1;
  const resume = exchange(frame, [{ id: pickup.id, status: 'succeeded',
    result: { gained: 1, product: 'meat' } }]).command;
  assert.equal(resume.verb, 'move_to');
  assert.deepEqual(resume.args, waypoint);
  assert.deepEqual(b.tasks.jobs.get(task.id).memory.failed_targets, []);
});

test('damage and positive low health do not arbitrarily terminate a task', () => {
  const { b, exchange } = harness();
  const task = start(b), child = exchange().command;
  exchange(observed({ player: { x: 0, z: 0, health: { current: 100 }, hunger: { current: 100 } } }));
  assert.equal(b.action(child.id).status, 'running');
  assert.equal(b.tasks.status(task.id).status, 'running');
  const hurt = observed({ player: { x: 0, z: 0, health: { current: 1 }, hunger: { current: 100 } } });
  assert.equal(exchange(hurt).command.id, child.id);
  exchange({ ...hurt, player: { ...hurt.player, health: { current: 0 } } });
  assert.equal(b.tasks.status(task.id).failure_kind, 'death');
  assert.equal(b.action(child.id).status, 'failed');
});

test('guarded travel interrupts for light and resumes the same waypoint before advancing', () => {
  const { b, exchange } = harness();
  function frame(x, phase = 'day', held = false) {
    const torch = { item_id: '10', prefab: 'torch', count: 1, percent: 1,
      location: held ? 'equipped' : 'inventory', ...(held ? { equipped: 'hands' } : {}) };
    return observed({
      player: { x, z: 0, busy: false, controls_enabled: true, health: { current: 150 }, hunger: { current: 100 }, in_light: true },
      world: { day: 1, phase, time_to_night: phase === 'day' ? 300 : 0 },
      inventory: { counts: { torch: 1, cutgrass: 2, twigs: 2 }, items: [torch], equipped: held ? { hands: torch } : {} },
      recipes: { torch: { product: 'torch', can_build: true, ingredients: [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }] } },
    });
  }
  exchange(frame(0));
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: 8, z: 0 }, { x: 16, z: 0 }] }, 60);
  const first = exchange(frame(0)).command;
  assert.deepEqual(first.args, { x: 8, z: 0 });
  assert.equal(exchange(frame(4, 'night')).command, null);
  const stop = exchange(frame(4, 'night')).command;
  assert.equal(stop.verb, 'stop');
  const equip = exchange(frame(4, 'night'), [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(equip.verb, 'equip');
  const resumed = exchange(frame(4, 'night', true), [{ id: equip.id, status: 'succeeded' }]).command;
  assert.deepEqual(resumed.args, { x: 8, z: 0 }, 'Safety cancellation cannot skip a waypoint.');
  const next = exchange(frame(8, 'night', true), [{ id: resumed.id, status: 'succeeded' }]).command;
  assert.deepEqual(next.args, { x: 16, z: 0 });
  exchange(frame(16, 'night', true), [{ id: next.id, status: 'succeeded' }]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

test('defense can cross an intermediate waypoint without handing the client back early', () => {
  for (const reached of [true, false]) {
    const { b, exchange } = harness();
    const state = observed({ targets: [] });
    exchange(state);
    const waypoints = [{ x: 12, z: 0 }, { x: 20, z: 4 }];
    const task = b.tasks.start({ type: 'travel', waypoints });
    const first = exchange(state).command;
    assert.deepEqual(first.next_waypoint, waypoints[1]);
    state.local_control = { owner_id: task.id, encounter: { active: true } };
    state.player.x = reached ? 11.5 : 8;
    const receipt = { id: first.id, status: 'succeeded', result: { x: 12, z: 0, during_defense: true } };
    assert.equal(exchange(state, [receipt]).command, null);
    state.player.x = reached ? 17 : 12;
    assert.equal(exchange(state, [receipt]).command, null);
    delete state.local_control.encounter;
    const next = exchange(state).command;
    if (reached) {
      assert.deepEqual(next.args, waypoints[1]);
      assert.equal(next.next_waypoint, undefined);
      Object.assign(state.player, waypoints[1]);
      exchange(state, [{ id: next.id, status: 'succeeded' }]);
      assert.equal(b.tasks.status(task.id).status, 'succeeded');
    } else {
      assert.equal(next, null);
      assert.match(b.tasks.status(task.id).reason, /no observed arrival/);
    }
  }
});

test('spatial memory records fresh walking frames between actions, survives tasks, and clears for a new session', () => {
  const { b, exchange } = harness();
  const resource = { target_id: 'gold', prefab: 'rock2', action: 'MINE', products: ['goldnugget'], x: -20, z: 0 };
  exchange(observed({ targets: [resource] }));
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: 12, z: 0 }] });
  // This test concerns memory rather than the travel plan; collect valid fresh
  // walking positions even while a native action is running or the task ends.
  for (let x = 4; x <= 40; x += 4) exchange(observed({ player: { x, z: 0 }, targets: [] }));
  assert.equal(b.tasks.navigation.nodes.length, 11);
  assert.equal(b.tasks.navigation.edges.length, 10);
  assert.equal(b.tasks.navigation.resources[0].target_id, 'gold');
  b.command('stop', {});
  assert.equal(b.tasks.navigation.resources.length, 1, 'Stopping task execution does not erase witnessed terrain.');
  exchange(observed(), [], 'new-session');
  assert.equal(b.tasks.navigation.resources.length, 0);
  assert.equal(b.tasks.navigation.nodes.length, 1);
  assert.notEqual(b.tasks.status(task.id).status, 'running');
});

test('tasks without an explicit deadline keep running beyond 300 actions and elapsed time while safety remains active', () => {
  const { b, exchange, advance } = harness();
  const task = b.tasks.start({ type: 'gather', product: 'cutgrass', count: 1000 });
  assert.equal(task.deadline, null);
  let child = exchange().command;
  for (let count = 1; count <= 305; count += 1) {
    advance(4000);
    child = exchange(observed({ inventory: { counts: { cutgrass: count, torch: 1 },
      items: [{ item_id: '10', prefab: 'torch', count: 1, location: 'inventory', percent: 1 }], equipped: {} } }),
    [{ id: child.id, status: 'succeeded' }]).command;
    assert.equal(child.verb, 'harvest');
  }
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.tasks.status(task.id).steps, 305);
  advance(6000);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.snapshot().autonomy.state, 'detached');
});

test('a failed native den approach is blacklisted for that scout task', () => {
  const { b, exchange } = harness();
  const frame = observed({ targets: [], structures: [{ target_id: 'den', prefab: 'spiderden', x: 20, z: 0 }],
    exploration_points: [{ x: 0, z: 12 }] });
  exchange(frame);
  b.tasks.start({ type: 'scout', prefab: 'spider' });
  const approach = exchange(frame).command;
  assert.deepEqual(approach.args, { x: 8, z: 0 });
  const next = exchange(frame, [{ id: approach.id, status: 'failed', error: 'Blocked' }]).command;
  assert.deepEqual(b.tasks.active.memory.failed_scout_dens, ['den']);
  assert.deepEqual(next.args, { x: 0, z: 12 });
});

test('native busy does not blacklist a den or erase a remembered return edge', () => {
  const { b, exchange } = harness();
  const frame = observed({ targets: [], structures: [{ target_id: 'den', prefab: 'spiderden', x: 20, z: 0 }],
    exploration_points: [{ x: 0, z: 12 }] });
  exchange(frame);
  b.tasks.start({ type: 'scout', prefab: 'spider' });
  const approach = exchange(frame).command;
  const retry = exchange(frame, [{ id: approach.id, status: 'failed',
    error: 'Player is busy; wait for the current animation' }]).command;
  assert.equal(b.tasks.active.memory.failed_scout_dens, undefined);
  assert.deepEqual(retry.args, approach.args);

  b.tasks.cancel();
  exchange(frame, [{ id: retry.id, status: 'succeeded' }]);
  const origin = observed({ targets: [], player: { ...frame.player, x: 4 } });
  exchange(origin);
  const navigation = b.tasks.navigation;
  assert.equal(navigation.edges.length, 1);
  navigation.resources = [{ approach_reachable: true, target_id: 'old', prefab: 'carrot', products: ['carrot'], action: 'PICK',
    x: -8, z: 0, anchor: navigation.nodes.find(node => node.x === 0).id }];
  b.tasks.start({ type: 'gather', product: 'carrot', count: 1 });
  const move = exchange(origin).command;
  assert.deepEqual(move.args, { x: 0, z: 0 });
  assert.ok(b.tasks.active.plan.navigation);
  const repeated = exchange(origin, [{ id: move.id, status: 'failed',
    error: 'Player is busy; wait for the current animation' }]).command;
  assert.equal(b.tasks.navigation.edges.length, 1);
  assert.equal(b.tasks.navigation.resources.length, 1);
  assert.deepEqual(repeated.args, move.args);
});

test('explicit retreat keeps moving after damage without requiring a known damage source', () => {
  const { b, exchange } = harness();
  const frame = observed({ threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }],
    exploration_points: [{ x: -12, z: 0 }], targets: [] });
  exchange(frame);
  const task = b.tasks.start({ type: 'retreat' });
  const move = exchange(frame).command;
  assert.deepEqual(move.args, { x: -12, z: 0 });
  assert.equal(exchange({ ...frame, player: { ...frame.player, x: -4 },
    threats: [{ prefab: 'tallbird', x: -1, z: 0, distance: 3 }] }).command.id, move.id);
  assert.equal(b.tasks.status(task.id).status, 'running');
  exchange({ ...frame, player: { ...frame.player, health: { current: 130 } } });
  assert.equal(b.tasks.status(task.id).status, 'running');
  exchange({ ...frame, threats: [], player: { ...frame.player, health: { current: 100 } } });
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.action(move.id).status, 'running');
});

test('ordinary work switches to emergency retreat, survives observed damage, then resumes after clearance', () => {
  const { b, exchange } = harness();
  const task = start(b), gather = exchange().command;
  const near = observed({ threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }],
    exploration_points: [{ x: -12, z: 0 }] });
  assert.equal(exchange(near).command, null);
  assert.equal(b.action(gather.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).emergency_retreat, true);
  const stop = exchange(near).command;
  const escape = exchange(near, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.deepEqual(escape.args, { x: -12, z: 0 });
  const hurt = { ...near, player: { ...near.player, x: -4, health: { current: 60 } },
    threats: [{ prefab: 'tallbird', x: -1, z: 0, distance: 3 }], exploration_points: [{ x: -16, z: 0 }] };
  assert.equal(exchange(hurt).command.id, escape.id, 'Another observed attack must not freeze escape.');
  const distant = observed({ player: { ...near.player, x: -12, health: { current: 60 } },
    threats: [{ prefab: 'spider_warrior', x: 9, z: 0, distance: 21 }], exploration_points: [{ x: -24, z: 0 }] });
  const further = exchange(distant, [{ id: escape.id, status: 'succeeded' }]).command;
  assert.equal(further.verb, 'move_to');
  assert.equal(b.tasks.status(task.id).emergency_retreat, true);
  const farther = { ...distant, player: { ...distant.player, x: -24 },
    threats: [{ prefab: 'spider_warrior', x: 3, z: 0, distance: 27 }], exploration_points: [{ x: -36, z: 0 }] };
  const finalLeg = exchange(farther, [{ id: further.id, status: 'succeeded' }]).command;
  assert.equal(finalLeg.verb, 'move_to');
  assert.equal(b.tasks.status(task.id).emergency_retreat, true);
  const clear = { ...farther, player: { ...farther.player, x: -36 },
    threats: [{ prefab: 'spider_warrior', x: -1, z: 0, distance: 35 }] };
  const resumed = exchange(clear, [{ id: finalLeg.id, status: 'succeeded' }]).command;
  assert.equal(resumed.verb, 'harvest');
  assert.equal(b.tasks.status(task.id).emergency_retreat, false);
});

test('low-health emergency escape runs before the original activity floor, and explicit stop never resumes it', () => {
  const { b, exchange } = harness();
  const task = start(b);
  exchange();
  const hurt = observed({ player: { x: 0, z: 0, health: { current: 20 }, hunger: { current: 100 } },
    threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }], exploration_points: [{ x: -12, z: 0 }] });
  exchange(hurt);
  const release = exchange(hurt).command;
  const escape = exchange(hurt, [{ id: release.id, status: 'succeeded' }]).command;
  assert.equal(escape.verb, 'move_to');
  const stop = b.command('stop', {});
  assert.equal(b.tasks.status(task.id).status, 'cancelled');
  exchange(hurt, [{ id: stop.id, status: 'succeeded' }]);
  assert.equal(b.tasks.active, null);
  assert.equal(b.active, null);
});

test('emergency escape preserves immediate lighting and fails explicitly without a visible exit', () => {
  const { b, exchange } = harness();
  const task = start(b);
  exchange();
  const dark = observed({ world: { day: 1, phase: 'night', time_to_night: 0 },
    threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }], exploration_points: [{ x: -12, z: 0 }] });
  exchange(dark);
  const stop = exchange(dark).command;
  assert.equal(exchange(dark, [{ id: stop.id, status: 'succeeded' }]).command.verb, 'equip');
  assert.equal(b.tasks.status(task.id).status, 'running');
  const isolated = harness();
  const blocked = start(isolated.b);
  isolated.exchange(observed({ threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }], exploration_points: [] }));
  assert.equal(isolated.b.tasks.status(blocked.id).status, 'failed');
  assert.match(isolated.b.tasks.status(blocked.id).reason, /no currently observed clear escape/);

  const boxed = harness();
  const cave = observed({ world: { day: 3, phase: 'night', shard: 'caves' },
    threats: [{ prefab: 'tentacle', x: 4, z: 0, distance: 4 },
      { prefab: 'crawlinghorror', x: 2, z: 0, distance: 2, targeting_player: true }],
    exploration_points: [] });
  boxed.exchange(cave);
  const scout = boxed.b.tasks.start({ type: 'scout', prefab: 'lichen' });
  const retained = boxed.exchange(cave);
  assert.equal(boxed.b.tasks.status(scout.id).status, 'running');
  assert.equal(retained.control.owner_id, scout.id);
  assert.equal(retained.control.intent, 'run');
});

test('delegated butterfly attacks are interrupted for night light before the recovery task continues', () => {
  const { b, exchange } = harness();
  const axe = { item_id: 'axe', prefab: 'axe', count: 1, location: 'equipped', equipped: 'hands' };
  const torch = { item_id: 'torch', prefab: 'torch', count: 1, location: 'inventory', percent: 1 };
  const frame = observed({ player: { x: 0, z: 0, health: { current: 7 }, hunger: { current: 100 } },
    inventory: { counts: { axe: 1, torch: 1 }, items: [axe, torch], equipped: { hands: axe } },
    targets: [{ target_id: 'butterfly', prefab: 'butterfly', action: 'ATTACK', attackable: true, x: 3, z: 0, distance: 3 }] });
  exchange(frame);
  const task = b.tasks.start({ type: 'recover', target_health: 100 });
  const attack = exchange(frame).command;
  assert.equal(attack.verb, 'attack');
  assert.equal(exchange(frame).command.id, attack.id, 'Living low-health recovery remains active during a neutral hunt.');
  const dark = { ...frame, world: { day: 1, phase: 'night', time_to_night: 0 } };
  exchange(dark);
  assert.equal(b.action(attack.id).status, 'cancelled');
  const stop = exchange(dark).command;
  const equip = exchange(dark, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.deepEqual(equip.args, { item_id: 'torch' });
  assert.equal(b.tasks.status(task.id).status, 'running');
});

test('retreat stops and replans when a fresh threat moves ahead of its remaining route', () => {
  const { b, exchange } = harness();
  const initial = observed({ threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }],
    exploration_points: [{ x: -12, z: 0 }], targets: [] });
  exchange(initial);
  const task = b.tasks.start({ type: 'retreat' });
  const move = exchange(initial).command;
  const changed = { ...initial, player: { ...initial.player, x: -4 },
    threats: [{ prefab: 'tallbird', x: -6, z: 0, distance: 2 }],
    exploration_points: [{ x: 8, z: 0 }] };
  assert.equal(exchange(changed).command, null);
  assert.equal(b.action(move.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).status, 'running', 'A changed escape route replans instead of ending the retreat.');
  const stop = exchange(changed).command;
  assert.equal(stop.verb, 'stop');
  const replacement = exchange(changed, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.deepEqual(replacement.args, { x: 8, z: 0 });
  assert.deepEqual(b.tasks.active.memory.failed_moves, [], 'Safety replanning must not blacklist traversable ground.');
});

test('retreat light interruption still precedes movement when fresh danger is ahead', () => {
  const { b, exchange } = harness();
  const initial = observed({ threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }],
    exploration_points: [{ x: -12, z: 0 }], targets: [] });
  exchange(initial);
  const task = b.tasks.start({ type: 'retreat' });
  exchange(initial);
  const changed = { ...initial, world: { day: 1, phase: 'night', time_to_night: 0 },
    player: { ...initial.player, x: -4 }, threats: [{ prefab: 'tallbird', x: -6, z: 0, distance: 2 }],
    exploration_points: [{ x: 8, z: 0 }] };
  exchange(changed);
  const stop = exchange(changed).command;
  const light = exchange(changed, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(light.verb, 'equip');
  assert.equal(b.tasks.status(task.id).status, 'running');
});

test('actual frontier arrival records a bounded inspected lookout before another plan', () => {
  const { b, exchange } = harness();
  const a = { x: 535.21624755859, z: 87.341827392578 };
  const target = { x: 538.11737060547, z: 84.440582275391 };
  const frontier = { x: target.x, z: target.z - 46, anchor: 2 };
  const frame = observed({ player: { x: a.x, z: a.z, health: { current: 150 }, hunger: { current: 100 } }, targets: [] });
  exchange(frame);
  b.tasks.navigation = { ...b.tasks.navigation, nodes: [{ ...a, id: 1 }, { ...target, id: 2 }],
    last: 1, next_id: 3, edges: [{ a: 1, b: 2, key: '1:2' }], frontiers: [frontier] };
  b.tasks.start({ type: 'gather', product: 'cutgrass', count: 1 });
  const move = exchange(frame).command;
  assert.deepEqual(move.args, target);
  const job = b.tasks.active;
  exchange({ ...frame, player: { ...frame.player, x: 537.45550537109, z: 85.102508544922 } },
    [{ id: move.id, status: 'succeeded' }]);
  assert.deepEqual(job.memory.inspected_frontiers, [{ x: frontier.x, z: frontier.z }]);
  assert.equal(job.memory.return_target, null);
});

test('damage during a safe retreat remainder does not require a new exploration exit', () => {
  const { b, exchange } = harness();
  const initial = observed({ player: { x: 0, z: 0, health: { current: 100 }, hunger: { current: 100 } },
    threats: [{ prefab: 'tallbird', x: 3, z: 0, distance: 3 }], exploration_points: [{ x: -12, z: 0 }] });
  exchange(initial);
  const task = b.tasks.start({ type: 'retreat' });
  const move = exchange(initial).command;
  const hurt = { ...initial, player: { ...initial.player, x: -8, health: { current: 80 } },
    threats: [{ prefab: 'tallbird', x: -5, z: 0, distance: 3 }], exploration_points: [] };
  assert.equal(exchange(hurt).command.id, move.id);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.action(move.id).status, 'running');
  const blocked = { ...hurt, player: { ...hurt.player, health: { current: 60 } },
    threats: [{ prefab: 'tallbird', x: -10, z: 0, distance: 2 }] };
  exchange(blocked);
  assert.equal(b.tasks.status(task.id).status, 'running', 'A blocked route first releases native movement.');
  assert.equal(b.action(move.id).status, 'cancelled');
  const stop = exchange(blocked).command;
  exchange(blocked, [{ id: stop.id, status: 'succeeded' }]);
  assert.equal(b.tasks.status(task.id).status, 'failed', 'A fresh replan with no exit fails explicitly.');
  assert.equal(b.tasks.status(task.id).failure_kind, 'blocked');
});

test('gap retreat preserves its exception, tolerates pursuers behind, and replans for a new blocked gap', () => {
  const { b, exchange } = harness();
  const initial = observed({ threats: [[-2, 0], [2, 0], [0, -2], [0, 2]].map(([x, z], i) =>
    ({ target_id: String(i), prefab: 'spider', x, z, distance: 2 })),
  exploration_points: [{ x: -Math.sqrt(72), z: -Math.sqrt(72) }], targets: [] });
  exchange(initial);
  const task = b.tasks.start({ type: 'retreat' });
  const move = exchange(initial).command;
  assert.equal(b.tasks.status(task.id).plan.retreat_route.kind, 'gap');
  assert.equal(exchange(initial).command.id, move.id, 'The initial nonmonotonic gap must remain active.');
  const hurt = { ...initial, player: { ...initial.player, x: -7, z: -7, health: { current: 130 } },
    threats: initial.threats.map(threat => ({ ...threat, x: -6, z: -6, distance: Math.sqrt(2) })), exploration_points: [] };
  assert.equal(exchange(hurt).command.id, move.id, 'Damage with following pursuers and a valid short remainder must not freeze escape.');
  assert.equal(b.tasks.status(task.id).status, 'running');
  const blocked = { ...hurt, threats: [...hurt.threats,
    { target_id: 'new', prefab: 'spider_warrior', x: -8, z: -8, distance: Math.sqrt(2) }] };
  exchange(blocked);
  assert.equal(b.action(move.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).status, 'running', 'A newly blocked gap replans while guards stay active.');
});

test('a transient native busy rejection waits and retries the same usable retreat exit', () => {
  const { b, exchange } = harness();
  const initial = observed({ threats: [{ target_id: 'spider', prefab: 'spider', x: 2, z: 0, distance: 2 }],
    exploration_points: [{ x: -12, z: 0 }], targets: [] });
  exchange(initial);
  const task = b.tasks.start({ type: 'retreat' });
  const move = exchange(initial).command;
  const busy = { ...initial, player: { ...initial.player, busy: true } };
  assert.equal(exchange(busy, [{ id: move.id, status: 'failed',
    error: '[string "../mods/dst_mcp/modmain.lua"]:335: Player is busy; wait for the current animation' }]).command, null);
  assert.deepEqual(b.tasks.active.memory.failed_moves, []);
  assert.deepEqual(b.tasks.active.memory.failures, {});
  const retry = exchange(initial).command;
  assert.deepEqual(retry.args, move.args);
  assert.notEqual(retry.id, move.id);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.tasks.status(task.id).recent_actions[0].status, 'failed', 'History retains the actual error.');
});

test('night work stops on shrinking stationary light and equips its spare before continuing', () => {
  const { b, exchange } = harness();
  const torch = { item_id: '10', prefab: 'torch', count: 1, location: 'inventory', percent: 0.8 };
  const pickaxe = { item_id: '11', prefab: 'pickaxe', count: 1, location: 'equipped', equipped: 'hands' };
  const frame = observed({
    world: { day: 1, phase: 'night', time_to_night: 0 },
    inventory: { counts: { torch: 1, pickaxe: 1 }, items: [torch, pickaxe], equipped: { hands: pickaxe } },
    targets: [{ target_id: 'rock', prefab: 'rock1', products: ['flint', 'rocks'], action: 'MINE', required_tool: 'pickaxe', x: 2, z: 0, distance: 2 }],
    lights: [{ target_id: 'fire', prefab: 'campfire', x: 0, z: 0, radius: 4 }],
  });
  exchange(frame);
  const task = b.tasks.start({ type: 'gather', product: 'rocks', count: 1 }, 60);
  const work = exchange(frame).command;
  assert.equal(work.verb, 'work');
  assert.equal(exchange(frame).command.id, work.id, 'Stable light permits sustained work.');
  const fading = { ...frame, lights: [{ ...frame.lights[0], radius: 1 }] };
  assert.equal(exchange(fading).command, null);
  assert.equal(b.action(work.id).status, 'cancelled');
  const stop = exchange(fading).command;
  assert.equal(stop.verb, 'stop');
  const light = exchange(fading, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(light.verb, 'equip');
  assert.deepEqual(light.args, { item_id: '10' });
  assert.equal(b.tasks.status(task.id).status, 'running');
});

test('night food gathering uses stationary-light workspace metadata and remains interruptible', () => {
  const { b, exchange } = harness();
  const torch = { item_id: '10', prefab: 'torch', count: 1, location: 'inventory', percent: 0.8 };
  const pickaxe = { item_id: '11', prefab: 'pickaxe', count: 1, location: 'equipped', equipped: 'hands' };
  const frame = observed({
    world: { day: 1, phase: 'night', time_to_night: 0 },
    inventory: { counts: { torch: 1, pickaxe: 1 }, items: [torch, pickaxe], equipped: { hands: pickaxe } },
    targets: [{ target_id: 'berries', prefab: 'berrybush', product: 'berries', action: 'PICK', x: 2, z: 0, distance: 2 }],
    lights: [{ target_id: 'fire', prefab: 'campfire', x: 0, z: 0, radius: 4 }],
  });
  exchange(frame);
  const task = b.tasks.start({ type: 'gather', product: 'rocks', count: 1 }, 60);
  const harvest = exchange(frame).command;
  assert.equal(harvest.verb, 'harvest');
  assert.deepEqual(harvest.args, { target_id: 'berries' });
  assert.deepEqual(b.tasks.status(task.id).plan.workspace, { x: 2, z: 0 });
  assert.equal(exchange(frame).command.id, harvest.id, 'Valid stationary light must not trigger a torch interruption loop.');
  const fading = { ...frame, lights: [{ ...frame.lights[0], radius: 1 }] };
  assert.equal(exchange(fading).command, null);
  assert.equal(b.action(harvest.id).status, 'cancelled');
  const stop = exchange(fading).command;
  assert.equal(stop.verb, 'stop');
  const light = exchange(fading, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.equal(light.verb, 'equip');
  assert.deepEqual(light.args, { item_id: '10' });
});

test('dawn interrupts torch-held work to stow the actual torch before resuming', () => {
  const { b, exchange } = harness();
  const torch = { item_id: '10', prefab: 'torch', count: 1, location: 'equipped', equipped: 'hands', percent: 0.8 };
  const night = observed({ world: { day: 1, phase: 'night', time_to_night: 0 },
    inventory: { counts: { torch: 1 }, items: [torch], equipped: { hands: torch } } });
  exchange(night);
  const task = start(b);
  const harvest = exchange(night).command;
  assert.equal(harvest.verb, 'harvest');
  const dawn = { ...night, world: { day: 2, phase: 'day', time_to_night: 300 } };
  assert.equal(exchange(dawn).command, null);
  assert.equal(b.action(harvest.id).status, 'cancelled');
  const stop = exchange(dawn).command;
  assert.equal(stop.verb, 'stop');
  const stow = exchange(dawn, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.deepEqual({ verb: stow.verb, args: stow.args }, { verb: 'unequip', args: { item_id: '10' } });
  const stowed = { ...dawn, inventory: { counts: { torch: 1 },
    items: [{ ...torch, location: 'inventory', equipped: undefined }], equipped: {} } };
  const resumed = exchange(stowed, [{ id: stow.id, status: 'succeeded' }]).command;
  assert.equal(resumed.verb, 'harvest');
  assert.equal(b.tasks.status(task.id).status, 'running');
});

function missingHarvest(action = 'PICKUP') {
  const { b, exchange, advance } = harness();
  const item = { target_id: '41', prefab: action === 'PICKUP' ? 'cutgrass' : 'grass', product: 'cutgrass',
    action, distance: 5.55, x: 5.55, z: 0 };
  const frame = observed({ targets: [item] });
  Object.assign(frame.player, { moving: false, in_light: true });
  exchange(frame);
  const task = start(b);
  const work = exchange(frame).command;
  assert.equal(work.verb, 'harvest');
  frame.local_control = { owner_id: task.id };
  frame.active_command = { id: work.id, verb: 'harvest' };
  frame.targets = [];
  const tick = (changes = {}, results = []) => {
    advance(250);
    return exchange({ ...frame, ...changes }, results);
  };
  return { b, frame, task, work, tick, item, advance };
}

test('a vanished loose pickup fails after continuous idle frames, retaining ownership and replanning after the scoped stop', () => {
  const { b, frame, task, work, tick, item } = missingHarvest();
  frame.targets.push({ ...item, target_id: '42' });
  for (let i = 0; i < 6; i++) assert.equal(tick().command.id, work.id);
  const { command: stop, control } = tick();
  assert.equal(control.owner_id, task.id);
  assert.equal(stop.verb, 'stop');
  assert.deepEqual(stop.args, { action_id: work.id });
  assert.equal(b.action(work.id).status, 'failed');
  assert.match(b.action(work.id).error, /without an inventory gain/);
  assert.equal(tick().command.id, stop.id);
  const next = tick({ active_command: null }, [
    { id: work.id, status: 'cancelled' }, { id: stop.id, status: 'succeeded' },
  ]).command;
  assert.equal(next.verb, 'harvest');
  assert.equal(next.args.target_id, '42');
  assert.deepEqual(b.tasks.active.memory.failed_targets, ['41']);
});

test('pickup loss needs a complete nearby scan, no gain, matching ownership and an uninterrupted idle interval', () => {
  const { frame, work, item, advance, tick } = missingHarvest();
  const waiting = changes => assert.equal(tick(changes).command.id, work.id);
  for (const interruption of [
    { targets: [item] }, { targets: Array(100).fill({ ...item, target_id: '42' }) },
    { active_command: null }, { local_control: { ...frame.local_control, encounter: { active: true } } },
    { player: { ...frame.player, moving: true } }, { player: { ...frame.player, busy: true } },
    { player: { ...frame.player, in_light: false } }, { player: { ...frame.player, x: -8 } },
    { inventory: { ...frame.inventory, counts: { torch: 1, cutgrass: 1 } } },
  ]) {
    for (let i = 0; i < 6; i++) waiting();
    waiting(interruption);
  }
  for (let i = 0; i < 6; i++) waiting();
  advance(6000);
  for (let i = 0; i < 6; i++) waiting();
  assert.equal(tick().command.verb, 'stop');
});

test('native harvest results take precedence and stationary plant picking retains its native deadline', () => {
  const plant = missingHarvest('PICK');
  for (let i = 0; i < 12; i++) assert.equal(plant.tick().command.id, plant.work.id);
  const { b, task, work, frame, tick } = missingHarvest();
  for (let i = 0; i < 6; i++) tick();
  frame.inventory.counts.cutgrass = 1;
  const done = tick({}, [{ id: work.id, status: 'succeeded', result: { product: 'cutgrass', gained: 1 } }]);
  assert.equal(done.command, null);
  assert.equal(b.action(work.id).status, 'succeeded');
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

test('a combat-invalidated suspended resource replans without resource or navigation blacklisting', () => {
  const { b, exchange } = harness();
  const task = start(b);
  const child = exchange().command;
  const frame = observed({ local_control: { owner_id: task.id, encounter: null } });
  const response = exchange(frame, [{ id: child.id, status: 'cancelled', result: { reason: 'resume_invalidated', replan: true },
    error: 'Suspended work tool changed; replan after defense.' }]);
  assert.equal(response.command.verb, 'harvest');
  assert.equal(response.command.args.target_id, child.args.target_id);
  assert.notEqual(response.command.id, child.id);
  assert.deepEqual(b.tasks.active.memory.failed_targets, []);
  assert.equal(b.tasks.status(task.id).recent_actions[0].result.reason, 'resume_invalidated');
});

test('defense completed during an outage can reconcile already resumed work without a stale timeout', () => {
  const { b, exchange, advance } = harness();
  const task = b.tasks.start({ type: 'gather', product: 'cutgrass', count: 1 });
  const work = exchange().command;
  const deadline = b.active.deadline;
  advance(95000);
  const frame = observed({ local_control: { owner_id: task.id, encounter: null }, active_command: { id: work.id, verb: 'harvest' } });
  const response = exchange(frame);
  assert.equal(response.command.id, work.id);
  assert.equal(response.control.intent, 'run');
  assert.equal(b.active.deadline, deadline + 95000);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.equal(b.pendingStop, null);
  frame.inventory.counts.cutgrass = 1;
  exchange(frame, [{ id: work.id, status: 'succeeded', result: { gained: 1 } }]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
});

test('identified world maps and need searches survive adapter reloads and ghosts without reviving task ownership', () => {
  const { b, exchange } = harness();
  const worldA = { id: 'owned-world-a', shard: 'surface', day: 3, time: 0.4, phase: 'day', time_to_night: 300 };
  const worldB = { ...worldA, id: 'owned-world-b' };
  const target = { target_id: 'native-pig-head', prefab: 'pighead', action: 'HAMMER', required_tool: 'hammer',
    products: ['pigskin'], x: -20, z: 0 };
  const at = (world, x, targets = []) => observed({ world, player: { ...observed().player, x }, targets });
  exchange(at(worldA, 0, [target]), [], 'first-client');
  exchange(at(worldA, 4), [], 'first-client');
  b.tasks.navigation.searched = [{ need: 'food', sector: '0:0', x: 0, z: 0, visits: 3 }];
  exchange(at(worldA, 4), [], 'first-client');
  const job = b.tasks.start({ type: 'gather', product: 'goldnugget', count: 1 });
  exchange(at(worldA, 100), [], 'reloaded-client');
  assert.equal(b.tasks.navigation.nodes.length, 3);
  assert.equal(b.tasks.navigation.edges.length, 1, 'A new transport cannot connect its spawn to the old last sample.');
  assert.equal(b.tasks.navigation.searched[0].visits, 3);
  assert.match(b.tasks.navigation.resources[0].target_id, /^hint:/);
  assert.equal(b.tasks.active, null);
  assert.notEqual(b.tasks.status(job.id).status, 'running');
  const ghost = { ...at(worldA, 100), lifecycle: 'ghost' };
  exchange(ghost, [], 'reloaded-client');
  assert.equal(b.tasks.navigation.resources.length, 1, 'Ghost lifecycle retains the world map for an authorized retry.');
  exchange(at(worldB, 0), [], 'other-world-client');
  assert.equal(b.tasks.navigation.nodes.length, 1);
  assert.deepEqual(b.tasks.navigation.searched, []);
  exchange(at(worldA, 100), [], 'returned-client');
  assert.equal(b.tasks.navigation.nodes.length, 3);
  assert.equal(b.tasks.navigation.searched[0].visits, 3);
  assert.equal(b.tasks.navigationKey, '["owned-world-a","surface"]');
  assert.equal(b.active, null);
});

test('pursuing frogs trigger retreat until genuine clearance then resume useful gathering without blacklists', () => {
  const { b, exchange } = harness();
  const task = start(b), harvest = exchange().command;
  const frog = { target_id: 'frog', prefab: 'frog', attackable: true, targeting_player: true, x: 12, z: 0, distance: 12 };
  const pursued = observed({ threats: [frog], exploration_points: [{ x: -12, z: 0 }] });
  assert.equal(exchange(pursued).command, null);
  assert.equal(b.action(harvest.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).emergency_retreat, true);
  const stop = exchange(pursued).command;
  const retreat = exchange(pursued, [{ id: stop.id, status: 'succeeded' }]).command;
  assert.deepEqual(retreat.args, { x: -12, z: 0 });
  const stillPursued = observed({ player: { ...pursued.player, x: -12 },
    threats: [{ ...frog, x: 23, distance: 35 }], exploration_points: [{ x: -24, z: 0 }] });
  const farther = exchange(stillPursued, [{ id: retreat.id, status: 'succeeded' }]).command;
  assert.equal(farther.verb, 'move_to', 'Distance alone cannot declare clearance while the frog still targets Wilson.');
  assert.equal(b.tasks.status(task.id).emergency_retreat, true);
  const clear = observed({ player: { ...pursued.player, x: -24 },
    threats: [{ ...frog, x: 11, distance: 35, targeting_player: false }],
    targets: [{ target_id: '20', prefab: 'grass', product: 'cutgrass', action: 'PICK', x: -26, z: 0, distance: 2 }] });
  const resumed = exchange(clear, [{ id: farther.id, status: 'succeeded' }]).command;
  assert.deepEqual({ verb: resumed.verb, args: resumed.args }, { verb: 'harvest', args: { target_id: '20' } });
  assert.equal(b.tasks.status(task.id).emergency_retreat, false);
  assert.equal(b.tasks.status(task.id).status, 'running');
  assert.deepEqual(b.tasks.active.memory.failed_targets, []);
  assert.deepEqual(b.tasks.navigation.blocked, []);
});

test('a merm winding up directly ahead triggers a flank during a native walk and preserves the travel cursor', () => {
  const { b, exchange } = harness(), destination = {x: 28, z: 0};
  const state = observed({threats: [], targets: [], exploration_points: [{x:-12,z:0}, {x:12,z:0}, {x:8,z:9}]});
  exchange(state);
  const task = b.tasks.start({type: 'travel', waypoints:[destination]});
  const first = exchange(state).command;
  state.threats = [{target_id:'4', prefab:'merm', x:3,z:0, distance:3, targeting_player:true, attacking:false}];
  assert.equal(exchange(state).command.id, first.id);
  state.threats[0].attacking = true;
  exchange(state);
  assert.equal(b.action(first.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).emergency_retreat, false);
  const stopping = exchange(state);
  assert.equal(stopping.control.owner_id, task.id);
  assert.equal(stopping.control.intent, 'run');
  assert.deepEqual(stopping.command.args, {action_id: first.id});
  const stop = stopping.command;
  const exits = state.exploration_points;
  state.exploration_points = [];
  const boxedIn = exchange(state, [{id:stop.id, status:'succeeded'}]);
  assert.equal(boxedIn.command, null);
  assert.equal(boxedIn.control.owner_id, task.id);
  assert.equal(b.tasks.status(task.id).plan.status, 'waiting');
  state.exploration_points = exits;
  const side = exchange(state).command;
  assert.deepEqual(side.args, {x:8,z:9});
  Object.assign(state.player, side.args);
  state.threats[0].attacking = false;
  const resume = exchange(state, [{id:side.id, status:'succeeded'}]).command;
  assert.deepEqual(resume.args, destination);
  assert.equal(b.tasks.active.memory.travel.cursor, 0);
});

test('cave scouts preserve the route through passing pickups, torch reserves and requested plants', () => {
  for (const change of ['reacquired', 'gone', 'unreachable', 'reserve', 'requested']) {
    const { b, exchange } = harness();
    const state = observed({ world: { id: 'under', shard: 'caves', day: 5, phase: 'night' }, targets: [],
      exploration_points: [{ x: 12, z: 0, passable: true, terrain_type: 'MUD' }] });
    state.player.in_light = true;
    state.inventory.equipped.hands = state.inventory.items[0];
    state.inventory.counts.cutgrass = change === 'reserve' ? 1 : 12;
    exchange(state);
    b.tasks.start({ type: 'scout', prefab: 'lichen' });
    const walk = exchange(state).command;
    assert.equal(walk.verb, 'move_to');
    assert.ok(!walk.args.native_route);
    if (change === 'requested') b.tasks.active.memory.pending_gathers = [{ type: 'gather', product: 'cutgrass', count: 14 }];
    const plant = { target_id: 'tuft', prefab: 'grass', action: 'PICK', product: 'cutgrass',
      distance: 1.5, x: 1.5, z: 0, approach: { reachable: true } };
    state.targets = [plant];
    exchange(state);
    const rooted = change === 'reserve' || change === 'requested';
    const drop = rooted ? plant : { ...plant, target_id: 'loose', prefab: 'cutgrass', action: 'PICKUP' };
    if (!rooted) {
      assert.equal(b.action(walk.id).status, 'running');
      state.targets.push(drop);
      exchange(state);
    }
    assert.equal(b.action(walk.id).status, 'cancelled');
    const stop = exchange(state).command;
    assert.equal(stop.verb, 'stop');
    state.player.x = 3;
    state.targets = change === 'gone' ? [plant] : [{ ...drop, target_id: 'fresh', approach: { reachable: change !== 'unreachable' } }];
    let next = exchange(state, [{ id: stop.id, status: 'succeeded' }]).command;
    if (rooted || change === 'reacquired') {
      assert.equal(next.verb, 'harvest');
      assert.equal(next.args.target_id, 'fresh');
      state.targets = [];
      state.inventory.counts.cutgrass++;
      next = exchange(state, [{ id: next.id, status: 'succeeded', result: { product: 'cutgrass', gained: 1 } }]).command;
    }
    assert.equal(next.verb, 'move_to');
    assert.deepEqual(next.args, walk.args);
  }
});


test('the cave scout halts its walk on first sight and keeps native defense until explicit stop', () => {
  for (const prefab of ['monkeybarrel', 'dropperweb']) {
    const { b, exchange } = harness();
    const state = observed({ world: { id: 'under', shard: 'caves', day: 4, phase: 'day' }, targets: [], structures: [],
      threats: [], exploration_points: [{ x: 12, z: 0, passable: true, terrain_type: 'MUD' }] });
    state.inventory.equipped.hands = state.inventory.items[0];
    exchange(state);
    const job = b.tasks.start({ type: 'scout', prefab });
    const walk = exchange(state).command;
    assert.equal(walk.verb, 'move_to');
    state.structures = [{ prefab, target_id: 'visible', x: 7, z: 0 }];
    state.local_control = { owner_id: job.id, armed: true };
    const sighted = exchange(state);
    assert.equal(b.action(walk.id).status, 'cancelled');
    assert.equal(b.tasks.status(job.id).status, 'succeeded');
    assert.equal(b.tasks.status(job.id).plan.target.target_id, 'visible');
    assert.equal(sighted.control.owner_id, job.id);
    assert.equal(sighted.control.keep_defense, true);
    const stopWalk = exchange(state);
    assert.deepEqual(stopWalk.command.args, { action_id: walk.id });
    assert.equal(stopWalk.control.keep_defense, true);
    const guarded = exchange(state, [{ id: stopWalk.command.id, status: 'succeeded' }]);
    assert.equal(guarded.command, null);
    assert.equal(guarded.control.owner_id, job.id);
    assert.equal(guarded.control.keep_defense, true);
    state.local_control.encounter = { active: true };
    assert.equal(exchange(state).control.intent, 'run');
    b.command('stop', {});
    const released = exchange(state);
    assert.deepEqual(released.command.args, {});
    assert.equal(released.control.intent, 'release');
    assert.equal(released.control.keep_defense, false);
  }
});

test('a completed cave travel keeps defense until the client adopts the next task', () => {
  const { b, exchange } = harness();
  const state = observed({ world: { id: 'under', shard: 'caves', day: 4, phase: 'day' }, targets: [], structures: [],
    threats: [], exploration_points: [{ x: 12, z: 0, passable: true, terrain_type: 'MUD' }] });
  state.inventory.equipped.hands = state.inventory.items[0];
  exchange(state);
  const first = b.tasks.start({ type: 'travel', waypoints: [{ x: 0, z: 0 }] });
  assert.equal(exchange(state).control.owner_id, first.id);
  assert.equal(b.tasks.status(first.id).status, 'succeeded');
  state.local_control = { owner_id: first.id, armed: true };
  assert.equal(exchange(state).control.keep_defense, true);
  const next = b.tasks.start({ type: 'travel', waypoints: [{ x: 12, z: 0 }] });
  const handoff = exchange(state);
  assert.equal(handoff.control.owner_id, next.id);
  assert.equal(handoff.command, null);
  state.local_control.owner_id = next.id;
  assert.equal(exchange(state).command.verb, 'move_to');
});

test('a failed cave waypoint leaves defense armed for the next route', () => {
  const { b, exchange } = harness();
  const state = observed({ world: { id: 'under', shard: 'caves', day: 4, phase: 'day' }, targets: [],
    exploration_points: [{ x: 12, z: 0, passable: true, terrain_type: 'MUD' }] });
  state.inventory.equipped.hands = state.inventory.items[0];
  exchange(state);
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: 12, z: 0 }] });
  const walk = exchange(state).command;
  assert.equal(walk.verb, 'move_to');
  state.local_control = { owner_id: task.id, armed: true };
  const blocked = exchange(state, [{ id: walk.id, status: 'failed', error: 'Movement stalled.' }]);
  assert.equal(b.tasks.status(task.id).failure_kind, 'blocked');
  assert.equal(blocked.command, null);
  assert.equal(blocked.control.owner_id, task.id);
  assert.equal(blocked.control.keep_defense, true);
});

test('a blocked cave scout resumes after a pursuing shadow moves without a manual task restart', () => {
  const {b,exchange}=harness();
  const state=observed({world:{id:'under',shard:'caves',day:8,phase:'day'}, targets:[], structures:[], threats:[],
    exploration_points:[]});
  state.inventory.equipped.hands=state.inventory.items[0];
  state.threats=[{prefab:'terrorbeak',target_id:'s',targeting_player:true,attackable:true,distance:4,x:4,z:0}];
  exchange(state);
  const job=b.tasks.start({type:'scout',prefab:'lichen'});
  assert.equal(exchange(state).command,null);
  assert.equal(b.tasks.status(job.id).status,'running');
  assert.match(b.tasks.status(job.id).reason,/safe opening/);
  state.exploration_points=[{x:-4,z:0,passable:true}];
  const escapeReply=exchange(state);
  assert.equal(escapeReply.native_rl_mode.active, true);
  assert.equal(escapeReply.native_rl_mode.task_mode, 2);
  assert.equal(escapeReply.native_rl_mode.backend, 'lua');
  state.player.x=-4;
  state.threats=[];
  state.structures=[{prefab:'lichen',target_id:'plant',x:-9,z:0}];
  state.native_rl={active:false,backend:'lua',last_receipt:{seq:1,activation_id:escapeReply.native_rl_mode.activation_id,handoff_reason:'pursuit_dropped'}};
  exchange(state);
  assert.equal(b.tasks.status(job.id).status,'succeeded');
  assert.equal(b.tasks.status(job.id).plan.target.target_id,'plant');
});
