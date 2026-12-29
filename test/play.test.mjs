import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';
import { milestoneEvidence } from '../src/play.mjs';

function observed(overrides = {}) {
  return { lifecycle: 'in_game', player: { prefab: 'wilson', x: 0, z: 0, controls_enabled: true, busy: false,
    in_light: true, health: { current: 150 }, hunger: { current: 150 } },
  world: { day: 1, phase: 'day', time_to_night: 300 },
  inventory: { counts: { torch: 1, carrot: 6 }, full: false, free_slots: 13,
    items: [{ item_id: '10', prefab: 'torch', count: 1, location: 'inventory', percent: 1 },
      { item_id: '11', prefab: 'carrot', count: 6, location: 'inventory', can_eat: true, hunger_value: 12.5 }], equipped: {} },
  targets: [{ target_id: '20', prefab: 'grass', action: 'PICK', product: 'cutgrass', distance: 2, x: 2, z: 0 }],
  structures: [], threats: [], exploration_points: [], recipes: {
    torch: { product: 'torch', can_build: false, ingredients: [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }] },
    researchlab: { product: 'researchlab', structure: true, can_build: false,
      ingredients: [{ prefab: 'goldnugget', amount: 1 }, { prefab: 'log', amount: 4 }, { prefab: 'rocks', amount: 4 }] },
    backpack: { product: 'backpack', can_build: false, ingredients: [{ prefab: 'cutgrass', amount: 4 }, { prefab: 'twigs', amount: 4 }] },
  }, ...overrides };
}

function harness(initial = observed()) {
  let time = 1000;
  const seq = new Map();
  const bridge = new GameBridge({ clock: () => time });
  const exchange = (observation = initial, results = [], session = 'world') => {
    time += 250;
    seq.set(session, (seq.get(session) ?? 0) + 1);
    return bridge.exchange({ session, seq: seq.get(session), lifecycle: observation.lifecycle, observation, results });
  };
  exchange(initial);
  return { bridge, exchange, advance: ms => { time += ms; } };
}

function waitingMaintenance() {
  const o = observed({ targets: [], world: { day: 1, phase: 'night', time_to_day: 50 } });
  const torch = { item_id: '10', prefab: 'torch', count: 1, location: 'equipped', equipped: 'hands', percent: 1 };
  o.inventory = { counts: { torch: 2, carrot: 6, cutgrass: 12, twigs: 12, log: 12, axe: 1, pickaxe: 1 },
    full: false, free_slots: 8, equipped: { hands: torch }, items: [torch,
      { item_id: '12', prefab: 'torch', count: 1, location: 'inventory', percent: 1 },
      { item_id: '11', prefab: 'carrot', count: 6, location: 'inventory', can_eat: true, hunger_value: 12.5 },
      { item_id: '13', prefab: 'axe', count: 1, location: 'inventory', percent: 1 },
      { item_id: '14', prefab: 'pickaxe', count: 1, location: 'inventory', percent: 1 }] };
  // Keep the maintenance task from independently taking the test's gold pickup.
  // These cases isolate the blocked shopping milestone's opportunity handoff.
  const h = harness(o), play = h.bridge.play.start({ standing_orders: { goldnugget: 0 } });
  h.exchange(o);
  h.bridge.tasks.finish(h.bridge.tasks.active, 'failed', 'No reachable gold is observed.', 'blocked');
  h.exchange(o);
  h.exchange(o);
  assert.equal(h.bridge.tasks.active.plan.status, 'waiting');
  return { ...h, observation: o, play, maintenance: h.bridge.tasks.active };
}

test('prearmed startup owns join and Wilson selection, then dispatches without a second MCP call', () => {
  const frontend = { lifecycle: 'frontend' };
  const { bridge: b, exchange } = harness(frontend);
  const play = b.play.start({ until_day: 8 });
  const joining = exchange(frontend);
  const join = joining.command;
  assert.equal(joining.control.intent, 'release');
  assert.equal(joining.control.owner_id, null);
  assert.equal(join.owner_id, null);
  assert.equal(join.verb, 'join');
  exchange(frontend, [{ id: join.id, status: 'succeeded', result: { connection_started: true } }]);
  exchange({ lifecycle: 'loading' }, [], 'joined');
  const selecting = exchange({ lifecycle: 'character_select' }, [], 'joined');
  const selection = selecting.command;
  assert.equal(selecting.control.intent, 'release');
  assert.equal(selecting.control.owner_id, null);
  assert.equal(selection.owner_id, null);
  assert.equal(selection.verb, 'select_character');
  const ready = observed();
  exchange({ ...ready, player: { ...ready.player, controls_enabled: false } }, [], 'joined');
  assert.equal(b.play.status(play.id).child_task, null);
  exchange(ready, [{ id: selection.id, status: 'succeeded', result: { character: 'wilson' } }], 'joined');
  assert.ok(b.play.status(play.id).child_task);
  const first = exchange(ready, [], 'joined').command;
  assert.equal(first.verb, 'harvest');
  assert.equal(first.owner_id, play.id);
  assert.equal(b.control().intent, 'run');
  assert.equal(b.play.status(play.id).startup_idle_ms, 250);
});

test('saved survivor startup never selects a replacement character', () => {
  const { bridge: b, exchange } = harness();
  const play = b.play.start();
  assert.equal(exchange().command, null);
  assert.equal(exchange().command.verb, 'harvest');
  assert.equal(b.play.status(play.id).phase, 'playing');
  assert.ok([...b.actions.values()].every(action => action.verb !== 'select_character'));
});

test('owned startup tolerates native loading gaps but retains action and runtime limits', () => {
  const frontend = { lifecycle: 'frontend' };
  const { bridge: b, exchange, advance } = harness(frontend);
  const play = b.play.start();
  const join = exchange(frontend).command;
  exchange(frontend, [{ id: join.id, status: 'succeeded', result: { connection_started: true } }]);
  advance(12000);
  assert.equal(b.play.status(play.id).status, 'running');
  const selection = exchange({ lifecycle: 'character_select' }, [], 'joined').command;
  assert.equal(selection.verb, 'select_character');
  advance(12000);
  assert.equal(b.play.status(play.id).status, 'running');
  exchange(observed(), [{ id: selection.id, status: 'succeeded' }], 'joined');
  exchange(observed(), [], 'joined');
  advance(6000);
  assert.equal(b.play.status(play.id).status, 'running');
  assert.equal(b.snapshot().autonomy.state, 'detached');

  const stalled = harness(frontend);
  const pending = stalled.bridge.play.start();
  stalled.exchange(frontend);
  stalled.advance(46000);
  assert.equal(stalled.bridge.play.status(pending.id).status, 'running');
  stalled.advance(45000);
  assert.equal(stalled.bridge.play.status(pending.id).status, 'failed');
  assert.equal(stalled.bridge.active, null);

  const unowned = harness(frontend);
  const armed = unowned.bridge.play.start();
  unowned.advance(6000);
  assert.equal(unowned.bridge.play.status(armed.id).outcome, 'disconnected');
});

test('manual takeover disarms armed startup before join and cannot restart it', () => {
  const frontend = { lifecycle: 'frontend' };
  const { bridge: b, exchange } = harness(frontend);
  const play = b.play.start();
  const stop = b.command('stop', {});
  assert.equal(b.play.status(play.id).status, 'cancelled');
  assert.equal(exchange(frontend).command.id, stop.id);
  assert.equal(exchange(frontend, [{ id: stop.id, status: 'succeeded' }]).command, null);
});

test('manual commands and task starts cannot race automatic play ownership', () => {
  const { bridge: b, exchange } = harness();
  const play = b.play.start();
  assert.throws(() => b.command('move_to', { x: 1, z: 0 }), /Automatic play is active/);
  assert.throws(() => b.tasks.start({ type: 'survive' }), /play/i);
  exchange();
  const move = exchange().command;
  assert.ok(move);
  const stop = b.command('stop', {});
  assert.equal(b.play.status(play.id).status, 'cancelled');
  assert.equal(b.action(move.id).status, 'cancelled');
  assert.equal(exchange().command.id, stop.id);
  assert.equal(exchange(observed(), [{ id: stop.id, status: 'succeeded' }]).command, null);
});

test('telemetry loss pauses continuous planning while same-owner local defense reconciles', () => {
  const { bridge: b, exchange, advance } = harness();
  const play = b.play.start();
  exchange();
  const work = exchange().command;
  advance(95000);
  assert.equal(b.play.status(play.id).status, 'running');
  assert.equal(b.snapshot().autonomy.state, 'detached');
  const frame = observed({ local_control: { owner_id: play.id,
    encounter: { active: true, phase: 'counter', prefab: 'spider' }, suspended_command_id: work.id } });
  const response = exchange(frame);
  assert.equal(response.command.id, work.id);
  assert.equal(response.control.owner_id, play.id);
  assert.equal(response.control.intent, 'run');
  assert.equal(b.play.status(play.id).status, 'running');
  assert.equal(b.pendingStop, null);
});

test('physical takeover during a transport gap cancels play without overriding human input', () => {
  const { bridge: b, exchange, advance } = harness();
  const play = b.play.start();
  exchange();
  const work = exchange().command;
  const task = b.tasks.active;
  advance(95000);
  const response = exchange(observed({ local_control: { owner_id: null, revoked_owner_id: play.id, encounter: null } }));
  assert.equal(b.play.status(play.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).status, 'cancelled');
  assert.equal(b.action(work.id).status, 'cancelled');
  assert.equal(response.command, null);
  assert.equal(response.control.intent, 'release');
  assert.equal(b.pendingStop, null);
  assert.ok([...b.actions.values()].every(action => action.verb !== 'stop'));
  const restarted = b.play.start();
  assert.notEqual(restarted.id, play.id);
});

test('unexpected session replacement cannot adopt an armed or running play session', () => {
  for (const initial of [{ lifecycle: 'frontend' }, observed()]) {
    const { bridge: b, exchange } = harness(initial);
    const play = b.play.start();
    const packet = exchange(observed(), [], 'unrelated');
    assert.equal(b.play.status(play.id).outcome, 'session_changed');
    assert.equal(packet.command, null);
  }
});

test('expected join permits only one session transition and rejects a second reset', () => {
  const frontend = { lifecycle: 'frontend' };
  const { bridge: b, exchange } = harness(frontend);
  const play = b.play.start();
  const join = exchange(frontend).command;
  exchange(frontend, [{ id: join.id, status: 'succeeded', result: { connection_started: true } }]);
  exchange({ lifecycle: 'loading' }, [], 'joined');
  exchange({ lifecycle: 'loading' }, [], 'second-reset');
  assert.equal(b.play.status(play.id).outcome, 'session_changed');
  assert.equal(b.active, null);
});

test('ghost and disconnect outcomes stop play without respawn or automatic rejoin', () => {
  for (const lifecycle of ['ghost', 'disconnected']) {
    const { bridge: b, exchange } = harness();
    const play = b.play.start();
    exchange();
    exchange({ ...observed(), lifecycle });
    assert.equal(b.play.status(play.id).outcome, lifecycle);
    assert.equal(b.play.active, null);
    assert.ok([...b.actions.values()].every(action => action.verb !== 'join' && action.verb !== 'select_character'));
  }
});

test('blocked milestone falls back to survival without erasing its failure or retrying each frame', () => {
  const o = observed();
  const { bridge: b, exchange } = harness(o);
  const play = b.play.start();
  exchange();
  const child = b.tasks.active;
  b.tasks.finish(child, 'failed', 'Inventory is full; make room.', 'blocked');
  exchange(o);
  const state = b.play.status(play.id);
  assert.equal(state.milestones[0].status, 'blocked');
  assert.equal(state.milestones[0].attempts, 1);
  assert.equal(state.recent_tasks[0].status, 'failed');
  assert.equal(b.tasks.active.goal.type, 'survive');
  const maintenance = b.tasks.active.id;
  exchange(o);
  assert.equal(b.play.status(play.id).child_task, maintenance);
  assert.equal(b.play.status(play.id).milestones[0].attempts, 1);
});

test('idle night maintenance resumes a blocked milestone when a resource gains a clear approach', () => {
  const h = waitingMaintenance(), { bridge: b, observation: o, play, maintenance } = h;
  maintenance.memory.placed_lights = [{ target_id: 'placed-light', x: -3, z: 0 }];
  const source = { target_id: 'gold', prefab: 'goldnugget', action: 'PICKUP', product: 'goldnugget',
    x: 4, z: 0, distance: 4, approach: { reachable: false, reason: 'water' } };
  o.targets = [source];
  h.exchange(o);
  assert.equal(b.tasks.active.id, maintenance.id, 'An unusable sighting cannot resume the milestone.');
  o.targets = [{ ...source, approach: { reachable: true, reason: 'clear' } }];
  h.exchange(o);
  const next = b.tasks.active;
  assert.equal(next.goal.type, 'science_and_backpack');
  assert.notEqual(next.id, maintenance.id);
  assert.equal(b.play.status(play.id).milestones[0].attempts, 2);
  assert.equal(maintenance.status, 'cancelled');
  assert.match(maintenance.reason, /new observed opportunity/);
  assert.deepEqual(next.memory.placed_lights, maintenance.memory.placed_lights);
  assert.equal(b.pendingStop, null);
  assert.equal(b.play.status(play.id).status, 'running');
  const response = h.exchange(o);
  assert.equal(response.command.verb, 'harvest');
  assert.equal(response.command.args.target_id, 'gold');
  assert.equal(response.control.owner_id, play.id);
  assert.equal(o.world.phase, 'night', 'Progression resumes before daylight.');
});

test('a new mineable night resource resumes worksite lighting and then actual mining', () => {
  const { bridge: b, exchange, observation: o, play, maintenance } = waitingMaintenance();
  o.inventory.counts.rocks = 12;
  o.player.skills = ['wilson_torch_7'];
  o.targets = [{ target_id: 'gold-rock', prefab: 'rock2', action: 'MINE', products: ['rocks', 'goldnugget'],
    required_tool: 'pickaxe', x: 1, z: 0, distance: 1, approach: { reachable: true } }];
  exchange(o);
  assert.notEqual(b.tasks.active.id, maintenance.id);
  assert.equal(b.tasks.active.goal.type, 'science_and_backpack');
  const toss = exchange(o).command;
  assert.equal(toss.verb, 'toss_torch');
  assert.deepEqual(b.tasks.active.plan.preparing_workspace, { x: 1, z: 0 });
  o.inventory.counts.torch = 1;
  o.inventory.items = o.inventory.items.filter(item => item.item_id !== '10');
  o.inventory.equipped = {};
  o.lights = [{ target_id: '10', prefab: 'torch', x: 0, z: 0, radius: 8 }];
  const equip = exchange(o, [{ id: toss.id, status: 'succeeded', result: { lit: true, target_id: '10', x: 0, z: 0 } }]).command;
  assert.equal(equip.verb, 'equip');
  assert.equal(equip.args.item_id, '14');
  const pickaxe = o.inventory.items.find(item => item.item_id === '14');
  Object.assign(pickaxe, { location: 'equipped', equipped: 'hands' });
  o.inventory.equipped = { hands: pickaxe };
  const work = exchange(o, [{ id: equip.id, status: 'succeeded' }]).command;
  assert.deepEqual({ verb: work.verb, args: work.args }, { verb: 'work', args: { target_id: 'gold-rock' } });
  assert.equal(b.play.status(play.id).milestones[0].attempts, 2);
  assert.equal([...b.actions.values()].filter(action => action.verb === 'toss_torch').length, 1);
  assert.equal([...b.actions.values()].filter(action => action.verb === 'craft' && action.args.recipe === 'torch').length, 0);
  assert.deepEqual(b.tasks.active.memory.placed_lights, [{ target_id: '10', x: 0, z: 0 }]);
});

test('maintenance ignores hunger and unrelated food changes without handoff churn', () => {
  const { bridge: b, exchange, observation: o, play, maintenance } = waitingMaintenance();
  for (let index = 0; index < 4; index += 1) {
    o.player.hunger.current -= 1;
    o.inventory.counts.carrot += 1;
    exchange(o);
    assert.equal(b.tasks.active.id, maintenance.id);
    assert.equal(b.play.status(play.id).milestones[0].attempts, 1);
  }
});

test('new milestone opportunities do not cancel maintenance actions or local encounters', () => {
  for (const active of ['action', 'encounter']) {
    const { bridge: b, exchange, observation: o, play, maintenance } = waitingMaintenance();
    o.targets = [{ target_id: 'gold', prefab: 'goldnugget', action: 'PICKUP', product: 'goldnugget',
      x: 4, z: 0, distance: 4, approach: { reachable: true } }];
    let action;
    if (active === 'action') {
      action = b.command('move_to', { x: 0, z: 4 }, { taskId: maintenance.id });
      maintenance.child = action.id;
      maintenance.plan = { status: 'running', command: { verb: 'move_to', args: { x: 0, z: 4 } }, reason: 'Finish native travel.' };
    } else {
      o.local_control = { owner_id: play.id, encounter: { active: true, phase: 'counter', prefab: 'spider' } };
    }
    exchange(o);
    assert.equal(b.tasks.active.id, maintenance.id);
    assert.equal(b.play.status(play.id).milestones[0].attempts, 1);
    assert.equal(b.pendingStop, null);
    if (action) assert.equal(b.action(action.id).status, 'running');
  }
});

test('a new night resource does not bypass urgent food or portable-light preparation', () => {
  for (const guard of ['food', 'light']) {
    const { bridge: b, exchange, observation: o, maintenance } = waitingMaintenance();
    o.targets = [{ target_id: 'gold', prefab: 'goldnugget', action: 'PICKUP', product: 'goldnugget',
      x: 4, z: 0, distance: 4, approach: { reachable: true } }];
    if (guard === 'food') o.player.hunger.current = 20;
    else o.inventory.equipped.hands.percent = 0;
    b.observation = o;
    b.play.update();
    assert.equal(b.tasks.active.id, maintenance.id, 'Urgent preparation retains maintenance ownership.');
    const response = exchange(o);
    assert.equal(response.command.verb, guard === 'food' ? 'eat' : 'equip');
    assert.equal(response.command.args.item_id, guard === 'food' ? '11' : '12');
    assert.equal(b.tasks.active.id, maintenance.id);
  }
});

test('unknown child failure and observation errors fail visibly rather than retrying forever', () => {
  const { bridge: b, exchange } = harness();
  const play = b.play.start();
  exchange();
  b.tasks.finish(b.tasks.active, 'failed', 'Unexpected native failure.', 'planner_error');
  exchange();
  assert.equal(b.play.status(play.id).status, 'failed');
  assert.match(b.play.status(play.id).reason, /Unexpected native failure/);
  const other = harness();
  const second = other.bridge.play.start();
  other.exchange({ ...observed(), observation_failed: true });
  assert.equal(other.bridge.play.status(second.id).outcome, 'observation_failed');
});

test('milestone evidence ignores unrelated food changes and notices relevant new supplies', () => {
  const o = observed();
  const goal = craftGoal('hammer');
  const before = milestoneEvidence(goal, o);
  o.inventory.counts.carrot += 1;
  o.player.hunger.current -= 1;
  assert.equal(milestoneEvidence(goal, o), before);
  o.inventory.counts.twigs = 4;
  assert.notEqual(milestoneEvidence(goal, o), before);
});

function craftGoal(recipe) { return { type: 'craft', recipe, count: 1 }; }

test('a child success without observed milestone output cannot advance the campaign', () => {
  const { bridge: b, exchange } = harness();
  const play = b.play.start();
  exchange();
  b.tasks.finish(b.tasks.active, 'succeeded', 'Claimed complete.');
  exchange();
  assert.equal(b.play.status(play.id).outcome, 'invalid_completion');
});

test('day eight alone does not complete missing equipment milestones', () => {
  const { bridge: b, exchange } = harness(observed({ world: { day: 8, phase: 'day' } }));
  const play = b.play.start({ until_day: 8 });
  exchange();
  assert.equal(b.play.status(play.id).status, 'running');
  assert.equal(b.play.status(play.id).milestones[0].status, 'running');
});

test('native failed revocation preserves death and controller fault outcomes instead of reporting manual cancellation', () => {
  for (const death of [true, false]) {
    const { bridge: b, exchange } = harness();
    const play = b.play.start();
    exchange();
    const child = exchange().command;
    const task = b.tasks.active;
    const reason = death ? 'Player left the active world' : 'Local combat controller fault: missing replica';
    const frame = observed({ lifecycle: death ? 'ghost' : 'in_game', local_control: { owner_id: null,
      revoked_owner_id: play.id, revoked_status: 'failed', revoked_reason: reason, encounter: null } });
    const response = exchange(frame, [{ id: child.id, status: 'failed', error: reason,
      result: { outcome: 'fault', trace: [{ event: death ? 'death' : 'controller_fault' }] } }]);
    assert.equal(b.play.status(play.id).status, 'failed');
    assert.equal(b.play.status(play.id).outcome, death ? 'ghost' : 'native_fault');
    assert.equal(b.tasks.status(task.id).failure_kind, death ? 'death' : 'fatal');
    assert.equal(b.action(child.id).status, 'failed');
    assert.equal(b.action(child.id).result.trace.length, 1);
    assert.equal(response.command, null);
    assert.equal(response.control.intent, 'release');
  }
});

test('Pilot #1 surface Alchemy Engine defaults do not block Wilson on livinglog:3', async () => {
  const { readFileSync } = await import('node:fs');
  const { autumnMilestones } = await import('../src/play.mjs');
  const ids = autumnMilestones.map(m => m.id);
  assert.ok(ids.includes('alchemy_engine'), 'Surface Alchemy Engine milestone must stay in autumnMilestones');
  assert.ok(ids.indexOf('alchemy_engine') < ids.indexOf('helmet'), 'Surface Alchemy Engine precedes footballhat');
  assert.ok(ids.indexOf('helmet') < ids.indexOf('hambat'), 'Helmet precedes hambat');
  assert.equal(ids.includes('living_logs'), false, 'Wilson must not block on livinglog:3 milestone');
  assert.equal(autumnMilestones.some(m => m.goal?.product === 'livinglog'), false);

  const cfg = JSON.parse(readFileSync(new URL('../config/guardian-opening.json', import.meta.url), 'utf8'));
  const shop = cfg.shopping_list;
  assert.ok(shop.some(s => s.type === 'craft' && s.recipe === 'researchlab2'), 'guardian-opening.json must retain surface researchlab2');
  assert.equal(shop.some(s => s.product === 'livinglog'), false, 'guardian-opening.json shopping_list must not block on livinglog:3');
});
