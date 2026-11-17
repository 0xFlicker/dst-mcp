import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';
import { milestoneEvidence } from '../src/play.mjs';

function observed(overrides = {}) {
  return { lifecycle: 'in_game', player: { prefab: 'wilson', x: 0, z: 0, controls_enabled: true, busy: false,
    in_light: true, health: { current: 150 }, hunger: { current: 100 } },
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
