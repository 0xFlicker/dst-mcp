import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

function observed(overrides = {}) {
  return {
    lifecycle: 'in_game', player: { x: 0, z: 0, busy: false, controls_enabled: true,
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

test('disconnected task fails and sends a stop on reconnect rather than resuming work', () => {
  const { b, exchange, advance } = harness();
  const task = start(b), child = exchange().command;
  advance(6000);
  assert.equal(b.tasks.status(task.id).status, 'failed');
  assert.equal(b.action(child.id).status, 'cancelled');
  assert.equal(exchange().command.verb, 'stop');
  assert.equal(b.tasks.active, null);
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

test('unexpected damage stops autonomous movement even without a reported threat', () => {
  const { b, exchange } = harness();
  const task = start(b), child = exchange().command;
  exchange(observed({ player: { x: 0, z: 0, health: { current: 100 }, hunger: { current: 100 } } }));
  assert.equal(b.action(child.id).status, 'cancelled');
  assert.equal(b.tasks.status(task.id).status, 'failed');
  assert.match(b.tasks.status(task.id).reason, /150 to 100/);
  assert.equal(exchange().command.verb, 'stop');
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
