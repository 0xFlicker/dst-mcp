import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

const packet = (session, seq, lifecycle = 'in_game', results = []) => ({ session, seq, lifecycle, observation: {}, results });

const mappedPacket = (session, seq, x, world = 'save', local_control) => ({
  ...packet(session, seq), observation: {
    lifecycle: 'in_game', player: { x, z: 0 }, world: { id: world, shard: 'surface', day: 1 },
    terrain: { x, z: 0, tile: 4 }, map_samples: [{ x, z: 0, tile: 4, passable: true }],
    ...(local_control ? { local_control } : {}),
  },
});

test('viewer map permits only the active peaceful travel leg and can be switched off mid-walk', () => {
  const b = new GameBridge();
  let sequence = 0;
  const frame = (local_control, results = []) => b.exchange({ ...packet('client', ++sequence, 'in_game', results),
    observation: { lifecycle: 'in_game', player: { x: 0, z: 0, controls_enabled: true, health: { current: 150 }, hunger: { current: 100 } },
      world: { day: 2, phase: 'day' }, targets: [], local_control,
      inventory: { counts: { torch: 1 }, items: [{ item_id: '10', prefab: 'torch', percent: 1, location: 'inventory' }], equipped: {} } } });
  assert.equal(frame().viewer_map_enabled, false);
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: 48, z: 0 }] });
  const walk = frame();
  assert.equal(walk.command.verb, 'move_to');
  assert.equal(walk.viewer_map_enabled, false);
  b.viewerMapEnabled = true;
  assert.equal(frame().viewer_map_enabled, true);
  assert.equal(frame({ owner_id: task.id, encounter: { active: true } }).viewer_map_enabled, false);
  b.viewerMapEnabled = false;
  const disabled = frame();
  assert.equal(disabled.viewer_map_enabled, false);
  assert.equal(disabled.command.id, walk.command.id);
  b.viewerMapEnabled = true;
  const stop = b.command('stop', {});
  assert.equal(frame().viewer_map_enabled, false);
  frame(null, [{ id: stop.id, status: 'succeeded' }]);
  b.command('move_to', { x: 16, z: 0 });
  assert.equal(frame().viewer_map_enabled, false, 'Raw movement has no managed safety context');
});

test('every fresh packet captures witnessed map memory during native combat and orphaned ownership', () => {
  const b = new GameBridge();
  let captures = 0, planning = 0;
  const capture = b.tasks.captureObservation.bind(b.tasks);
  b.tasks.captureObservation = () => { captures++; capture(); };
  b.tasks.update = () => { planning++; };
  b.exchange(mappedPacket('first', 1, 0));
  const attack = b.command('attack', { target_id: '12' });
  b.exchange(mappedPacket('first', 2, 4, 'save', {
    owner_id: attack.owner_id, encounter: { active: true, phase: 'counter' },
  }));
  assert.equal(b.tasks.navigation.nodes.length, 2);
  assert.equal(planning, 1, 'Map capture must not resume the suspended planner.');
  b.exchange(mappedPacket('first', 2, 100));
  b.exchange(mappedPacket('first', 1, 100));
  assert.equal(captures, 2, 'Duplicate and stale sequences cannot capture observations.');
  b.exchange(mappedPacket('second', 1, 8, 'save', {
    owner_id: 'old-owner', orphaned: true, encounter: { active: true, phase: 'dodge' },
  }));
  assert.equal(captures, 3);
  assert.equal(b.tasks.navigation.nodes.length, 3);
  assert.equal(b.tasks.navigation.edges.length, 1, 'A reconnect does not invent a walked edge.');
  assert.equal(planning, 1, 'Orphaned native combat stays in charge.');
  assert.equal(b.control().intent, 'release');
  assert.throws(() => b.exchange(mappedPacket('first', 3, 100)), /Stale/);
  assert.equal(captures, 3, 'Retired transports cannot mutate map memory.');
});

test('same-save reconnect retains spatial memory while a different save has an isolated map', () => {
  const b = new GameBridge();
  b.exchange(mappedPacket('first', 1, 0));
  b.exchange(mappedPacket('first', 2, 4));
  const action = b.command('move_to', { x: 6, z: 0 });
  b.exchange(mappedPacket('second', 1, 8));
  assert.equal(b.action(action.id).status, 'failed', 'Spatial persistence does not restore action authority.');
  assert.equal(b.tasks.navigation.nodes.length, 3);
  b.exchange(mappedPacket('second', 2, 80, 'other-save'));
  assert.equal(b.tasks.navigation.nodes.length, 1);
  assert.equal(b.tasks.navigation.nodes[0].x, 80);
  b.exchange(mappedPacket('third', 1, 12));
  assert.equal(b.tasks.navigation.nodes.length, 4);
  assert.equal(b.tasks.navigation.edges.length, 1);
});

test('a command is not successful until the mod confirms its outcome', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const job = b.command('harvest', { target_id: '12' });
  assert.equal(b.exchange(packet('a', 2)).command.id, job.id);
  assert.equal(b.action(job.id).status, 'running');
  b.exchange(packet('a', 3, 'in_game', [{ id: job.id, status: 'succeeded', result: { gained: 1 } }]));
  assert.equal(b.action(job.id).status, 'succeeded');
});
test('join completes only after the game actually reaches the next lifecycle', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1, 'frontend'));
  const job = b.command('join', { host: '127.0.0.1', port: 10999 });
  b.exchange(packet('a', 2, 'frontend', [{ id: job.id, status: 'succeeded', result: { connection_started: true } }]));
  assert.equal(b.action(job.id).status, 'connecting');
  b.exchange(packet('b', 1, 'loading'));
  assert.equal(b.action(job.id).status, 'connecting');
  b.exchange(packet('b', 2, 'character_select'));
  assert.equal(b.action(job.id).status, 'succeeded');
});
test('resuming a saved player keeps join pending until controls are ready', () => {
  const b = new GameBridge();
  b.exchange(packet('frontend', 1, 'frontend'));
  const job = b.command('join', { host: '127.0.0.1', port: 10999 });
  b.exchange(packet('frontend', 2, 'frontend', [{ id: job.id, status: 'succeeded', result: { connection_started: true } }]));
  b.exchange(packet('world', 1, 'in_game'));
  assert.equal(b.action(job.id).status, 'connecting', 'Missing readiness must not complete join.');
  const frame = ready => ({ lifecycle: 'in_game', player: { prefab: 'wilson', controls_enabled: ready } });
  b.exchange({ ...packet('world', 2), observation: frame(false) });
  assert.equal(b.snapshot().lifecycle, 'in_game', 'Controls do not change the world lifecycle.');
  assert.equal(b.action(job.id).status, 'connecting');
  assert.throws(() => b.command('equip', { item_id: 'axe' }), /still connecting/);
  b.exchange({ ...packet('world', 3), observation: { ...frame(true), observation_failed: true } });
  assert.equal(b.action(job.id).status, 'connecting', 'Failed observations cannot establish readiness.');
  b.exchange({ ...packet('world', 4), observation: frame(true) });
  assert.equal(b.action(job.id).status, 'succeeded');
  assert.deepEqual(b.action(job.id).result, { lifecycle: 'in_game' });
});

test('old-world commands cannot be delivered into a new world', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const job = b.command('harvest', { target_id: '12' });
  assert.equal(b.exchange(packet('b', 1)).command, null);
  assert.equal(b.action(job.id).status, 'failed');
  assert.throws(() => b.exchange(packet('a', 2)), /Stale/);
});
test('stale observations and duplicate results do not overwrite current state', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 2));
  b.exchange(packet('a', 1, 'frontend'));
  assert.equal(b.snapshot().lifecycle, 'in_game');
});
test('joining an already active world cannot report a false success', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  assert.throws(() => b.command('join', {}), /main menu/);
  b.exchange(packet('a', 2, 'frontend'));
  const job = b.command('join', {});
  b.exchange(packet('a', 3, 'in_game'));
  assert.notEqual(b.action(job.id).status, 'succeeded');
});
test('transport loss retains ownership; a fresh idle frame expires unfinished work', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const job = b.command('move_to', { x: 1, z: 2 });
  time += 46000;
  assert.equal(b.action(job.id).status, 'queued');
  assert.equal(b.snapshot().autonomy.state, 'detached');
  assert.equal(b.pendingStop, null);
  assert.throws(() => b.command('harvest', { target_id: '12' }), /disconnected/);
  const stop = b.exchange(packet('a', 2)).command;
  assert.equal(b.action(job.id).status, 'failed');
  assert.equal(stop.verb, 'stop', 'Fresh evidence of no local defense permits timeout cleanup.');
  assert.notEqual(stop.id, job.id);
});

test('stop cancels a disconnected direct action locally and is delivered on reconnect', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const move = b.command('move_to', { x: 1, z: 2 });
  time += 6000;
  const stop = b.command('stop', {});
  assert.equal(b.action(move.id).status, 'cancelled');
  assert.equal(b.exchange(packet('a', 2)).command.id, stop.id);
});

test('attack deadline requests local disengagement and ends only after observed clearance', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const attack = b.command('attack', { target_id: '12' });
  const local = { owner_id: attack.owner_id, encounter: { active: true, phase: 'counter', target_id: '12' } };
  for (let seq = 2; seq <= 48; seq++) {
    time += 4000;
    const reply = b.exchange({ ...packet('a', seq), observation: { local_control: local } });
    assert.equal(reply.command.id, attack.id);
  }
  assert.equal(b.action(attack.id).status, 'running');
  assert.equal(b.control().intent, 'disengage');
  assert.equal(b.pendingStop, null);
  const cleared = b.exchange({ ...packet('a', 49), observation: { local_control: { owner_id: attack.owner_id, encounter: null } } });
  assert.equal(b.action(attack.id).status, 'failed');
  assert.equal(cleared.command.verb, 'stop');
});

test('same-owner combat reconciles 5s and 95s outages before deadline processing', () => {
  for (const gap of [5000, 95000, 190000]) {
    let time = 1000;
    const b = new GameBridge({ clock: () => time });
    b.exchange(packet('a', 1));
    const attack = b.command('attack', { target_id: 'bird' });
    const local_control = { owner_id: attack.owner_id, encounter: { active: true, phase: 'bait', target_id: 'bird' } };
    b.exchange({ ...packet('a', 2), observation: { local_control } });
    time += gap;
    assert.equal(b.action(attack.id).status, 'running');
    assert.equal(b.snapshot().autonomy.state, 'detached');
    const response = b.exchange({ ...packet('a', 3, 'in_game', [{ id: attack.id, status: 'succeeded', result: { killed: true, outcome: 'killed' } }]),
      observation: { local_control: { owner_id: attack.owner_id, encounter: null } } });
    assert.equal(b.action(attack.id).status, 'succeeded', 'A fresh completed result wins over the old deadline.');
    assert.equal(response.command, null);
    assert.equal(response.control.intent, 'release');
    assert.equal(b.pendingStop, null);
    assert.throws(() => b.command('harvest', { target_id: 'grass' }), /earlier encounter/);
    b.exchange({ ...packet('a', 4), observation: { local_control: { owner_id: null, encounter: null } } });
    const next = b.command('harvest', { target_id: 'grass' });
    assert.notEqual(next.owner_id, attack.owner_id);
  }
});

test('cold bridges observe orphaned encounters without adopting their owner or commands', () => {
  const b = new GameBridge();
  const local_control = { owner_id: 'old-owner', orphaned: true, encounter: { active: true, phase: 'dodge' } };
  const reply = b.exchange({ ...packet('world', 1), observation: { local_control } });
  assert.equal(reply.command, null);
  assert.equal(reply.control.intent, 'release');
  assert.equal(b.snapshot().autonomy.state, 'orphaned');
  assert.throws(() => b.command('attack', { target_id: 'bird' }), /cannot be adopted/);
  assert.throws(() => b.tasks.start({ type: 'survive' }), /client owns/);
  assert.throws(() => b.play.start(), /client still owns/);
  const stop = b.command('stop', {});
  assert.equal(b.exchange({ ...packet('world', 2), observation: { local_control } }).command.id, stop.id);
  b.exchange({ ...packet('world', 3, 'in_game', [{ id: stop.id, status: 'succeeded' }]),
    observation: { local_control: { owner_id: null, encounter: null } } });
  const next = b.command('attack', { target_id: 'bird' });
  assert.notEqual(next.owner_id, 'old-owner');
});

test('stale packets cannot revoke a newer owner or trigger obsolete deadlines', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const action = b.command('attack', { target_id: 'bird' });
  b.exchange({ ...packet('a', 3), observation: { local_control: { owner_id: action.owner_id, encounter: { active: true, phase: 'bait' } } } });
  b.exchange({ ...packet('a', 2), observation: { local_control: { revoked_owner_id: action.owner_id } } });
  assert.equal(b.action(action.id).status, 'running');
  assert.equal(b.localEncounter().phase, 'bait');
});

test('fresh native lifecycle loss disarms direct actions', () => {
  const b = new GameBridge();
  b.exchange(packet('a', 1));
  const action = b.command('attack', { target_id: 'bird' });
  b.exchange(packet('a', 2, 'disconnected'));
  assert.equal(b.action(action.id).status, 'failed');
  assert.equal(b.control().intent, 'release');
});

test('manual revocation removes a queued automatic stop but preserves an explicit stop', () => {
  for (const delivered of [false, true]) {
    let time = 1000;
    const b = new GameBridge({ clock: () => time });
    b.exchange(packet('a', 1));
    const move = b.command('move_to', { x: 1, z: 2 });
    b.exchange(packet('a', 2));
    time += 44000;
    b.exchange(packet('a', 3));
    time += 2000;
    assert.equal(b.action(move.id).status, 'failed');
    assert.equal(b.pendingStop.owner_id, move.owner_id);
    let stop;
    if (delivered) {
      stop = b.exchange(packet('a', 4)).command;
      assert.equal(stop.verb, 'stop');
      assert.equal(stop.owner_id, move.owner_id);
    }
    const response = b.exchange({ ...packet('a', 5), observation: { local_control: { owner_id: null, revoked_owner_id: move.owner_id } } });
    assert.equal(response.command, null);
    assert.equal(b.pendingStop, null);
    if (stop) assert.equal(b.action(stop.id).status, 'cancelled');
    const explicit = b.command('stop', {});
    assert.equal(explicit.owner_id, null);
    const next = b.exchange({ ...packet('a', 6), observation: { local_control: { owner_id: null, revoked_owner_id: move.owner_id } } });
    assert.equal(next.command.id, explicit.id);
  }
});

test('map suspension extends an explicit encounter deadline without requesting disengagement', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('a', 1));
  const action = b.command('attack', { target_id: 'bird' });
  const original = b.active.deadline;
  time += 190000;
  const local_control = { owner_id: action.owner_id, paused: true, encounter: { active: true, phase: 'counter' } };
  const response = b.exchange({ ...packet('a', 2), observation: { local_control } });
  assert.equal(b.active.deadline, original + 190000);
  assert.equal(response.control.intent, 'run');
  assert.equal(b.action(action.id).status, 'running');
});
