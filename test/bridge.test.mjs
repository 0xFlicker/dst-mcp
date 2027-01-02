import { test } from 'node:test';
import assert from 'node:assert/strict';
import { GameBridge } from '../src/bridge.mjs';

const packet = (session, seq, lifecycle = 'in_game', results = []) => ({ session, seq, lifecycle, observation: {}, results });

test('observation references identify the native exchange even across duplicate delivery and session changes', () => {
  const bridge = new GameBridge();
  assert.equal(bridge.snapshot().observation_seq, null);
  bridge.exchange(packet('first', 4)); bridge.exchange(packet('first', 3));
  assert.equal(bridge.snapshot().observation_seq, 4);
  bridge.exchange(packet('second', 1));
  assert.equal(bridge.snapshot().session, 'second');
  assert.equal(bridge.snapshot().observation_seq, 1);
});

const portalPacket = (session, seq, shard, overrides = {}, results = []) => {
  const surface = shard === 'surface', x = surface ? 80 : -200;
  return { ...packet(session, seq, 'in_game', results), observation: {
    lifecycle: 'in_game', world: { id: shard + '-save', day: 1, shard, server_name: 'Cave Trial' },
    connection: { host: '127.0.0.1', port: surface ? 10999 : 11000 },
    player: { x, z: 0, prefab: 'wilson', health: { current: 150 }, controls_enabled: true },
    structures: [{ target_id: surface ? '11' : '22', prefab: surface ? 'cave_entrance_open' : 'cave_exit',
      travel_available: true, map_visible: true, x: x + 2, z: 0 }],
    ...overrides,
  } };
};

function leaveSurface(b) {
  b.exchange(portalPacket('a', 1, 'surface'));
  const job = b.command('cave_travel', { target_id: '11' });
  assert.equal(b.exchange(portalPacket('a', 2, 'surface')).command.id, job.id);
  const ack = [{ id: job.id, status: 'succeeded',
    result: { travel_started: true, target_id: '11', from_shard: 'surface', to_shard: 'caves' } }];
  const released = b.exchange(portalPacket('a', 3, 'surface', {}, ack));
  assert.equal(released.command, null);
  assert.equal(released.control.intent, 'release');
  assert.equal(b.action(job.id).status, 'traveling');
  return job;
}

test('a finished standalone cave walk keeps defense through the next decision', () => {
  for (const [verb, args] of [
    ['move_to', { x: -205, z: 0 }],
    ['follow_cave_edge', { x: -205, z: 0, void_x: -200, void_z: -2 }],
  ]) {
    const bridge = new GameBridge();
    bridge.exchange(portalPacket('caves', 1, 'caves'));
    const walk = bridge.command(verb, args);
    assert.equal(bridge.exchange(portalPacket('caves', 2, 'caves')).command.id, walk.id);
    const done = bridge.exchange(portalPacket('caves', 3, 'caves',
      { local_control: { owner_id: walk.id, armed: true } },
      [{ id: walk.id, status: 'succeeded', result: { x: -205, z: 0 } }]));
    assert.equal(bridge.action(walk.id).status, 'succeeded');
    assert.equal(done.control.owner_id, walk.id);
    assert.equal(done.control.keep_defense, true);
    bridge.command('stop', {});
    const released = bridge.exchange(portalPacket('caves', 4, 'caves'));
    assert.equal(released.command.verb, 'stop');
    assert.equal(released.control.keep_defense, false);
  }
});

const lampRejection = '[string "../mods/dst_mcp/modmain.lua"]:3454: Emergency light restoration is still in progress';

function caveWaypoint() {
  let now = 1000, seq = 0;
  const b = new GameBridge({ clock: () => now });
  const frame = portalPacket('caves', 1, 'caves').observation;
  const lamp = { item_id: '31', prefab: 'lantern', percent: 0.8, location: 'equipped', equipped: 'hands' };
  frame.inventory = { counts: { lantern: 1 }, items: [lamp], equipped: { hands: lamp } };
  Object.assign(frame.player, { hunger: { current: 100 }, in_light: true, busy: false });
  const tick = (results = []) => b.exchange({ ...packet('caves', ++seq, 'in_game', results), observation: frame });
  tick();
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: -228, z: 0 }] });
  frame.local_control = { owner_id: task.id, armed: true, passage: { maneuver: 'idle', defense_owns_movement: false } };
  const move = tick().command;
  assert.equal(move.verb, 'move_to');
  return { b, task, frame, move, tick, advance: ms => { now += ms; } };
}

test('a cave walk refused during light restoration replans only after native defense and light recovery', () => {
  const { b, task, frame, move, tick, advance } = caveWaypoint();
  frame.threats = [{ target_id: 's', prefab: 'slurper', targeting_player: true, distance: 4, x: -196, z: 0 }];
  frame.local_control.encounter = { active: true, prefab: 'slurper', phase: 'evade' };
  frame.local_control.passage.defense_owns_movement = true;
  const failed = [{ id: move.id, status: 'failed', error: lampRejection }];
  const defending = tick(failed);
  assert.equal(defending.command, null);
  assert.equal(defending.control.keep_defense, true);
  advance(6000);
  assert.equal(b.snapshot().autonomy.state, 'detached');
  assert.equal(b.control().owner_id, task.id);
  frame.local_control.encounter = null;
  assert.equal(tick().command, null, 'Local avoidance still owns movement.');
  frame.local_control.passage.defense_owns_movement = false;
  frame.player.restoring_light = frame.player.busy = true;
  assert.equal(tick().command, null);
  frame.player.restoring_light = frame.player.busy = false;
  const resumed = tick(failed);
  assert.equal(resumed.control.owner_id, task.id);
  assert.equal(resumed.control.keep_defense, true);
  assert.equal(resumed.command.verb, 'move_to');
  assert.notEqual(resumed.command.id, move.id);
  assert.deepEqual(resumed.command.args, move.args);
  assert.equal(b.action(move.id).status, 'failed');
  assert.equal(b.tasks.active.memory.travel.cursor, 0);
  assert.deepEqual(b.tasks.active.memory.failed_moves, []);
  frame.threats = [];
  frame.player.x = move.args.x;
  const done = tick([{ id: resumed.command.id, status: 'succeeded' }]);
  assert.equal(b.tasks.status(task.id).status, 'succeeded');
  assert.equal(done.control.keep_defense, true);
});

test('light restoration refusal gets one retry per waypoint and actual movement failures get none', () => {
  for (const error of [lampRejection, 'Emergency light restoration failed', 'Movement stalled.']) {
    const { b, task, move, tick } = caveWaypoint();
    let reply = tick([{ id: move.id, status: 'failed', error }]);
    if (error === lampRejection) {
      assert.equal(reply.command.verb, 'move_to');
      reply = tick([{ id: reply.command.id, status: 'failed', error }]);
    }
    assert.equal(reply.command, null);
    assert.equal(b.tasks.status(task.id).failure_kind, 'blocked');
    assert.equal(reply.control.keep_defense, true);
    assert.equal(reply.control.owner_id, task.id);
  }
});

test('wormhole travel records a same-shard pair only after the living player reaches a different visible mouth', () => {
  const entry = { prefab: 'wormhole', target_id: '11', travel_available: true, x: 82, z: 0 };
  const exit = { ...entry, target_id: '12', x: 240 };
  const from = { x: 82, z: 0 }, to = { x: 240, z: 0 };
  for (const valid of [false, true]) {
    const bridge = new GameBridge();
    const start = portalPacket('surface', 1, 'surface', { structures: [entry] });
    bridge.exchange(start);
    const job = bridge.command('wormhole_travel', { target_id: '11' });
    bridge.exchange({ ...start, seq: 2 });
    const arrived = { ...start.observation, structures: [valid ? exit : entry],
      player: { ...start.observation.player, x: to.x } };
    bridge.exchange({ ...start, seq: 3, observation: arrived, results: [{ id: job.id,
      status: 'succeeded', result: { from, to, target_id: '11', arrival_id: '12' } }] });
    assert.equal(bridge.action(job.id).status, valid ? 'succeeded' : 'failed');
    assert.deepEqual(bridge.tasks.navigation.wormholes ?? [], valid ? [[from, to]] : []);
    assert.equal(bridge.tasks.navigation.edges.length, 0);
  }
});

test('a cave round trip links two witnessed shard maps and never replays a departure', () => {
  const b = new GameBridge(), down = leaveSurface(b);
  assert.equal(b.exchange(packet('b', 1, 'loading')).command, null);
  assert.equal(b.exchange(portalPacket('b', 2, 'caves', { structures: [] })).command, null);
  assert.equal(b.action(down.id).status, 'traveling', 'Arrival needs the visible stairs.');
  assert.throws(() => b.exchange(portalPacket('a', 4, 'surface')), /Stale/);
  const unrevealed = portalPacket('b', 3, 'caves');
  unrevealed.observation.structures[0].map_visible = false;
  b.exchange(unrevealed);
  assert.equal(b.action(down.id).status, 'traveling', 'The stairs must be revealed on the native map.');
  b.exchange(portalPacket('b', 4, 'caves'));
  const { cave_link: link } = b.action(down.id).result;
  assert.deepEqual(link.caves, { shard: 'caves', world_key: '["caves-save","caves"]', prefab: 'cave_exit', x: -198, z: 0 });
  assert.deepEqual(link.surface, { shard: 'surface', world_key: '["surface-save","surface"]', prefab: 'cave_entrance_open', x: 82, z: 0 });
  const up = b.command('cave_travel', { target_id: '22' });
  b.exchange(portalPacket('b', 5, 'caves'));
  b.exchange(portalPacket('b', 6, 'caves', {}, [{ id: up.id, status: 'succeeded',
    result: { travel_started: true, target_id: '22', from_shard: 'caves', to_shard: 'surface' } }]));
  b.exchange(portalPacket('c', 1, 'surface'));
  assert.deepEqual(b.action(up.id).result, { from: link.caves, to: link.surface, cave_link: link, connection: { host: '127.0.0.1', port: 10999 } });
  for (const site of Object.values(link)) assert.deepEqual(b.navigationStore.get(site.world_key).cave_links, [link]);
});

test('migration remains passive through an empty frontend and partially replicated player', () => {
  const b = new GameBridge(), crossing = leaveSurface(b);
  const connecting = packet('b', 1, 'frontend');
  const boot = [connecting, { ...packet('b', 2, 'loading'), observation: { screen: 'ConnectingToGamePopup', migrating: true } },
    portalPacket('b', 3, 'caves', { world: {}, player: { prefab: 'wilson', health: { current: 0 }, controls_enabled: false } })];
  for (const frame of boot) {
    const reply = b.exchange(frame);
    assert.equal(reply.command, null);
    assert.equal(reply.control.intent, 'release');
    assert.equal(b.action(crossing.id).status, 'traveling');
  }
  b.exchange(portalPacket('b', 4, 'caves'));
  assert.equal(b.action(crossing.id).status, 'succeeded');
});

test('an explicit lobby, disconnect, native error or unexpected destination endpoint ends migration', () => {
  for (const frame of [
    { ...packet('b', 1, 'frontend'), observation: { screen: 'MultiplayerMainScreen' } },
    packet('a', 4, 'disconnected'), { ...packet('b', 1, 'loading'), observation: { observation_failed: true } },
    { ...packet('b', 1, 'loading'), observation: { connection: { host: '127.0.0.1', port: 10999 } } },
    portalPacket('b', 1, 'caves', { connection: { loopback: false } }),
    portalPacket('b', 1, 'caves', { connection: { host: '127.0.0.1', port: 11022 } }),
  ]) {
    const b = new GameBridge(), crossing = leaveSurface(b);
    assert.equal(b.exchange(frame).command, null);
    assert.equal(b.action(crossing.id).status, 'failed');
    assert.deepEqual(b.tasks.navigation.cave_links, []);
  }
});

test('a typed join or native peer on another port cannot start travel in a same-named server', () => {
  const b = new GameBridge();
  b.exchange(packet('menu', 1, 'frontend'));
  const join = b.command('join', { host: '127.0.0.1', port: 11222 });
  b.exchange(packet('menu', 2, 'frontend', [{ id: join.id, status: 'succeeded', result: { connection_started: true } }]));
  b.exchange(portalPacket('a', 1, 'surface', { connection: undefined }));
  assert.equal(b.action(join.id).status, 'succeeded');
  assert.throws(() => b.command('cave_travel', { target_id: '11' }), /owned local/);
  b.exchange(portalPacket('new', 1, 'surface', { connection: { loopback: false } }));
  assert.throws(() => b.command('cave_travel', { target_id: '11' }), /owned local/);
});

test('a known staircase cannot silently relink to another surface save or sinkhole', () => {
  for (const wrong of ['world', 'passage']) {
    const b = new GameBridge(), down = leaveSurface(b);
    b.exchange(portalPacket('b', 1, 'caves'));
    const { cave_link } = b.action(down.id).result;
    const up = b.command('cave_travel', { target_id: '22' });
    b.exchange(portalPacket('b', 2, 'caves'));
    b.exchange(portalPacket('b', 3, 'caves', {}, [{ id: up.id, status: 'succeeded',
      result: { travel_started: true, target_id: '22', from_shard: 'caves', to_shard: 'surface' } }]));
    const arrival = portalPacket('c', 1, 'surface');
    if (wrong === 'world') arrival.observation.world.id = 'unrelated-save';
    else arrival.observation.structures[0].x += 4;
    b.exchange(arrival);
    assert.equal(b.action(up.id).status, 'failed');
    assert.deepEqual(b.navigationStore.get(cave_link.caves.world_key).cave_links, [cave_link]);
  }
});

test('an unopened, unseen or unacknowledged sinkhole cannot authorize migration', () => {
  const b = new GameBridge();
  b.exchange(portalPacket('a', 1, 'surface', { structures: [{ target_id: '11', prefab: 'cave_entrance', x: 1, z: 1 }] }));
  assert.throws(() => b.command('cave_travel', { target_id: '11' }), /currently observed open/);
  b.exchange(portalPacket('a', 2, 'surface'));
  assert.throws(() => b.command('cave_travel', { target_id: '123' }), /currently observed open/);
  const job = b.command('cave_travel', { target_id: '11' });
  b.exchange(portalPacket('a', 3, 'surface'));
  const arrival = b.exchange(portalPacket('b', 1, 'caves', {}, [
    { id: job.id, status: 'succeeded', result: { travel_started: true } },
  ]));
  assert.equal(arrival.command, null);
  assert.equal(b.action(job.id).status, 'failed');
  assert.deepEqual(b.tasks.navigation.cave_links, []);
});

test('the Mac connecting popup passes its verified peer to the fresh shard runtime without replaying a command', () => {
  const b = new GameBridge(), job = leaveSurface(b);
  const connection = { host: '127.0.0.1', port: 11000 };
  const bootstrap = { ...packet('popup', 1, 'loading'), observation: { screen: 'ConnectingToGamePopup', migrating: true, connection } };
  for (const frame of [bootstrap, packet('runtime', 1, 'loading')]) {
    const response = b.exchange(frame);
    assert.equal(response.command, null);
    assert.equal(response.control.intent, 'release');
    assert.equal(b.action(job.id).status, 'traveling');
  }
  const ready = portalPacket('runtime', 2, 'caves', { connection: undefined });
  assert.equal(b.exchange(ready).command, null);
  assert.equal(b.action(job.id).status, 'succeeded');
  assert.deepEqual(b.action(job.id).result.connection, connection);
  assert.throws(() => b.exchange({ ...bootstrap, seq: 2 }), /Stale client session/);
  assert.throws(() => b.exchange(portalPacket('a', 4, 'surface')), /Stale client session/);
});

test('cave travel rejects a different server, survivor, wrong shard, ghost or unverified reset', () => {
  const bootstrap = { ...packet('b', 1, 'loading'), observation: { screen: 'ConnectingToGamePopup', connection: { host: '127.0.0.1', port: 11000 } } };
  for (const packets of [
    [portalPacket('b', 1, 'caves', { world: { id: 'another', shard: 'caves', server_name: 'Other World' } })],
    [portalPacket('b', 1, 'caves', { player: { x: -200, z: 0, prefab: 'wendy', health: { current: 150 }, controls_enabled: true } })],
    [portalPacket('b', 1, 'surface')], [packet('b', 1, 'ghost')], [packet('b', 1, 'character_select')],
    [packet('b', 1, 'loading'), portalPacket('c', 1, 'caves')],
    [bootstrap, { ...packet('c', 1, 'frontend'), observation: { screen: 'MultiplayerMainScreen' } }],
    [bootstrap, portalPacket('c', 1, 'caves', { connection: { host: '127.0.0.1', port: 10999 } })],
    [bootstrap, packet('c', 1, 'loading'), portalPacket('d', 1, 'caves')],
    [bootstrap, portalPacket('b', 2, 'caves', { structures: [] }), portalPacket('c', 1, 'caves')],
  ]) {
    const b = new GameBridge(), job = leaveSurface(b);
    for (const data of packets) assert.equal(b.exchange(data).command, null);
    assert.equal(b.action(job.id).status, 'failed');
    assert.deepEqual(b.tasks.navigation.cave_links, []);
  }
});

test('stop, manual takeover and a deadline during loading prevent late cave completion', () => {
  for (const end of ['stop', 'manual', 'timeout']) {
    let now = 0;
    const b = new GameBridge({ clock: () => now }), job = leaveSurface(b);
    if (end === 'stop') b.command('stop', {});
    if (end === 'manual') b.exchange(portalPacket('a', 4, 'surface', { local_control: { revoked_owner_id: job.id, revoked_reason: 'Manual takeover' } }));
    if (end === 'timeout') {
      now = 91000;
      assert.equal(b.action(job.id).status, 'failed');
    }
    assert.equal(b.exchange(portalPacket('b', 1, 'caves')).command, null);
    assert.equal(b.action(job.id).status, end === 'timeout' ? 'failed' : 'cancelled');
    assert.deepEqual(b.tasks.navigation.cave_links, []);
  }
});

const mappedPacket = (session, seq, x, world = 'save', local_control) => ({
  ...packet(session, seq), observation: {
    lifecycle: 'in_game', player: { x, z: 0 }, world: { id: world, shard: 'surface', day: 1 },
    terrain: { x, z: 0, tile: 4 }, map_samples: [{ x, z: 0, tile: 4, passable: true }],
    ...(local_control ? { local_control } : {}),
  },
});

test('viewer map and camera independently follow the active travel leg and suspend for combat and stop', () => {
  const b = new GameBridge();
  let sequence = 0;
  const frame = (local_control, results = []) => b.exchange({ ...packet('client', ++sequence, 'in_game', results),
    observation: { lifecycle: 'in_game', player: { x: 0, z: 0, controls_enabled: true, health: { current: 150 }, hunger: { current: 100 } },
      world: { day: 2, phase: 'day' }, targets: [], local_control,
      inventory: { counts: { torch: 1 }, items: [{ item_id: '10', prefab: 'torch', percent: 1, location: 'inventory' }], equipped: {} } } });
  const idle = frame();
  assert.equal(idle.viewer_map_enabled, false);
  assert.equal(idle.viewer_camera_enabled, false);
  const task = b.tasks.start({ type: 'travel', waypoints: [{ x: 48, z: 0 }] });
  const walk = frame();
  assert.equal(walk.command.verb, 'move_to');
  assert.equal(walk.viewer_map_enabled, true);
  assert.equal(walk.viewer_camera_enabled, true);
  const combat = frame({ owner_id: task.id, encounter: { active: true } });
  assert.equal(combat.viewer_map_enabled, false);
  assert.equal(combat.viewer_camera_enabled, false);
  b.viewerMapEnabled = false;
  const disabled = frame();
  assert.equal(disabled.viewer_map_enabled, false);
  assert.equal(disabled.viewer_camera_enabled, true);
  assert.equal(disabled.command.id, walk.command.id);
  b.viewerMapEnabled = true;
  b.viewerCameraEnabled = false;
  const mapOnly = frame();
  assert.equal(mapOnly.viewer_map_enabled, true);
  assert.equal(mapOnly.viewer_camera_enabled, false);
  assert.equal(mapOnly.command.id, walk.command.id);
  b.viewerCameraEnabled = true;
  const duplicate = b.exchange(packet('client', sequence));
  assert.equal(duplicate.viewer_camera_enabled, false);
  assert.equal(duplicate.viewer_map_enabled, false);
  const stop = b.command('stop', {});
  const stopping = frame();
  assert.equal(stopping.viewer_map_enabled, false);
  assert.equal(stopping.viewer_camera_enabled, false);
  frame(null, [{ id: stop.id, status: 'succeeded' }]);
  b.command('move_to', { x: 16, z: 0 });
  const rawWalk = frame();
  assert.equal(rawWalk.viewer_map_enabled, true);
  assert.equal(rawWalk.viewer_camera_enabled, true);
  frame(null, [{ id: rawWalk.command.id, status: 'succeeded' }]);
  b.command('harvest', { target_id: 'sapling' });
  const picking = frame();
  assert.equal(picking.viewer_camera_enabled, true);
  assert.equal(picking.viewer_map_enabled, false);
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
  let now = 0;
  const b = new GameBridge({clock: () => now});
  b.exchange(packet('a', 1, 'frontend'));
  const job = b.command('join', { host: '127.0.0.1', port: 10999 });
  b.exchange(packet('a', 2, 'frontend', [{ id: job.id, status: 'succeeded', result: { connection_started: true } }]));
  assert.equal(b.action(job.id).status, 'connecting');
  now = 60_000; // The Mac can still be downloading world data after the first 45 seconds.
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
  time = b.active.deadline + 1;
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

test('a session-bound stop only interrupts the currently connected session', () => {
  let time = 1000;
  const b = new GameBridge({ clock: () => time });
  b.exchange(packet('old', 1));
  b.exchange(packet('current', 1));
  const move = b.command('move_to', { x: 1, z: 2 });
  assert.throws(() => b.command('stop', { expected_session: 'old' }), /session changed/);
  assert.equal(b.action(move.id).status, 'queued');
  time += 6000;
  assert.throws(() => b.command('stop', { expected_session: 'current' }), /disconnected/);
  b.exchange(packet('current', 2));
  const stop = b.command('stop', { expected_session: 'current' });
  assert.equal(b.exchange(packet('current', 3)).command.id, stop.id);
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
  assert.equal(b.control().keep_defense, true);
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
    time = b.active.deadline - 1000;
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

test('mob rules bind to the observed session and native owner through a cave guard handoff', () => {
  const b = new GameBridge();
  const mobs = [{ target_id: '99', prefab: 'frog', attackable: true }];
  b.exchange(portalPacket('c', 1, 'caves', { mobs }));
  const job = b.tasks.start({ type: 'gather', product: 'twigs', count: 8 });
  const change = { owner_id: job.id, expected_session: 'c', mob_policy: { targets: { '99': 'safe' } } };
  assert.throws(() => b.setMobPolicy({ ...change, expected_session: 'old' }));
  assert.throws(() => b.setMobPolicy({ ...change, owner_id: 'stranger' }));
  assert.throws(() => b.setMobPolicy({ ...change, mob_policy: { targets: { '100': 'hostile' } } }));
  b.setMobPolicy(change);
  assert.deepEqual(b.control().mob_policy, change.mob_policy);
  b.tasks.finish(b.tasks.active, 'succeeded', 'Completed useful work');
  assert.deepEqual(b.control().mob_policy, change.mob_policy);
  b.command('stop', {});
  assert.equal(b.control().mob_policy, undefined);
});

test('catalog pages use the native reply and late edge receipts stay in their cave map', async () => {
  const b = new GameBridge();
  b.exchange(portalPacket('c', 1, 'caves'));
  const read = b.readRecipes({ catalog: 'mobs', query: 'mole', limit: 1, offset: 0 });
  const { recipe_query } = b.exchange(portalPacket('c', 2, 'caves'));
  assert.equal(recipe_query.catalog, 'mobs');
  const mobs = [{ prefab: 'mole', disposition: 'hostile', observed: [] }];
  b.exchange(portalPacket('c', 3, 'caves', { recipe_page: { id: recipe_query.id, total: 2, offset: 0, next_offset: 1, mobs } }));
  assert.deepEqual(await read, { total: 2, offset: 0, next_offset: 1, mobs });
  const edge = b.command('follow_cave_edge', { x: -195, z: 0, void_x: -200, void_z: 1 });
  b.exchange(portalPacket('c', 4, 'caves'));
  b.command('stop', {});
  const receipt = { id: edge.id, status: 'cancelled', result: { from: { x: -200, z: 0 },
    landing: { x: -198, z: 0, web: true, passable: true }, end_reason: 'interrupted' } };
  b.exchange(portalPacket('c', 5, 'caves', {}, [receipt]));
  b.exchange(portalPacket('c', 6, 'caves', {}, [receipt]));
  assert.equal(b.tasks.navigation.edge_landings.length, 1);
  assert.equal(b.actions.get(edge.id).result.landing.web, true);
  assert.equal(b.tasks.navigation.stalls.length, 0);
  b.exchange(portalPacket('s', 1, 'surface', {}, [receipt]));
  assert.equal(b.tasks.navigation.edge_landings?.length ?? 0, 0);
});

test('setNativeRlMode supersedes passive cave guardOwner and idle ambush atomically while still rejecting active tasks and foreign owners', () => {
  const b = new GameBridge();
  b.exchange(portalPacket('c', 1, 'caves', {
    player: { x: -200, z: 0, prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
  }));
  // Complete a cave walk to leave passive guardOwner armed + idle native_rl ambush armed
  const walk = b.command('move_to', { x: -205, z: 0 });
  b.exchange(portalPacket('c', 2, 'caves', {
    player: { x: -200, z: 0, prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
  }));
  b.exchange(portalPacket('c', 3, 'caves', {
    player: { x: -205, z: 0, prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
    local_control: { owner_id: walk.id, armed: true },
  }, [{ id: walk.id, status: 'succeeded', result: { x: -205, z: 0 } }]));
  b.armNativeRlBackend('lua', { ambushArmed: true });
  assert.equal(b.guardOwner, walk.id);
  assert.equal(b.nativeRlMode.ambush_armed, true);

  // Arming AG native_rl policy succeeds atomically, clearing passive guardOwner & idle ambush and setting atomic_handoff: true
  const armed = b.setNativeRlMode({ active: true, backend: 'lua', specialist: 'ag' });
  assert.equal(armed.active, true);
  assert.equal(armed.atomic_handoff, true);
  assert.equal(b.guardOwner, null);
  assert.equal(b.nativeRlMode.ambush_armed, false);
  const ex = b.exchange(portalPacket('c', 4, 'caves', {
    player: { x: -205, z: 0, prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
  }));
  assert.equal(ex.native_rl_mode.active, true);
  assert.equal(ex.native_rl_mode.specialist, 'ag');
  assert.equal(ex.native_rl_mode.ambush_armed, false);
  assert.equal(ex.control.keep_defense, false);

  // Native native_rl.last_receipt disarms bridge cleanly and records lastNativeRlReceipt
  const exDone = b.exchange(portalPacket('c', 5, 'caves', {
    player: { x: -205, z: 0, prefab: 'wilson', health: { current: 140 }, controls_enabled: true, movement_prediction: false },
    native_rl: {
      active: false,
      last_receipt: { seq: 1, activation_id: armed.activation_id, outcome: 'guardian_killed', handoff_reason: 'guardian_killed', chest_id: '777' },
    },
  }));
  assert.equal(exDone.native_rl_mode.active, false);
  assert.equal(b.nativeRlMode.active, false);
  assert.equal(b.lastNativeRlReceipt.chest_id, '777');

  // Active non-guard task and orphaned foreign owner must STILL be rejected
  b.tasks.start({ type: 'survive' });
  assert.throws(() => b.setNativeRlMode({ active: true }), /owns the client/);
  b.command('stop', {});
  b.exchange(portalPacket('c', 6, 'caves', {
    player: { x: -205, z: 0, prefab: 'wilson', health: { current: 140 }, controls_enabled: true, movement_prediction: false },
    local_control: { owner_id: 'other-owner', orphaned: true, encounter: { active: true } },
  }));
  assert.throws(() => b.setNativeRlMode({ active: true }), /owns the client/);
});
