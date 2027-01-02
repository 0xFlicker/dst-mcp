import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';

test('a paged recipe lookup shares the native client with a craft outside the starter list', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'crafting-library-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const frame = (observation = {}, results = []) => bridge.exchange({ session: 'crafting', seq: ++seq,
    lifecycle: 'in_game', observation: { player: { health: { current: 150 } }, ...observation }, results });
  try {
    frame();
    const craft = await client.callTool({ name: 'dst_craft', arguments: { recipe: 'trap' } });
    const id = craft.structuredContent.id;
    const lookup = client.callTool({ name: 'dst_recipes', arguments: { query: 'transmute', offset: 2, limit: 4 } });
    await new Promise(resolve => setImmediate(resolve));
    const reply = frame();
    assert.equal(reply.command.id, id);
    assert.equal(reply.command.args.recipe, 'trap');
    const query = reply.recipe_query;
    assert.deepEqual([query.query, query.offset, query.limit], ['transmute', 2, 4]);
    const recipes = { transmute_rocks: { product: 'rocks', can_build: true } };
    frame({ recipe_page: { id: query.id, total: 8, offset: 2, next_offset: 6, recipes } });
    const page = (await lookup).structuredContent;
    assert.equal(page.next_offset, 6);
    assert.deepEqual(page.recipes, recipes);
    assert.equal(bridge.active.id, id);
    frame({}, [{ id, status: 'succeeded', result: { product: 'trap', gained: 1 } }]);
    assert.equal(bridge.action(id).result.gained, 1);

    const preview = client.callTool({ name: 'dst_plan', arguments: { goal: { type: 'craft', recipe: 'icebox' } } });
    await new Promise(resolve => setImmediate(resolve));
    const next = frame();
    assert.deepEqual(next.recipe_watch, ['icebox']);
    const root = { name: 'icebox', product: 'icebox', known: true, structure: true, can_build: true,
      ingredients: [{ prefab: 'cutstone', amount: 1 }] };
    frame({ lifecycle: 'in_game', world: { day: 2, phase: 'day', shard: 'surface' },
      player: { x: 0, z: 0, in_light: true, health: { current: 150 }, hunger: { current: 150 } },
      inventory: { counts: { cutstone: 1, torch: 1, carrot: 8 }, items: [
        { prefab: 'torch', item_id: '20', count: 1, percent: 1, location: 'inventory' },
        { prefab: 'carrot', item_id: '21', count: 8, can_eat: true, hunger_value: 12.5, health_value: 1, location: 'inventory' },
      ] },
      recipes: { icebox: { ...root, placement: { x: 2, z: 0 } } }, recipe_watch: ['icebox'],
      recipe_page: { id: next.recipe_query.id, total: 1, offset: 0, recipes: { icebox: root } } });
    const plan = (await preview).structuredContent.plan;
    assert.deepEqual(plan.command, { verb: 'craft', args: { recipe: 'icebox', x: 2, z: 0 } });
  } finally {
    await client.close();
    await server.close();
  }
});

test('MCP can arm startup once, inspect progress, and disarm it without exposing credentials', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'play-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    bridge.exchange({ session: 'frontend', seq: 1, lifecycle: 'frontend', observation: {}, results: [] });
    const invalid = await client.callTool({ name: 'dst_play_start', arguments: { host: 'example.com' } });
    assert.equal(invalid.isError, true);
    const started = await client.callTool({ name: 'dst_play_start', arguments: { until_day: 8, password: 'test-secret' } });
    assert.equal(started.isError, undefined);
    const playId = started.structuredContent.id;
    assert.equal(JSON.stringify(started).includes('test-secret'), false);
    const command = bridge.exchange({ session: 'frontend', seq: 2, lifecycle: 'frontend', observation: {}, results: [] }).command;
    assert.equal(command.verb, 'join');
    const state = await client.callTool({ name: 'dst_play_status', arguments: { id: playId } });
    assert.equal(state.structuredContent.play.startup_action, command.id);
    assert.equal(JSON.stringify(state).includes('test-secret'), false);
    const manualTask = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'survive' } } });
    assert.equal(manualTask.isError, true);
    await client.callTool({ name: 'dst_stop', arguments: {} });
    const stopped = await client.callTool({ name: 'dst_play_status', arguments: { id: playId } });
    assert.equal(stopped.structuredContent.play.status, 'cancelled');
    assert.equal(stopped.isError, true);
  } finally {
    await client.close();
    await server.close();
  }
});

test('official MCP client discovers helper schemas and receives typed lifecycle and terminal errors', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const { tools } = await client.listTools();
    assert.equal(tools.length, 54);
    for (const name of ['dst_set_interests', 'dst_log_decision', 'dst_mob_catalog', 'dst_set_mob_policy', 'dst_cook_meat', 'dst_loot_container', 'dst_demo_record', 'dst_expedition_mark', 'dst_native_rl_mode', 'dst_watch_pois', 'dst_predict_map']) assert.ok(tools.some(t => t.name === name));
    const edgeWalk = tools.find(tool => tool.name === 'dst_follow_cave_edge');
    assert.deepEqual(edgeWalk.inputSchema.required.sort(), ['void_x', 'void_z', 'x', 'z']);
    for (const name of ['dst_cook_green_cap', 'dst_cook_blue_cap']) {
      const cookCap = tools.find(tool => tool.name === name);
      assert.deepEqual(cookCap.inputSchema.required.sort(), ['item_id', 'target_id']);
    }
    const playFlute = tools.find(tool => tool.name === 'dst_play_pan_flute');
    assert.deepEqual(playFlute.inputSchema.required, ['item_id']);
    assert.match(playFlute.description, /monkey_nightmare.*rook_nightmare.*knight_nightmare/);
    const lootChest = tools.find(tool => tool.name === 'dst_loot_container');
    assert.ok(lootChest.inputSchema.properties.priority);
    assert.ok(lootChest.inputSchema.properties.decision);
    for (const name of ['dst_record_start', 'dst_record_status', 'dst_record_stop', 'dst_snapshot_latest']) {
      assert.ok(tools.some(tool => tool.name === name));
    }
    const incident = tools.find(tool => tool.name === 'dst_capture_incident');
    assert.deepEqual(incident.inputSchema.required, ['note']);
    const capture = await client.callTool({ name: incident.name, arguments: { note: 'Disconnected fixture' } });
    assert.equal(capture.isError, true);
    assert.match(capture.structuredContent.error, /fresh client position/);
    assert.ok(tools.some(tool => tool.name === 'dst_drop_item'));
    assert.ok(tools.some(tool => tool.name === 'dst_wormhole_travel'));
    assert.ok(tools.some(tool => tool.name === 'dst_open_tumbleweed'));
    assert.equal((await client.callTool({ name: 'dst_open_tumbleweed', arguments: { target_id: 'weed' } })).isError, true);
    for (const feature of ['viewer_map', 'viewer_camera']) {
      const name = 'dst_' + feature;
      assert.ok(tools.some(tool => tool.name === name));
      assert.equal((await client.callTool({ name, arguments: { enabled: 'yes' } })).isError, true);
      for (const enabled of [false, true]) {
        const result = await client.callTool({ name, arguments: { enabled } });
        assert.deepEqual(result.structuredContent, { enabled });
        assert.equal((await client.callTool({ name: 'dst_observe', arguments: {} })).structuredContent[feature + '_enabled'], enabled);
      }
    }
    assert.equal((await client.callTool({ name: 'dst_demo_record', arguments: { active: true, run_id: '../escape' } })).isError, true);
    const demoOn = await client.callTool({ name: 'dst_demo_record', arguments: { active: true, run_id: 'human-test-01', source: 'human', hz: 20 } });
    assert.deepEqual(demoOn.structuredContent, { active: true, run_id: 'human-test-01', source: 'human', hz: 20 });
    assert.deepEqual((await client.callTool({ name: 'dst_observe', arguments: {} })).structuredContent.demo_record, demoOn.structuredContent);
    const demoOff = await client.callTool({ name: 'dst_demo_record', arguments: { active: false } });
    assert.equal(demoOff.structuredContent.active, false);
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, backend: 'cuda', port: 80 } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, backend: 'cuda', port: 8771, hz: 10 } })).isError, true);
    const rlOff = await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: false } });
    assert.equal(rlOff.structuredContent.active, false);
    for (const name of ['dst_refuel_lantern', 'dst_drop_light', 'dst_cook_meatballs', 'dst_work', 'dst_craft', 'dst_precraft', 'dst_eat', 'dst_feed_beefalo', 'dst_equip', 'dst_unequip', 'dst_attack', 'dst_toss_torch', 'dst_ignite', 'dst_cave_travel', 'dst_plan', 'dst_task_start', 'dst_task_status', 'dst_play_start', 'dst_play_status']) {
      assert.ok(tools.some(tool => tool.name === name), name);
    }
    const bad = await client.callTool({ name: 'dst_craft', arguments: { recipe: 'anything' } });
    assert.equal(bad.isError, true);
    assert.equal((await client.callTool({ name: 'dst_precraft', arguments: { recipe: 'spear' } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_craft', arguments: { recipe: 'hammer', temporary: true } })).isError, true);
    const emptyRoute = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'travel', waypoints: [] } } });
    assert.equal(emptyRoute.isError, true);
    const longRoute = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'travel', waypoints: Array.from({ length: 17 }, () => ({ x: 0, z: 0 })) } } });
    assert.equal(longRoute.isError, true);
    const disconnected = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'science_and_backpack' } } });
    assert.equal(disconnected.isError, true);
    const snapshot = { session: 'test', seq: 1, lifecycle: 'in_game', observation: {}, results: [] };
    bridge.exchange(snapshot);
    const issued = await client.callTool({ name: 'dst_craft', arguments: { recipe: 'torch' } });
    const id = issued.structuredContent.id;
    assert.equal(issued.structuredContent.status, 'queued');
    bridge.exchange({ ...snapshot, seq: 2, results: [{ id, status: 'failed', error: 'Ingredients missing' }] });
    const failed = await client.callTool({ name: 'dst_action_status', arguments: { id } });
    assert.equal(failed.isError, true);
    assert.equal(failed.structuredContent.action.error, 'Ingredients missing');
    assert.equal((await client.callTool({ name: 'dst_craft', arguments: { recipe: 'researchlab', x: 2 } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'recover', target_health: 151 } } })).isError, true);
    const recovery = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'recover' } } });
    assert.equal(recovery.structuredContent.goal.target_health, 100);
    assert.equal(recovery.structuredContent.deadline, null);
    await client.callTool({ name: 'dst_stop', arguments: {} });
    assert.equal(bridge.tasks.status(recovery.structuredContent.id).status, 'cancelled');
  } finally {
    await client.close();
    await server.close();
  }
});

test('MCP lichen scout returns a witnessed plant through planning and delegated task status', async () => {
  const bridge = new GameBridge(), server = createMcp(bridge);
  const client = new Client({ name: 'cave-scout-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const plant = { prefab: 'lichen', target_id: '21', x: 4, z: 3 };
    const snapshot = { session: 'cave-scout', lifecycle: 'in_game', results: [], observation: {
      lifecycle: 'in_game', player: { x: 0, z: 0, health: { current: 130 } }, world: { id: 'under', shard: 'caves' },
      structures: [plant], targets: [], threats: [], inventory: { counts: {}, items: [] },
    } };
    bridge.exchange({ ...snapshot, seq: 1 });
    const goal = { type: 'scout', prefab: 'lichen' };
    const preview = await client.callTool({ name: 'dst_plan', arguments: { goal } });
    assert.deepEqual(preview.structuredContent.plan.target, plant);
    const task = await client.callTool({ name: 'dst_task_start', arguments: { goal } });
    bridge.exchange({ ...snapshot, seq: 2 });
    const done = await client.callTool({ name: 'dst_task_status', arguments: { id: task.structuredContent.id } });
    assert.equal(done.structuredContent.task.status, 'succeeded');
    assert.deepEqual(done.structuredContent.task.plan.target, plant);
  } finally {
    await client.close();
    await server.close();
  }
});

test('light drop and crock-pot tools retain a single command ID through delivery and native completion', async () => {
  const bridge = new GameBridge(), server = createMcp(bridge);
  const client = new Client({ name: 'camp-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const frame = (results = []) => bridge.exchange({ session: 'camp', seq: ++seq, lifecycle: 'in_game',
    observation: { player: { controls_enabled: true } }, results });
  try {
    frame();
    for (const [verb, args, receipt] of [
      ['drop_light', { item_id: '12' }, { target_id: '12', prefab: 'lantern', lit: true }],
      ['drop_item', { item_id: '14' }, { target_id: '14', prefab: 'spear', dropped: true, x: 1, z: 2 }],
      ['refuel_lantern', {item_id: '12', fuel_id: '13'}, {item_id: '12', consumed: 1, fuel_before: 0.4, fuel_after: 0.59}],
      ['cook_meatballs', { target_id: '24' }, { target_id: '24', product: 'meatballs', gained: 1 }],
    ]) {
      const queued = await client.callTool({ name: 'dst_' + verb, arguments: args });
      const id = queued.structuredContent.id;
      assert.deepEqual(frame().command, { id, verb, args, owner_id: id });
      assert.equal(frame().command.id, id);
      frame([{ id, status: 'succeeded', result: receipt }]);
      const finished = await client.callTool({ name: 'dst_action_status', arguments: { id } });
      assert.equal(finished.structuredContent.action.status, 'succeeded');
      assert.deepEqual(finished.structuredContent.action.result, receipt);
    }
  } finally {
    await client.close();
    await server.close();
  }
});

test('MCP cave travel exposes witnessed stairs and both maps only after observed arrival', async () => {
  const bridge = new GameBridge(), server = createMcp(bridge);
  const client = new Client({ name: 'cave-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  const frame = (shard, seq, results = []) => {
    const surface = shard === 'surface', x = surface ? 20 : -30;
    return bridge.exchange({ session: shard, seq, results, lifecycle: 'in_game', observation: {
      lifecycle: 'in_game', player: { prefab: 'wilson', controls_enabled: true, health: { current: 150 }, x, z: 0 },
      world: { id: shard + '-world', shard, server_name: 'Test', day: 1 },
      medallion_markers: !surface && seq === 1 ? [{ x: -664, z: -100 }] : [],
      structures: [{ target_id: '123', prefab: surface ? 'cave_entrance_open' : 'cave_exit', travel_available: true, map_visible: true, x, z: 0 }],
    } });
  };
  const call = (name, args) => client.callTool({ name, arguments: args });
  try {
    frame('surface', 1);
    assert.equal((await call('dst_map', { shard: 'caves' })).isError, true);
    assert.equal((await call('dst_cave_travel', { target_id: 'hint:old' })).isError, true);
    const { id } = (await call('dst_cave_travel', { target_id: '123' })).structuredContent;
    assert.equal(frame('surface', 2).command.id, id);
    frame('surface', 3, [{ id, status: 'succeeded', result: { travel_started: true, target_id: '123', from_shard: 'surface', to_shard: 'caves' } }]);
    assert.deepEqual((await call('dst_map', {})).structuredContent.cave_links, []);
    frame('caves', 1);
    const { action } = (await call('dst_action_status', { id })).structuredContent;
    assert.equal(action.status, 'succeeded');
    for (const shard of ['surface', 'caves']) {
      const map = (await call('dst_map', { shard })).structuredContent;
      assert.deepEqual(map.cave_links, [action.result.cave_link]);
      assert.equal(map.world_key, action.result.cave_link[shard].world_key);
      assert.deepEqual(map.medallion_markers, shard === 'caves' ? [{ x: -664, z: -100 }] : []);
      assert.equal(map.structures[0].prefab, action.result.cave_link[shard].prefab);
    }
    frame('caves', 2);
    assert.deepEqual((await call('dst_map', {})).structuredContent.medallion_markers, []);
  } finally {
    await client.close();
    await server.close();
  }
});

test('MCP keeps buffering a station separate from placement and deliberate salvage', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'field-science-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const frame = (lifecycle, results = []) => bridge.exchange({ session: 'field', seq: ++seq, lifecycle, observation: {}, results });
  try {
    frame('frontend');
    const bufferArgs = { recipe: 'researchlab' };
    assert.equal((await client.callTool({ name: 'dst_precraft', arguments: bufferArgs })).isError, true);
    frame('in_game');
    for (const [verb, args, result] of [
      ['precraft', bufferArgs, { recipe: 'researchlab', buffered: true }],
      ['craft', { ...bufferArgs, temporary: true }, { product: 'researchlab', built: true, target_id: '57' }],
      ['work', { target_id: '57', pack_station: true }, { packed_station: true }],
    ]) {
      const call = await client.callTool({ name: 'dst_' + verb, arguments: args });
      const { id } = call.structuredContent;
      assert.deepEqual(frame('in_game').command, { id, verb, args, owner_id: id });
      frame('in_game', [{ id, status: 'succeeded', result }]);
      assert.deepEqual(bridge.action(id).result, result);
    }
  } finally {
    await client.close();
    await server.close();
  }
});

test('map inspection exposes world-bound coverage, search intent and isolated save knowledge', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'map-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    bridge.exchange({ session: 'first', seq: 1, lifecycle: 'in_game', results: [], observation: {
      lifecycle: 'in_game', player: { x: 0, z: 0 }, terrain: { x: 0, z: 0, tile: 4, road: true },
      world: { id: 'save', shard: 'surface', day: 1 },
      map_samples: [{ x: 0, z: 0, tile: 4, road: true, passable: true }],
      structures: [{ target_id: '123', prefab: 'pighouse', x: 5, z: 0 }],
    } });
    const map = (await client.callTool({ name: 'dst_map', arguments: {} })).structuredContent;
    assert.equal(map.session, 'first');
    assert.equal(map.world_key, JSON.stringify(['save', 'surface']));
    assert.equal(map.nodes[0].road, true);
    assert.equal(map.structures[0].prefab, 'pighouse');
    assert.equal(map.edges.length, 0, 'A visible landmark does not prove a traversed route.');
    assert.equal(map.coverage[0].passable, true);
    assert.deepEqual(map.searched, []);
    assert.deepEqual(map.destinations, []);
    bridge.tasks.navigation.searched = [{ need: 'goldnugget', sector: '0:0', x: 0, z: 0, visits: 1 }];
    bridge.tasks.navigation.destinations = [{ need: 'goldnugget', x: 40, z: 0, kind: 'frontier', reason: 'Continue toward the observed fog edge.' }];
    const audit = (await client.callTool({ name: 'dst_map', arguments: {} })).structuredContent;
    assert.equal(audit.searched[0].need, 'goldnugget');
    assert.match(audit.destinations[0].reason, /fog edge/);
    bridge.exchange({ session: 'second', seq: 1, lifecycle: 'in_game', results: [], observation: {
      lifecycle: 'in_game', player: { x: 8, z: 0 }, world: { id: 'save', shard: 'surface', day: 1 },
      terrain: { x: 8, z: 0, tile: 4, road: true },
    } });
    const reconnected = (await client.callTool({ name: 'dst_map', arguments: {} })).structuredContent;
    assert.equal(reconnected.world_key, map.world_key);
    assert.equal(reconnected.nodes.length, 2);
    assert.equal(reconnected.edges.length, 0);
    bridge.exchange({ session: 'second', seq: 2, lifecycle: 'in_game', results: [], observation: {
      lifecycle: 'in_game', player: { x: 80, z: 0 }, world: { id: 'another-save', shard: 'surface', day: 1 },
    } });
    const other = (await client.callTool({ name: 'dst_map', arguments: {} })).structuredContent;
    assert.equal(other.world_key, JSON.stringify(['another-save', 'surface']));
    assert.equal(other.nodes.length, 1);
    assert.deepEqual(other.structures, []);
    bridge.exchange({ session: 'third', seq: 1, lifecycle: 'frontend', results: [], observation: {} });
    const reset = (await client.callTool({ name: 'dst_map', arguments: {} })).structuredContent;
    assert.equal(reset.session, 'third');
    assert.equal(reset.lifecycle, 'frontend');
    assert.equal(reset.world_key, other.world_key, 'Frontend packets retain the last known save map.');
    assert.equal(reset.nodes.length, 1);
    assert.equal(reset.structures.length, 0);
  } finally {
    await client.close();
    await server.close();
  }
});

test('native light and Beefalo feeding tools preserve typed requests and action completion evidence', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'light-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const frame = (lifecycle, results = []) => bridge.exchange({ session: 'light-test', seq: ++seq, lifecycle, observation: {}, results });
  try {
    frame('frontend');
    assert.equal((await client.callTool({ name: 'dst_toss_torch', arguments: { x: 1, z: 2 } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_ignite', arguments: { target_id: '17' } })).isError, true);
    const feeding = { target_id: '17', item_id: '42' };
    assert.equal((await client.callTool({ name: 'dst_feed_beefalo', arguments: feeding })).isError, true);
    frame('in_game');
    assert.equal((await client.callTool({ name: 'dst_toss_torch', arguments: { x: 1 } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_ignite', arguments: { target_id: 'arbitrary_code' } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_feed_beefalo', arguments: { ...feeding, item_id: 'grass' } })).isError, true);
    const offered = await client.callTool({ name: 'dst_feed_beefalo', arguments: feeding });
    const feedId = offered.structuredContent.id;
    assert.equal(offered.structuredContent.status, 'queued');
    assert.deepEqual(frame('in_game').command, { id: feedId, verb: 'feed_beefalo', args: feeding, owner_id: feedId });
    frame('in_game', [{ id: feedId, status: 'succeeded', result: { target_id: '17', consumed: 1 } }]);
    const receipt = await client.callTool({ name: 'dst_action_status', arguments: { id: feedId } });
    assert.equal(receipt.structuredContent.action.result.consumed, 1);
    const tossed = await client.callTool({ name: 'dst_toss_torch', arguments: { x: 1, z: 2 } });
    assert.equal(tossed.structuredContent.status, 'queued');
    const id = tossed.structuredContent.id;
    assert.deepEqual(frame('in_game').command, { id, verb: 'toss_torch', args: { x: 1, z: 2 }, owner_id: id });
    frame('in_game', [{ id, status: 'failed', error: 'Torch Toss skill is not active.' }]);
    const failed = await client.callTool({ name: 'dst_action_status', arguments: { id } });
    assert.equal(failed.isError, true);
    assert.match(failed.structuredContent.action.error, /skill/);
    const ignition = await client.callTool({ name: 'dst_ignite', arguments: { target_id: '17' } });
    assert.equal(ignition.structuredContent.status, 'queued');
    await client.callTool({ name: 'dst_stop', arguments: {} });
    assert.equal(bridge.action(ignition.structuredContent.id).status, 'cancelled');
  } finally {
    await client.close();
    await server.close();
  }
});

test('unequip requires a living player and preserves native inventory confirmation', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'equipment-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const frame = (lifecycle, results = []) => bridge.exchange({ session: 'equipment-test', seq: ++seq, lifecycle, observation: {}, results });
  try {
    frame('frontend');
    assert.equal((await client.callTool({ name: 'dst_unequip', arguments: { item_id: '17' } })).isError, true);
    frame('in_game');
    assert.equal((await client.callTool({ name: 'dst_unequip', arguments: { item_id: 'hands' } })).isError, true);
    const issued = await client.callTool({ name: 'dst_unequip', arguments: { item_id: '17' } });
    const id = issued.structuredContent.id;
    assert.equal(issued.structuredContent.status, 'queued');
    assert.deepEqual(frame('in_game').command, { id, verb: 'unequip', args: { item_id: '17' }, owner_id: id });
    frame('in_game', [{ id, status: 'succeeded', result: { unequipped: true, item_id: '17' } }]);
    const completed = await client.callTool({ name: 'dst_action_status', arguments: { id } });
    assert.equal(completed.structuredContent.action.status, 'succeeded');
    assert.equal(completed.structuredContent.action.result.unequipped, true);
  } finally {
    await client.close();
    await server.close();
  }
});

test('dst_observe reports the bridge startup source identity before a game connects', async () => {
  const runtimeBuild = { sha256: 'a'.repeat(64), files: ['src/bridge.mjs'] };
  const bridge = new GameBridge({ runtimeBuild });
  const server = createMcp(bridge);
  const client = new Client({ name: 'runtime-build-test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const result = await client.callTool({ name: 'dst_observe', arguments: {} });
    assert.equal(result.structuredContent.connected, false);
    assert.deepEqual(result.structuredContent.runtime_build, runtimeBuild);
  } finally {
    await client.close();
    await server.close();
  }
});

test('MCP discovers typed stock and source orders, applies custom shopping milestones and passes them to native task planning', async () => {
  const bridge = new GameBridge(), server = createMcp(bridge);
  const client = new Client({ name: 'orders-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a); await client.connect(b);
  let seq = 0;
  const state = { player: { prefab: 'wilson', x: 0, z: 0, controls_enabled: true, health: { current: 150 }, hunger: { current: 100 } },
    world: { day: 1, phase: 'day' }, inventory: { items: [], counts: { cutgrass: 4, twigs: 4 } },
    recipes: { torch: { ingredients: [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }] } } };
  const frame = () => bridge.exchange({ session: 'orders', seq: ++seq, lifecycle: 'in_game', observation: state, results: [] });
  const call = (name, args) => client.callTool({ name, arguments: args });
  try {
    frame();
    const discovery = await client.listTools();
    for (const name of ['dst_plan', 'dst_task_start', 'dst_play_start']) {
      const props = discovery.tools.find(t => t.name === name).inputSchema.properties;
      assert.ok(props.sources && props.standing_orders);
    }
    assert.ok(discovery.tools.find(t => t.name === 'dst_play_start').inputSchema.properties.shopping_list);
    for (const args of [{ sources: { pighouse: 'yes' } }, { standing_orders: { typo_flint: 10 } },
      { standing_orders: { rocks: -1 } }, { shopping_list: [{ type: 'travel' }] }]) {
      assert.equal((await call('dst_play_start', args)).isError, true);
    }
    const shopping_list = [{ type: 'gather', product: 'livinglog', count: 3 },
      { type: 'craft', recipe: 'goldenaxe', count: 1 }, { type: 'craft', recipe: 'goldenpickaxe', count: 1 }];
    const args = { shopping_list, sources: { pighead: false, pighouse: true, green_mushroom: 'dig' }, standing_orders: { twigs: 5, meat: 'unlimited', goldnugget: 0 } };
    const started = await call('dst_play_start', args);
    assert.equal(started.isError, undefined);
    const play = started.structuredContent;
    assert.deepEqual(play.milestones.map(m => m.goal), shopping_list);
    assert.equal(play.standing_orders.cutgrass, 33);
    assert.equal(play.sources.blue_mushroom, 'pick');
    frame();
    const child = (await call('dst_task_status', { id: bridge.tasks.active.id })).structuredContent.task;
    assert.deepEqual(child.goal, shopping_list[0]);
    assert.deepEqual(child.sources, play.sources);
    assert.deepEqual(child.standing_orders, play.standing_orders);
    const stopped = await call('dst_stop', {});
    const stop = stopped.structuredContent;
    bridge.exchange({ session: 'orders', seq: ++seq, lifecycle: 'in_game', observation: state,
      results: [{ id: stop.id, status: 'succeeded', result: {} }] });
    const defaults = (await call('dst_play_start', {})).structuredContent;
    assert.equal(defaults.sources.pighouse, true);
    assert.equal(defaults.standing_orders.log, 4);
    assert.equal(defaults.milestones.some(m => m.goal.recipe === 'armorwood'), false);
    const goals = defaults.milestones.map(m => m.goal);
    const helmet = goals.findIndex(g => g.recipe === 'footballhat');
    assert.ok(helmet >= 0 && helmet < goals.findIndex(g => g.type === 'hunt'));
    assert.ok(['hambat', 'goldenaxe', 'goldenpickaxe'].every(recipe => defaults.milestones.some(m => m.goal.recipe === recipe)));
  } finally {
    await client.close(); await server.close();
  }
});

test('native RL mode activation is session-bound and disarms on session change, death, stop, and manual takeover', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'native-rl-session-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    // Disconnected / frontend cannot arm native_rl
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true } })).isError, true);
    bridge.exchange({ session: 'fe', seq: 1, lifecycle: 'frontend', observation: {}, results: [] });
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true } })).isError, true);

    // Living in-game session can arm native_rl, rejects expected_session mismatches, and requires Lag Compensation OFF
    const predObs = { player: { prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: true } };
    bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: predObs, results: [] });
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, expected_session: 's1' } })).isError, true);
    const livingObs = { player: { prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false } };
    bridge.exchange({ session: 's1', seq: 2, lifecycle: 'in_game', observation: livingObs, results: [] });
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, expected_session: 'other-session' } })).isError, true);
    const armed1 = await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, backend: 'cuda', port: 8771, hz: 10, expected_session: 's1' } });
    assert.equal(armed1.isError, undefined);
    assert.equal(armed1.structuredContent.active, true);
    assert.equal(armed1.structuredContent.backend, 'http');
    assert.equal(armed1.structuredContent.session, 's1');
    const act1 = armed1.structuredContent.activation_id;
    assert.ok(typeof act1 === 'string' && act1.length > 0);
    const ex1 = bridge.exchange({ session: 's1', seq: 3, lifecycle: 'in_game', observation: livingObs, results: [] });
    assert.equal(ex1.native_rl_mode.active, true);
    assert.equal(ex1.native_rl_mode.activation_id, act1);

    // Manual takeover reported by mod immediately disarms bridge-side native_rl so next heartbeat never rearms
    const exRevoked = bridge.exchange({
      session: 's1', seq: 4, lifecycle: 'in_game',
      observation: { ...livingObs, native_rl: { active: false, revoked_activation_id: act1, revoked_reason: 'Manual gameplay input took control' } },
      results: [],
    });
    assert.equal(exRevoked.native_rl_mode.active, false);
    assert.equal(bridge.nativeRlMode.active, false);

    // Re-arm in s1, then switch to a new session s2 -> very first tick of s2 gets active=false
    const armed2 = await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, backend: 'lua', hz: 10 } });
    assert.equal(armed2.structuredContent.active, true);
    const exNewSess = bridge.exchange({ session: 's2', seq: 1, lifecycle: 'in_game', observation: livingObs, results: [] });
    assert.equal(exNewSess.native_rl_mode.active, false);
    assert.equal(bridge.nativeRlMode.active, false);

    // Re-arm in s2, verify mutual exclusion with gameplay commands/tasks/play, then disarm via ghost
    const armed3 = await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true, backend: 'lua', hz: 10 } });
    assert.equal(armed3.structuredContent.active, true);
    assert.equal((await client.callTool({ name: 'dst_craft', arguments: { recipe: 'torch' } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'survive' } } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_play_start', arguments: {} })).isError, true);
    const exGhost = bridge.exchange({ session: 's2', seq: 2, lifecycle: 'ghost', observation: { player: { health: { current: 0 } } }, results: [] });
    assert.equal(exGhost.native_rl_mode.active, false);
    assert.equal(bridge.nativeRlMode.active, false);

    // Conversely, an active gameplay command blocks arming native_rl until completed or stopped
    bridge.exchange({ session: 's3', seq: 1, lifecycle: 'in_game', observation: livingObs, results: [] });
    const craftCmd = await client.callTool({ name: 'dst_craft', arguments: { recipe: 'torch' } });
    assert.equal(craftCmd.isError, undefined);
    assert.equal((await client.callTool({ name: 'dst_native_rl_mode', arguments: { active: true } })).isError, true);
    await client.callTool({ name: 'dst_stop', arguments: {} });
  } finally {
    await client.close();
    await server.close();
  }
});

test('status tools wake early on AG sighting, combat/rl receipts, low HP, and shard change, and support raw: true', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'early-wake-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const baseObs = {
    lifecycle: 'in_game',
    world: { id: 'w-wake', shard: 'caves', day: 5, phase: 'night' },
    player: { prefab: 'wilson', x: 0, z: 0, health: { current: 140 }, hunger: { current: 120 }, sanity: { current: 150 }, controls_enabled: true, in_light: true },
    inventory: { counts: { torch: 1, twigs: 2, cutgrass: 2 }, items: [{ item_id: '10', prefab: 'torch', percent: 0.9, location: 'equipped' }], equipped: { hands: { item_id: '10', prefab: 'torch', percent: 0.9 } } },
    recipes: { torch: { ingredients: [{ prefab: 'cutgrass', amount: 2 }, { prefab: 'twigs', amount: 2 }], can_build: true } },
    targets: [], structures: [], threats: [], mobs: [],
  };
  const tick = (obsPatch = {}, session = 's-wake') => bridge.exchange({
    session, seq: ++seq, lifecycle: 'in_game', observation: { ...baseObs, ...obsPatch }, results: [],
  });
  try {
    tick();
    const task = (await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'survive', until_day: 8 } } })).structuredContent;

    // 1. Wake early on AG sighted (well before 3000ms wait_ms!)
    const t0 = Date.now();
    const agWait = client.callTool({ name: 'dst_task_status', arguments: { id: task.id, wait_ms: 3000 } });
    setTimeout(() => tick({ mobs: [{ target_id: '999', prefab: 'minotaur', x: 18, z: 0, dead: false, guardian_approach: true }] }), 60);
    const agRes = await agWait;
    assert.equal(agRes.structuredContent.wake_reason, 'ag_sighted');
    assert.equal(agRes.structuredContent.state.summary, true);
    assert.ok(Date.now() - t0 < 1500, 'must wake immediately on AG sighting');

    // 2. Wake early on low HP drop below threshold + raw: true fallback returns full snapshot
    const hpWait = client.callTool({ name: 'dst_task_status', arguments: { id: task.id, wait_ms: 3000, hp_threshold: 60, raw: true } });
    setTimeout(() => tick({ player: { ...baseObs.player, health: { current: 45 } } }), 60);
    const hpRes = await hpWait;
    assert.equal(hpRes.structuredContent.wake_reason, 'low_hp');
    assert.equal(hpRes.structuredContent.state.summary, undefined);
    assert.equal(hpRes.structuredContent.state.observation.player.health.current, 45);

    // 3. Wake early on native_rl handoff receipt
    const combatWait = client.callTool({ name: 'dst_task_status', arguments: { id: task.id, wait_ms: 3000, hp_threshold: 20 } });
    setTimeout(() => tick({
      player: { ...baseObs.player, health: { current: 90 } },
      native_rl: { active: false, last_receipt: { seq: 1, handoff_reason: 'threats_cleared' } },
    }), 60);
    const combatRes = await combatWait;
    assert.equal(combatRes.structuredContent.wake_reason, 'native_rl_receipt');

    // 4. Sticky revoked_owner_id / revoked_activation_id from an earlier owner must NOT spuriously wake wait_ms,
    // while a fresh revocation change wakes immediately with control_revoked.
    tick({
      player: { ...baseObs.player, health: { current: 120 } },
      local_control: { revoked_owner_id: 'stale-owner-1' },
      native_rl: { active: false, revoked_activation_id: 'stale-native-1', last_receipt: { seq: 1, handoff_reason: 'threats_cleared' } },
    });
    const tSticky = Date.now();
    const stickyRes = await client.callTool({ name: 'dst_task_status', arguments: { id: task.id, wait_ms: 180 } });
    assert.equal(stickyRes.structuredContent.wake_reason, undefined, 'sticky prior revocation must not wake wait_ms early');
    assert.ok(Date.now() - tSticky >= 140, 'wait_ms must not short-circuit on sticky revocation');

    const freshRevokeWait = client.callTool({ name: 'dst_task_status', arguments: { id: task.id, wait_ms: 3000 } });
    setTimeout(() => tick({
      player: { ...baseObs.player, health: { current: 120 } },
      local_control: { revoked_owner_id: 'fresh-owner-2' },
      native_rl: { active: false, revoked_activation_id: 'stale-native-1', last_receipt: { seq: 1, handoff_reason: 'threats_cleared' } },
    }), 60);
    const freshRevokeRes = await freshRevokeWait;
    assert.equal(freshRevokeRes.structuredContent.wake_reason, 'control_revoked');

    // 5. labyrinth goal schema preserves on_guardian and guardian_handoff on dst_task_start & dst_plan
    await client.callTool({ name: 'dst_stop', arguments: {} });
    const stopCmd = tick({ local_control: {} }).command;
    bridge.exchange({ session: 's-wake', seq: ++seq, lifecycle: 'in_game', observation: { ...baseObs, local_control: {} }, results: [{ id: stopCmd.id, status: 'succeeded', result: {} }] });
    const planLab = await client.callTool({
      name: 'dst_plan',
      arguments: { goal: { type: 'labyrinth', on_guardian: 'handoff', guardian_handoff: true } },
    });
    assert.equal(planLab.isError, undefined);
    const labTask = await client.callTool({
      name: 'dst_task_start',
      arguments: { goal: { type: 'labyrinth', on_guardian: 'handoff', guardian_handoff: true } },
    });
    assert.equal(labTask.isError, undefined);
    assert.equal(labTask.structuredContent.goal.on_guardian, 'handoff');
    assert.equal(labTask.structuredContent.goal.guardian_handoff, true);
    const badLab = await client.callTool({
      name: 'dst_task_start',
      arguments: { goal: { type: 'labyrinth', on_guardian: 'invalid_mode' } },
    });
    assert.equal(badLab.isError, true);

    // 6. dst_predict_map backend="auto" passes "auto" directly even if oracle.slot.result is populated
    let seenBackend = null;
    bridge.oracle = { slot: { result: { id: 'oracle-1' } } };
    bridge.tasks.mapPredictor.predict = async req => { seenBackend = req.backend; return { backend: 'mock', predictions: {} }; };
    await client.callTool({ name: 'dst_predict_map', arguments: { targets: ['poi_ancient_altar'] } });
    assert.equal(seenBackend, 'auto', 'dst_predict_map must pass backend="auto" through without oracle.slot.result gating');
  } finally {
    await client.close();
    await server.close();
  }
});
