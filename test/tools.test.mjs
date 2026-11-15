import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';

test('official MCP client discovers helper schemas and receives typed lifecycle and terminal errors', async () => {
  const bridge = new GameBridge();
  const server = createMcp(bridge);
  const client = new Client({ name: 'test', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const { tools } = await client.listTools();
    assert.equal(tools.length, 16);
    for (const name of ['dst_work', 'dst_craft', 'dst_eat', 'dst_equip', 'dst_attack', 'dst_plan', 'dst_task_start', 'dst_task_status']) {
      assert.ok(tools.some(tool => tool.name === name), name);
    }
    const bad = await client.callTool({ name: 'dst_craft', arguments: { recipe: 'anything' } });
    assert.equal(bad.isError, true);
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
