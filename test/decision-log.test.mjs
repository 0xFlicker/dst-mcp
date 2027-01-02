import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import { TraceRotator, resolveLatestTrace } from '../src/expedition.mjs';

test('standalone dst_log_decision and inline decisions write joined client-only records to decisions.jsonl', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dst-decisions-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  let now = 1_700_000_000_000;
  const bridge = new GameBridge({
    clock: () => now,
    expeditionsDir: dir,
    runContext: { run_id: 'pilot-01', attempt_id: 'att-1', is_restored: false, parent_checkpoint: null },
  });
  const server = createMcp(bridge);
  const client = new Client({ name: 'decision-test', version: '1' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  let seq = 0;
  const baseObs = {
    lifecycle: 'in_game',
    world: { id: 'w-dec', shard: 'caves', server_name: 'SECRET_SERVER', day: 5, phase: 'night' },
    player: { prefab: 'wilson', name: 'SECRET_USER', x: 10, z: 20, health: { current: 140 }, hunger: { current: 110 }, sanity: { current: 130 }, controls_enabled: true, movement_prediction: false, in_light: true },
    inventory: { counts: { twigs: 4, cutgrass: 4, torch: 1, lantern: 1 }, items: [{ item_id: '10', prefab: 'lantern', percent: 0.8, location: 'equipped' }], equipped: { hands: { item_id: '10', prefab: 'lantern', percent: 0.8 } } },
    structures: [{ target_id: '55', prefab: 'minotaurchest', x: 12, z: 20 }],
    exploration_points: [{ x: 20, z: 20, passable: true }],
    targets: [], threats: [], mobs: [],
  };
  const tick = (obsPatch = {}, results = []) => {
    now += 250;
    return bridge.exchange({ session: 's-dec', seq: ++seq, lifecycle: 'in_game', observation: { ...baseObs, ...obsPatch }, results });
  };

  try {
    tick();

    // 1. Standalone dst_log_decision
    const logged = await client.callTool({
      name: 'dst_log_decision',
      arguments: {
        goal: 'Skip distant gold boulder',
        alternatives: ['Mine rock2 28u east', { option: 'Stay on Ruins route', est_cost: '0s', risk: 'low' }],
        chosen: 'Stay on Ruins route',
        rationale: 'Already hold 8 gold for underground crafts',
        expected: 'Reach Ruins before Day 6',
        tag: 'route_discipline',
      },
    });
    assert.equal(logged.isError, undefined);
    assert.equal(logged.structuredContent.logged, true);
    assert.equal(logged.structuredContent.run_id, 'pilot-01');

    // 2. Inline decision on dst_loot_container -> joined with receipt & duration on completion
    const lootCall = await client.callTool({
      name: 'dst_loot_container',
      arguments: {
        target_id: '55',
        priority: ['yellowstaff', 'ruinshat', 'minotaurhorn'],
        decision: {
          goal: 'Loot AG ornate chest',
          alternatives: ['Drop stale hambat first'],
          rationale: 'Inventory has 4 free slots; prioritize Star Caller',
          expected: 'yellowstaff in inventory',
        },
      },
    });
    assert.ok(lootCall.structuredContent.decision_id);
    const lootCmd = tick().command;
    assert.deepEqual(lootCmd.args, { target_id: '55', priority: ['yellowstaff', 'ruinshat', 'minotaurhorn'] });
    now += 1500;
    tick({}, [{ id: lootCmd.id, status: 'succeeded', result: { target_id: '55', prefab: 'minotaurchest', looted: [{ prefab: 'yellowstaff', count: 1 }], remaining: [] } }]);

    // 3. Inline decision on dst_task_start + combat interruption + task completion join
    const taskCall = await client.callTool({
      name: 'dst_task_start',
      arguments: {
        goal: { type: 'gather', product: 'twigs', count: 10 },
        decision: {
          goal: 'Restock twigs',
          alternatives: ['Continue with 4 twigs'],
          rationale: 'Maintain torch craft buffer',
          expected: '10 twigs in inventory',
        },
      },
    });
    assert.ok(taskCall.structuredContent.decision_id);
    // Simulate native_rl ambush + handoff receipt during task
    const afterCombat = tick({
      native_rl: {
        active: false,
        last_receipt: { seq: 1, outcome: 'cleared', handoff_reason: 'threats_cleared', damage_taken: 10 },
      },
    });
    // Complete any dispatched move_to child action while inventory reaches 10 twigs
    const childResults = afterCombat.command ? [{ id: afterCombat.command.id, status: 'succeeded', result: {} }] : [];
    tick({ inventory: { ...baseObs.inventory, counts: { ...baseObs.inventory.counts, twigs: 10 } } }, childResults);
    assert.equal(bridge.tasks.status(taskCall.structuredContent.id).status, 'succeeded');

    // 4. Inline decision on dst_native_rl_mode (superseding cave guardOwner atomically) + native_rl.last_receipt completion
    assert.ok(bridge.guardOwner, 'completed cave task should leave passive guardOwner armed');
    const rlCall = await client.callTool({
      name: 'dst_native_rl_mode',
      arguments: {
        active: true,
        backend: 'lua',
        specialist: 'ag',
        decision: {
          goal: 'Defeat Ancient Guardian',
          alternatives: ['Back off and craft fresh hambat'],
          rationale: 'Kit meets floor; AG isolated on approach',
          expected: 'guardian_killed receipt and chest spawn',
        },
      },
    });
    assert.equal(rlCall.isError, undefined);
    assert.equal(rlCall.structuredContent.atomic_handoff, true);
    assert.ok(rlCall.structuredContent.decision_id);
    const actId = rlCall.structuredContent.activation_id;
    now += 4000;
    tick({
      native_rl: {
        active: false,
        revoked_activation_id: actId,
        last_receipt: { seq: 2, activation_id: actId, outcome: 'guardian_killed', handoff_reason: 'guardian_killed', elapsed_s: 4.0, hits_taken: 1, chest_id: '55' },
      },
    });
    assert.equal(bridge.nativeRlMode.active, false);

    // 5. Inline decision on dst_stop
    const stopCall = await client.callTool({
      name: 'dst_stop',
      arguments: {
        decision: {
          goal: 'Pause before paired save',
          alternatives: ['Keep exploring'],
          rationale: 'Chest looted; ready for shutdown',
          expected: 'Clean stop ack',
        },
      },
    });
    assert.ok(stopCall.structuredContent.decision_id);
    const stopCmd = tick().command;
    tick({}, [{ id: stopCmd.id, status: 'succeeded', result: {} }]);

    await bridge.decisions.flush();
    const file = join(dir, 'pilot-01', 'decisions.jsonl');
    const text = await readFile(file, 'utf8');
    assert.ok(!text.includes('SECRET_USER'), 'decisions.jsonl must exclude player names');
    assert.ok(!text.includes('SECRET_SERVER'), 'decisions.jsonl must exclude server names');
    const rows = text.trim().split('\n').map(JSON.parse);
    assert.equal(rows.length, 5);

    assert.equal(rows[0].kind, 'standalone');
    assert.equal(rows[0].tag, 'route_discipline');
    assert.equal(rows[0].run_id, 'pilot-01');
    assert.equal(rows[0].attempt_id, 'att-1');
    assert.equal(rows[0].is_restored, false);

    const lootRow = rows.find(r => r.chosen?.tool === 'dst_loot_container');
    assert.equal(lootRow.outcome.status, 'succeeded');
    assert.ok(lootRow.outcome.duration_ms >= 1500);
    assert.equal(lootRow.outcome.receipt.looted[0].prefab, 'yellowstaff');

    const taskRow = rows.find(r => r.chosen?.tool === 'dst_task_start');
    assert.equal(taskRow.outcome.status, 'succeeded');
    assert.ok(taskRow.outcome.interruptions.some(i => i.kind === 'native_rl_handoff'));
    assert.ok(taskRow.outcome.control_changes.length >= 1);

    const rlRow = rows.find(r => r.chosen?.tool === 'dst_native_rl_mode');
    assert.equal(rlRow.outcome.status, 'succeeded');
    assert.equal(rlRow.outcome.receipt.outcome, 'guardian_killed');
    assert.equal(rlRow.outcome.receipt.chest_id, '55');

    const stopRow = rows.find(r => r.chosen?.tool === 'dst_stop');
    assert.equal(stopRow.outcome.status, 'succeeded');

    // 6. Inline decision on dst_play_start (cancelled cleanly on stop) and dst_cave_travel
    const playCall = await client.callTool({
      name: 'dst_play_start',
      arguments: {
        shopping_list: [],
        decision: {
          goal: 'Run continuous survival maintenance',
          alternatives: ['Stay idle'],
          rationale: 'Keep food/light managed while planning',
          expected: 'Play session active until stopped',
        },
      },
    });
    assert.ok(playCall.structuredContent.decision_id);
    const stopPlay = await client.callTool({ name: 'dst_stop', arguments: {} });
    const stopPlayCmd = tick().command;
    tick({}, [{ id: stopPlayCmd.id, status: 'succeeded', result: {} }]);
    assert.equal(bridge.play.status(playCall.structuredContent.id).status, 'cancelled');

    const stairObs = {
      ...baseObs,
      world: { id: 'w-dec', shard: 'caves', server_name: 'SECRET_SERVER', day: 5, phase: 'night' },
      connection: { host: '127.0.0.1', port: 11000 },
      structures: [{ target_id: '88', prefab: 'cave_exit', travel_available: true, map_visible: true, x: 11, z: 20 }],
    };
    tick(stairObs);
    const caveCall = await client.callTool({
      name: 'dst_cave_travel',
      arguments: {
        target_id: '88',
        decision: {
          goal: 'Ascend to surface for resupply',
          alternatives: ['Stay underground'],
          rationale: 'Need more pigskin before Ruins',
          expected: 'Arrive on surface shard beside sinkhole',
        },
      },
    });
    assert.ok(caveCall.structuredContent.decision_id);
    const caveCmd = tick(stairObs).command;
    tick(stairObs, [{ id: caveCmd.id, status: 'succeeded', result: { travel_started: true, target_id: '88', from_shard: 'caves', to_shard: 'surface' } }]);
    now += 2000;
    bridge.exchange({
      session: 's-surface', seq: 1, lifecycle: 'in_game', results: [],
      observation: {
        lifecycle: 'in_game',
        world: { id: 'w-surf', shard: 'surface', server_name: 'SECRET_SERVER', day: 5, phase: 'day' },
        connection: { host: '127.0.0.1', port: 10999 },
        player: { prefab: 'wilson', name: 'SECRET_USER', x: 50, z: 0, health: { current: 140 }, hunger: { current: 110 }, sanity: { current: 130 }, controls_enabled: true },
        structures: [{ target_id: '99', prefab: 'cave_entrance_open', travel_available: true, map_visible: true, x: 51, z: 0 }],
      },
    });
    assert.equal(bridge.action(caveCmd.id).status, 'succeeded');

    await bridge.decisions.flush();
    const allRows = (await readFile(file, 'utf8')).trim().split('\n').map(JSON.parse);
    assert.equal(allRows.find(r => r.chosen?.tool === 'dst_play_start')?.outcome?.status, 'cancelled');
    assert.equal(allRows.find(r => r.chosen?.tool === 'dst_cave_travel')?.outcome?.status, 'succeeded');
    assert.equal(allRows.find(r => r.chosen?.tool === 'dst_cave_travel')?.outcome?.receipt?.to?.shard, 'surface');
  } finally {
    await client.close();
    await server.close();
  }
});

test('TraceRotator writes per-run traces, rolls over by size, updates trace.latest.json, and leaves legacy trace.jsonl untouched', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dst-trace-rot-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const legacyPath = join(dir, 'trace.jsonl');
  await writeFile(legacyPath, '{"legacy":true}\n');
  assert.equal(await resolveLatestTrace(dir), legacyPath);

  const rotator = new TraceRotator({ bridgeDir: dir, runId: 'run-alpha', maxBytes: 1024 });
  rotator.write({ event: 'session', session: 's1' });
  await rotator.flush();

  const latest1 = JSON.parse(await readFile(join(dir, 'trace.latest.json'), 'utf8'));
  assert.equal(latest1.run_id, 'run-alpha');
  assert.equal(latest1.part, 1);
  assert.equal(latest1.relative_path, 'traces/run-alpha.jsonl');
  assert.equal(await resolveLatestTrace(dir), latest1.path);
  assert.equal(await readFile(legacyPath, 'utf8'), '{"legacy":true}\n', 'legacy trace.jsonl must never be modified');

  // Force size-cap rollover (>1024 bytes)
  for (let i = 0; i < 20; i++) {
    rotator.write({ event: 'command', i, pad: 'x'.repeat(80) });
  }
  await rotator.flush();
  const latest2 = JSON.parse(await readFile(join(dir, 'trace.latest.json'), 'utf8'));
  assert.ok(latest2.part >= 2, `expected rollover to part >= 2, got ${latest2.part}`);
  assert.ok(existsSync(join(dir, 'traces', 'run-alpha.jsonl')));
  assert.ok(existsSync(join(dir, 'traces', 'run-alpha.part002.jsonl')));

  // Rotate to a new run_id cleanly
  rotator.rotate('pilot-day6');
  rotator.write({ event: 'session', session: 's2' });
  await rotator.close();
  const latest3 = JSON.parse(await readFile(join(dir, 'trace.latest.json'), 'utf8'));
  assert.equal(latest3.run_id, 'pilot-day6');
  assert.equal(latest3.part, 1);
  assert.equal(latest3.relative_path, 'traces/pilot-day6.jsonl');
  assert.equal(await resolveLatestTrace(dir), join(dir, 'traces', 'pilot-day6.jsonl'));
});
