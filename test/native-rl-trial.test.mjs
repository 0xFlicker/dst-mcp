import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync } from 'node:fs';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import fengari from 'fengari';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import {
  CHAMPION_SUITES,
  computeFileSha256,
  executeLiveTrialCase,
  parseArgs,
  resolveScenarios,
  runLiveTrialSuite,
  runMockE2E,
  verifyLiveScenarioPreconditions,
  verifyPolicyHealthForScenario,
} from '../scripts/native-rl-trial.mjs';

const REPO_ROOT = fileURLToPath(new URL('../', import.meta.url));

test('dst_native_rl_mode enforces Lag Compensation OFF and session/revocation/stop lifecycle via MCP', async () => {
  let clock = 1_700_000_000_000;
  const bridge = new GameBridge({ clock: () => clock });
  const server = createMcp(bridge);
  const client = new Client({ name: 'test-nrl', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);

  const inGameObs = (overrides = {}) => ({
    world: { shard: 'surface', id: 'world-nrl-1' },
    player: {
      x: 0, z: 0, controls_enabled: true, movement_prediction: false,
      health: { current: 150, max: 150 },
      ...(overrides.player ?? {}),
    },
    inventory: { equipped: {}, items: [] },
    mobs: [],
    targets: [],
    ...overrides,
  });

  try {
    // 1. Lag Compensation ON AND unknown/missing movement_prediction must BOTH be rejected
    bridge.exchange({
      session: 's-nrl',
      seq: 1,
      lifecycle: 'in_game',
      observation: inGameObs({ player: { movement_prediction: true } }),
      results: [],
    });
    const lagErr = await client.callTool({
      name: 'dst_native_rl_mode',
      arguments: { active: true, port: 8771, task_mode: 'fight_clear' },
    });
    assert.equal(lagErr.isError, true);
    assert.match(lagErr.structuredContent.error, /Lag Compensation/i);

    clock += 100;
    bridge.exchange({
      session: 's-nrl',
      seq: 2,
      lifecycle: 'in_game',
      observation: {
        world: { shard: 'surface', id: 'world-nrl-1' },
        player: { x: 0, z: 0, controls_enabled: true, health: { current: 150, max: 150 } },
        inventory: { equipped: {}, items: [] },
      },
      results: [],
    });
    const unknownLagErr = await client.callTool({
      name: 'dst_native_rl_mode',
      arguments: { active: true, port: 8771, task_mode: 'fight_clear' },
    });
    assert.equal(unknownLagErr.isError, true);
    assert.match(unknownLagErr.structuredContent.error, /Lag Compensation/i);

    // 2. Lag Compensation confirmed OFF arms cleanly and emits native_rl_mode in exchange reply
    clock += 100;
    bridge.exchange({
      session: 's-nrl',
      seq: 3,
      lifecycle: 'in_game',
      observation: inGameObs(),
      results: [],
    });
    const armed = await client.callTool({
      name: 'dst_native_rl_mode',
      arguments: { active: true, port: 8771, hz: 10, task_mode: 'target_mobs', target_ids: ['999'] },
    });
    assert.equal(armed.isError, undefined);
    assert.equal(armed.structuredContent.active, true);
    assert.equal(armed.structuredContent.task_mode, 4);
    assert.ok(armed.structuredContent.activation_id);

    clock += 100;
    const reply = bridge.exchange({
      session: 's-nrl',
      seq: 4,
      lifecycle: 'in_game',
      observation: inGameObs(),
      results: [],
    });
    assert.equal(reply.native_rl_mode.active, true);
    assert.equal(reply.native_rl_mode.activation_id, armed.structuredContent.activation_id);

    // 3. Mid-run Lag Compensation flip to ON immediately disarms active native_rl_mode
    clock += 100;
    const flippedReply = bridge.exchange({
      session: 's-nrl',
      seq: 5,
      lifecycle: 'in_game',
      observation: inGameObs({ player: { movement_prediction: true } }),
      results: [],
    });
    assert.equal(flippedReply.native_rl_mode.active, false);

    // Re-arm with Lag Comp OFF, then verify client manual takeover revocation disarms cleanly
    clock += 100;
    bridge.exchange({
      session: 's-nrl',
      seq: 6,
      lifecycle: 'in_game',
      observation: inGameObs(),
      results: [],
    });
    const armed2 = await client.callTool({
      name: 'dst_native_rl_mode',
      arguments: { active: true, port: 8771, hz: 10, task_mode: 'fight_clear' },
    });
    assert.equal(armed2.structuredContent.active, true);

    clock += 100;
    const revReply = bridge.exchange({
      session: 's-nrl',
      seq: 7,
      lifecycle: 'in_game',
      observation: inGameObs({
        native_rl: {
          active: false,
          revoked_activation_id: armed2.structuredContent.activation_id,
          revoked_reason: 'Manual gameplay input took control',
          last_receipt: {
            seq: 1,
            activation_id: armed2.structuredContent.activation_id,
            handoff_reason: 'revoked',
            steps: 5,
            damage_taken: 0,
            charlie_hits: null,
            charlie_telemetry_available: false,
          },
        },
      }),
      results: [],
    });
    assert.equal(revReply.native_rl_mode.active, false);
    assert.equal(bridge.snapshot().last_native_rl_receipt.handoff_reason, 'revoked');
  } finally {
    await client.close();
    await server.close();
  }
});

test('native-rl-trial manifest resolution and --dry-run cover Overworld, Caves, and Ancient Guardian', async () => {
  assert.ok(CHAMPION_SUITES.overworld.scenarios.length >= 5);
  assert.ok(CHAMPION_SUITES.caves.scenarios.length >= 3);
  assert.equal(CHAMPION_SUITES.ancient_guardian.scenarios[0].name, 'ancient_guardian');

  const all = resolveScenarios('all');
  assert.ok(all.some(s => s.name === 'spider' && s.shard === 'overworld'));
  assert.ok(all.some(s => s.name === 'cave_spiders' && s.shard === 'caves'));
  assert.ok(all.some(s => s.name === 'ancient_guardian' && s.shard === 'caves'));
  assert.throws(() => resolveScenarios('invalid_suite'), /Unknown suite/);
  assert.throws(() => resolveScenarios('overworld', ['nonexistent']), /Unknown scenario/);

  const opts = parseArgs(['--suite', 'ancient_guardian', '--dry-run', '--hz', '12']);
  const { plan } = await runLiveTrialSuite(opts);
  assert.equal(plan.mode, 'dry_run');
  assert.equal(plan.hz, 12);
  assert.equal(plan.lag_compensation_required, 'OFF');
  assert.equal(plan.scenarios.length, 1);
  assert.equal(plan.scenarios[0].name, 'ancient_guardian');
});

test('native-rl-trial --mock-e2e proves full serve.py + libdst_rl + native_rl_host.lua + recorder.lua + dst-viewer convert coherence', async t => {
  const viewerBin = join(
    REPO_ROOT,
    'sim/dst-rust-sim/target/release',
    process.platform === 'win32' ? 'dst-viewer.exe' : 'dst-viewer',
  );
  const libFile = join(
    REPO_ROOT,
    'sim/dst-rust-sim/target/release',
    process.platform === 'darwin' ? 'libdst_rl.dylib' : process.platform === 'win32' ? 'dst_rl.dll' : 'libdst_rl.so',
  );
  if (!existsSync(viewerBin) || !existsSync(libFile)) {
    t.skip('Requires release-built dst-viewer and libdst_rl');
    return;
  }

  const outDir = await mkdtemp(join(tmpdir(), 'dst-native-rl-e2e-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));

  const { scoreboard, scoreboardPath } = await runMockE2E({
    outDir,
    suite: 'overworld',
    scenarios: ['spider'],
    hz: 10,
    steps: 6,
  });

  assert.equal(scoreboard.mode, 'mock_e2e');
  assert.equal(scoreboard.schema_version, 'dst_native_v1.2');
  assert.equal(scoreboard.lag_compensation_off_enforced, true);
  assert.equal(scoreboard.bridge_disarmed_on_receipt, true);
  assert.equal(scoreboard.trials.length, 1);

  const tr = scoreboard.trials[0];
  assert.equal(tr.coherence_ok, true);
  assert.equal(tr.steps, 6);
  assert.equal(tr.recorded_rl_frames, 6);
  assert.equal(tr.charlie_verified, false);
  assert.equal(tr.charlie_hits, null);
  assert.ok(tr.dstreplay_bytes > 0 && existsSync(tr.dstreplay_path));
  assert.ok(tr.telemetry_sidecar_bytes > 0 && existsSync(tr.telemetry_sidecar_path));
  assert.match(tr.telemetry_sidecar_path, /\.rl\.jsonl\.zst$/);
  assert.ok(tr.serve_flushed_telemetry.length >= 1);

  const saved = JSON.parse(await readFile(scoreboardPath, 'utf8'));
  assert.equal(saved.trials[0].coherence_ok, true);
});

test('live scenario verifier enforces shard, checkpoint, Guardian designation, and per-trial finally disarm on poll failure', async t => {
  const agScenario = resolveScenarios('ancient_guardian')[0];
  const outDir = await mkdtemp(join(tmpdir(), 'dst-nrl-finally-'));
  t.after(() => rm(outDir, { recursive: true, force: true }));
  const realCkpt = join(outDir, 'cv.pt');
  await writeFile(realCkpt, 'fake-checkpoint-bytes-for-sha256-proof');
  const realSha = computeFileSha256(realCkpt);
  const wrongSha = 'b'.repeat(64);
  const baseHealth = {
    ok: true,
    schema_version: 'dst_native_v1.2',
    libdst_rl_loaded: true,
    obs_dim: 2347,
    mask_dim: 2250,
    shard: 'caves',
    checkpoint: realCkpt,
    checkpoint_sha256: realSha,
  };
  assert.doesNotThrow(() => verifyPolicyHealthForScenario(baseHealth, agScenario, realCkpt));
  // Matching path + valid-format WRONG SHA-256 digest MUST fail closed!
  assert.throws(
    () => verifyPolicyHealthForScenario({ ...baseHealth, checkpoint_sha256: wrongSha }, agScenario, realCkpt),
    /does not match expected SHA-256/i,
  );
  assert.throws(
    () => verifyPolicyHealthForScenario({ ...baseHealth, checkpoint_sha256: undefined }, agScenario, realCkpt),
    /checkpoint_sha256/i,
  );
  // Even without explicit expectedCheckpoint, external /health MUST match scenario defaultCheckpoint
  assert.throws(
    () => verifyPolicyHealthForScenario(baseHealth, agScenario),
    /checkpoint/i,
  );
  assert.throws(
    () => verifyPolicyHealthForScenario({ ...baseHealth, shard: 'overworld' }, agScenario, realCkpt),
    /shard/i,
  );
  assert.throws(
    () => verifyPolicyHealthForScenario(baseHealth, agScenario, '/tmp/other.pt'),
    /checkpoint/i,
  );

  // Concrete encounter roster, minimum counts, dedup, and required phase checks
  const swScenario = resolveScenarios('overworld', ['spider_warrior'])[0];
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      connected: true, session: 's', lifecycle: 'in_game',
      observation: {
        world: { shard: 'surface', phase: 'day' },
        player: { movement_prediction: false },
        mobs: [
          { prefab: 'spider', target_id: '1', dead: false },
          { prefab: 'spider_warrior', target_id: '2', dead: false },
        ],
      },
    }, swScenario),
    />= 2 live \[spider\]/i,
  );
  const beefScenario = resolveScenarios('overworld', ['beefalo_pair'])[0];
  // Same target_id listed in both mobs and targets must NOT inflate count from 1 to 2
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      connected: true, session: 's', lifecycle: 'in_game',
      observation: {
        world: { shard: 'surface', phase: 'day' },
        player: { movement_prediction: false },
        mobs: [{ prefab: 'beefalo', target_id: '50', dead: false }],
        targets: [{ prefab: 'beefalo', target_id: '50', dead: false }],
      },
    }, beefScenario),
    />= 2 live \[beefalo\]/i,
  );
  const nightScenario = resolveScenarios('overworld', ['tallbird_night'])[0];
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      connected: true, session: 's', lifecycle: 'in_game',
      observation: {
        world: { shard: 'surface', phase: 'day' },
        player: { movement_prediction: false },
        mobs: [{ prefab: 'tallbird', target_id: '60', dead: false }],
      },
    }, nightScenario),
    /phase "night"/i,
  );
  assert.doesNotThrow(() => verifyLiveScenarioPreconditions({
    connected: true, session: 's', lifecycle: 'in_game',
    observation: {
      world: { shard: 'surface', phase: 'night' },
      player: { movement_prediction: false },
      mobs: [{ prefab: 'tallbird', target_id: '60', dead: false }],
    },
  }, nightScenario));

  const agObsBase = {
    connected: true,
    session: 's-ag',
    lifecycle: 'in_game',
    observation: {
      world: { shard: 'caves' },
      player: { movement_prediction: false },
      mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
    },
  };
  assert.deepEqual(verifyLiveScenarioPreconditions(agObsBase, agScenario).targetIds, ['777']);
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      ...agObsBase,
      observation: { ...agObsBase.observation, world: { shard: 'surface' } },
    }, agScenario),
    /shard/i,
  );
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      ...agObsBase,
      observation: { ...agObsBase.observation, mobs: [] },
    }, agScenario),
    /minotaur/i,
  );
  assert.throws(
    () => verifyLiveScenarioPreconditions({
      ...agObsBase,
      observation: { ...agObsBase.observation, player: {} },
    }, agScenario),
    /Lag Compensation/i,
  );

  // Per-trial finally block MUST disarm scoped activation & stop demo_rec even when polling throws!
  const calls = [];
  let obsCount = 0;
  const failingCallTool = async (name, args) => {
    calls.push({ name, args });
    if (name === 'dst_observe') {
      obsCount += 1;
      if (obsCount === 1) return agObsBase;
      throw new Error('simulated_poll_transport_error');
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      assert.deepEqual(args.target_ids, ['777']);
      return { active: true, activation_id: 'act-ag-42' };
    }
    return { ok: true };
  };
  const resets = [];

  await assert.rejects(
    executeLiveTrialCase({
      callTool: failingCallTool,
      scenario: agScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir,
      stamp: 'test',
      pollIntervalMs: 1,
      resetPolicy: async b => { resets.push(b); },
    }),
    /simulated_poll_transport_error/,
  );
  assert.ok(
    calls.some(c => c.name === 'dst_native_rl_mode' && c.args.active === false && c.args.expected_activation_id === 'act-ag-42'),
    'finally must disarm exact activation_id on error',
  );
  assert.ok(
    calls.some(c => c.name === 'dst_demo_record' && c.args.active === false),
    'finally must stop demo recording on error',
  );
  assert.ok(resets.some(r => r.activation_id === 'act-ag-42'));

  // Scoped disarm ownership mismatch MUST NOT fall back to an unscoped disarm!
  const scopedCalls = [];
  let obsScoped = 0;
  const ownershipMismatchCallTool = async (name, args) => {
    scopedCalls.push({ name, args });
    if (name === 'dst_observe') {
      obsScoped += 1;
      if (obsScoped === 1) return agObsBase;
      return { ...agObsBase, lifecycle: 'ghost' };
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      return { active: true, activation_id: 'act-old-1' };
    }
    if (name === 'dst_native_rl_mode' && args.active === false) {
      throw new Error('A different native_rl activation owns the client; refusing unscoped disarm.');
    }
    return { ok: true };
  };
  const scopedRes = await executeLiveTrialCase({
    callTool: ownershipMismatchCallTool,
    scenario: agScenario,
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    hz: 10,
    timeoutSec: 10,
    outDir,
    stamp: 'scoped',
    pollIntervalMs: 1,
    resetPolicy: async () => {},
  });
  const disarmCalls = scopedCalls.filter(c => c.name === 'dst_native_rl_mode' && c.args.active === false);
  assert.equal(disarmCalls.length, 1, 'must NEVER retry with unscoped disarm');
  assert.equal(disarmCalls[0].args.expected_activation_id, 'act-old-1');
  assert.match(scopedRes.disarm_error, /different native_rl activation/i);

  // Unmatched activation receipt MUST NOT be adopted; Charlie hits remain null when unverified.
  let obs2 = 0;
  const staleReceiptCallTool = async (name, args) => {
    if (name === 'dst_observe') {
      obs2 += 1;
      if (obs2 === 1) return agObsBase;
      return {
        ...agObsBase,
        lifecycle: 'ghost',
        observation: {
          ...agObsBase.observation,
          native_rl: {
            active: false,
            last_receipt: {
              seq: 1,
              activation_id: 'unrelated-old-act',
              handoff_reason: 'stopped',
              steps: 99,
              damage_taken: 50,
              charlie_hits: 3,
              charlie_telemetry_available: false,
            },
          },
        },
      };
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      return { active: true, activation_id: 'act-ag-99' };
    }
    return { ok: true };
  };
  const trialOut = await executeLiveTrialCase({
    callTool: staleReceiptCallTool,
    scenario: agScenario,
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    hz: 10,
    timeoutSec: 10,
    outDir,
    stamp: 'test2',
    pollIntervalMs: 1,
    resetPolicy: async () => {},
  });
  assert.equal(trialOut.receipt_matched, false);
  assert.equal(trialOut.steps, null);
  assert.equal(trialOut.charlie_verified, false);
  assert.equal(trialOut.charlie_hits, null);

  // Victory detection: designated Ancient Guardian dies while Wilson stays alive -> outcome === 'victory'!
  // Also assert every dst_observe call passes { raw: true } and verify post-disarm receipt capture!
  let obsWin = 0;
  let winDisarmed = false;
  const winObserveArgs = [];
  const winDisarms = [];
  const victoryCallTool = async (name, args) => {
    if (name === 'dst_observe') {
      winObserveArgs.push(args);
      obsWin += 1;
      if (obsWin === 1) return agObsBase;
      if (winDisarmed) {
        return {
          ...agObsBase,
          observation: {
            ...agObsBase.observation,
            mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
            native_rl: {
              active: false,
              activation_id: 'act-ag-win',
              last_receipt: {
                seq: 1,
                activation_id: 'act-ag-win',
                handoff_reason: 'disarmed_by_bridge',
                steps: 42,
                actions_dispatched: 45,
                hits_taken: 0,
                damage_taken: 0,
                charlie_hits: null,
                charlie_telemetry_available: false,
              },
            },
          },
        };
      }
      return {
        ...agObsBase,
        observation: {
          ...agObsBase.observation,
          mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
          structures: [{ prefab: 'minotaurchest', target_id: '888' }],
          native_rl: {
            active: true,
            activation_id: 'act-ag-win',
            targets_total: 1,
            targets_alive: 0,
            targets_defeated: 1,
            targets_confirmed_dead: ['777'],
          },
        },
      };
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      return { active: true, activation_id: 'act-ag-win' };
    }
    if (name === 'dst_native_rl_mode' && args.active === false) {
      winDisarmed = true;
      winDisarms.push(args);
    }
    return { ok: true };
  };
  const winOut = await executeLiveTrialCase({
    callTool: victoryCallTool,
    scenario: agScenario,
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    hz: 10,
    timeoutSec: 60,
    outDir,
    stamp: 'win',
    pollIntervalMs: 1,
    resetPolicy: async () => {},
  });
  assert.equal(winOut.outcome, 'victory', 'Guardian kill while Wilson lives must report victory, not timeout');
  assert.equal(winDisarms.length, 1);
  assert.equal(winDisarms[0].expected_activation_id, 'act-ag-win');
  assert.ok(winObserveArgs.length >= 3, 'must poll dst_observe before, during, and after disarm for receipt');
  for (const a of winObserveArgs) {
    assert.deepEqual(a, { raw: true }, 'every dst_observe call in executeLiveTrialCase must pass { raw: true }');
  }
  assert.equal(winOut.receipt_matched, true, 'post-disarm receipt poll must capture activation-matched last_receipt');
  assert.equal(winOut.steps, 42);
  assert.equal(winOut.actions_dispatched, 45);

  // Disappearance without confirmed death evidence MUST NOT score victory (must time out instead)!
  let obsVanish = 0;
  const vanishCallTool = async (name, args) => {
    if (name === 'dst_observe') {
      obsVanish += 1;
      if (obsVanish === 1) return agObsBase;
      // Target disappeared from view, but NO dead flag, NO new chest/horn, NO confirmed death!
      return {
        ...agObsBase,
        observation: {
          ...agObsBase.observation,
          mobs: [],
          native_rl: {
            active: obsVanish < 5,
            activation_id: 'act-ag-vanish',
            targets_total: 1,
            targets_alive: 0,
            targets_defeated: 0,
            targets_confirmed_dead: [],
            ...(obsVanish >= 5 ? {
              last_receipt: {
                seq: 1,
                activation_id: 'act-ag-vanish',
                handoff_reason: 'timeout',
                steps: 4,
              },
            } : {}),
          },
        },
      };
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      return { active: true, activation_id: 'act-ag-vanish' };
    }
    return { ok: true };
  };
  const vanishOut = await executeLiveTrialCase({
    callTool: vanishCallTool,
    scenario: agScenario,
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    hz: 10,
    timeoutSec: 10,
    outDir,
    stamp: 'vanish',
    pollIntervalMs: 1,
    resetPolicy: async () => {},
  });
  assert.equal(vanishOut.outcome, 'timeout', 'Target merely leaving view must NOT score victory');

  // Even newly-seen minotaurhorn/minotaurchest MUST NOT trigger false victory when minotaur merely leaves view!
  let obsNewLoot = 0;
  const newLootCallTool = async (name, args) => {
    if (name === 'dst_observe') {
      obsNewLoot += 1;
      if (obsNewLoot === 1) return agObsBase;
      return {
        ...agObsBase,
        observation: {
          ...agObsBase.observation,
          mobs: [],
          structures: [{ prefab: 'minotaurchest', target_id: '955' }],
          loot: [{ prefab: 'minotaurhorn', target_id: '956' }],
          native_rl: {
            active: obsNewLoot < 5,
            activation_id: 'act-ag-newloot',
            targets_total: 1,
            targets_alive: 0,
            targets_defeated: 0,
            targets_confirmed_dead: [],
            ...(obsNewLoot >= 5 ? {
              last_receipt: {
                seq: 1,
                activation_id: 'act-ag-newloot',
                handoff_reason: 'timeout',
                steps: 4,
              },
            } : {}),
          },
        },
      };
    }
    if (name === 'dst_native_rl_mode' && args.active) {
      return { active: true, activation_id: 'act-ag-newloot' };
    }
    return { ok: true };
  };
  const newLootOut = await executeLiveTrialCase({
    callTool: newLootCallTool,
    scenario: agScenario,
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    hz: 10,
    timeoutSec: 10,
    outDir,
    stamp: 'newloot',
    pollIntervalMs: 1,
    resetPolicy: async () => {},
  });
  assert.equal(newLootOut.outcome, 'timeout', 'Sighting minotaurchest/minotaurhorn without confirmed minotaur death must NOT score victory');
});

test('native_rl_host.lua enforces zero-cheat visibility fail-closed, single in-flight seq, reply Lag Comp gate, and honest Charlie telemetry', async () => {
  const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    const hostSource = await readFile(join(REPO_ROOT, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8');
    lua.lua_pushstring(L, to_luastring(hostSource));
    lua.lua_setglobal(L, to_luastring('HOST_SRC'));
    const script = `
local rpcs = {}
local http_reqs = {}
local sim_t = 0.0
local player_hp = 150
local ctrl = { locomotor = nil }
local player = {
  GUID = 1, prefab = "wilson",
  Transform = { GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end },
  IsValid = function() return true end,
  HasTag = function() return false end,
  LightWatcher = { IsInLight = function() return false end, GetLightValue = function() return 0 end },
  components = { playercontroller = ctrl },
  replica = {
    health = { GetCurrent = function() return player_hp end, Max = function() return 150 end },
    hunger = { GetCurrent = function() return 150 end, Max = function() return 150 end },
    sanity = { GetCurrent = function() return 200 end, Max = function() return 200 end },
    inventory = { GetItems = function() return {} end, GetNumSlots = function() return 15 end },
  },
}
local function ent(opts)
  local tags = {}
  for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
  local entity_tbl = nil
  if not opts.no_entity then
    local vis_fn = function() return opts.visible ~= false end
    if opts.no_is_visible then vis_fn = nil
    elseif opts.nil_visible then vis_fn = function() return nil end end
    entity_tbl = {
      GetParent = function() return opts.native_parent end,
      IsVisible = vis_fn,
    }
  end
  return {
    GUID = opts.guid, prefab = opts.prefab,
    Network = (not opts.no_net) and {} or nil,
    entity = entity_tbl,
    Transform = { GetWorldPosition = function() return opts.x, 0, opts.z end, GetRotation = function() return 0 end },
    Physics = { GetRadius = function() return 1.0 end },
    IsValid = function() return true end,
    HasTag = function(_, tg) return tags[tg] == true end,
  }
end
local ents = {
  ent({ guid = 10, prefab = "spider", x = 3, z = 0, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 11, prefab = "spider", x = 4, z = 0, native_parent = {}, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 12, prefab = "spider", x = 5, z = 0, visible = false, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 13, prefab = "spider", x = 6, z = 0, no_net = true, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 14, prefab = "spider", x = 7, z = 0, tags = {"INLIMBO", "wall"} }),
  ent({ guid = 15, prefab = "spider", x = 8, z = 0, tags = {"NOCLICK", "_combat", "hostile", "wall"} }),
  ent({ guid = 16, prefab = "spider", x = 9, z = 0, nil_visible = true, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 17, prefab = "spider", x = 10, z = 0, no_is_visible = true, tags = {"_combat", "hostile", "wall"} }),
  ent({ guid = 18, prefab = "forest", x = 2, z = 0, tags = {"wall"} }),
}
local world_sid = "w1"
local world_is_cave = false
GLOBAL = {
  pcall = pcall, pairs = pairs, ipairs = ipairs, type = type,
  tostring = tostring, tonumber = tonumber, math = math, table = table,
  -- Installed preparedfoods disagrees with catalog_data.lua on meatballs sanity (12 vs 5);
  -- preparedfoods MUST take precedence over compatibility catalog!
  require = function(name)
    if name == "preparedfoods" then
      return { meatballs = { health = 3.0, hunger = 62.5, sanity = 12.0 } }
    end
    error("unexpected require: " .. tostring(name))
  end,
  walltime = function() return sim_t end,
  EQUIPSLOTS = { HANDS = "hands", HEAD = "head", BODY = "body" },
  ACTIONS = { ATTACK = { code = 1, id = "ATTACK" } },
  RPC = { DirectWalking = "DirectWalking", StopWalking = "StopWalking" },
  Ents = { [1] = player },
  ThePlayer = player,
  -- Deliberately omit GetIsClient to prove network gate still fails closed whenever TheNet exists!
  TheNet = { GetSessionIdentifier = function() return world_sid end },
  TheWorld = {
    meta = { session_identifier = world_sid },
    HasTag = function(_, tg) return tg == "cave" and world_is_cave end,
    state = { isday = false, isnight = true },
    Map = { IsPassableAtPoint = function() return true end },
  },
  TheSim = { FindEntities = function() return ents end, GetLightAtPoint = function() return 0 end },
  -- Deliberately omit CanEntitySeePoint first!
  TheGlobalInstance = { DoStaticPeriodicTask = function(_, _, fn) return { fn = fn, Cancel = function() end } end },
  SendRPCToServer = function(rpc) rpcs[#rpcs + 1] = rpc end,
  json = {
    encode_compliant = function(t) return tostring(t.step) .. ":" .. tostring(t.reset_hidden) end,
    decode = function() return { ok = true, dispatch = { verb = 0, move_active = true, move_dir = 1, move_dx = 1, move_dz = 0 } } end,
  },
}
local native_rl = {}
local host = assert(load(HOST_SRC, "@native_rl_host.lua"))()
host.bind({
  G = GLOBAL, session = "s1", now = function() return sim_t end, lifecycle = function() return "in_game" end,
  report_error = function(e) error(tostring(e)) end, stop_player = function() end,
  native_rl = native_rl,
  http_url_valid = function() return true end,
  http_default_url = function() return "http://127.0.0.1:8771/act" end,
  http_post_act = function(url, payload, cb) http_reqs[#http_reqs + 1] = { payload = payload, cb = cb } end,
})

-- 1. Without CanEntitySeePoint: MUST fail closed (0 entities, 20u unobstructed clr8)!
local snap_no_vis = native_rl.build_client_snapshot(0)
assert(#snap_no_vis.entities == 0, "must fail closed without CanEntitySeePoint")
assert(snap_no_vis.world.clr8[1] == 20, "unseen entities must not leak into clr8 rays")

-- 2. With CanEntitySeePoint: ONLY guid=10 passes (11 parented, 12 invisible, 13 non-networked,
--    14 INLIMBO, 15 NOCLICK, 16 nil IsVisible, 17 missing IsVisible, 18 forest prefab ALL dropped)!
GLOBAL.CanEntitySeePoint = function() return true end
local snap_vis = native_rl.build_client_snapshot(0)
assert(#snap_vis.entities == 1 and snap_vis.entities[1].guid == 10, "only valid visible networked unparented entity admitted")

-- 3. Darkness HP drop must NOT fabricate charlie_hits!
native_rl.sync({ active = true, url = "http://127.0.0.1:8771/act", hz = 10, activation_id = "a1" })
assert(native_rl.active == true)
native_rl.build_client_snapshot(0)
player_hp = 120
native_rl.build_client_snapshot(1)
assert(native_rl.damage_taken == 30 and native_rl.hits_taken == 1)
assert(native_rl.charlie_hits == nil and native_rl.charlie_telemetry_available == false, "darkness HP drop must not claim Charlie hit")

-- 4. Single in-flight request + monotonic req_seq
sim_t = 0.1
native_rl.tick()
sim_t = 0.2
native_rl.tick() -- ignored while req 0 in flight!
assert(#http_reqs == 1, "at most one in-flight request allowed")
assert(http_reqs[1].payload == "0:true", "first req must have step=0, reset_hidden=true")

-- 5. Lag Comp flipped ON before delayed reply arrives -> skip dispatch & disarm!
ctrl.locomotor = {}
http_reqs[1].cb("{}", true, 200)
assert(#rpcs == 0, "delayed reply with Lag Comp ON must not dispatch RPC")
assert(native_rl.active == false, "must disarm on Lag Comp ON reply")
assert(native_rl.last_receipt.handoff_reason == "lag_compensation_not_confirmed_off")

-- 6. World/shard/player change before delayed reply arrives -> skip dispatch & disarm!
ctrl.locomotor = nil
native_rl.sync({ active = true, url = "http://127.0.0.1:8771/act", hz = 10, activation_id = "a2" })
assert(native_rl.active == true)
sim_t = 0.3
native_rl.tick()
assert(#http_reqs == 2)
world_sid = "w2_changed"
GLOBAL.TheWorld.meta.session_identifier = world_sid
http_reqs[2].cb("{}", true, 200)
assert(#rpcs == 0, "delayed reply after world change must not dispatch RPC")
assert(native_rl.active == false, "must disarm on bound world change in reply")
assert(native_rl.last_receipt.handoff_reason == "world_or_shard_changed")

-- 7. HTTP in-flight timeout MUST fail closed (disarm activation, no 2nd /act, late reply ignored)!
native_rl.sync({ active = true, url = "http://127.0.0.1:8771/act", hz = 10, activation_id = "a3" })
assert(native_rl.active == true)
sim_t = 1.0
native_rl.tick()
assert(#http_reqs == 3)
sim_t = 2.6 -- > 1.5s timeout while req 3 still in flight
native_rl.tick()
assert(native_rl.active == false, "HTTP timeout must disarm activation")
assert(native_rl.last_receipt.handoff_reason == "http_timeout")
assert(#http_reqs == 3, "timed-out activation must not send another /act")
-- Late reply after timeout must be completely ignored!
http_reqs[3].cb("{}", true, 200)
assert(#rpcs == 0, "late reply after http_timeout disarm must not dispatch RPC")
assert(native_rl.step == 0, "late reply must not advance step count")

-- 8. Stale rejected ATTACK response (verb 1 or verb 2 on passive/unaggroed mob) MUST NOT
--    issue StopWalking or clear native_rl.last_move!
local passive_beefalo = {
  GUID = 20, prefab = "beefalo",
  IsValid = function() return true end,
  HasTag = function(_, tg) return tg == "_combat" end,
  Transform = { GetWorldPosition = function() return 4, 0, 0 end },
  replica = { combat = { GetTarget = function() return nil end } },
}
GLOBAL.Ents[20] = passive_beefalo
GLOBAL.ACTIONS = { ATTACK = { code = 7, canforce = true } }
GLOBAL.RPC = { DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4 }
native_rl.sync({ active = true, url = "http://127.0.0.1:8771/act", hz = 10, activation_id = "a4" })
native_rl.last_move = 2
sim_t = 3.0
native_rl.tick()
assert(#http_reqs == 4)
GLOBAL.json.decode = function()
  return { dispatch = { verb = 1, move_active = false, move_dir = 0, action_code = "ATTACK", target_guid = 20 } }
end
http_reqs[4].cb("{}", true, 200)
assert(#rpcs == 0, "rejected verb=1 ATTACK on passive mob must NOT emit StopWalking or LeftClick")
assert(native_rl.last_move == 2, "rejected verb=1 ATTACK must preserve native_rl.last_move")
sim_t = 3.2
native_rl.tick()
assert(#http_reqs == 5)
GLOBAL.json.decode = function()
  return { dispatch = { verb = 2, move_active = false, move_dir = 0, action_code = "ATTACK", target_guid = 20 } }
end
http_reqs[5].cb("{}", true, 200)
assert(#rpcs == 0, "rejected verb=2 ATTACK on passive mob must NOT emit StopWalking or RightClick")
assert(native_rl.last_move == 2, "rejected verb=2 ATTACK must preserve native_rl.last_move")
return "OK"
`;
    const rc = lauxlib.luaL_dostring(L, to_luastring(script));
    assert.equal(rc, lua.LUA_OK, rc === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(L, -1)));
  } finally {
    lua.lua_close(L);
  }
});

test('native_rl_host.lua populates zero-cheat item stats (weapon/armor/speed/food staleness) and dispatches backpack EAT & EQUIP RPCs', async () => {
  const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    const catalogSource = await readFile(join(REPO_ROOT, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8');
    const hostSource = await readFile(join(REPO_ROOT, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8');
    lua.lua_pushstring(L, to_luastring(catalogSource));
    lua.lua_setglobal(L, to_luastring('CATALOG_SRC'));
    lua.lua_pushstring(L, to_luastring(hostSource));
    lua.lua_setglobal(L, to_luastring('HOST_SRC'));
    const script = `
local rpcs = {}
local function make_item(opts)
  local tags = {}
  for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
  local cls = {}
  if opts.percentused ~= nil then
    cls.percentused = { value = function() return opts.percentused end }
  end
  if opts.perish ~= nil then
    cls.perish = { value = function() return opts.perish end }
  end
  local eq = nil
  if opts.equip_slot then
    eq = {
      EquipSlot = function() return opts.equip_slot end,
      ShouldPreventUnequipping = function() return false end,
      IsRestricted = function() return false end,
    }
  end
  return {
    GUID = opts.guid,
    prefab = opts.prefab,
    IsValid = function() return true end,
    HasTag = function(_, tg) return tags[tg] == true end,
    replica = {
      inventoryitem = { classified = cls },
      equippable = eq,
      stackable = opts.count and { StackSize = function() return opts.count end, MaxSize = function() return 40 end } or nil,
      container = opts.container,
    },
  }
end

local hambat_fresh = make_item({ guid = 101, prefab = "hambat", equip_slot = "hands", perish = 62, percentused = 255 })
local hambat_half = make_item({ guid = 102, prefab = "hambat", equip_slot = "hands", perish = 31, percentused = 255 })
local spear = make_item({ guid = 103, prefab = "spear", equip_slot = "hands", percentused = 100 })
local shovel = make_item({ guid = 104, prefab = "shovel", equip_slot = "hands", percentused = 100, tags = {"DIG_tool"} })
local footballhat = make_item({ guid = 105, prefab = "footballhat", equip_slot = "head", percentused = 100 })
local cane = make_item({ guid = 106, prefab = "cane", equip_slot = "hands" })
local lantern = make_item({ guid = 107, prefab = "lantern", equip_slot = "hands", percentused = 90 })
local blue_fresh = make_item({ guid = 201, prefab = "blue_cap", count = 5, perish = 33, percentused = 255, tags = {"edible_VEGGIE", "fresh"} })
local blue_stale = make_item({ guid = 202, prefab = "blue_cap", count = 3, perish = 25, percentused = 255, tags = {"edible_VEGGIE"} })
local blue_spoiled = make_item({ guid = 203, prefab = "blue_cap", count = 1, perish = 10, percentused = 255, tags = {"edible_VEGGIE", "spoiled"} })
local blue_cooked = make_item({ guid = 204, prefab = "blue_cap_cooked", count = 2, perish = 60, percentused = 255, tags = {"edible_VEGGIE", "fresh"} })
local meatballs = make_item({ guid = 205, prefab = "meatballs", count = 1, perish = 62, percentused = 255, tags = {"edible_MEAT", "fresh"} })
local bp_blue = make_item({ guid = 301, prefab = "blue_cap", count = 4, perish = 45, percentused = 255, tags = {"edible_VEGGIE", "fresh"} })
local bp_hambat = make_item({ guid = 302, prefab = "hambat", equip_slot = "hands", perish = 50, percentused = 255 })

local backpack_container = {
  GetItems = function() return { [1] = bp_blue, [2] = bp_hambat } end,
  GetNumSlots = function() return 8 end,
}
local backpack = make_item({ guid = 108, prefab = "backpack", equip_slot = "body", container = backpack_container })

local main_items = {
  [1] = hambat_half,
  [2] = spear,
  [3] = shovel,
  [4] = cane,
  [5] = lantern,
  [6] = blue_fresh,
  [7] = blue_stale,
  [8] = blue_spoiled,
  [9] = blue_cooked,
  [10] = meatballs,
}
local equipped = { hands = hambat_fresh, head = footballhat, body = backpack }
local player = {
  GUID = 1, prefab = "wilson",
  Transform = { GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end },
  IsValid = function() return true end,
  HasTag = function() return false end,
  LightWatcher = { IsInLight = function() return true end, GetLightValue = function() return 1 end },
  components = { playercontroller = { locomotor = nil } },
  replica = {
    health = { GetCurrent = function() return 100 end, Max = function() return 150 end },
    hunger = { GetCurrent = function() return 100 end, Max = function() return 150 end },
    sanity = { GetCurrent = function() return 150 end, Max = function() return 200 end },
    inventory = {
      GetEquippedItem = function(_, slot) return equipped[slot] end,
      GetItems = function() return main_items end,
      GetNumSlots = function() return 15 end,
      GetOverflowContainer = function() return backpack_container end,
    },
  },
}

local ents_by_guid = { [1] = player }
for _, it in ipairs({
  hambat_fresh, hambat_half, spear, shovel, footballhat, cane, lantern,
  blue_fresh, blue_stale, blue_spoiled, blue_cooked, meatballs, bp_blue, bp_hambat, backpack
}) do
  ents_by_guid[it.GUID] = it
end

GLOBAL = {
  pcall = pcall, pairs = pairs, ipairs = ipairs, type = type,
  tostring = tostring, tonumber = tonumber, math = math, table = table,
  -- Installed preparedfoods disagrees with catalog_data.lua on meatballs sanity (12 vs 5);
  -- preparedfoods MUST take precedence over compatibility catalog!
  require = function(name)
    if name == "preparedfoods" then
      return { meatballs = { health = 3.0, hunger = 62.5, sanity = 12.0 } }
    end
    error("unexpected require: " .. tostring(name))
  end,
  walltime = function() return 0 end,
  EQUIPSLOTS = { HANDS = "hands", HEAD = "head", BODY = "body" },
  TUNING = {
    HAMBAT_DAMAGE = 59.5, HAMBAT_MIN_DAMAGE_MODIFIER = 0.5,
    SPEAR_DAMAGE = 34.0, SHOVEL_DAMAGE = 17.0, CANE_DAMAGE = 17.0,
    ARMOR_FOOTBALLHAT_ABSORPTION = 0.8, CANE_SPEED_MULT = 1.25,
    HEALING_TINY = 1, HEALING_SMALL = 3, HEALING_MEDSMALL = 8, HEALING_MED = 20, HEALING_MEDLARGE = 30, HEALING_LARGE = 40,
    CALORIES_TINY = 9.375, CALORIES_SMALL = 12.5, CALORIES_MED = 25,
    SANITY_TINY = 5, SANITY_SMALL = 10, SANITY_MED = 15,
    PERISH_MED = 4800, PERISH_FAST = 2880, PERISH_TWO_DAY = 960, PERISH_SUPERSLOW = 19200,
    PERISH_FRESH = 0.5, PERISH_STALE = 0.2,
    STALE_FOOD_HEALTH = 1/3, STALE_FOOD_HUNGER = 2/3,
    SPOILED_FOOD_HEALTH = 0, SPOILED_FOOD_HUNGER = 0.5,
  },
  ACTIONS = {
    ATTACK = { code = 1, id = "ATTACK", canforce = true },
    FEEDPLAYER = { code = 2, id = "FEEDPLAYER", canforce = true },
    TOSS = { code = 3, id = "TOSS" },
    EAT = { code = 11, id = "EAT" },
    EQUIP = { code = 12, id = "EQUIP" },
    UNEQUIP = { code = 13, id = "UNEQUIP" },
  },
  RPC = {
    DirectWalking = "DirectWalking",
    StopWalking = "StopWalking",
    LeftClick = "LeftClick",
    RightClick = "RightClick",
    UseItemFromInvTile = "UseItemFromInvTile",
  },
  Ents = ents_by_guid,
  ThePlayer = player,
  TheNet = { GetSessionIdentifier = function() return "w-items" end },
  TheWorld = {
    meta = { session_identifier = "w-items" },
    HasTag = function() return false end,
    state = { isday = true },
    Map = { IsPassableAtPoint = function() return true end },
  },
  TheSim = { FindEntities = function() return {} end, GetLightAtPoint = function() return 1 end },
  CanEntitySeePoint = function() return true end,
  SendRPCToServer = function(rpc, ...)
    local args = { ... }
    rpcs[#rpcs + 1] = { rpc = rpc, code = args[1], item = args[2], args = args }
  end,
  json = { encode_compliant = function() return "{}" end, decode = function() return {} end },
}

local CAT = assert(load(CATALOG_SRC, "@catalog_data.lua"))()
local native_rl = {}
local host = assert(load(HOST_SRC, "@native_rl_host.lua"))()
host.bind({
  G = GLOBAL, session = "s-items", now = function() return 0 end, lifecycle = function() return "in_game" end,
  report_error = function(e) error(tostring(e)) end, stop_player = function() end,
  native_rl = native_rl, catalog = CAT,
  http_url_valid = function() return true end,
  http_default_url = function() return "http://127.0.0.1:8771/act" end,
  http_post_act = function() end,
})

local snap = native_rl.build_client_snapshot(0)
local by_slot = {}
for _, row in ipairs(snap.inv) do by_slot[row.slot] = row end

-- Weapon damage hierarchy: fresh hambat (59.5) > half hambat (44.625) > spear (34) > shovel (17) > lantern (0)
assert(by_slot[0].prefab == "hambat" and by_slot[0].weapon_dmg == 59.5, "fresh hambat must be 59.5, got " .. tostring(by_slot[0].weapon_dmg))
assert(by_slot[3].prefab == "hambat" and math.abs(by_slot[3].weapon_dmg - 44.625) < 0.01, "half hambat must be 44.625, got " .. tostring(by_slot[3].weapon_dmg))
assert(by_slot[4].prefab == "spear" and by_slot[4].weapon_dmg == 34.0, "spear must be 34, got " .. tostring(by_slot[4].weapon_dmg))
assert(by_slot[5].prefab == "shovel" and by_slot[5].weapon_dmg == 17.0, "shovel must be 17, got " .. tostring(by_slot[5].weapon_dmg))
assert(by_slot[7].prefab == "lantern" and by_slot[7].weapon_dmg == 0.0, "lantern must have 0 weapon_dmg, got " .. tostring(by_slot[7].weapon_dmg))
assert(by_slot[0].weapon_dmg > by_slot[3].weapon_dmg and by_slot[3].weapon_dmg > by_slot[4].weapon_dmg and by_slot[4].weapon_dmg > by_slot[5].weapon_dmg)

-- Armor & speed multipliers
assert(by_slot[1].prefab == "footballhat" and by_slot[1].armor_absorb == 0.8, "footballhat armor_absorb must be 0.8")
assert(by_slot[6].prefab == "cane" and by_slot[6].speed_mult == 1.25 and by_slot[6].weapon_dmg == 17.0, "cane must have speed_mult=1.25, weapon_dmg=17")

-- Food stats & staleness rules (blue_cap fresh +20, stale +6.667, spoiled 0; blue_cap_cooked -3 HP / +10 sanity)
assert(by_slot[8].prefab == "blue_cap" and by_slot[8].eat_hp == 20.0 and by_slot[8].eat_hunger == 12.5 and by_slot[8].eat_sanity == -15.0)
assert(by_slot[9].prefab == "blue_cap" and math.abs(by_slot[9].eat_hp - 6.667) < 0.02 and by_slot[9].eat_sanity == -15.0, "stale blue_cap eat_hp=" .. tostring(by_slot[9].eat_hp))
assert(by_slot[10].prefab == "blue_cap" and by_slot[10].eat_hp == 0.0 and by_slot[10].eat_hunger == 6.25 and by_slot[10].eat_sanity == -15.0, "spoiled blue_cap eat_hp=" .. tostring(by_slot[10].eat_hp))
assert(by_slot[11].prefab == "blue_cap_cooked" and by_slot[11].eat_hp == -3.0 and by_slot[11].eat_sanity == 10.0, "blue_cap_cooked eat_hp=" .. tostring(by_slot[11].eat_hp))
-- Installed preparedfoods (sanity=12) MUST override compatibility catalog (SANITY_TINY=5)
assert(by_slot[12].prefab == "meatballs" and by_slot[12].eat_hp == 3.0 and by_slot[12].eat_hunger == 62.5 and by_slot[12].eat_sanity == 12.0, "installed preparedfoods must override catalog meatballs sanity, got " .. tostring(by_slot[12].eat_sanity))

-- Backpack overflow slots (18..31): blue_cap has EAT + eat_hp=20, hambat has EQUIP + perish-scaled dmg
assert(by_slot[18] ~= nil and by_slot[18].prefab == "blue_cap" and by_slot[18].use_action == "EAT" and by_slot[18].eat_hp == 20.0, "backpack blue_cap slot 18 must have EAT and eat_hp=20")
assert(by_slot[19] ~= nil and by_slot[19].prefab == "hambat" and by_slot[19].equip_action == "EQUIP" and by_slot[19].weapon_dmg > 50.0, "backpack hambat slot 19 must have EQUIP and perish-scaled dmg")

-- Dispatch INV_USE (EAT) on backpack slot 18 (guid 301) and INV_EQUIP (EQUIP) on backpack slot 19 (guid 302)
native_rl.dispatch_action({ dispatch = { verb = 4, move_active = false, action_code = "EAT", src_guid = 301, inv_slot = 18 } })
native_rl.dispatch_action({ dispatch = { verb = 3, move_active = true, move_dir = 0, action_code = "EQUIP", src_guid = 302, inv_slot = 19 } })
assert(#rpcs == 2, "expected 2 UseItemFromInvTile RPCs, got " .. tostring(#rpcs))
assert(rpcs[1].rpc == "UseItemFromInvTile" and rpcs[1].code == 11 and rpcs[1].item == bp_blue, "backpack EAT must dispatch RPC.UseItemFromInvTile(ACTIONS.EAT.code, bp_blue)")
assert(rpcs[2].rpc == "UseItemFromInvTile" and rpcs[2].code == 12 and rpcs[2].item == bp_hambat, "backpack EQUIP must dispatch RPC.UseItemFromInvTile(ACTIONS.EQUIP.code, bp_hambat)")

-- WORLD_PRIMARY ATTACK & WORLD_SECONDARY canforce actions MUST pass noforce = act_obj.canforce (true)
-- with Lag Comp OFF so server closes distance instead of forcing an in-place swing!
local boss = {
  GUID = 900, prefab = "minotaur",
  IsValid = function() return true end,
  HasTag = function(_, tag) return tag == "epic" or tag == "hostile" or tag == "_combat" end,
  Transform = { GetWorldPosition = function() return 8, 0, 0 end },
}
ents_by_guid[900] = boss
native_rl.dispatch_action({ dispatch = { verb = 1, move_active = false, action_code = "ATTACK", target_guid = 900 } })
native_rl.dispatch_action({ dispatch = { verb = 2, move_active = false, action_code = "FEEDPLAYER", target_guid = 900 } })
native_rl.dispatch_action({ dispatch = { verb = 4, move_active = false, action_code = "TOSS", toss_target = { 3, 0 } } })
assert(#rpcs == 5, "expected 5 total RPCs, got " .. tostring(#rpcs))
-- LeftClick args: (code, x, z, target, isreleased, controlmods, noforce, mod_name, platform, is_on_platform)
assert(rpcs[3].rpc == "LeftClick" and rpcs[3].args[1] == 1 and rpcs[3].args[4] == boss and rpcs[3].args[6] == 2 and rpcs[3].args[7] == true,
  "WORLD_PRIMARY ATTACK must pass noforce=true (ACTIONS.ATTACK.canforce), got " .. tostring(rpcs[3].args[7]))
-- RightClick args: (code, x, z, target, rotation, isreleased, controlmods, noforce, mod_name, platform, is_on_platform)
assert(rpcs[4].rpc == "RightClick" and rpcs[4].args[1] == 2 and rpcs[4].args[4] == boss and rpcs[4].args[8] == true,
  "WORLD_SECONDARY canforce action must pass noforce=true, got " .. tostring(rpcs[4].args[8]))
assert(rpcs[5].rpc == "RightClick" and rpcs[5].args[1] == 3 and rpcs[5].args[8] == nil,
  "TOSS (canforce=nil) must pass noforce=nil, got " .. tostring(rpcs[5].args[8]))
return "OK"
`;
    const rc = lauxlib.luaL_dostring(L, to_luastring(script));
    assert.equal(rc, lua.LUA_OK, rc === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(L, -1)));
  } finally {
    lua.lua_close(L);
  }
});

test('dst_native_rl_mode dual-backend (lua/cuda), specialist routing, survival handoff, and live Risk Advisor EvadeEscape pivot', async () => {
  const { GameBridge } = await import('../src/bridge.mjs');
  const { planSurvival, createSurvivalMemory, evaluateNativeRiskAdvisor } = await import('../src/survival.mjs');
  const { summarizeSnapshot } = await import('../src/summary.mjs');

  let now = 10_000;
  const events = [];
  const bridge = new GameBridge({ clock: () => now, trace: e => events.push(e) });

  const baseObs = (overrides = {}) => ({
    lifecycle: 'in_game',
    world: { id: 'w-nrl-1', shard: 'surface', day: 2, phase: 'day', isday: true, isdusk: false, isnight: false },
    player: {
      prefab: 'wilson', x: 0, z: 0, facing: 0,
      health: { current: 130, max: 150 }, hunger: { current: 120, max: 150 }, sanity: { current: 180, max: 200 },
      controls_enabled: true, movement_prediction: false, in_light: true, light: 1.0,
    },
    inventory: {
      equipped: {
        hands: { item_id: '10', prefab: 'hambat', finiteuses: 1, damage: 59.5 },
        head: { item_id: '11', prefab: 'footballhat', armor: 0.9 },
        body: { item_id: '12', prefab: 'armorwood', armor: 0.9 },
      },
      items: [
        { item_id: '13', prefab: 'torch', finiteuses: 1, location: 'inventory' },
        { item_id: '14', prefab: 'cutgrass', stack: 6, location: 'inventory' },
        { item_id: '15', prefab: 'twigs', stack: 6, location: 'inventory' },
      ],
      free_slots: 12,
    },
    targets: [
      { target_id: '201', prefab: 'spider', x: 6, z: 0, distance: 6, attackable: true, targeting_player: true, dead: false, approach: { reachable: true } },
    ],
    threats: [
      { target_id: '201', prefab: 'spider', x: 6, z: 0, distance: 6, targeting_player: true, attacking: false },
    ],
    mobs: [
      { target_id: '201', prefab: 'spider', x: 6, z: 0, distance: 6, targeting_player: true, attacking: false },
    ],
    structures: [],
    lights: [],
    fog_frontiers: [{ x: -16, z: 0, distance: 16, passable: true }],
    exploration_points: [
      { x: -10, z: 0, passable: true },
      { x: -14, z: 0, passable: true },
      { x: -18, z: 0, passable: true },
    ],
    map_samples: [
      { x: 0, z: 0, passable: true },
      { x: -8, z: 0, passable: true },
      { x: -14, z: 0, passable: true },
    ],
    ...overrides,
  });

  bridge.exchange({ session: 'sess-nrl', sequence: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });

  // 1. Arm pure-Lua backend (zero HTTP URL) & verify summary reporting
  const armedLua = bridge.setNativeRlMode({ active: true, backend: 'lua', specialist: 'overworld', task_mode: 'fight_clear', target_ids: ['201'] });
  assert.equal(armedLua.active, true);
  assert.equal(armedLua.backend, 'lua');
  assert.equal(armedLua.specialist, 'overworld');
  assert.equal(armedLua.url, null);
  assert.equal(armedLua.task_mode, 0);
  const actId = armedLua.activation_id;
  assert.ok(actId);

  // 2. Live in-place update preserves activation_id (keeps GRU hidden state intact!)
  const updated = bridge.setNativeRlMode({ active: true, backend: 'lua', specialist: 'overworld', task_mode: 'evade_escape', waypoint: [-14, 0], target_ids: [] });
  assert.equal(updated.activation_id, actId);
  assert.equal(updated.task_mode, 2);
  assert.deepEqual(updated.waypoint, [-14, 0]);

  // 3. Disarm and arm CUDA backend alias ('cuda' -> 'http' loopback)
  bridge.setNativeRlMode({ active: false, backend: 'lua' });
  const armedCuda = bridge.setNativeRlMode({ active: true, backend: 'cuda', specialist: 'ag', task_mode: 'fight_clear' });
  assert.equal(armedCuda.active, true);
  assert.equal(armedCuda.backend, 'http');
  assert.equal(armedCuda.specialist, 'ag');
  assert.equal(armedCuda.url, 'http://127.0.0.1:8771/act');
  bridge.setNativeRlMode({ active: false, backend: 'cuda' });

  // 4. planSurvival emits native_rl_mode for native_lua / native_cuda (including spider_warrior and minotaur -> specialist:'ag')
  const spiderObs = baseObs({
    targets: [
      { target_id: '201', prefab: 'spider_warrior', x: 5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true, dead: false, approach: { reachable: true } },
    ],
    threats: [
      { target_id: '201', prefab: 'spider_warrior', x: 5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true, attacking: false },
    ],
    mobs: [
      { target_id: '201', prefab: 'spider_warrior', x: 5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true, attacking: false },
    ],
  });
  const spMem = createSurvivalMemory(spiderObs, { type: 'gather', product: 'log', count: 4 }, undefined, { combat_backend: 'cuda' });
  const spPlan = planSurvival(spiderObs, { type: 'gather', product: 'log', count: 4 }, spMem);
  assert.ok(spPlan.native_rl_mode, `Expected native_rl_mode for engaging spider_warrior under cuda, got: ${JSON.stringify(spPlan)}`);
  assert.equal(spPlan.native_rl_mode.backend, 'http');
  assert.equal(spPlan.native_rl_mode.specialist, 'auto');
  assert.ok(['defend_only', 'fight_clear', 'target_mobs'].includes(spPlan.native_rl_mode.task_mode));

  const luaMem = createSurvivalMemory(spiderObs, { type: 'gather', product: 'log', count: 4 }, undefined, { combat_backend: 'lua' });
  const luaPlan = planSurvival(spiderObs, { type: 'gather', product: 'log', count: 4 }, luaMem);
  assert.ok(luaPlan.native_rl_mode, `Expected native_rl_mode under lua, got: ${JSON.stringify(luaPlan)}`);
  assert.equal(luaPlan.native_rl_mode.backend, 'lua');
  assert.equal(luaPlan.native_rl_mode.specialist, 'auto');
  assert.ok(['defend_only', 'fight_clear', 'target_mobs'].includes(luaPlan.native_rl_mode.task_mode));

  // 5. Actor-Side Risk Advisor hysteresis: 1 high-risk strike warns, 2nd triggers EvadeEscape, safe resets
  const rMem = {};
  const highRiskObs = baseObs({ native_rl: { active: true, last_rl_policy: { p_win: 0.18, p_death_5s: 0.52, expected_dmg_5s: 62.0 } } });
  const safeObs = baseObs({ native_rl: { active: true, last_rl_policy: { p_win: 0.92, p_death_5s: 0.04, expected_dmg_5s: 5.0 } } });
  assert.equal(evaluateNativeRiskAdvisor(highRiskObs, rMem).evade, false);
  assert.equal(rMem.risk_advisor_strikes, 1);
  assert.equal(evaluateNativeRiskAdvisor(safeObs, rMem).evade, false);
  assert.equal(rMem.risk_advisor_strikes, 0);
  assert.equal(evaluateNativeRiskAdvisor(highRiskObs, rMem).evade, false);
  const trig = evaluateNativeRiskAdvisor(highRiskObs, rMem);
  assert.equal(trig.evade, true);
  assert.equal(trig.strikes, 2);

  // 6. Live SurvivalTasks feedback loop pivots active native_rl FightClear -> EvadeEscape while keeping activation_id
  const task = bridge.tasks.start({ type: 'gather', product: 'log', count: 4 }, 60, { combat_backend: 'lua' });
  assert.equal(task.status, 'running');
  // Manually arm native_rl as if planSurvival handed off to FightClear
  const fightArm = bridge.setNativeRlMode({ active: true, backend: 'lua', specialist: 'auto', task_mode: 'fight_clear', target_ids: ['201'], _allowActiveTask: true });
  now += 200;
  bridge.exchange({
    session: 'sess-nrl', sequence: 2, lifecycle: 'in_game',
    observation: baseObs({
      native_rl: {
        active: true, backend: 'lua', specialist: 'overworld', task_mode: 0,
        activation_id: fightArm.activation_id,
        last_rl_policy: { p_win: 0.15, p_death_5s: 0.55, expected_dmg_5s: 70.0, specialist: 'overworld' },
      },
    }),
    results: [],
  });
  assert.equal(bridge.nativeRlMode.task_mode, 0, 'First high-risk frame should wait for 2nd consecutive strike');
  now += 200;
  bridge.exchange({
    session: 'sess-nrl', sequence: 3, lifecycle: 'in_game',
    observation: baseObs({
      native_rl: {
        active: true, backend: 'lua', specialist: 'overworld', task_mode: 0,
        activation_id: fightArm.activation_id,
        last_rl_policy: { p_win: 0.12, p_death_5s: 0.62, expected_dmg_5s: 78.0, specialist: 'overworld' },
      },
    }),
    results: [],
  });
  assert.equal(bridge.nativeRlMode.task_mode, 2, 'Second high-risk frame must pivot native_rl to EvadeEscape (2)');
  assert.equal(bridge.nativeRlMode.activation_id, fightArm.activation_id, 'Pivot must preserve activation_id / GRU state');
  assert.ok(Array.isArray(bridge.nativeRlMode.waypoint) && bridge.nativeRlMode.waypoint.length === 2);
  assert.ok(events.some(e => e.event === 'native_risk_advisor_evade'));

  const sum = summarizeSnapshot(bridge, bridge.snapshot());
  assert.equal(sum.combat.native_rl.active, true);
  assert.equal(sum.combat.native_rl.backend, 'lua');
  assert.equal(sum.combat.native_rl.risk.p_death_5s, 0.62);
});

test('Codex R1 regressions: bridge revocations/rearm/dropped_lights/dedup, Risk Advisor step gating, and multi-specialist trial health', async () => {
  const { GameBridge } = await import('../src/bridge.mjs');
  const { evaluateNativeRiskAdvisor } = await import('../src/survival.mjs');
  const { verifyPolicyHealthForScenario, resolveScenarios } = await import('../scripts/native-rl-trial.mjs');

  let now = 20_000;
  const bridge = new GameBridge({ clock: () => now });
  const baseObs = (overrides = {}) => ({
    lifecycle: 'in_game',
    world: { id: 'w-r1', shard: 'surface', day: 1, phase: 'day', isday: true },
    player: {
      prefab: 'wilson', x: 0, z: 0, facing: 0,
      health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
      controls_enabled: true, movement_prediction: false, in_light: true, light: 1.0,
    },
    inventory: {
      equipped: {},
      items: [
        { item_id: '50', prefab: 'torch', finiteuses: 1, location: 'inventory' },
        { item_id: '51', prefab: 'axe', finiteuses: 1, location: 'inventory' },
        { item_id: '52', prefab: 'cutgrass', count: 4, location: 'inventory' },
        { item_id: '53', prefab: 'twigs', count: 4, location: 'inventory' },
      ],
      counts: { torch: 1, axe: 1, cutgrass: 4, twigs: 4 },
      free_slots: 11,
    },
    targets: [
      { target_id: '301', prefab: 'evergreen', action: 'CHOP', product: 'log', x: 5, z: 0, distance: 5, approach: { reachable: true } },
    ],
    threats: [], mobs: [], structures: [], lights: [],
    exploration_points: [{ x: 10, z: 0, passable: true }],
    map_samples: [{ x: 0, z: 0, passable: true }, { x: 10, z: 0, passable: true }],
    ...overrides,
  });

  bridge.exchange({ session: 's-r1', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });

  // 1. P2: Rearm (new activation_id) when non-live-updatable settings change (port, hz, timeout, auto_disengage_when_clear).
  const a0 = bridge.setNativeRlMode({ active: true, backend: 'http', port: 8771, hz: 10, timeout_seconds: 90, auto_disengage_when_clear: false });
  const aSame = bridge.setNativeRlMode({ active: true, backend: 'http', port: 8771, hz: 10, timeout_seconds: 90, auto_disengage_when_clear: false, task_mode: 'evade_escape', waypoint: [4, 5] });
  assert.equal(aSame.activation_id, a0.activation_id, 'Live task_mode/waypoint update preserves activation_id');
  const aPort = bridge.setNativeRlMode({ active: true, backend: 'http', port: 8772, hz: 10, timeout_seconds: 90, auto_disengage_when_clear: false });
  assert.notEqual(aPort.activation_id, a0.activation_id, 'Changing HTTP port must mint a new activation_id');
  const aHz = bridge.setNativeRlMode({ active: true, backend: 'http', port: 8772, hz: 15, timeout_seconds: 90, auto_disengage_when_clear: false });
  assert.notEqual(aHz.activation_id, aPort.activation_id, 'Changing hz must mint a new activation_id');
  const aDis = bridge.setNativeRlMode({ active: true, backend: 'http', port: 8772, hz: 15, timeout_seconds: 90, auto_disengage_when_clear: true });
  assert.notEqual(aDis.activation_id, aHz.activation_id, 'Changing auto_disengage_when_clear must mint a new activation_id');
  bridge.setNativeRlMode({ active: false, backend: 'lua' });

  // 2. P1: Historical manual revocation must NOT cancel a subsequent newly started survival task!
  const task1 = bridge.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(task1.status, 'running');
  now += 200;
  bridge.exchange({
    session: 's-r1', seq: 2, lifecycle: 'in_game',
    observation: baseObs({
      native_rl: {
        active: false,
        revoked_activation_id: 'nrl-guard-100',
        revoked_status: 'cancelled',
        revoked_reason: 'Manual takeover',
      },
    }),
    results: [],
  });
  assert.equal(bridge.tasks.jobs.get(task1.id).status, 'cancelled', 'Active task cancels on fresh guard revocation');
  // Start a new task while Lua still carries the historical revoked_activation_id
  const task2 = bridge.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(task2.status, 'running');
  now += 200;
  bridge.exchange({
    session: 's-r1', seq: 3, lifecycle: 'in_game',
    observation: baseObs({
      native_rl: {
        active: false,
        revoked_activation_id: 'nrl-guard-100',
        revoked_status: 'cancelled',
        revoked_reason: 'Manual takeover',
      },
    }),
    results: [],
  });
  assert.equal(
    bridge.tasks.jobs.get(task2.id).status,
    'running',
    `Historical revocation must not cancel a newly started task (reason=${bridge.tasks.jobs.get(task2.id).reason})`,
  );

  // 3. P1 (dropped_lights handoff) + P3 (record each native handoff interruption exactly once)
  const intrCalls = [];
  const origRecord = bridge.decisions.recordInterruption.bind(bridge.decisions);
  bridge.decisions.recordInterruption = ev => { intrCalls.push(ev); return origRecord(ev); };
  now += 200;
  bridge.exchange({
    session: 's-r1', seq: 4, lifecycle: 'in_game',
    observation: baseObs({
      native_rl: {
        active: false,
        last_receipt: {
          seq: 1,
          activation_id: 'nrl-guard-200',
          handoff_reason: 'threats_cleared',
          dropped_lights: [
            { target_id: '901', prefab: 'lantern', x: 3.5, z: -2.0 },
            { target_id: '50', prefab: 'torch', x: 1.0, z: 1.0 }, // already carried -> filtered out!
          ],
        },
      },
    }),
    results: [],
  });
  assert.equal(intrCalls.length, 1, 'native_rl_handoff must record exactly one interruption per receipt');
  assert.deepEqual(
    bridge.tasks.active.memory.placed_lights,
    [{ target_id: '901', prefab: 'lantern', x: 3.5, z: -2.0 }],
    'Outstanding combat dropped_lights must transfer into survival placed_lights',
  );
  bridge.tasks.finish(bridge.tasks.active, 'cancelled', 'cleanup');

  // 4. P2: Risk Advisor counts distinct native_rl.step values and resets on activation_id change.
  const rm = {};
  const step1High = baseObs({
    native_rl: { active: true, activation_id: 'act-A', step: 5, last_rl_policy: { p_win: 0.1, p_death_5s: 0.6, expected_dmg_5s: 60 } },
  });
  assert.equal(evaluateNativeRiskAdvisor(step1High, rm).evade, false);
  assert.equal(rm.risk_advisor_strikes, 1);
  // Same step repeated on a fast bridge poll must NOT increment strikes!
  assert.equal(evaluateNativeRiskAdvisor(step1High, rm).evade, false);
  assert.equal(rm.risk_advisor_strikes, 1);
  // New activation_id resets streak cleanly even if step number is new!
  const actBHigh = baseObs({
    native_rl: { active: true, activation_id: 'act-B', step: 1, last_rl_policy: { p_win: 0.1, p_death_5s: 0.6, expected_dmg_5s: 60 } },
  });
  assert.equal(evaluateNativeRiskAdvisor(actBHigh, rm).evade, false);
  assert.equal(rm.risk_advisor_strikes, 1);
  // Advancing step on same activation triggers strike 2 -> EvadeEscape!
  const actBHigh2 = baseObs({
    native_rl: { active: true, activation_id: 'act-B', step: 2, last_rl_policy: { p_win: 0.1, p_death_5s: 0.6, expected_dmg_5s: 60 } },
  });
  assert.equal(evaluateNativeRiskAdvisor(actBHigh2, rm).evade, true);
  assert.equal(rm.risk_advisor_strikes, 2);

  // 5. P2: verifyPolicyHealthForScenario checks exact specialist entry in multi-specialist /health.
  const owSha = 'a'.repeat(64);
  const cvSha = 'b'.repeat(64);
  const agSha = 'c'.repeat(64);
  const multiHealth = {
    ok: true,
    schema_version: 'dst_native_v1.2',
    libdst_rl_loaded: true,
    obs_dim: 2347,
    mask_dim: 2250,
    shard: 'auto',
    checkpoint: '/tmp/models/overworld.pt',
    checkpoint_sha256: owSha,
    specialists: {
      overworld: { checkpoint: '/tmp/models/overworld.pt', checkpoint_sha256: owSha },
      caves: { checkpoint: '/tmp/models/caves.pt', checkpoint_sha256: cvSha },
      ag: { checkpoint: '/tmp/models/ag.pt', checkpoint_sha256: agSha },
    },
  };
  const agSc = resolveScenarios('ancient_guardian')[0];
  const verAg = verifyPolicyHealthForScenario(multiHealth, agSc, '/tmp/models/ag.pt', agSha, 'ag');
  assert.equal(verAg.specialist, 'ag');
  assert.equal(verAg.checkpoint_sha256, agSha);
  const cvSc = resolveScenarios('caves')[0];
  const verCv = verifyPolicyHealthForScenario(multiHealth, cvSc, '/tmp/models/caves.pt', cvSha);
  assert.equal(verCv.specialist, 'caves');
  assert.equal(verCv.checkpoint_sha256, cvSha);
  const partialHealth = { ...multiHealth, specialists: { overworld: multiHealth.specialists.overworld, caves: multiHealth.specialists.caves } };
  assert.throws(
    () => verifyPolicyHealthForScenario(partialHealth, agSc, '/tmp/models/ag.pt', agSha, 'ag'),
    /does not have requested specialist "ag"/i,
  );
});

test('Codex R1 regressions: native_rl_host.lua client ownership, target_lost, auto specialist, mob_policy, dropped_lights, guard_backend, init_failed, and snapshot isolation', async () => {
  const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    const hostSource = await readFile(join(REPO_ROOT, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8');
    lua.lua_pushstring(L, to_luastring(hostSource));
    lua.lua_setglobal(L, to_luastring('HOST_SRC'));
    const script = `
local sim_t = 10.0
local rpcs = {}
local http_reqs = {}
local finished_jobs = {}
local active_job = nil
local mob_policy = { prefabs = { beefalo = "safe" }, targets = {} }
local lua_engine_fail = false

local reusable_action = { verb = 0, move_dir = 1 }
local reusable_rl_pol = { p_win = 0.8, p_death_5s = 0.05, expected_dmg_5s = 2.0, specialist = "overworld" }
local reusable_verb_probs = { 0.9, 0.1 }
local reusable_tel = { action = reusable_action, policy = { verb_probs = reusable_verb_probs } }

local player = {
  GUID = 1, prefab = "wilson", Network = {}, entity = { GetParent = function() return nil end, IsVisible = function() return true end },
  Transform = { GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end },
  Physics = { GetRadius = function() return 0.5 end },
  AnimState = { GetCurrentAnimationFrame = function() return 0 end, IsCurrentAnimation = function() return false end },
  IsValid = function() return true end, HasTag = function(_, tg) return tg == "player" end,
  components = { playercontroller = { locomotor = nil } },
  LightWatcher = { IsInLight = function() return true end, GetLightValue = function() return 1.0 end },
}
local lantern = {
  GUID = 55, prefab = "lantern", IsValid = function() return true end,
  Transform = { GetWorldPosition = function() return 2.5, 0, -1.5 end },
  HasTag = function() return false end,
}
local carried_lantern = false
player.replica = {
  health = { GetCurrent = function() return 150 end, Max = function() return 150 end },
  hunger = { GetCurrent = function() return 150 end, Max = function() return 150 end },
  sanity = { GetCurrent = function() return 200 end, Max = function() return 200 end },
  inventory = {
    GetEquips = function() return {} end,
    GetItems = function() return carried_lantern and { lantern } or {} end,
    GetEquippedItem = function() return nil end,
    GetNumSlots = function() return 15 end,
    GetActiveItem = function() return nil end,
    IsHeavyLifting = function() return false end,
  },
}

local function mk_mob(guid, prefab, x, targeting_player, dead)
  local tags = { _combat = true, hostile = true }
  if dead then tags.isdead = true end
  return {
    GUID = guid, prefab = prefab, Network = {},
    entity = { GetParent = function() return nil end, IsVisible = function() return true end },
    Transform = { GetWorldPosition = function() return x, 0, 0 end, GetRotation = function() return 0 end },
    Physics = { GetRadius = function() return 0.5 end },
    AnimState = { GetCurrentAnimationFrame = function() return 0 end, IsCurrentAnimation = function() return false end },
    IsValid = function() return true end,
    HasTag = function(_, tg) return tags[tg] == true end,
    replica = { combat = { GetTarget = function() return targeting_player and player or nil end } },
    _tags = tags,
  }
end

local safe_beefalo = mk_mob(201, "beefalo", 4, true, false)
local spider = mk_mob(202, "spider", 5, true, false)
local world_ents = { player, safe_beefalo }

GLOBAL = {
  pcall = pcall, pairs = pairs, ipairs = ipairs, type = type, error = error,
  tostring = tostring, tonumber = tonumber, math = math, table = table,
  walltime = function() return sim_t end,
  EQUIPSLOTS = { HANDS = "hands", HEAD = "head", BODY = "body" },
  ACTIONS = { ATTACK = { code = 1, id = "ATTACK" }, DROP = { code = 5, id = "DROP" } },
  RPC = { DirectWalking = "DirectWalking", StopWalking = "StopWalking", LeftClick = "LeftClick", DropItemFromInvTile = "DropItemFromInvTile" },
  Ents = { [1] = player, [55] = lantern, [201] = safe_beefalo, [202] = spider },
  ThePlayer = player,
  TheNet = { GetSessionIdentifier = function() return "w-lua-r1" end },
  TheWorld = {
    meta = { session_identifier = "w-lua-r1" },
    HasTag = function() return false end,
    state = { isday = true, isnight = false },
    Map = { IsPassableAtPoint = function() return true end },
  },
  TheSim = { FindEntities = function() return world_ents end, GetLightAtPoint = function() return 1 end },
  CanEntitySeePoint = function() return true end,
  TheGlobalInstance = { DoStaticPeriodicTask = function(_, _, fn) return { fn = fn, Cancel = function() end } end },
  SendRPCToServer = function(rpc, ...) rpcs[#rpcs + 1] = { rpc = rpc, args = { ... } } end,
  json = {
    encode_compliant = function(t) return t.specialist or "NONE" end,
    decode = function() return { ok = true, dispatch = { verb = 1, action_code = "ATTACK", target_guid = 201 } } end,
  },
}

local native_rl = {}
local host = assert(load(HOST_SRC, "@native_rl_host.lua"))()
host.bind({
  G = GLOBAL, session = "s-lua-r1", now = function() return sim_t end, lifecycle = function() return "in_game" end,
  report_error = function(e) error(tostring(e)) end, stop_player = function() end,
  finish = function(id, st, receipt, err) finished_jobs[#finished_jobs + 1] = { id = id, status = st, reason = err, receipt = receipt } end,
  get_active = function() return active_job end,
  get_mob_policy = function() return mob_policy end,
  native_rl = native_rl,
  http_url_valid = function(u) return type(u) == "string" and u:find("^http://127%.0%.0%.1:%d+/act$") ~= nil end,
  native_rl_default_url = function() return "http://127.0.0.1:8771/act" end,
  http_post_act = function(url, payload, cb) http_reqs[#http_reqs + 1] = { url = url, payload = payload, cb = cb } end,
  load_native_rl_lua_engine = function()
    if lua_engine_fail then return nil, "weights missing" end
    return {
      reset = function() end,
      step_snapshot = function()
        return {
          ok = true,
          action = reusable_action,
          dispatch = { verb = 5, action_code = "DROP", src_guid = 55 },
          rl_policy = reusable_rl_pol,
          telemetry = reusable_tel,
        }
      end,
    }
  end,
})

-- 1. P2: Init failure emits activation-scoped failed revocation & receipt!
lua_engine_fail = true
native_rl.sync({ active = true, backend = "lua", activation_id = "act-fail-1" })
assert(not native_rl.active, "failed init must not activate native_rl")
assert(native_rl.revoked_activation_id == "act-fail-1", "failed init must set revoked_activation_id")
assert(native_rl.revoked_status == "failed", "failed init must set revoked_status=failed")
assert(native_rl.last_receipt and native_rl.last_receipt.handoff_reason == "init_failed", "failed init must emit init_failed receipt")
lua_engine_fail = false

-- 1b. P2: Death animation alone (without replicated isdead/corpse tags) must NOT populate targets_confirmed_dead!
local anim_only_mob = {
  GUID = 909, prefab = "minotaur",
  IsValid = function() return true end,
  HasTag = function(_, tag) return tag == "hostile" or tag == "epic" end,
  Transform = { GetWorldPosition = function() return 4, 0, 0 end, GetRotation = function() return 0 end },
  Physics = { GetMotorVel = function() return 0, 0, 0 end },
  AnimState = { GetCurrentAnimationFrame = function() return 5 end, IsCurrentAnimation = function(_, name) return name == "death" end },
  entity = { IsVisible = function() return true end },
  replica = { combat = { GetTarget = function() return player end } },
}
GLOBAL.Ents[909] = anim_only_mob
native_rl.sync({ active = true, backend = "lua", activation_id = "act-anim-death", task_mode = 4, target_ids = { "909" } })
assert(native_rl.active, "act-anim-death must activate")
local snap_anim = native_rl.snapshot()
assert(snap_anim.targets_alive == 1 and snap_anim.targets_defeated == 0 and #snap_anim.targets_confirmed_dead == 0,
  "IsCurrentAnimation('death') alone must NOT confirm target death without replicated isdead/corpse tag")
native_rl.stop("disarmed_by_bridge")
assert(native_rl.last_receipt.targets_defeated == 0 and #native_rl.last_receipt.targets_confirmed_dead == 0,
  "receipt must NOT include animation-only death in targets_confirmed_dead")
GLOBAL.Ents[909] = nil

-- 2. P1: mob_policy ("safe") blocks passive ambush, masks entity attackability, and blocks ATTACK RPC!
native_rl.sync({ active = false, ambush_armed = true, backend = "http", hz = 12, url = "http://127.0.0.1:8775/act" })
assert(native_rl.guard_backend == "http" and native_rl.guard_hz == 12 and native_rl.guard_url == "http://127.0.0.1:8775/act")
native_rl.check_ambush()
assert(not native_rl.active, "safe beefalo must NOT trigger passive ambush")
local snap_safe = native_rl.build_client_snapshot(0)
assert(#snap_safe.entities == 1 and snap_safe.entities[1].is_hostile == false and snap_safe.entities[1].primary_action ~= "ATTACK")

-- 3. P2 (guard_backend applied on ambush) + P1 (bridge active=false heartbeat preserves ambush) + P1 (auto omitted) + P1 (ATTACK blocked on safe mob)
world_ents = { player, safe_beefalo, spider }
sim_t = sim_t + 0.2
native_rl.check_ambush()
assert(native_rl.active == true and native_rl.origin == "ambush")
assert(native_rl.backend == "http" and native_rl.hz == 12 and native_rl.url == "http://127.0.0.1:8775/act", "ambush must use stored guard config")
native_rl.sync({ active = false, ambush_armed = true, backend = "http", hz = 12 })
assert(native_rl.active == true, "ordinary active=false bridge heartbeat must NOT stop client-owned ambush")
sim_t = sim_t + 0.1
native_rl.tick()
assert(#http_reqs == 1 and http_reqs[1].payload == "NONE", "automatic specialist must be omitted from HTTP snapshot")
http_reqs[1].cb("{}", true, 200)
assert(#rpcs == 0, "ATTACK dispatch against policy-protected beefalo must be blocked")
native_rl.stop("test_done")

-- 4. P1 (target_lost vs targets_defeated) + P1 (bridge active=false heartbeat preserves attack job)
active_job = { id = "job-1" }
world_ents = { player, spider }
native_rl.start_for_job(active_job, spider, { backend = "lua" })
assert(native_rl.active == true and native_rl.origin == "job")
native_rl.sync({ active = false, ambush_armed = false })
assert(native_rl.active == true, "bridge active=false heartbeat must NOT cancel job-owned attack")
-- Target vanishes without dying (unreplicated) -> must fail with target_lost, NOT succeed!
GLOBAL.Ents[202] = nil
world_ents = { player }
sim_t = sim_t + 0.1
native_rl.tick()
sim_t = sim_t + 2.6
native_rl.tick()
assert(native_rl.active == false)
assert(#finished_jobs == 1 and finished_jobs[1].status == "failed" and finished_jobs[1].reason == "target_lost")

-- 5. P1 (dropped_lights tracked on INV_DROP & emitted in receipt) + P2 (snapshot isolation across steps)
native_rl.sync({ active = true, backend = "lua", activation_id = "act-lua-1" })
sim_t = sim_t + 0.1
native_rl.tick()
local pol1 = native_rl.last_rl_policy
local tel1 = native_rl.last_telemetry
-- Mutate reusable Lua runtime tables as step 2 would!
reusable_rl_pol.p_death_5s = 0.99
reusable_action.verb = 8
reusable_verb_probs[1] = 0.01
assert(pol1.p_death_5s == 0.05, "step 1 last_rl_policy must be isolated from reusable table mutation")
assert(tel1.action.verb == 0 and tel1.policy.verb_probs[1] == 0.9, "step 1 telemetry must be isolated from reusable table mutation")
native_rl.stop("threats_cleared")
assert(native_rl.last_receipt.dropped_lights and #native_rl.last_receipt.dropped_lights == 1 and native_rl.last_receipt.dropped_lights[1].target_id == "55")
local saved_seq = native_rl.last_receipt.seq
-- Stale bridge heartbeat repeating the already-completed activation_id must NOT re-arm or clobber last_receipt!
native_rl.sync({ active = true, backend = "lua", activation_id = "act-lua-1" })
assert(native_rl.active == false, "stale sync for completed activation_id must not re-arm")
assert(native_rl.last_receipt.seq == saved_seq and native_rl.last_receipt.handoff_reason == "threats_cleared", "stale sync must preserve completed receipt")

-- 6. Passive ambient wildlife (non-hostile, non-aggroed, non-designated) must NOT expose ATTACK primary_action
local gekko = mk_mob(205, "grassgekko", 3.0, false, false)
gekko._tags.hostile = false
world_ents = { player, spider, gekko }
GLOBAL.Ents[202] = spider
GLOBAL.Ents[205] = gekko
native_rl.sync({ active = true, backend = "lua", activation_id = "act-passive-1", target_ids = {} })
local snap_passive = native_rl.build_client_snapshot()
local gekko_row, spider_row = nil, nil
for _, e in ipairs(snap_passive.entities or {}) do
  if e.guid == 205 then gekko_row = e end
  if e.guid == 202 then spider_row = e end
end
assert(gekko_row and gekko_row.primary_action == nil, "passive grassgekko must not expose ATTACK")
assert(spider_row and spider_row.primary_action == "ATTACK", "hostile spider must expose ATTACK")
native_rl.sync({ active = true, backend = "lua", activation_id = "act-passive-1", target_ids = { "205" } })
local snap_desig = native_rl.build_client_snapshot()
local gekko_desig = nil
for _, e in ipairs(snap_desig.entities or {}) do if e.guid == 205 then gekko_desig = e end end
assert(gekko_desig and gekko_desig.primary_action == "ATTACK", "designated target must expose ATTACK even when passive")
native_rl.stop("test_done")

-- 7. Completed bridge activation A must stay retired across an interleaved local ambush encounter B
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-bridge-A" })
assert(native_rl.active == true and native_rl.activation_id == "act-bridge-A")
native_rl.stop("threats_cleared")
assert(native_rl.completed_bridge_receipt and native_rl.completed_bridge_receipt.activation_id == "act-bridge-A")
-- Now local ambush encounter B starts and finishes, replacing last_receipt!
native_rl.sync({ active = true, origin = "ambush", backend = "lua", activation_id = "nrl-guard-B" })
assert(native_rl.active == true and native_rl.activation_id == "nrl-guard-B")
native_rl.stop("threats_cleared")
assert(native_rl.last_receipt.activation_id == "nrl-guard-B")
local snap_after_B = native_rl.snapshot()
assert(snap_after_B.completed_bridge_receipt and snap_after_B.completed_bridge_receipt.activation_id == "act-bridge-A",
  "completed_bridge_receipt must preserve bridge activation A after local encounter B")
-- Stale bridge heartbeat repeating A with ambush_armed=true must NOT re-arm A OR undo manual revocation of B!
native_rl.sync({ active = true, origin = "ambush", backend = "lua", activation_id = "nrl-guard-B2" })
native_rl.revoke("Manual gameplay input took control")
assert(native_rl.ambush_armed == false, "manual revocation must disarm ambush_armed")
local manual_gs = native_rl.guard_stop_seq or 0
assert(manual_gs >= 1 and native_rl.guard_stop_reason == "revoked", "manual revocation must advance guard_stop_seq with revoked")
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-bridge-A", ambush_armed = true })
assert(native_rl.active == false, "stale heartbeat for bridge activation A must not re-arm after local encounter B")
assert(native_rl.ambush_armed == false, "stale heartbeat for completed activation A must not re-enable ambush_armed after manual takeover")

-- 7b. Idle passive guard (ambush_armed=true, active=false, no activation_id) revoked by manual input
-- MUST stay disarmed across unacknowledged bridge heartbeats carrying ambush_armed=true OR new active=true!
native_rl.sync({ active = false, origin = "bridge", backend = "lua", ambush_armed = true, ack_guard_stop_seq = manual_gs })
assert(native_rl.ambush_armed == true and native_rl.active == false)
native_rl.activation_id = nil
local before_idle_rev_seq = native_rl.guard_stop_seq or 0
native_rl.revoke("Manual gameplay input took control")
assert(native_rl.ambush_armed == false)
assert((native_rl.guard_stop_seq or 0) == before_idle_rev_seq + 1 and native_rl.guard_stop_reason == "revoked")
native_rl.sync({ active = false, origin = "bridge", backend = "lua", ambush_armed = true, ack_guard_stop_seq = before_idle_rev_seq })
assert(native_rl.ambush_armed == false, "unacknowledged bridge heartbeat must NOT re-arm passive guard after manual takeover")
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-unacked-after-manual", ambush_armed = true, ack_guard_stop_seq = before_idle_rev_seq })
assert(native_rl.active == false and native_rl.ambush_armed == false, "unacknowledged bridge activation must NOT start after manual takeover")

-- 8. dispatch_action must recheck passive target eligibility if target_ids changed while inference was in flight
local before_dispatched = native_rl.actions_dispatched or 0
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-dispatch-guard", target_ids = {}, ack_guard_stop_seq = native_rl.guard_stop_seq })
native_rl.dispatch_action({ dispatch = { verb = 1, action_code = "ATTACK", target_guid = 205, move_active = false } })
native_rl.dispatch_action({ dispatch = { verb = 2, action_code = "ATTACK", target_guid = 205, move_active = false } })
assert((native_rl.actions_dispatched or 0) == before_dispatched, "dispatch_action must reject stale ATTACK against undesignated passive grassgekko")
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-dispatch-guard", target_ids = { "205" } })
native_rl.dispatch_action({ dispatch = { verb = 1, action_code = "ATTACK", target_guid = 205, move_active = false } })
assert((native_rl.actions_dispatched or 0) == before_dispatched + 1, "dispatch_action must allow ATTACK once grassgekko is designated")

-- 9. Explicit mob_policy "hostile" override (with target-over-prefab precedence) exposes ATTACK and dispatches RPC
mob_policy = { prefabs = { grassgekko = "safe" }, targets = { ["205"] = "hostile" } }
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-policy-hostile", target_ids = {} })
local snap_pol_hostile = native_rl.build_client_snapshot()
local gekko_pol = nil
for _, e in ipairs(snap_pol_hostile.entities or {}) do if e.guid == 205 then gekko_pol = e end end
assert(gekko_pol and gekko_pol.is_hostile == true and gekko_pol.primary_action == "ATTACK",
  "target-level hostile mob_policy must override prefab safe and expose ATTACK")
local before_pol_disp = native_rl.actions_dispatched or 0
native_rl.dispatch_action({ dispatch = { verb = 1, action_code = "ATTACK", target_guid = 205, move_active = false } })
assert((native_rl.actions_dispatched or 0) == before_pol_disp + 1,
  "dispatch_action must allow ATTACK for entity marked hostile by mob_policy")
mob_policy = { prefabs = { beefalo = "safe" }, targets = {} }
native_rl.stop("test_done")

-- 10. fail_activation_init MUST emit zeroed receipt (never inheriting kills/steps/dropped_lights from prior encounter!)
spider._tags.isdead = true
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-prior-win", target_ids = { "202" } })
sim_t = sim_t + 0.1
native_rl.tick()
native_rl.stop("targets_defeated")
assert(native_rl.last_receipt.targets_defeated == 1 and native_rl.last_receipt.steps >= 1, "prior encounter should record its own kill and steps")
lua_engine_fail = true
native_rl.lua_engine = nil
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-init-fail-isolated", target_ids = { "202" } })
lua_engine_fail = false
assert(native_rl.completed_bridge_receipt and native_rl.completed_bridge_receipt.activation_id == "act-init-fail-isolated")
assert(native_rl.completed_bridge_receipt.handoff_reason == "init_failed")
assert(native_rl.completed_bridge_receipt.steps == 0 and native_rl.completed_bridge_receipt.targets_defeated == 0,
  "init_failed receipt must NOT inherit prior encounter steps or kills")
assert(#(native_rl.completed_bridge_receipt.targets_confirmed_dead or {}) == 0 and #(native_rl.completed_bridge_receipt.dropped_lights or {}) == 0,
  "init_failed receipt must have empty confirmed_dead and dropped_lights")

-- 11. stop_native_rl normalizes control.lua death reason ("Player has no health") -> "player_dead"
native_rl.sync({ active = true, origin = "bridge", backend = "lua", activation_id = "act-ctrl-death", target_ids = { "202" } })
native_rl.stop("Player has no health")
assert(native_rl.last_receipt and native_rl.last_receipt.handoff_reason == "player_dead",
  "stop_native_rl must normalize 'Player has no health' to 'player_dead'")
spider._tags.isdead = false
return "OK"
`;
    const rc = lauxlib.luaL_dostring(L, to_luastring(script));
    assert.equal(rc, lua.LUA_OK, rc === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(L, -1)));
  } finally {
    lua.lua_close(L);
  }
});

test('GameBridge retires bridge activation A via completed_bridge_receipt and preserves its dropped lights even after local encounter B replaces last_receipt', async () => {
  let now = 1000;
  const bridge = new GameBridge({ clock: () => now });
  const baseObs = (extra = {}) => ({
    lifecycle: 'in_game',
    world: { id: 'w-r2', shard: 'surface', day: 1, phase: 'day', isday: true },
    player: {
      prefab: 'wilson', x: 0, z: 0, facing: 0,
      health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
      controls_enabled: true, movement_prediction: false, in_light: true, light: 1.0,
    },
    inventory: {
      equipped: {},
      items: [
        { item_id: '50', prefab: 'torch', finiteuses: 1, location: 'inventory' },
        { item_id: '51', prefab: 'axe', finiteuses: 1, location: 'inventory' },
        { item_id: '52', prefab: 'cutgrass', count: 4, location: 'inventory' },
        { item_id: '53', prefab: 'twigs', count: 4, location: 'inventory' },
      ],
      counts: { torch: 1, axe: 1, cutgrass: 4, twigs: 4 },
      free_slots: 11,
    },
    targets: [
      { target_id: '301', prefab: 'evergreen', action: 'CHOP', product: 'log', x: 5, z: 0, distance: 5, approach: { reachable: true } },
    ],
    threats: [], mobs: [], structures: [], lights: [],
    exploration_points: [{ x: 10, z: 0, passable: true }],
    map_samples: [{ x: 0, z: 0, passable: true }, { x: 10, z: 0, passable: true }],
    ...extra,
  });
  bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const task = bridge.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(task.status, 'running');
  const armed = bridge.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, _allowActiveTask: true });
  assert.equal(armed.active, true);
  const actA = armed.activation_id;

  // Bridge outage: A drops lantern 77 and completes locally (seq 1), then ambush B overwrites last_receipt (seq 2).
  now += 200;
  bridge.exchange({
    session: 's1',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        last_receipt: { seq: 2, activation_id: 'nrl-guard-B', handoff_reason: 'threats_cleared', dropped_lights: [] },
        completed_bridge_receipt: {
          seq: 1,
          activation_id: actA,
          handoff_reason: 'targets_defeated',
          dropped_lights: [{ target_id: '77', prefab: 'lantern', x: 12.5, z: -4.25 }],
        },
      },
    }),
  });
  assert.equal(bridge.nativeRlMode.active, false, 'bridge must disarm activation A via completed_bridge_receipt');
  assert.equal(bridge.nativeRlMode.activation_id, null, 'bridge must clear retired activation_id A');
  assert.equal(bridge.tasks.active.memory.placed_lights.length, 1, 'bridge must retain dropped lantern from recovered activation A');
  assert.equal(bridge.tasks.active.memory.placed_lights[0].target_id, '77');
  bridge.tasks.finish(bridge.tasks.active, 'cancelled', 'cleanup');

  // Revocation recovery across an outage + subsequent local HUD encounter B (which clears revoked_activation_id):
  // Bridge MUST clear ambush_armed and cancel the active task so manual takeover is preserved!
  const bridge2 = new GameBridge({ clock: () => now });
  bridge2.exchange({ session: 's2', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const task2 = bridge2.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(task2.status, 'running');
  const armed2 = bridge2.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  assert.equal(armed2.active, true);
  assert.equal(bridge2.nativeRlMode.ambush_armed, true);
  const actRevoked = armed2.activation_id;

  now += 200;
  bridge2.exchange({
    session: 's2',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        revoked_activation_id: null,
        last_receipt: { seq: 4, activation_id: 'nrl-hud-B', handoff_reason: 'threats_cleared', dropped_lights: [] },
        completed_bridge_receipt: {
          seq: 3,
          activation_id: actRevoked,
          handoff_reason: 'revoked',
          dropped_lights: [],
        },
      },
    }),
  });
  assert.equal(bridge2.nativeRlMode.active, false, 'bridge must disarm revoked activation A via completed_bridge_receipt');
  assert.equal(bridge2.nativeRlMode.ambush_armed, false, 'recovering revoked activation A must clear ambush_armed to preserve manual takeover');
  assert.equal(bridge2.tasks.active, null, 'recovering revoked activation A must cancel active survival task');

  // init_failed recovery across an outage + subsequent local encounter B (which clears revoked_activation_id):
  // Bridge MUST fail the owning task (fatal), clear ambush_armed, and NOT issue follow-up commands!
  const bridge3 = new GameBridge({ clock: () => now });
  bridge3.exchange({ session: 's3', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const task3 = bridge3.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(task3.status, 'running');
  const armed3 = bridge3.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  const actFailed = armed3.activation_id;

  now += 200;
  const res3 = bridge3.exchange({
    session: 's3',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        revoked_activation_id: null,
        last_receipt: { seq: 6, activation_id: 'cm-boss-B', handoff_reason: 'threats_cleared', dropped_lights: [] },
        completed_bridge_receipt: {
          seq: 5,
          activation_id: actFailed,
          handoff_reason: 'init_failed',
          last_error: 'lua backend unavailable',
          dropped_lights: [],
        },
      },
    }),
  });
  assert.equal(bridge3.nativeRlMode.active, false, 'bridge must disarm init_failed activation A');
  assert.equal(bridge3.nativeRlMode.ambush_armed, false, 'recovering init_failed activation A must clear ambush_armed');
  assert.equal(bridge3.tasks.status(task3.id).status, 'failed', 'recovering init_failed activation A must fail the owning task');
  assert.equal(bridge3.tasks.status(task3.id).failure_kind, 'fatal');
  assert.match(bridge3.tasks.status(task3.id).reason, /lua backend unavailable/);
  assert.equal(bridge3.active, null, 'recovering init_failed activation A must cancel queued/running child action');
  assert.equal(res3.command, null, 'failed task must not emit follow-up commands on recovery tick');

  // Guard init_failed while task has an active child equip command:
  // bridge MUST fail task, cancel this.active, and emit a scoped stop (never continuing equip)!
  const bridge3b = new GameBridge({ clock: () => now });
  bridge3b.exchange({ session: 's3b', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const task3b = bridge3b.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  now += 200;
  const res3bStep = bridge3b.exchange({ session: 's3b', seq: 2, lifecycle: 'in_game', observation: baseObs(), results: [] });
  assert.ok(bridge3b.active && res3bStep.command?.verb === 'equip', 'gather task should dispatch child equip on seq 2');
  const childId = bridge3b.active.id;
  now += 200;
  const res3b = bridge3b.exchange({
    session: 's3b',
    seq: 3,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        revoked_activation_id: null,
        last_receipt: { seq: 10, activation_id: 'nrl-guard-1', handoff_reason: 'init_failed', last_error: 'guard init boom' },
      },
    }),
  });
  assert.equal(bridge3b.tasks.status(task3b.id).status, 'failed');
  assert.equal(bridge3b.actions.get(childId).status, 'failed');
  assert.equal(bridge3b.active?.verb, 'stop', 'running child equip must be replaced by an owner-scoped stop command');
  assert.equal(bridge3b.active?.args?.action_id, undefined, 'fatal guard failure stop must release owner (not action-scoped owner_retained)');
  assert.equal(bridge3b.active?.owner_id, task3b.id);
  assert.equal(res3b.command?.verb, 'stop', 'running child equip must be stopped on client after guard init_failed');

  // Live trial runner receipt matching must end immediately on completed_bridge_receipt even if
  // a subsequent encounter B is active or later died (never attributing B's death to revoked A!).
  const { matchActivationReceipt } = await import('../scripts/native-rl-trial.mjs');
  const matched = matchActivationReceipt({
    last_receipt: { seq: 2, activation_id: 'nrl-guard-B', handoff_reason: 'threats_cleared', steps: 5 },
    completed_bridge_receipt: { seq: 1, activation_id: 'act-trial-A', handoff_reason: 'targets_defeated', steps: 42 },
  }, 'act-trial-A');
  assert.equal(matched?.activation_id, 'act-trial-A');
  assert.equal(matched?.steps, 42);

  let trialPollN = 0;
  const agTrialScenario = resolveScenarios('ancient_guardian')[0];
  const trialOutDir = await mkdtemp(join(tmpdir(), 'dst-nrl-trial-revoked-'));
  try {
    const trialRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          trialPollN += 1;
          if (trialPollN === 1) {
            return {
              connected: true, session: 's-trial-rev', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-rev', lifecycle: 'ghost',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 0, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
              targets: [],
              native_rl: {
                active: true,
                activation_id: 'nrl-guard-B',
                last_receipt: { seq: 2, activation_id: 'nrl-guard-B', handoff_reason: 'player_died', steps: 5 },
                completed_bridge_receipt: { seq: 1, activation_id: 'act-trial-rev', handoff_reason: 'revoked', steps: 17 },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-trial-rev' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'rev',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(trialRes.outcome, 'revoked', 'revoked activation A must NOT be attributed to subsequent encounter B death');
    assert.equal(trialRes.receipt_matched, true);
    assert.equal(trialRes.steps, 17);

    // player_dead receipt MUST classify as 'death' even if the target also died simultaneously!
    let deadPollN = 0;
    const deadBothRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          deadPollN += 1;
          if (deadPollN === 1) {
            return {
              connected: true, session: 's-trial-dead', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-dead', lifecycle: 'ghost',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 0, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-dead-both', handoff_reason: 'player_dead',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 30,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-dead-both' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'dead-both',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(deadBothRes.outcome, 'death', 'player_dead receipt must classify as death even when target also died');

    // lag_compensation_not_confirmed_off receipt MUST classify as abort even if target died!
    let lagPollN = 0;
    const lagRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          lagPollN += 1;
          if (lagPollN === 1) {
            return {
              connected: true, session: 's-trial-lag', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-lag', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-lag-abort', handoff_reason: 'lag_compensation_not_confirmed_off',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 12,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-lag-abort' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'lag-abort',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(lagRes.outcome, 'aborted_lag_compensation_not_off', 'lag_compensation_not_confirmed_off receipt must override kill counts');

    // Delayed player_dead receipt arriving on the post-disarm poll MUST override a provisional 'victory'!
    let delayedPollN = 0;
    const delayedDeathRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          delayedPollN += 1;
          if (delayedPollN === 1) {
            return {
              connected: true, session: 's-trial-delayed', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          if (delayedPollN === 2) {
            // Target dies first before the next heartbeat delivers player_dead receipt!
            return {
              connected: true, session: 's-trial-delayed', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 5, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
                targets: [],
                native_rl: { active: true, activation_id: 'act-delayed-death' },
              },
            };
          }
          // Post-disarm receipt poll delivers the activation-matched player_dead receipt!
          return {
            connected: true, session: 's-trial-delayed', lifecycle: 'ghost',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 0, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: { seq: 1, activation_id: 'act-delayed-death', handoff_reason: 'player_dead', steps: 40 },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-delayed-death' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'delayed-death',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(delayedDeathRes.outcome, 'death', 'delayed player_dead receipt on post-disarm poll must override provisional victory');
    assert.equal(delayedDeathRes.receipt_matched, true);

    // Timeout receipt containing confirmed kills of all tracked targets (while Wilson lives) MUST score 'victory'!
    let toWinPollN = 0;
    const toWinRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          toWinPollN += 1;
          if (toWinPollN === 1) {
            return {
              connected: true, session: 's-trial-towin', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-towin', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 120, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-timeout-win', handoff_reason: 'timeout',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 120,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-timeout-win' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'timeout-win',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(toWinRes.outcome, 'victory', 'timeout receipt with all tracked targets confirmed dead must score victory');

    // Delayed timeout receipt confirming all tracked targets dead arriving on post-disarm poll after a
    // provisional ghost (from subsequent encounter B) MUST classify as 'victory', matching the polling loop!
    let delayedWinPollN = 0;
    const delayedWinRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          delayedWinPollN += 1;
          if (delayedWinPollN === 1) {
            return {
              connected: true, session: 's-trial-delwin', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          if (delayedWinPollN === 2) {
            // Provisional ghost arrives before activation A's completed_bridge_receipt is surfaced.
            return {
              connected: true, session: 's-trial-delwin', lifecycle: 'ghost',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 0, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
                targets: [],
                native_rl: { active: false },
              },
            };
          }
          // Post-disarm poll delivers activation A's timeout receipt confirming all tracked targets dead!
          return {
            connected: true, session: 's-trial-delwin', lifecycle: 'ghost',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 0, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                completed_bridge_receipt: {
                  seq: 1, activation_id: 'act-delayed-win', handoff_reason: 'timeout',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 90,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-delayed-win' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'delayed-win',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(delayedWinRes.outcome, 'victory', 'delayed timeout receipt with confirmed target kills must classify identically to polling loop');
    assert.equal(delayedWinRes.receipt_matched, true);

    // Observed Lag Compensation ON abort MUST NOT be upgraded to 'victory' by a late disarmed_by_bridge receipt with kills!
    let lagDelayedPollN = 0;
    const lagDelayedRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          lagDelayedPollN += 1;
          if (lagDelayedPollN === 1) {
            return {
              connected: true, session: 's-trial-lagdel', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          if (lagDelayedPollN === 2) {
            // Movement prediction enabled mid-trial -> polling loop aborts!
            return {
              connected: true, session: 's-trial-lagdel', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
                native_rl: { active: true, activation_id: 'act-lag-delayed' },
              },
            };
          }
          // Post-disarm receipt reports disarmed_by_bridge + dead target: MUST keep lag-comp abort!
          return {
            connected: true, session: 's-trial-lagdel', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-lag-delayed', handoff_reason: 'disarmed_by_bridge',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 15,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-lag-delayed' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'lag-delayed',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(lagDelayedRes.outcome, 'aborted_lag_compensation_not_off', 'late disarmed_by_bridge receipt with kills must not override lag-comp abort');
    assert.equal(lagDelayedRes.receipt_matched, true);

    // First-poll disarmed_by_bridge receipt arriving alongside movement_prediction: true + kills MUST still abort!
    let lagFirstPollN = 0;
    const lagFirstPollRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          lagFirstPollN += 1;
          if (lagFirstPollN === 1) {
            return {
              connected: true, session: 's-trial-lag1', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          // Bridge already saw movement_prediction: true and disarmed before trial's first poll!
          return {
            connected: true, session: 's-trial-lag1', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                completed_bridge_receipt: {
                  seq: 1, activation_id: 'act-lag-first-poll', handoff_reason: 'disarmed_by_bridge',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 9,
                },
                last_receipt: {
                  seq: 1, activation_id: 'act-lag-first-poll', handoff_reason: 'disarmed_by_bridge',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 9,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-lag-first-poll' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'lag-first-poll',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(lagFirstPollRes.outcome, 'aborted_lag_compensation_not_off', 'first-poll disarmed_by_bridge + movement_prediction:true must abort instead of scoring victory');
    assert.equal(lagFirstPollRes.receipt_matched, true);

    // Completed bridge activation A (targets_defeated) MUST NOT be poisoned by a later unrelated encounter B turning on Lag Comp!
    let supersededLagPollN = 0;
    const supersededLagRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          supersededLagPollN += 1;
          if (supersededLagPollN === 1) {
            return {
              connected: true, session: 's-trial-lag-sup', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-lag-sup', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: false,
                completed_bridge_receipt: {
                  seq: 1, activation_id: 'act-A-clean-win', handoff_reason: 'targets_defeated',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 31,
                },
                last_receipt: {
                  seq: 2, activation_id: 'act-B-later', handoff_reason: 'lag_compensation_not_confirmed_off',
                  steps: 2,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-A-clean-win' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'lag-superseded',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(supersededLagRes.outcome, 'victory', 'older completed_bridge_receipt A must not be poisoned by later encounter B lag-comp state');

    // Completed activation A (timeout receipt confirming all targets dead) while a NEWER activation B
    // is currently active (with no receipt of its own yet!) and has movement_prediction: true:
    // B's live movement_prediction MUST NOT poison A's confirmed victory!
    let activeSupersededPollN = 0;
    const activeSupersededRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          activeSupersededPollN += 1;
          if (activeSupersededPollN === 1) {
            return {
              connected: true, session: 's-trial-lag-act-sup', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-lag-act-sup', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: true }],
              targets: [],
              native_rl: {
                active: true,
                activation_id: 'act-B-currently-running',
                completed_bridge_receipt: {
                  seq: 1, activation_id: 'act-A-timeout-win', handoff_reason: 'timeout',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 45,
                },
                last_receipt: {
                  seq: 1, activation_id: 'act-A-timeout-win', handoff_reason: 'timeout',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['777'],
                  steps: 45,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-A-timeout-win' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'lag-active-superseded',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(activeSupersededRes.outcome, 'victory', 'newer active encounter B with movement_prediction:true must not poison completed A timeout-win receipt');

    // Init-time lag-comp rejection (init_failed arriving while movement_prediction: true) MUST classify as aborted_lag_compensation_not_off!
    let initLagPollN = 0;
    const initLagRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          initLagPollN += 1;
          if (initLagPollN === 1) {
            return {
              connected: true, session: 's-trial-init-lag', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-init-lag', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: true, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-init-lag', handoff_reason: 'init_failed',
                  last_error: 'native_rl requires confirmed Lag Compensation OFF',
                  steps: 0,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-init-lag' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'init-lag',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(initLagRes.outcome, 'aborted_lag_compensation_not_off', 'init_failed alongside movement_prediction:true must classify as aborted_lag_compensation_not_off');

    // Unrelated target ID 888 killed while originally tracked Guardian ID 777 is still alive MUST NOT score victory!
    let wrongIdPollN = 0;
    const wrongIdRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          wrongIdPollN += 1;
          if (wrongIdPollN === 1) {
            return {
              connected: true, session: 's-trial-wrongid', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-wrongid', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-wrong-id', handoff_reason: 'timeout',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['888'],
                  steps: 20,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-wrong-id' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'wrong-id',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(wrongIdRes.outcome, 'timeout', 'killing unrelated target ID 888 must not score victory for tracked ID 777');

    // Even a targets_defeated receipt confirming only unrelated ID 888 MUST NOT score victory!
    let wrongDefeatedN = 0;
    const wrongDefeatedRes = await executeLiveTrialCase({
      callTool: async (name, args) => {
        if (name === 'dst_observe') {
          wrongDefeatedN += 1;
          if (wrongDefeatedN === 1) {
            return {
              connected: true, session: 's-trial-wrongdef', lifecycle: 'in_game',
              observation: {
                world: { shard: 'caves', id: 'c-1' },
                player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
                mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
                targets: [],
              },
            };
          }
          return {
            connected: true, session: 's-trial-wrongdef', lifecycle: 'in_game',
            observation: {
              world: { shard: 'caves', id: 'c-1' },
              player: { x: 0, z: 0, movement_prediction: false, health: { current: 150, max: 150 } },
              mobs: [{ prefab: 'minotaur', target_id: '777', dead: false }],
              targets: [],
              native_rl: {
                active: false,
                last_receipt: {
                  seq: 1, activation_id: 'act-wrong-def', handoff_reason: 'targets_defeated',
                  targets_total: 1, targets_defeated: 1, targets_alive: 0, targets_confirmed_dead: ['888'],
                  steps: 15,
                },
              },
            },
          };
        }
        if (name === 'dst_native_rl_mode' && args.active) return { active: true, activation_id: 'act-wrong-def' };
        return { ok: true };
      },
      scenario: agTrialScenario,
      policyBase: 'http://127.0.0.1:8771',
      policyPort: 8771,
      hz: 10,
      timeoutSec: 10,
      outDir: trialOutDir,
      stamp: 'wrong-defeated',
      pollIntervalMs: 1,
      resetPolicy: async () => {},
    });
    assert.equal(wrongDefeatedRes.outcome, 'unconfirmed_targets', 'targets_defeated for unrelated ID 888 must not score victory for tracked ID 777');
  } finally {
    await rm(trialOutDir, { recursive: true, force: true });
  }

  // Completed bridge activation A recovered on a ghost heartbeat (after subsequent encounter B killed Wilson):
  // Bridge must complete A's inline decision as succeeded WITH A's receipt AND still disarm ambush_armed/control!
  const completedDecisions = [];
  const bridgeGhost = new GameBridge({ clock: () => now });
  const origComplete = bridgeGhost.decisions.completeInline.bind(bridgeGhost.decisions);
  bridgeGhost.decisions.completeInline = (refType, refId, payload) => {
    completedDecisions.push({ refType, refId, payload });
    return origComplete(refType, refId, payload);
  };
  bridgeGhost.exchange({ session: 's-ghost', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const armedGhost = bridgeGhost.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true });
  now += 200;
  bridgeGhost.exchange({
    session: 's-ghost',
    seq: 2,
    lifecycle: 'ghost',
    results: [],
    observation: baseObs({
      lifecycle: 'ghost',
      player: {
        prefab: 'wilson', x: 0, z: 0, facing: 0,
        health: { current: 0, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
        controls_enabled: true, movement_prediction: false, in_light: true, light: 1.0,
      },
      native_rl: {
        active: false,
        last_receipt: { seq: 2, activation_id: 'nrl-guard-B', handoff_reason: 'player_dead', steps: 5 },
        completed_bridge_receipt: { seq: 1, activation_id: armedGhost.activation_id, handoff_reason: 'targets_defeated', steps: 22 },
      },
    }),
  });
  assert.equal(bridgeGhost.nativeRlMode.active, false);
  assert.equal(bridgeGhost.nativeRlMode.ambush_armed, false, 'ghost heartbeat must still disarm ambush_armed');
  const recA = completedDecisions.find(d => d.refType === 'native_rl' && d.refId === armedGhost.activation_id);
  assert.ok(recA, 'activation A inline decision must be completed on ghost recovery');
  assert.equal(recA.payload.status, 'succeeded', 'completed activation A must keep succeeded status even when encounter B later died');
  assert.equal(recA.payload.receipt?.activation_id, armedGhost.activation_id);
  assert.equal(recA.payload.receipt?.steps, 22);

  // Explicit dst_stop queued during active RL must NOT be cancelled when RL revokes on the next heartbeat!
  const bridgeStop = new GameBridge({ clock: () => now });
  bridgeStop.exchange({
    session: 's-stop', seq: 1, lifecycle: 'in_game', results: [],
    observation: baseObs({ native_rl: { active: true, activation_id: 'nrl-guard-live' } }),
  });
  const stopJob = bridgeStop.command('stop', { expected_session: 's-stop' });
  now += 100;
  const stopRes = bridgeStop.exchange({
    session: 's-stop', seq: 2, lifecycle: 'in_game', results: [],
    observation: baseObs({
      native_rl: { active: false, revoked_activation_id: 'nrl-guard-live', revoked_reason: 'Manual takeover' },
    }),
  });
  assert.equal(bridgeStop.actions.get(stopJob.id).status, 'running', 'explicit dst_stop must not be cancelled by RL revocation');
  assert.equal(stopRes.command?.verb, 'stop');

  // Terminal child result delivered in the same heartbeat as guard init_failed must keep its succeeded status!
  const bridgeTerm = new GameBridge({ clock: () => now });
  bridgeTerm.exchange({ session: 's-term', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskTerm = bridgeTerm.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  now += 100;
  const stepTerm = bridgeTerm.exchange({ session: 's-term', seq: 2, lifecycle: 'in_game', observation: baseObs(), results: [] });
  assert.equal(stepTerm.command?.verb, 'equip');
  const eqId = stepTerm.command.id;
  now += 100;
  const resTerm = bridgeTerm.exchange({
    session: 's-term',
    seq: 3,
    lifecycle: 'in_game',
    results: [{ id: eqId, status: 'succeeded', result: { equipped: true } }],
    observation: baseObs({
      native_rl: {
        active: false,
        last_receipt: { seq: 11, activation_id: 'nrl-guard-term', handoff_reason: 'init_failed', last_error: 'guard boom' },
      },
    }),
  });
  assert.equal(bridgeTerm.actions.get(eqId).status, 'succeeded', 'delivered terminal equip result must remain succeeded');
  assert.deepEqual(bridgeTerm.actions.get(eqId).result, { equipped: true });
  assert.equal(bridgeTerm.tasks.status(taskTerm.id).status, 'failed');
  assert.equal(resTerm.command, null, 'already-completed equip must not trigger a bogus stop command');

  // Completed cave move_to delivered alongside guard init_failed MUST preserve its succeeded result
  // WITHOUT restoring guardOwner / keep_defense on the failed task!
  const bridgeCaveWalk = new GameBridge({ clock: () => now });
  const caveObs = (extra = {}) => baseObs({
    world: { id: 'c-walk-1', shard: 'caves', day: 2, phase: 'day', isday: true },
    inventory: {
      equipped: { hands: { item_id: '50', prefab: 'lantern', fuel: 0.9, location: 'equipped' } },
      items: [
        { item_id: '51', prefab: 'axe', finiteuses: 1, location: 'inventory' },
        { item_id: '52', prefab: 'cutgrass', count: 4, location: 'inventory' },
        { item_id: '53', prefab: 'twigs', count: 4, location: 'inventory' },
        { item_id: '54', prefab: 'torch', finiteuses: 1, location: 'inventory' },
      ],
      counts: { lantern: 1, torch: 1, axe: 1, cutgrass: 4, twigs: 4 },
      free_slots: 11,
    },
    targets: [],
    ...extra,
  });
  bridgeCaveWalk.exchange({ session: 's-cwalk', seq: 1, lifecycle: 'in_game', observation: caveObs(), results: [] });
  const taskCW = bridgeCaveWalk.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const moveJob = bridgeCaveWalk.command('move_to', { x: 10, z: 0 }, { taskId: taskCW.id });
  bridgeCaveWalk.tasks.active.child = moveJob.id;
  now += 100;
  bridgeCaveWalk.exchange({ session: 's-cwalk', seq: 2, lifecycle: 'in_game', observation: caveObs(), results: [] });
  now += 100;
  const cwRes = bridgeCaveWalk.exchange({
    session: 's-cwalk',
    seq: 3,
    lifecycle: 'in_game',
    results: [{ id: moveJob.id, status: 'succeeded', result: { arrived: true } }],
    observation: caveObs({
      native_rl: {
        active: false,
        last_receipt: { seq: 12, activation_id: 'nrl-guard-cw', handoff_reason: 'init_failed', last_error: 'cave guard boom' },
      },
    }),
  });
  assert.equal(bridgeCaveWalk.actions.get(moveJob.id).status, 'succeeded', 'delivered cave walk result must stay succeeded');
  assert.equal(bridgeCaveWalk.tasks.status(taskCW.id).status, 'failed');
  assert.equal(bridgeCaveWalk.guardOwner, null, 'completed cave walk on revoked/failed heartbeat must NOT restore guardOwner');
  assert.equal(cwRes.control?.keep_defense, false, 'failed task must NOT keep defense armed via restored guardOwner');

  // Guard init_failed combined with survivor death (ghost / 0 HP) MUST classify the owning survival task
  // as failure_kind='death' (never masking death as 'fatal') while preserving the guard's init_failed receipt!
  const bridgeGuardDeath = new GameBridge({ clock: () => now });
  bridgeGuardDeath.exchange({ session: 's-gd', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskGD = bridgeGuardDeath.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  now += 200;
  bridgeGuardDeath.exchange({
    session: 's-gd',
    seq: 2,
    lifecycle: 'ghost',
    results: [],
    observation: baseObs({
      lifecycle: 'ghost',
      player: {
        prefab: 'wilson', x: 0, z: 0, facing: 0,
        health: { current: 0, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
        controls_enabled: true, movement_prediction: false, in_light: true, light: 1.0,
      },
      local_control: { revoked_owner_id: taskGD.id, revoked_status: 'failed', revoked_reason: 'Player has no health' },
      native_rl: {
        active: false,
        last_receipt: { seq: 15, activation_id: 'nrl-guard-gd', handoff_reason: 'init_failed', last_error: 'guard init failed' },
      },
    }),
  });
  assert.equal(bridgeGuardDeath.tasks.status(taskGD.id).status, 'failed');
  assert.equal(bridgeGuardDeath.tasks.status(taskGD.id).failure_kind, 'death', 'survivor death alongside guard init_failed must classify task as death');
  assert.equal(bridgeGuardDeath.lastNativeRlReceipt?.handoff_reason, 'init_failed', 'guard failure receipt must still be preserved');

  // Revoked bridge activation A followed by an UNRELATED HUD activation B that failed init:
  // Bridge must NOT misattribute B's revoked_status="failed" to A's cancelled task!
  const bridge4 = new GameBridge({ clock: () => now });
  bridge4.exchange({ session: 's4', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const task4 = bridge4.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const armed4 = bridge4.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  bridge4.exchange({
    session: 's4',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        revoked_activation_id: 'nrl-hud-B',
        revoked_status: 'failed',
        revoked_reason: 'HUD backend weights missing',
        last_receipt: { seq: 8, activation_id: 'nrl-hud-B', handoff_reason: 'init_failed', last_error: 'HUD backend weights missing' },
        completed_bridge_receipt: {
          seq: 7,
          activation_id: armed4.activation_id,
          handoff_reason: 'revoked',
          dropped_lights: [],
        },
      },
    }),
  });
  assert.equal(bridge4.nativeRlMode.active, false);
  assert.equal(bridge4.nativeRlMode.ambush_armed, false);
  assert.equal(bridge4.tasks.status(task4.id).status, 'cancelled', 'revoked bridge activation A must cancel task even if unrelated HUD activation B later failed');
  assert.equal(bridge4.tasks.status(task4.id).failure_kind, null);
  assert.doesNotMatch(bridge4.tasks.status(task4.id).reason, /HUD backend weights missing/);

  // Disconnect / failed observation without player telemetry MUST disarm with lifecycle_or_observation_changed,
  // NOT lag_compensation_not_confirmed_off!
  const disconnectDecisions = [];
  const bridgeDisc = new GameBridge({ clock: () => now });
  const origDiscComplete = bridgeDisc.decisions.completeInline.bind(bridgeDisc.decisions);
  bridgeDisc.decisions.completeInline = (refType, refId, payload) => {
    disconnectDecisions.push({ refType, refId, payload });
    return origDiscComplete(refType, refId, payload);
  };
  bridgeDisc.exchange({ session: 's-disc', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const armedDisc = bridgeDisc.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true });
  now += 200;
  bridgeDisc.exchange({
    session: 's-disc',
    seq: 2,
    lifecycle: 'frontend',
    results: [],
    observation: { lifecycle: 'frontend', observation_failed: false },
  });
  assert.equal(bridgeDisc.nativeRlMode.active, false);
  assert.equal(bridgeDisc.nativeRlMode.ambush_armed, false);
  const discRec = disconnectDecisions.find(d => d.refType === 'native_rl' && d.refId === armedDisc.activation_id);
  assert.ok(discRec, 'disconnect must complete inline native_rl decision');
  assert.equal(discRec.payload.error, 'lifecycle_or_observation_changed', 'disconnect without player telemetry must NOT misreport lag_compensation_not_confirmed_off');

  // Observed Lag Compensation ON one heartbeat BEFORE Lua emits lag_compensation_not_confirmed_off:
  // Bridge MUST immediately disarm active + ambush_armed, fail the active task, and NOT dispatch equip!
  const bridgeLagRace = new GameBridge({ clock: () => now });
  bridgeLagRace.exchange({ session: 's-lagrace', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskLagRace = bridgeLagRace.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const armedLagRace = bridgeLagRace.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  const lagRaceRes = bridgeLagRace.exchange({
    session: 's-lagrace',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      player: {
        prefab: 'wilson', x: 0, z: 0, facing: 0,
        health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
        controls_enabled: true, movement_prediction: true, in_light: true, light: 1.0,
      },
      native_rl: { active: true, activation_id: armedLagRace.activation_id },
    }),
  });
  assert.equal(bridgeLagRace.nativeRlMode.active, false, 'observed Lag Comp ON must disarm active immediately');
  assert.equal(bridgeLagRace.nativeRlMode.ambush_armed, false, 'observed Lag Comp ON must clear ambush_armed immediately');
  assert.equal(bridgeLagRace.tasks.status(taskLagRace.id).status, 'failed', 'observed Lag Comp ON must fail owning task immediately');
  assert.notEqual(lagRaceRes.command?.verb, 'equip', 'failed task must NOT dispatch equip after Lag Comp turns ON');

  // Bridge activation A manually revoked during a transport gap, followed by an unrelated HUD
  // encounter B encountering movement_prediction: true:
  // Bridge MUST preserve A's manual-takeover 'cancelled' task outcome (not 'failed'/'fatal')
  // while STILL clearing ambush_armed and disarming unsafe control!
  const bridgeRevHudLag = new GameBridge({ clock: () => now });
  bridgeRevHudLag.exchange({ session: 's-rev-hudlag', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskRevHudLag = bridgeRevHudLag.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const armedRevHudLag = bridgeRevHudLag.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  bridgeRevHudLag.exchange({
    session: 's-rev-hudlag',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      player: {
        prefab: 'wilson', x: 0, z: 0, facing: 0,
        health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
        controls_enabled: true, movement_prediction: true, in_light: true, light: 1.0,
      },
      native_rl: {
        active: false,
        revoked_activation_id: 'cm-hud-B',
        revoked_status: 'failed',
        revoked_reason: 'native_rl requires confirmed Lag Compensation OFF',
        last_receipt: {
          seq: 2, activation_id: 'cm-hud-B', handoff_reason: 'lag_compensation_not_confirmed_off',
          last_error: 'native_rl requires confirmed Lag Compensation OFF', steps: 0,
        },
        completed_bridge_receipt: {
          seq: 1, activation_id: armedRevHudLag.activation_id, handoff_reason: 'revoked', steps: 11,
        },
      },
    }),
  });
  assert.equal(bridgeRevHudLag.nativeRlMode.active, false);
  assert.equal(bridgeRevHudLag.nativeRlMode.ambush_armed, false, 'unsafe ambush_armed must still be cleared');
  assert.equal(bridgeRevHudLag.tasks.status(taskRevHudLag.id).status, 'cancelled', 'manually revoked bridge activation A must keep cancelled outcome even if later HUD B hit Lag Comp ON');
  assert.equal(bridgeRevHudLag.tasks.status(taskRevHudLag.id).failure_kind, null);

  // Successful bridge receipt (threats_cleared) arriving alongside movement_prediction: true:
  // Bridge MUST preserve the combat receipt as 'succeeded' AND STILL fail/stop the owning
  // survival task (and NOT dispatch equip) so automation never continues with Lag Comp ON!
  const clearedLagDecisions = [];
  const bridgeClearLag = new GameBridge({ clock: () => now });
  const origClearComplete = bridgeClearLag.decisions.completeInline.bind(bridgeClearLag.decisions);
  bridgeClearLag.decisions.completeInline = (refType, refId, payload) => {
    clearedLagDecisions.push({ refType, refId, payload });
    return origClearComplete(refType, refId, payload);
  };
  bridgeClearLag.exchange({ session: 's-clear-lag', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskClearLag = bridgeClearLag.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const armedClearLag = bridgeClearLag.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  const clearLagRes = bridgeClearLag.exchange({
    session: 's-clear-lag',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      player: {
        prefab: 'wilson', x: 0, z: 0, facing: 0,
        health: { current: 150, max: 150 }, hunger: { current: 140, max: 150 }, sanity: { current: 190, max: 200 },
        controls_enabled: true, movement_prediction: true, in_light: true, light: 1.0,
      },
      native_rl: {
        active: false,
        last_receipt: { seq: 1, activation_id: armedClearLag.activation_id, handoff_reason: 'threats_cleared', steps: 14 },
        completed_bridge_receipt: { seq: 1, activation_id: armedClearLag.activation_id, handoff_reason: 'threats_cleared', steps: 14 },
      },
    }),
  });
  const clearRec = clearedLagDecisions.find(d => d.refType === 'native_rl' && d.refId === armedClearLag.activation_id);
  assert.ok(clearRec && clearRec.payload.status === 'succeeded', 'successful threats_cleared receipt must keep succeeded inline decision attribution');
  assert.equal(bridgeClearLag.nativeRlMode.active, false);
  assert.equal(bridgeClearLag.nativeRlMode.ambush_armed, false, 'unsafe ambush_armed must be cleared');
  assert.equal(bridgeClearLag.tasks.status(taskClearLag.id).status, 'failed', 'owning task must fail immediately when movement_prediction is ON after threats_cleared');
  assert.notEqual(clearLagRes.command?.verb, 'equip', 'owning task must NOT dispatch equip with Lag Comp ON');

  // Explicit HUD Stop button (handoff_reason: 'stopped_by_hud') MUST revoke ownership, clear ambush_armed,
  // log the inline decision as 'cancelled' (not 'failed' in _onTrace!), cancel the owning survival task
  // AND any running native child action (queueing a scoped stop), and ensure the next exchange does NOT re-arm ambush_armed!
  const hudStopDecisions = [];
  const bridgeHudStop = new GameBridge({ clock: () => now });
  const origHudComplete = bridgeHudStop.decisions.completeInline.bind(bridgeHudStop.decisions);
  bridgeHudStop.decisions.completeInline = (refType, refId, payload) => {
    hudStopDecisions.push({ refType, refId, payload });
    return origHudComplete(refType, refId, payload);
  };
  bridgeHudStop.exchange({ session: 's-hudstop', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskHudStop = bridgeHudStop.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const equipStep = bridgeHudStop.exchange({ session: 's-hudstop', seq: 2, lifecycle: 'in_game', observation: baseObs(), results: [] });
  assert.equal(equipStep.command?.verb, 'equip');
  const equipIdHud = equipStep.command.id;
  const armedHudStop = bridgeHudStop.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  const hudStopRes = bridgeHudStop.exchange({
    session: 's-hudstop',
    seq: 3,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        last_receipt: { seq: 1, activation_id: armedHudStop.activation_id, handoff_reason: 'stopped_by_hud', steps: 6 },
        completed_bridge_receipt: { seq: 1, activation_id: armedHudStop.activation_id, handoff_reason: 'stopped_by_hud', steps: 6 },
      },
    }),
  });
  const firstHudDecision = hudStopDecisions.find(d => d.refType === 'native_rl' && d.refId === armedHudStop.activation_id);
  assert.ok(firstHudDecision, 'HUD Stop must complete native_rl inline decision');
  assert.equal(firstHudDecision.payload.status, 'cancelled', 'first receipt handler (_onTrace) must record stopped_by_hud as cancelled, not failed');
  assert.equal(bridgeHudStop.nativeRlMode.active, false);
  assert.equal(bridgeHudStop.nativeRlMode.ambush_armed, false, 'HUD Stop receipt must clear bridge ambush_armed');
  assert.equal(hudStopRes.native_rl_mode.ambush_armed, false, 'next exchange payload must NOT re-arm ambush_armed after HUD Stop');
  assert.equal(bridgeHudStop.actions.get(equipIdHud).status, 'cancelled', 'HUD Stop must cancel running child action');
  assert.equal(hudStopRes.command?.verb, 'stop', 'HUD Stop must queue scoped stop to clear any suspended client work');
  assert.equal(bridgeHudStop.tasks.status(taskHudStop.id).status, 'cancelled', 'HUD Stop must cancel owning survival task');
  assert.equal(bridgeHudStop.tasks.status(taskHudStop.id).failure_kind, null);

  // Guard-only HUD Stop AND HUD-origin cm-* combat stop (ambush_armed=true, active=false, no bridge activation)
  // emitting guard_stop_seq MUST disarm bridge ambush_armed while preserving any completed bridge receipt!
  const bridgeGuardOnlyStop = new GameBridge({ clock: () => now });
  bridgeGuardOnlyStop.exchange({ session: 's-gstop', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  bridgeGuardOnlyStop.armNativeRlBackend('lua', { ambushArmed: true });
  assert.equal(bridgeGuardOnlyStop.nativeRlMode.ambush_armed, true);
  now += 200;
  const gStopRes = bridgeGuardOnlyStop.exchange({
    session: 's-gstop',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        guard_stop_seq: 1,
        guard_stop_reason: 'stopped_by_hud',
        last_receipt: { seq: 2, activation_id: 'cm-evade_and_escape-1', handoff_reason: 'stopped_by_hud', steps: 3 },
      },
    }),
  });
  assert.equal(bridgeGuardOnlyStop.nativeRlMode.ambush_armed, false, 'HUD-origin or guard-only HUD Stop must clear bridge ambush_armed via guard_stop_seq');
  assert.equal(gStopRes.native_rl_mode.ambush_armed, false, 'next exchange must keep ambush_armed=false');
  assert.equal(gStopRes.native_rl_mode.ack_guard_stop_seq, 1, 'exchange must echo ack_guard_stop_seq');

  // Fresh guard_stop_seq arriving while a newly queued move_to has not yet acquired a Lua owner
  // MUST cancel the queued command and return command: null, control.intent: 'release'!
  const bridgeQueuedStop = new GameBridge({ clock: () => now });
  bridgeQueuedStop.exchange({ session: 's-qstop', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  bridgeQueuedStop.armNativeRlBackend('lua', { ambushArmed: true });
  const queuedMove = bridgeQueuedStop.command('move_to', { x: 4, z: 0 });
  now += 200;
  const qStopRes = bridgeQueuedStop.exchange({
    session: 's-qstop',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        guard_stop_seq: 1,
        guard_stop_reason: 'stopped_by_hud',
      },
    }),
  });
  assert.equal(bridgeQueuedStop.actions.get(queuedMove.id).status, 'cancelled', 'fresh guard_stop_seq must cancel queued move_to before dispatch');
  assert.equal(qStopRes.command, null, 'fresh guard_stop_seq must NOT dispatch the queued move_to');
  assert.equal(qStopRes.control.intent, 'release', 'fresh guard_stop_seq must send release control intent');
  assert.equal(qStopRes.native_rl_mode.ambush_armed, false);
  assert.equal(qStopRes.native_rl_mode.ack_guard_stop_seq, 1);

  // Bridge activation A completes during an outage, THEN user presses HUD Stop on the idle guard:
  // Bridge MUST recover A's completed receipt as succeeded AND clear ambush_armed via guard_stop_seq!
  const outageStopDecisions = [];
  const bridgeOutageGuardStop = new GameBridge({ clock: () => now });
  const origOutageComplete = bridgeOutageGuardStop.decisions.completeInline.bind(bridgeOutageGuardStop.decisions);
  bridgeOutageGuardStop.decisions.completeInline = (refType, refId, payload) => {
    outageStopDecisions.push({ refType, refId, payload });
    return origOutageComplete(refType, refId, payload);
  };
  bridgeOutageGuardStop.exchange({ session: 's-outg', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const armedOutage = bridgeOutageGuardStop.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true });
  now += 200;
  const outageRes = bridgeOutageGuardStop.exchange({
    session: 's-outg',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        guard_stop_seq: 1,
        guard_stop_reason: 'stopped_by_hud',
        completed_bridge_receipt: { seq: 1, activation_id: armedOutage.activation_id, handoff_reason: 'targets_defeated', steps: 19 },
        last_receipt: { seq: 1, activation_id: armedOutage.activation_id, handoff_reason: 'targets_defeated', steps: 19 },
      },
    }),
  });
  const outageRec = outageStopDecisions.find(d => d.refType === 'native_rl' && d.refId === armedOutage.activation_id);
  assert.ok(outageRec && outageRec.payload.status === 'succeeded', 'activation A completed_bridge_receipt must survive subsequent idle guard HUD Stop');
  assert.equal(outageRec.payload.receipt?.steps, 19);
  assert.equal(bridgeOutageGuardStop.nativeRlMode.ambush_armed, false, 'idle guard HUD Stop must clear bridge ambush_armed');
  assert.equal(outageRes.native_rl_mode.ambush_armed, false);

  // Terminal equip result delivered in the SAME heartbeat as simultaneous HUD Stop + local.revoked_owner_id:
  // Bridge MUST preserve the delivered 'succeeded' equip result while still cancelling the owning task!
  const bridgeTermRev = new GameBridge({ clock: () => now });
  bridgeTermRev.exchange({ session: 's-termrev', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const taskTermRev = bridgeTermRev.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  const eqTermStep = bridgeTermRev.exchange({ session: 's-termrev', seq: 2, lifecycle: 'in_game', observation: baseObs(), results: [] });
  assert.equal(eqTermStep.command?.verb, 'equip');
  const eqTermId = eqTermStep.command.id;
  const armedTermRev = bridgeTermRev.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: true, _allowActiveTask: true });
  now += 200;
  bridgeTermRev.exchange({
    session: 's-termrev',
    seq: 3,
    lifecycle: 'in_game',
    results: [{ id: eqTermId, status: 'succeeded', result: { equipped: true } }],
    observation: baseObs({
      local_control: { revoked_owner_id: taskTermRev.id, revoked_status: 'cancelled', revoked_reason: 'User stopped combat from the HUD' },
      native_rl: {
        active: false,
        ambush_armed: false,
        last_receipt: { seq: 1, activation_id: armedTermRev.activation_id, handoff_reason: 'stopped_by_hud', steps: 4 },
        completed_bridge_receipt: { seq: 1, activation_id: armedTermRev.activation_id, handoff_reason: 'stopped_by_hud', steps: 4 },
      },
    }),
  });
  assert.equal(bridgeTermRev.actions.get(eqTermId).status, 'succeeded', 'delivered terminal equip result must stay succeeded even with simultaneous local.revoked_owner_id');
  assert.deepEqual(bridgeTermRev.actions.get(eqTermId).result, { equipped: true });
  assert.equal(bridgeTermRev.tasks.status(taskTermRev.id).status, 'cancelled', 'owning task must still be cancelled on HUD Stop');
  assert.equal(bridgeTermRev.guardOwner, null, 'revoked heartbeat must not restore guardOwner');

  // Pending bridge activation (not yet started in Lua, so no receipt) stopped by HUD Stop via
  // guard_stop_seq MUST record inline decision status='cancelled' with canonical error for BOTH
  // ambush_armed:false and ambush_armed:true!
  for (const armed of [false, true]) {
    const pendingStopDecisions = [];
    const bridgePendingHud = new GameBridge({ clock: () => now });
    const origPendingComplete = bridgePendingHud.decisions.completeInline.bind(bridgePendingHud.decisions);
    bridgePendingHud.decisions.completeInline = (refType, refId, payload) => {
      pendingStopDecisions.push({ refType, refId, payload });
      return origPendingComplete(refType, refId, payload);
    };
    bridgePendingHud.exchange({ session: `s-pend-${armed}`, seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
    const pendingAct = bridgePendingHud.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: armed });
    now += 200;
    const pRes = bridgePendingHud.exchange({
      session: `s-pend-${armed}`,
      seq: 2,
      lifecycle: 'in_game',
      results: [],
      observation: baseObs({
        native_rl: {
          active: false,
          ambush_armed: false,
          guard_stop_seq: 1,
          guard_stop_reason: 'stopped_by_hud',
        },
      }),
    });
    const rec = pendingStopDecisions.find(d => d.refType === 'native_rl' && d.refId === pendingAct.activation_id);
    assert.ok(rec, `inline decision must be recorded for pending activation (ambush_armed=${armed})`);
    assert.equal(rec.payload.status, 'cancelled', `pending HUD-stopped activation must be cancelled (ambush_armed=${armed})`);
    assert.equal(rec.payload.error, 'stopped_by_hud', `pending HUD-stopped activation must record canonical reason (ambush_armed=${armed})`);
    assert.equal(bridgePendingHud.nativeRlMode.active, false);
    assert.equal(bridgePendingHud.nativeRlMode.ambush_armed, false);
    assert.equal(pRes.native_rl_mode.ack_guard_stop_seq, 1);
  }

  // Manual takeover revocation carrying a human-readable revoked_reason and revoked_status='cancelled'
  // MUST also complete the inline native_rl decision as 'cancelled' (not 'failed')!
  const manualRevDecisions = [];
  const bridgeManualRev = new GameBridge({ clock: () => now });
  const origManualComplete = bridgeManualRev.decisions.completeInline.bind(bridgeManualRev.decisions);
  bridgeManualRev.decisions.completeInline = (refType, refId, payload) => {
    manualRevDecisions.push({ refType, refId, payload });
    return origManualComplete(refType, refId, payload);
  };
  bridgeManualRev.exchange({ session: 's-manrev', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  const manAct = bridgeManualRev.setNativeRlMode({ active: true, backend: 'lua', task_mode: 0, ambush_armed: false });
  now += 200;
  bridgeManualRev.exchange({
    session: 's-manrev',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        revoked_activation_id: manAct.activation_id,
        revoked_status: 'cancelled',
        revoked_reason: 'Manual gameplay input took control',
      },
    }),
  });
  const manRec = manualRevDecisions.find(d => d.refType === 'native_rl' && d.refId === manAct.activation_id);
  assert.ok(manRec && manRec.payload.status === 'cancelled', 'manual takeover revocation with revoked_status=cancelled must record cancelled');

  // Idle passive guard revoked by manual gameplay input (guard_stop_seq incremented with guard_stop_reason='revoked',
  // no activation_id) MUST clear bridge ambush_armed, echo ack_guard_stop_seq, cancel any queued task with manual
  // takeover reason (not 'HUD'), and NOT queue a stop command that would interrupt human movement!
  const bridgeIdleManual = new GameBridge({ clock: () => now });
  bridgeIdleManual.exchange({ session: 's-idleman', seq: 1, lifecycle: 'in_game', observation: baseObs(), results: [] });
  bridgeIdleManual.armNativeRlBackend('lua', { ambushArmed: true });
  const idleManualTask = bridgeIdleManual.tasks.start({ type: 'gather', product: 'log', count: 2 }, 60, { combat_backend: 'lua' });
  now += 200;
  const idleManRes = bridgeIdleManual.exchange({
    session: 's-idleman',
    seq: 2,
    lifecycle: 'in_game',
    results: [],
    observation: baseObs({
      native_rl: {
        active: false,
        ambush_armed: false,
        guard_stop_seq: 1,
        guard_stop_reason: 'revoked',
      },
    }),
  });
  assert.equal(bridgeIdleManual.nativeRlMode.ambush_armed, false, 'manual idle guard revocation must disarm bridge ambush_armed');
  assert.equal(idleManRes.native_rl_mode.ack_guard_stop_seq, 1, 'bridge must acknowledge manual guard_stop_seq');
  assert.equal(idleManRes.command, null, 'manual takeover must not queue a stop command interrupting human input');
  assert.equal(bridgeIdleManual.tasks.status(idleManualTask.id).status, 'cancelled');
  assert.match(bridgeIdleManual.tasks.status(idleManualTask.id).reason, /Manual gameplay input/i);
});

test('executeLiveTrialCase terminates as cancelled when HUD Stop or manual takeover cancels a pending activation before Lua starts it', async () => {
  const scenario = {
    name: 'spider_solo',
    shard: 'overworld',
    task_mode: 0,
    required_mobs: [{ prefabs: ['spider'], min_count: 1 }],
  };
  for (const [guardStopReason, expectedOutcome] of [
    ['stopped_by_hud', 'stopped_by_hud'],
    ['revoked', 'revoked_manual_takeover'],
  ]) {
    let obsCalls = 0;
    const callTool = async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: `act-cancel-${guardStopReason}`, ack_guard_stop_seq: 0 };
        return { active: false };
      }
      if (name === 'dst_observe') {
        obsCalls += 1;
        if (obsCalls === 1) {
          return {
            connected: true,
            session: 's-cancel',
            lifecycle: 'in_game',
            observation: {
              world: { shard: 'overworld' },
              player: { movement_prediction: false },
              mobs: [{ target_id: '101', prefab: 'spider', dead: false }],
              native_rl: { active: false, ambush_armed: false, guard_stop_seq: 0 },
            },
          };
        }
        // Pending activation was cancelled before Lua ever started it (no matching receipt),
        // AND the target mob simultaneously shows dead:true (must NOT be credited as victory!).
        return {
          connected: true,
          session: 's-cancel',
          lifecycle: 'in_game',
          observation: {
            world: { shard: 'overworld' },
            player: { movement_prediction: false },
            mobs: [{ target_id: '101', prefab: 'spider', dead: true }],
            native_rl: {
              active: false,
              ambush_armed: false,
              guard_stop_seq: 1,
              guard_stop_reason: guardStopReason,
            },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    };
    const res = await executeLiveTrialCase({
      callTool,
      scenario,
      backend: 'lua',
      timeoutSec: 5,
      outDir: '/tmp',
      stamp: 'test_cancel',
      pollIntervalMs: 1,
    });
    assert.equal(res.outcome, expectedOutcome, `pending cancelled activation (${guardStopReason}) must never be scored as victory`);
    assert.equal(res.receipt_matched, false);
    assert.equal(res.steps, null);
  }

  // Pre-existing guard_stop_seq already acknowledged at arming (ack_guard_stop_seq === 1)
  // must NOT falsely cancel a legitimate victory!
  let okCalls = 0;
  const resValid = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: 'act-valid-after-prior-stop', ack_guard_stop_seq: 1 };
        return { active: false };
      }
      if (name === 'dst_observe') {
        okCalls += 1;
        if (okCalls === 1) {
          return {
            connected: true,
            session: 's-ok',
            lifecycle: 'in_game',
            observation: {
              world: { shard: 'overworld' },
              player: { movement_prediction: false },
              mobs: [{ target_id: '202', prefab: 'spider', dead: false }],
              native_rl: { active: false, ambush_armed: false, guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' },
            },
          };
        }
        return {
          connected: true,
          session: 's-ok',
          lifecycle: 'in_game',
          observation: {
            world: { shard: 'overworld' },
            player: { movement_prediction: false },
            mobs: [{ target_id: '202', prefab: 'spider', dead: true }],
            native_rl: {
              active: false,
              ambush_armed: false,
              guard_stop_seq: 1,
              guard_stop_reason: 'stopped_by_hud',
              completed_bridge_receipt: {
                activation_id: 'act-valid-after-prior-stop',
                handoff_reason: 'targets_defeated',
                targets_confirmed_dead: ['202'],
                steps: 12,
              },
            },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_ok_after_prior',
    pollIntervalMs: 1,
  });
  assert.equal(resValid.outcome, 'victory');
  assert.equal(resValid.receipt_matched, true);
  assert.equal(resValid.steps, 12);
  assert.equal(resValid.cancelled_by_operator, false);

  // Intervening HUD Stop arriving AFTER obs0 (guard_stop_seq=0) and BEFORE dst_native_rl_mode
  // returns (ack_guard_stop_seq=1) MUST cancel immediately rather than adopting 1 as baseline!
  let prepCalls = 0;
  let disarmedPrepId = null;
  const resPrepStop = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: 'act-prep-stop', ack_guard_stop_seq: 1 };
        disarmedPrepId = args.expected_activation_id;
        return { active: false };
      }
      if (name === 'dst_observe') {
        prepCalls += 1;
        if (prepCalls === 1) {
          return {
            connected: true,
            session: 's-prep',
            lifecycle: 'in_game',
            observation: {
              world: { shard: 'overworld' },
              player: { movement_prediction: false },
              mobs: [{ target_id: '303', prefab: 'spider', dead: false }],
              native_rl: { active: false, ambush_armed: false, guard_stop_seq: 0 },
            },
          };
        }
        return {
          connected: true,
          session: 's-prep',
          lifecycle: 'in_game',
          observation: {
            world: { shard: 'overworld' },
            player: { movement_prediction: false },
            mobs: [{ target_id: '303', prefab: 'spider', dead: true }],
            native_rl: { active: false, ambush_armed: false, guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_prep_stop',
    pollIntervalMs: 1,
  });
  assert.equal(resPrepStop.outcome, 'stopped_by_hud', 'guard stop during trial preparation must cancel immediately');
  assert.equal(resPrepStop.cancelled_by_operator, true);
  assert.equal(disarmedPrepId, 'act-prep-stop');

  // Suite-wide stop: when trial 1 in runLiveTrialSuite is cancelled by HUD Stop, trial 2
  // (e.g. forage_survive_day1, which has no mob prerequisites) MUST NOT be armed, and the
  // partial scoreboard must record aborted_by_operator=true!
  const { runLiveTrialSuite } = await import('../scripts/native-rl-trial.mjs');
  const suiteOut = await mkdtemp(join(tmpdir(), 'dst-suite-cancel-'));
  try {
    let armCount = 0;
    let obsSeq = 0;
    const { scoreboard, scoreboardPath } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armCount += 1;
            return { active: true, activation_id: `act-suite-${armCount}`, ack_guard_stop_seq: 0 };
          }
          return { active: false };
        }
        if (name === 'dst_observe') {
          obsSeq += 1;
          if (obsSeq === 1) {
            return {
              connected: true,
              session: 's-suite',
              lifecycle: 'in_game',
              observation: {
                world: { shard: 'overworld' },
                player: { movement_prediction: false },
                mobs: [{ target_id: '404', prefab: 'spider', dead: false }],
                native_rl: { active: false, ambush_armed: false, guard_stop_seq: 0 },
              },
            };
          }
          return {
            connected: true,
            session: 's-suite',
            lifecycle: 'in_game',
            observation: {
              world: { shard: 'overworld' },
              player: { movement_prediction: false },
              mobs: [{ target_id: '404', prefab: 'spider', dead: false }],
              native_rl: { active: false, ambush_armed: false, guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' },
            },
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armCount, 1, 'suite must stop after operator cancellation and must never arm subsequent scenarios');
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'stopped_by_hud');
    assert.equal(scoreboard.planned_scenarios, 2);
    assert.equal(scoreboard.completed_scenarios, 1);
    assert.equal(scoreboard.trials.length, 1);
    assert.equal(scoreboard.trials[0].scenario, 'spider');
    assert.equal(scoreboard.trials[0].outcome, 'stopped_by_hud');
    const saved = JSON.parse(await readFile(scoreboardPath, 'utf8'));
    assert.equal(saved.aborted_by_operator, true);
    assert.equal(saved.trials.length, 1);
  } finally {
    await rm(suiteOut, { recursive: true, force: true });
  }

  // Atomic expected_guard_stop_seq rejection in GameBridge.setNativeRlMode:
  // if HUD Stop reaches the bridge after obs0 (guard_stop_seq=0) and before dst_native_rl_mode,
  // GameBridge MUST reject arming BEFORE staging active:true, and executeLiveTrialCase must
  // return cancelled_by_operator=true with activation_id=null!
  const bAtomic = new GameBridge();
  const baseLiveObs = (nrlExtra = {}) => ({
    world: { shard: 'overworld', phase: 'day' },
    player: { health: { current: 150, max: 150 }, movement_prediction: false },
    mobs: [{ target_id: '505', prefab: 'spider', dead: false }],
    native_rl: { active: false, ambush_armed: false, guard_stop_seq: 0, ...nrlExtra },
  });
  bAtomic.exchange({ session: 's-atomic-gs', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let obsStep = 0;
  let injectedAtomicStop = false;
  const resAtomicStop = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active && !injectedAtomicStop) {
          injectedAtomicStop = true;
          // Simulate operator pressing HUD Stop right after obs0 before setNativeRlMode!
          bAtomic.exchange({
            session: 's-atomic-gs',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
            results: [],
          });
        }
        return bAtomic.setNativeRlMode(args);
      }
      if (name === 'dst_observe') {
        obsStep += 1;
        return bAtomic.snapshot();
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_atomic_gs',
    pollIntervalMs: 1,
  });
  assert.equal(bAtomic.nativeRlMode.active, false, 'GameBridge must reject stale expected_guard_stop_seq atomically without staging active=true');
  assert.equal(resAtomicStop.activation_id, null);
  assert.equal(resAtomicStop.outcome, 'stopped_by_hud');
  assert.equal(resAtomicStop.cancelled_by_operator, true);

  // Completed receipt (e.g. timeout) delivered alongside a fresh HUD Stop MUST preserve the
  // completed trial outcome ('timeout') while still setting cancelled_by_operator=true so the
  // suite aborts and NEVER arms the next scenario!
  const suiteCoincideOut = await mkdtemp(join(tmpdir(), 'dst-suite-coincide-'));
  try {
    let armCoincide = 0;
    let obsCoincide = 0;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteCoincideOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armCoincide += 1;
            return { active: true, activation_id: `act-coincide-${armCoincide}`, ack_guard_stop_seq: 0 };
          }
          return { active: false };
        }
        if (name === 'dst_observe') {
          obsCoincide += 1;
          if (obsCoincide === 1) {
            return {
              connected: true,
              session: 's-coincide',
              lifecycle: 'in_game',
              observation: baseLiveObs(),
            };
          }
          return {
            connected: true,
            session: 's-coincide',
            lifecycle: 'in_game',
            observation: baseLiveObs({
              guard_stop_seq: 1,
              guard_stop_reason: 'stopped_by_hud',
              completed_bridge_receipt: {
                activation_id: 'act-coincide-1',
                handoff_reason: 'timeout',
                steps: 45,
              },
            }),
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armCoincide, 1, 'suite must stop when fresh HUD Stop accompanies a completed receipt');
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'stopped_by_hud');
    assert.equal(scoreboard.trials.length, 1);
    assert.equal(scoreboard.trials[0].outcome, 'timeout', 'completed trial outcome must be preserved');
    assert.equal(scoreboard.trials[0].cancelled_by_operator, true);
    assert.equal(scoreboard.trials[0].operator_stop_reason, 'stopped_by_hud');
  } finally {
    await rm(suiteCoincideOut, { recursive: true, force: true });
  }

  // External disarm observed during the active polling loop (before runner cleanup) — including
  // disarmed_by_bridge (from external dst_stop), stopped_by_agent, and toggled_off — MUST abort
  // the suite instead of starting the next scenario!
  for (const extReason of ['disarmed_by_bridge', 'stopped_by_agent', 'toggled_off']) {
    const suiteExtOut = await mkdtemp(join(tmpdir(), `dst-suite-ext-${extReason}-`));
    try {
      let armExt = 0;
      let obsExt = 0;
      const { scoreboard } = await runLiveTrialSuite({
        suite: 'overworld',
        scenarios: ['spider', 'forage_survive_day1'],
        backend: 'lua',
        hz: 10,
        outDir: suiteExtOut,
        pollIntervalMs: 1,
        callTool: async (name, args = {}) => {
          if (name === 'dst_demo_record') return { ok: true };
          if (name === 'dst_native_rl_mode') {
            if (args.active) {
              armExt += 1;
              return { active: true, activation_id: `act-ext-${armExt}`, ack_guard_stop_seq: 0 };
            }
            return { active: false };
          }
          if (name === 'dst_observe') {
            obsExt += 1;
            if (obsExt === 1) {
              return {
                connected: true,
                session: 's-ext',
                lifecycle: 'in_game',
                observation: baseLiveObs(),
              };
            }
            return {
              connected: true,
              session: 's-ext',
              lifecycle: 'in_game',
              observation: baseLiveObs({
                completed_bridge_receipt: {
                  activation_id: 'act-ext-1',
                  handoff_reason: extReason,
                  steps: 7,
                },
              }),
            };
          }
          throw new Error(`Unexpected tool ${name}`);
        },
      });
      assert.equal(armExt, 1, `suite must abort after external disarm (${extReason})`);
      assert.equal(scoreboard.aborted_by_operator, true);
      assert.equal(scoreboard.aborted_reason, extReason);
      assert.equal(scoreboard.trials.length, 1);
      assert.equal(scoreboard.trials[0].cancelled_by_operator, true);
    } finally {
      await rm(suiteExtOut, { recursive: true, force: true });
    }
  }

  // Between-scenario HUD Stop: if Trial 1 finishes cleanly at guard_stop_seq=0 and the operator
  // presses HUD Stop (guard_stop_seq=1) BEFORE Trial 2 starts, the suite MUST carry the baseline
  // sequence across scenarios, refuse to arm Trial 2, and record aborted_by_operator=true!
  const suiteBetweenOut = await mkdtemp(join(tmpdir(), 'dst-suite-between-'));
  try {
    let armBetween = 0;
    let trial1Done = false;
    let obsBetweenCalls = 0;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteBetweenOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') {
          if (args.active === false) trial1Done = true;
          return { ok: true };
        }
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armBetween += 1;
            return { active: true, activation_id: `act-between-${armBetween}`, ack_guard_stop_seq: 0 };
          }
          return { active: false };
        }
        if (name === 'dst_observe') {
          obsBetweenCalls += 1;
          if (obsBetweenCalls === 1) {
            return { connected: true, session: 's-between', lifecycle: 'in_game', observation: baseLiveObs() };
          }
          if (!trial1Done) {
            return {
              connected: true,
              session: 's-between',
              lifecycle: 'in_game',
              observation: baseLiveObs({
                completed_bridge_receipt: {
                  activation_id: 'act-between-1',
                  handoff_reason: 'targets_defeated',
                  targets_confirmed_dead: ['505'],
                  steps: 9,
                },
              }),
            };
          }
          // Operator pressed HUD Stop between Trial 1 completion and Trial 2!
          return {
            connected: true,
            session: 's-between',
            lifecycle: 'in_game',
            observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armBetween, 1, 'suite must not arm Trial 2 after HUD Stop between scenarios');
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'stopped_by_hud');
    assert.equal(scoreboard.planned_scenarios, 2);
    assert.equal(scoreboard.completed_scenarios, 1);
    assert.equal(scoreboard.trials.length, 1);
    assert.equal(scoreboard.trials[0].outcome, 'victory');
  } finally {
    await rm(suiteBetweenOut, { recursive: true, force: true });
  }

  // External dst_stop arriving AFTER GameBridge arms an activation and BEFORE Lua receives it
  // (no Lua receipt, no guard_stop_seq increment) MUST immediately cancel via bridge disarm state!
  const bPreLuaStop = new GameBridge();
  bPreLuaStop.exchange({ session: 's-prelua-stop', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resPreLuaStop = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        const res = bPreLuaStop.setNativeRlMode(args);
        if (args.active) {
          const stopJob = bPreLuaStop.command('stop', {});
          bPreLuaStop.exchange({ session: 's-prelua-stop', seq: 2, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
          bPreLuaStop.exchange({
            session: 's-prelua-stop',
            seq: 3,
            lifecycle: 'in_game',
            observation: baseLiveObs(),
            results: [{ id: stopJob.id, status: 'succeeded', result: { stopped: true } }],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bPreLuaStop.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_prelua_stop',
    pollIntervalMs: 1,
  });
  assert.equal(resPreLuaStop.outcome, 'stopped_by_agent', 'external dst_stop before Lua receives activation must terminate immediately as stopped_by_agent');
  assert.equal(resPreLuaStop.cancelled_by_operator, true);
  assert.equal(resPreLuaStop.operator_stop_reason, 'stopped_by_agent');

  // Initialization failure (`revoked_status='failed'`, `handoff_reason='init_failed'`) MUST NOT
  // be misattributed to manual operator takeover!
  let initFailObs = 0;
  const resInitFail = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: 'act-init-fail', ack_guard_stop_seq: 0 };
        return { active: false };
      }
      if (name === 'dst_observe') {
        initFailObs += 1;
        if (initFailObs === 1) {
          return { connected: true, session: 's-initfail', lifecycle: 'in_game', observation: baseLiveObs() };
        }
        return {
          connected: true,
          session: 's-initfail',
          lifecycle: 'in_game',
          observation: baseLiveObs({
            revoked_activation_id: 'act-init-fail',
            revoked_status: 'failed',
            revoked_reason: 'init_failed: lua weights unavailable',
            completed_bridge_receipt: {
              activation_id: 'act-init-fail',
              handoff_reason: 'init_failed',
              steps: 0,
            },
          }),
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_init_fail',
    pollIntervalMs: 1,
  });
  assert.equal(resInitFail.outcome, 'init_failed');
  assert.equal(resInitFail.cancelled_by_operator, false, 'init_failed revocation with revoked_status=failed must not be misattributed to operator takeover');
  assert.equal(resInitFail.operator_stop_reason, null);

  // 1. Operator takes ownership mid-trial (e.g. HUD Engage starts a new activation -> original
  //    completes with handoff_reason='rearmed' and scoped disarm gets ownership mismatch):
  //    the trial MUST mark cancelled_by_operator=true and the suite MUST NOT arm Trial 2!
  const suiteRearmedOut = await mkdtemp(join(tmpdir(), 'dst-suite-rearmed-'));
  try {
    let armRearmed = 0;
    let obsRearmed = 0;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteRearmedOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armRearmed += 1;
            return { active: true, activation_id: `act-rearm-${armRearmed}`, ack_guard_stop_seq: 0 };
          }
          throw new Error('A different native_rl activation owns the client; refusing unscoped disarm.');
        }
        if (name === 'dst_observe') {
          obsRearmed += 1;
          if (obsRearmed === 1) {
            return { connected: true, session: 's-rearm', lifecycle: 'in_game', observation: baseLiveObs() };
          }
          return {
            connected: true,
            session: 's-rearm',
            lifecycle: 'in_game',
            observation: baseLiveObs({
              active: true,
              activation_id: 'cm-hud-fight-99',
              completed_bridge_receipt: {
                activation_id: 'act-rearm-1',
                handoff_reason: 'rearmed',
                steps: 4,
              },
            }),
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armRearmed, 1, 'suite must abort when a newer HUD encounter takes ownership');
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'rearmed');
    assert.equal(scoreboard.trials.length, 1);
    assert.equal(scoreboard.trials[0].outcome, 'rearmed');
    assert.equal(scoreboard.trials[0].cancelled_by_operator, true);
    assert.match(scoreboard.trials[0].disarm_error, /different native_rl activation/i);
  } finally {
    await rm(suiteRearmedOut, { recursive: true, force: true });
  }

  // 2. External dst_native_rl_mode({ active: false }) before Lua receives the activation MUST
  //    record lastNativeRlDisarm='manual_disarm' on GameBridge so the trial exits immediately
  //    as disarmed_by_bridge rather than later scoring a dead target as victory!
  const bExtDisarm = new GameBridge();
  bExtDisarm.exchange({ session: 's-ext-disarm', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resExtDisarm = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        const res = bExtDisarm.setNativeRlMode(args);
        if (args.active) {
          // External explicit disarm before Lua ever receives the activation!
          bExtDisarm.setNativeRlMode({ active: false });
          // Subsequent observation even reports mob dead — MUST NOT score as victory!
          bExtDisarm.exchange({
            session: 's-ext-disarm',
            seq: 2,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs(),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
            results: [],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bExtDisarm.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_ext_disarm',
    pollIntervalMs: 1,
  });
  assert.equal(resExtDisarm.outcome, 'disarmed_by_bridge', 'external setNativeRlMode(active=false) must terminate trial as disarmed_by_bridge, never victory');
  assert.equal(resExtDisarm.cancelled_by_operator, true);
  assert.equal(resExtDisarm.operator_stop_reason, 'disarmed_by_bridge');

  // 3. GameBridge.setNativeRlMode must enforce expected_guard_stop_seq when arming passive
  //    guard alone ({ active: false, ambush_armed: true, expected_guard_stop_seq: 0 })!
  const bGuardSeq = new GameBridge();
  bGuardSeq.exchange({ session: 's-gseq', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  bGuardSeq.exchange({
    session: 's-gseq',
    seq: 2,
    lifecycle: 'in_game',
    observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
    results: [],
  });
  assert.throws(
    () => bGuardSeq.setNativeRlMode({ active: false, ambush_armed: true, expected_guard_stop_seq: 0 }),
    /Operator stop or manual takeover occurred before arming native_rl/i,
    'stale expected_guard_stop_seq must reject passive-guard-only arming after HUD Stop',
  );
  assert.equal(bGuardSeq.nativeRlMode.ambush_armed, false, 'rejected guard-only arm must keep ambush_armed=false');
  const freshGuardArm = bGuardSeq.setNativeRlMode({ active: false, ambush_armed: true, expected_guard_stop_seq: 1 });
  assert.equal(freshGuardArm.ambush_armed, true, 'guard-only arm with current expected_guard_stop_seq must succeed');

  // 4. Session reconnect between scenarios (old session seq=5 -> new session seq=1) MUST abort
  //    the suite instead of masking a new session's HUD Stop behind the old session's baseline!
  const suiteSessionOut = await mkdtemp(join(tmpdir(), 'dst-suite-session-'));
  try {
    let armSess = 0;
    let obsSess = 0;
    let t1Ended = false;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteSessionOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') {
          if (args.active === false) t1Ended = true;
          return { ok: true };
        }
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armSess += 1;
            return { active: true, activation_id: `act-sess-${armSess}`, ack_guard_stop_seq: 5 };
          }
          return { active: false };
        }
        if (name === 'dst_observe') {
          obsSess += 1;
          if (obsSess === 1) {
            return { connected: true, session: 's-old-5', lifecycle: 'in_game', observation: baseLiveObs({ guard_stop_seq: 5 }) };
          }
          if (!t1Ended) {
            return {
              connected: true,
              session: 's-old-5',
              lifecycle: 'in_game',
              observation: baseLiveObs({
                guard_stop_seq: 5,
                completed_bridge_receipt: {
                  activation_id: 'act-sess-1',
                  handoff_reason: 'targets_defeated',
                  targets_confirmed_dead: ['505'],
                  steps: 6,
                },
              }),
            };
          }
          // Reconnected Lua session resets guard_stop_seq to 1 after a fresh HUD Stop!
          return {
            connected: true,
            session: 's-new-reconnected',
            lifecycle: 'in_game',
            observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armSess, 1, 'suite must abort on session reconnect between scenarios rather than masking new session guard_stop_seq=1');
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'session_changed');
    assert.equal(scoreboard.completed_scenarios, 1);
  } finally {
    await rm(suiteSessionOut, { recursive: true, force: true });
  }

  // 5. Pre-arm cancellation on scenario 0 MUST report completed_scenarios === 0 (never 1)!
  const suitePreArm0Out = await mkdtemp(join(tmpdir(), 'dst-suite-prearm0-'));
  try {
    const bPre0 = new GameBridge();
    bPre0.exchange({ session: 's-pre0', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
    let injectedPre0Stop = false;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suitePreArm0Out,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active && !injectedPre0Stop) {
            injectedPre0Stop = true;
            bPre0.exchange({
              session: 's-pre0',
              seq: 2,
              lifecycle: 'in_game',
              observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
              results: [],
            });
          }
          return bPre0.setNativeRlMode(args);
        }
        if (name === 'dst_observe') return bPre0.snapshot();
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'stopped_by_hud');
    assert.equal(scoreboard.completed_scenarios, 0, 'pre-arm cancellation on scenario 0 must report completed_scenarios === 0');
    assert.equal(scoreboard.lag_compensation_off, null, 'zero-scenario pre-arm abort must report lag_compensation_off === null rather than certifying true');
    assert.equal(scoreboard.trials.length, 1);
    assert.equal(scoreboard.trials[0].aborted_before_arm, true);
  } finally {
    await rm(suitePreArm0Out, { recursive: true, force: true });
  }

  // 6. Completed dst_stop between obs0 and setNativeRlMode MUST NOT be superseded by trial arming!
  const bCompletedStop = new GameBridge();
  bCompletedStop.exchange({ session: 's-cstop', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let injectedCompletedStop = false;
  const resCompletedStop = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active && !injectedCompletedStop) {
          injectedCompletedStop = true;
          const stopJob = bCompletedStop.command('stop', {});
          bCompletedStop.exchange({
            session: 's-cstop',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs(),
            results: [{ id: stopJob.id, status: 'succeeded', result: { stopped: true } }],
          });
        }
        return bCompletedStop.setNativeRlMode(args);
      }
      if (name === 'dst_observe') return bCompletedStop.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_completed_stop',
    pollIntervalMs: 1,
  });
  assert.equal(bCompletedStop.nativeRlMode.active, false, 'completed dst_stop before arming must block setNativeRlMode atomically');
  assert.equal(resCompletedStop.activation_id, null);
  assert.equal(resCompletedStop.aborted_before_arm, true);
  assert.equal(resCompletedStop.outcome, 'stopped_by_agent');
  assert.equal(resCompletedStop.cancelled_by_operator, true);

  // 7. Conflicting HUD encounter observed before arming OR racing after staging MUST NEVER leave
  //    an aborted trial activation staged on the bridge to replace the operator's HUD encounter!
  const bHudPre = new GameBridge();
  bHudPre.exchange({
    session: 's-hud-pre',
    seq: 1,
    lifecycle: 'in_game',
    observation: baseLiveObs({ active: true, origin: 'hud', activation_id: 'cm-hud-existing' }),
    results: [],
  });
  const resHudPre = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') return bHudPre.setNativeRlMode(args);
      if (name === 'dst_observe') return bHudPre.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_hud_pre',
    pollIntervalMs: 1,
  });
  assert.equal(bHudPre.nativeRlMode.active, false, 'active HUD encounter must reject trial arming before staging active=true');
  assert.equal(resHudPre.activation_id, null);
  assert.equal(resHudPre.aborted_before_arm, true);
  assert.equal(resHudPre.outcome, 'ownership_changed');
  assert.equal(resHudPre.cancelled_by_operator, true);

  const bHudRace = new GameBridge();
  bHudRace.exchange({ session: 's-hud-race', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let raceExchangeReply = null;
  const resHudRace = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        const res = bHudRace.setNativeRlMode(args);
        if (args.active) {
          // Operator starts a HUD encounter before Lua receives the newly staged trial activation!
          raceExchangeReply = bHudRace.exchange({
            session: 's-hud-race',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs({ active: true, origin: 'hud', activation_id: 'cm-hud-race' }),
            results: [],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bHudRace.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_hud_race',
    pollIntervalMs: 1,
  });
  assert.equal(raceExchangeReply.native_rl_mode.active, false, 'exchange seeing foreign HUD encounter must withdraw staged trial immediately');
  assert.equal(bHudRace.nativeRlMode.active, false, 'aborted trial must never remain staged on the bridge');
  const nextHudReply = bHudRace.exchange({
    session: 's-hud-race',
    seq: 3,
    lifecycle: 'in_game',
    observation: baseLiveObs({ active: true, origin: 'hud', activation_id: 'cm-hud-race' }),
    results: [],
  });
  assert.equal(nextHudReply.native_rl_mode.active, false, 'subsequent exchange must NOT send active=true over operator HUD encounter');
  assert.equal(resHudRace.cancelled_by_operator, true);

  // 8. Transient Lag Compensation ON recorded in bridge last_disarmed_reason MUST abort as
  //    aborted_lag_compensation_not_off even if movement_prediction returns to false before the
  //    runner polls and the spider later dies!
  const bTransientLag = new GameBridge();
  bTransientLag.exchange({ session: 's-tlag', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resTransientLag = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        const res = bTransientLag.setNativeRlMode(args);
        if (args.active) {
          // Beat 2: Lag Comp turns ON -> bridge disarms pending activation!
          bTransientLag.exchange({
            session: 's-tlag',
            seq: 2,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs(),
              player: { health: { current: 150, max: 150 }, movement_prediction: true },
            },
            results: [],
          });
          // Beat 3: Lag Comp turns back OFF and spider dies before runner polls!
          bTransientLag.exchange({
            session: 's-tlag',
            seq: 3,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs(),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
            results: [],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bTransientLag.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_transient_lag',
    pollIntervalMs: 1,
  });
  assert.equal(resTransientLag.outcome, 'aborted_lag_compensation_not_off', 'recorded lag_compensation_not_confirmed_off disarm must never score as victory');
  assert.equal(resTransientLag.cancelled_by_operator, false);

  // 9. Normal victory detected while activation is still running -> runner finally disarms ->
  //    post-cleanup poll receives disarmed_by_bridge receipt: MUST remain cancelled_by_operator=false
  //    so runLiveTrialSuite proceeds to Scenario 2!
  const suiteCleanupOkOut = await mkdtemp(join(tmpdir(), 'dst-suite-cleanup-ok-'));
  try {
    let armOk = 0;
    let obsOk = 0;
    let disarmedAct1 = false;
    let disarmedAct2 = false;
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider', 'forage_survive_day1'],
      backend: 'lua',
      hz: 10,
      outDir: suiteCleanupOkOut,
      pollIntervalMs: 1,
      timeout: 0.05,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active) {
            armOk += 1;
            return { active: true, activation_id: `act-ok-${armOk}`, ack_guard_stop_seq: 0, bridge_stop_seq: 0 };
          }
          if (args.expected_activation_id === 'act-ok-1') disarmedAct1 = true;
          if (args.expected_activation_id === 'act-ok-2') disarmedAct2 = true;
          return { active: false };
        }
        if (name === 'dst_observe') {
          obsOk += 1;
          if (armOk === 0) {
            return { connected: true, session: 's-ok-cleanup', lifecycle: 'in_game', observation: baseLiveObs() };
          }
          if (armOk === 1 && !disarmedAct1) {
            // Victory observed while activation is still running (no receipt yet)!
            return {
              connected: true,
              session: 's-ok-cleanup',
              lifecycle: 'in_game',
              observation: {
                ...baseLiveObs({ active: true, activation_id: 'act-ok-1' }),
                mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
              },
            };
          }
          if (armOk === 1 && disarmedAct1) {
            // Post-cleanup poll returns the runner's own disarmed_by_bridge receipt!
            return {
              connected: true,
              session: 's-ok-cleanup',
              lifecycle: 'in_game',
              observation: {
                ...baseLiveObs({
                  active: false,
                  completed_bridge_receipt: {
                    activation_id: 'act-ok-1',
                    handoff_reason: 'disarmed_by_bridge',
                    targets_confirmed_dead: ['505'],
                    steps: 11,
                  },
                }),
                mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
              },
            };
          }
          // Scenario 2 completes cleanly
          return {
            connected: true,
            session: 's-ok-cleanup',
            lifecycle: 'in_game',
            observation: baseLiveObs({
              completed_bridge_receipt: {
                activation_id: 'act-ok-2',
                handoff_reason: 'completed',
                steps: 5,
              },
            }),
          };
        }
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armOk, 2, 'normal victory followed by runner cleanup disarmed_by_bridge receipt MUST continue to scenario 2');
    assert.equal(scoreboard.aborted_by_operator, false);
    assert.equal(scoreboard.completed_scenarios, 2);
    assert.equal(scoreboard.trials[0].outcome, 'victory');
    assert.equal(scoreboard.trials[0].cancelled_by_operator, false);
    assert.equal(scoreboard.trials[0].receipt_matched, true);
    assert.equal(scoreboard.trials[1].scenario, 'forage_survive_day1');
  } finally {
    await rm(suiteCleanupOkOut, { recursive: true, force: true });
  }

  // 10. Late disarmed_by_bridge receipt carrying targets_confirmed_dead AFTER bridge already
  //     recorded lag_compensation_not_confirmed_off (and movement_prediction flipped back OFF)
  //     MUST still score aborted_lag_compensation_not_off (never victory, never operator cancel)!
  const bLateLagReceipt = new GameBridge();
  bLateLagReceipt.exchange({ session: 's-latelag', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resLateLagReceipt = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        const res = bLateLagReceipt.setNativeRlMode(args);
        if (args.active) {
          bLateLagReceipt.exchange({
            session: 's-latelag',
            seq: 2,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs(),
              player: { health: { current: 150, max: 150 }, movement_prediction: true },
            },
            results: [],
          });
          bLateLagReceipt.exchange({
            session: 's-latelag',
            seq: 3,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs({
                active: false,
                completed_bridge_receipt: {
                  seq: 1,
                  activation_id: res.activation_id,
                  handoff_reason: 'disarmed_by_bridge',
                  targets_confirmed_dead: ['505'],
                  steps: 8,
                },
              }),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
            results: [],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bLateLagReceipt.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_late_lag_receipt',
    pollIntervalMs: 1,
  });
  assert.equal(resLateLagReceipt.outcome, 'aborted_lag_compensation_not_off', 'late disarmed_by_bridge receipt with dead target must preserve lag-comp abort');
  assert.equal(resLateLagReceipt.cancelled_by_operator, false);

  // 11. Operator HUD Stop occurring DURING initial HTTP policy-server startup/health check MUST
  //     be detected against the pre-startup baseline and prevent Scenario 0 from arming!
  const httpMod = await import('node:http');
  const suiteStartupStopOut = await mkdtemp(join(tmpdir(), 'dst-suite-startup-stop-'));
  const ckptStub = join(suiteStartupStopOut, 'stub_ow.pt');
  await writeFile(ckptStub, 'stub-weights-for-health-check', 'utf8');
  const stubSha = await computeFileSha256(ckptStub);
  const bStartupStop = new GameBridge();
  bStartupStop.exchange({ session: 's-startup-stop', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let armAfterStartupStop = 0;
  const mockPolicySrv = httpMod.createServer((req, res) => {
    if (req.url === '/health') {
      // Simulate operator pressing HUD Stop while policy health/startup is in flight!
      bStartupStop.exchange({
        session: 's-startup-stop',
        seq: 2,
        lifecycle: 'in_game',
        observation: baseLiveObs({ guard_stop_seq: 1, guard_stop_reason: 'stopped_by_hud' }),
        results: [],
      });
      res.writeHead(200, { 'content-type': 'application/json' });
      res.end(JSON.stringify({
        ok: true,
        schema_version: 'dst_native_v1.2',
        libdst_rl_loaded: true,
        obs_dim: 2347,
        mask_dim: 2250,
        shard: 'overworld',
        specialist: 'overworld',
        checkpoint: ckptStub,
        checkpoint_sha256: stubSha,
      }));
      return;
    }
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true }));
  });
  await new Promise(resolveListen => mockPolicySrv.listen(0, '127.0.0.1', resolveListen));
  try {
    const { port } = mockPolicySrv.address();
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider'],
      backend: 'http',
      checkpoint: ckptStub,
      policyUrl: `http://127.0.0.1:${port}`,
      hz: 10,
      outDir: suiteStartupStopOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          if (args.active) armAfterStartupStop += 1;
          return bStartupStop.setNativeRlMode(args);
        }
        if (name === 'dst_observe') return bStartupStop.snapshot();
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(armAfterStartupStop, 0, 'HUD Stop during initial policy startup must abort before arming Scenario 0');
    assert.equal(bStartupStop.nativeRlMode.active, false);
    assert.equal(scoreboard.aborted_by_operator, true);
    assert.equal(scoreboard.aborted_reason, 'stopped_by_hud');
    assert.equal(scoreboard.completed_scenarios, 0);
  } finally {
    await new Promise(resolveClose => mockPolicySrv.close(resolveClose));
    await rm(suiteStartupStopOut, { recursive: true, force: true });
  }

  // 12. Live parameter update targeting a newly rearmed activation B BEFORE the next client
  //     heartbeat acknowledges B (client still reports superseded activation A) MUST succeed!
  const bSelfRearm = new GameBridge();
  bSelfRearm.exchange({ session: 's-selfrearm', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const actA = bSelfRearm.setNativeRlMode({ active: true, backend: 'http', port: 8771, hz: 10 });
  bSelfRearm.exchange({
    session: 's-selfrearm',
    seq: 2,
    lifecycle: 'in_game',
    observation: baseLiveObs({ active: true, origin: 'bridge', activation_id: actA.activation_id }),
    results: [],
  });
  const actB = bSelfRearm.setNativeRlMode({ active: true, backend: 'http', port: 8771, hz: 15 });
  assert.notEqual(actB.activation_id, actA.activation_id, 'changing hz must mint activation B');
  // Before client heartbeat arrives (obs still shows A), live waypoint update targeting B MUST succeed:
  const actBLive = bSelfRearm.setNativeRlMode({
    active: true,
    backend: 'http',
    port: 8771,
    hz: 15,
    task_mode: 'evade_escape',
    waypoint: [8, -4],
    expected_activation_id: actB.activation_id,
  });
  assert.equal(actBLive.activation_id, actB.activation_id, 'live update while rearm B awaits heartbeat must preserve B');
  assert.equal(actBLive.task_mode, 2);
  assert.deepEqual(actBLive.waypoint, [8, -4]);

  // 13. Trial startup MUST refuse to reuse or clobber an existing active bridge encounter even
  //     when backend/hz/timeout match (require_idle: true)!
  const bExistingBridge = new GameBridge();
  bExistingBridge.exchange({ session: 's-exist-br', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const existingAct = bExistingBridge.setNativeRlMode({
    active: true,
    backend: 'lua',
    hz: 10,
    timeout_seconds: 5,
    target_ids: ['999'],
  });
  bExistingBridge.exchange({
    session: 's-exist-br',
    seq: 2,
    lifecycle: 'in_game',
    observation: baseLiveObs({ active: true, origin: 'bridge', activation_id: existingAct.activation_id }),
    results: [],
  });
  const resReuseRefused = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') return bExistingBridge.setNativeRlMode(args);
      if (name === 'dst_observe') return bExistingBridge.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    hz: 10,
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_reuse_refused',
    pollIntervalMs: 1,
  });
  assert.equal(resReuseRefused.aborted_before_arm, true);
  assert.equal(resReuseRefused.activation_id, null);
  assert.equal(resReuseRefused.outcome, 'ownership_changed');
  assert.equal(resReuseRefused.cancelled_by_operator, true);
  assert.equal(bExistingBridge.nativeRlMode.active, true, 'existing bridge encounter must NOT be disarmed by refused trial');
  assert.equal(bExistingBridge.nativeRlMode.activation_id, existingAct.activation_id);
  assert.deepEqual(bExistingBridge.nativeRlMode.target_ids, ['999'], 'existing encounter target_ids must remain intact');

  // 14. Zero-step death before activation runs (steps: 0 on cleanup receipt or never delivered)
  //     MUST NOT award 'victory'!
  let zeroStepObs = 0;
  let zeroStepDisarmed = false;
  const resZeroStep = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: 'act-zero-step', ack_guard_stop_seq: 0, bridge_stop_seq: 0 };
        zeroStepDisarmed = true;
        return { active: false };
      }
      if (name === 'dst_observe') {
        zeroStepObs += 1;
        if (zeroStepObs === 1) {
          return { connected: true, session: 's-zstep', lifecycle: 'in_game', observation: baseLiveObs() };
        }
        if (!zeroStepDisarmed) {
          return {
            connected: true,
            session: 's-zstep',
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs({ active: false }),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
          };
        }
        return {
          connected: true,
          session: 's-zstep',
          lifecycle: 'in_game',
          observation: {
            ...baseLiveObs({
              active: false,
              completed_bridge_receipt: {
                seq: 1,
                activation_id: 'act-zero-step',
                handoff_reason: 'disarmed_by_bridge',
                targets_confirmed_dead: ['505'],
                steps: 0,
                actions_dispatched: 0,
              },
            }),
            mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_zero_step',
    pollIntervalMs: 1,
  });
  assert.equal(resZeroStep.outcome, 'target_died_before_policy_step', 'zero-step cleanup receipt must never award victory');
  assert.equal(resZeroStep.steps, 0);

  // 15. Idle manual input (guard_stop_seq increment) arriving on the first in-game heartbeat of a
  //     connecting join MUST NOT cancel the join before arrival verification succeeds!
  const bJoinManual = new GameBridge();
  bJoinManual.exchange({
    session: 's-join-fe',
    seq: 1,
    lifecycle: 'frontend',
    observation: { player: null, world: null, native_rl: { guard_stop_seq: 0 } },
    results: [],
  });
  const joinJob = bJoinManual.command('join', { host: '127.0.0.1', port: 10999 });
  bJoinManual.exchange({
    session: 's-join-fe',
    seq: 2,
    lifecycle: 'frontend',
    observation: { player: null, world: null, native_rl: { guard_stop_seq: 0 } },
    results: [{ id: joinJob.id, status: 'succeeded', result: { connection_started: true } }],
  });
  assert.equal(bJoinManual.action(joinJob.id).status, 'connecting');
  bJoinManual.exchange({
    session: 's-join-game',
    seq: 1,
    lifecycle: 'in_game',
    observation: {
      world: { shard: 'overworld', server_name: 'dev' },
      player: { prefab: 'wilson', controls_enabled: true, health: { current: 150, max: 150 }, movement_prediction: false },
      native_rl: { active: false, ambush_armed: false, guard_stop_seq: 1, guard_stop_reason: 'revoked' },
    },
    results: [],
  });
  assert.equal(bJoinManual.action(joinJob.id).status, 'succeeded', 'idle manual input on first in-game heartbeat must not cancel pending join arrival verification');

  // 16. Explicit unscoped dst_native_rl_mode({ active: false, ambush_armed: false }) between
  //     preflight and trial arming MUST advance bridge_stop_seq and block arming!
  const bExplicitDisarmFence = new GameBridge();
  bExplicitDisarmFence.exchange({ session: 's-edfence', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let injectedExplicitDisarm = false;
  const resExplicitFence = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active && !injectedExplicitDisarm) {
          injectedExplicitDisarm = true;
          bExplicitDisarmFence.setNativeRlMode({ active: false, ambush_armed: false });
        }
        return bExplicitDisarmFence.setNativeRlMode(args);
      }
      if (name === 'dst_observe') return bExplicitDisarmFence.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_explicit_disarm_fence',
    pollIntervalMs: 1,
  });
  assert.equal(bExplicitDisarmFence.nativeRlMode.active, false, 'explicit unscoped disarm before arming must block trial startup');
  assert.equal(resExplicitFence.activation_id, null);
  assert.equal(resExplicitFence.aborted_before_arm, true);
  assert.equal(resExplicitFence.outcome, 'stopped_by_agent');
  assert.equal(resExplicitFence.cancelled_by_operator, true);

  // 17. Pre-policy target death observed at step=0 / actions_dispatched=0 MUST stay
  //     target_died_before_policy_step EVEN IF Lua ticks extra steps before cleanup disarm
  //     so the late cleanup receipt reports positive steps!
  let preDeathObs = 0;
  let preDeathDisarmed = false;
  const resPreDeathLateReceipt = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return { ok: true };
      if (name === 'dst_native_rl_mode') {
        if (args.active) return { active: true, activation_id: 'act-predeath-late', ack_guard_stop_seq: 0, bridge_stop_seq: 0 };
        preDeathDisarmed = true;
        return { active: false };
      }
      if (name === 'dst_observe') {
        preDeathObs += 1;
        if (preDeathObs === 1) {
          return { connected: true, session: 's-predeath', lifecycle: 'in_game', observation: baseLiveObs() };
        }
        if (!preDeathDisarmed) {
          return {
            connected: true,
            session: 's-predeath',
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs({ active: true, activation_id: 'act-predeath-late', step: 0, actions_dispatched: 0 }),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
          };
        }
        // Client ran 4 extra ticks before receiving the cleanup disarm!
        return {
          connected: true,
          session: 's-predeath',
          lifecycle: 'in_game',
          observation: {
            ...baseLiveObs({
              active: false,
              completed_bridge_receipt: {
                seq: 1,
                activation_id: 'act-predeath-late',
                handoff_reason: 'disarmed_by_bridge',
                targets_confirmed_dead: ['505'],
                steps: 4,
                actions_dispatched: 4,
              },
            }),
            mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_predeath_late_receipt',
    pollIntervalMs: 1,
  });
  assert.equal(resPreDeathLateReceipt.outcome, 'target_died_before_policy_step', 'late receipt with extra ticks must NOT overwrite a confirmed pre-policy target death with victory');

  // 18. Ownership rejection (require_idle) MUST happen BEFORE calling resetPolicy or dst_demo_record
  //     so a refused trial never wipes an active HTTP encounter's policy state or stops its recording!
  const bSharedGuard = new GameBridge();
  bSharedGuard.exchange({
    session: 's-shared-guard',
    seq: 1,
    lifecycle: 'in_game',
    observation: baseLiveObs({ active: true, origin: 'hud', activation_id: 'cm-hud-shared' }),
    results: [],
  });
  const resetCalls = [];
  const demoCalls = [];
  const resSharedGuard = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') {
        demoCalls.push(args);
        return { ok: true };
      }
      if (name === 'dst_native_rl_mode') return bSharedGuard.setNativeRlMode(args);
      if (name === 'dst_observe') return bSharedGuard.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    resetPolicy: async body => {
      resetCalls.push(body);
      return { ok: true };
    },
    scenario,
    backend: 'http',
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_shared_guard',
    pollIntervalMs: 1,
  });
  assert.equal(resSharedGuard.aborted_before_arm, true);
  assert.equal(resSharedGuard.outcome, 'ownership_changed');
  assert.equal(resetCalls.length, 0, 'refused trial must NEVER call resetPolicy on shared serve.py');
  assert.equal(demoCalls.length, 0, 'refused trial must NEVER start or stop dst_demo_record');

  // 19. Scoreboard lag_compensation_off MUST be derived from actual evidence (false on
  //     aborted_lag_compensation_not_off, never hardcoded true)!
  const suiteLagViolOut = await mkdtemp(join(tmpdir(), 'dst-suite-lagviol-'));
  try {
    const bSuiteLag = new GameBridge();
    bSuiteLag.exchange({ session: 's-suitelag', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
    const { scoreboard } = await runLiveTrialSuite({
      suite: 'overworld',
      scenarios: ['spider'],
      backend: 'lua',
      hz: 10,
      outDir: suiteLagViolOut,
      pollIntervalMs: 1,
      callTool: async (name, args = {}) => {
        if (name === 'dst_demo_record') return { ok: true };
        if (name === 'dst_native_rl_mode') {
          const res = bSuiteLag.setNativeRlMode(args);
          if (args.active) {
            bSuiteLag.exchange({
              session: 's-suitelag',
              seq: 2,
              lifecycle: 'in_game',
              observation: {
                ...baseLiveObs(),
                player: { health: { current: 150, max: 150 }, movement_prediction: true },
              },
              results: [],
            });
          }
          return res;
        }
        if (name === 'dst_observe') return bSuiteLag.snapshot();
        throw new Error(`Unexpected tool ${name}`);
      },
    });
    assert.equal(scoreboard.trials[0].outcome, 'aborted_lag_compensation_not_off');
    assert.equal(scoreboard.trials[0].lag_compensation_off, false);
    assert.equal(scoreboard.lag_compensation_off, false, 'scoreboard must report lag_compensation_off=false when any trial hit a lag-comp violation');
  } finally {
    await rm(suiteLagViolOut, { recursive: true, force: true });
  }

  // 20. HTTP trial MUST NOT call resetPolicy after arming (racing step 0's reset_hidden=true);
  //     resetPolicy runs ONLY once in post-disarm cleanup scoped to (session, activation_id)!
  const bNoRaceReset = new GameBridge();
  bNoRaceReset.exchange({ session: 's-norace', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resetOrder = [];
  let noRacePolls = 0;
  const resNoRace = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return bNoRaceReset.setDemoRecord(args);
      if (name === 'dst_native_rl_mode') {
        resetOrder.push(args.active ? 'arm' : 'disarm');
        return bNoRaceReset.setNativeRlMode(args);
      }
      if (name === 'dst_observe') {
        noRacePolls += 1;
        if (noRacePolls === 2) {
          bNoRaceReset.exchange({
            session: 's-norace',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs({
              active: false,
              completed_bridge_receipt: {
                seq: 1,
                activation_id: bNoRaceReset.nativeRlMode.activation_id,
                handoff_reason: 'targets_defeated',
                targets_confirmed_dead: ['505'],
                steps: 5,
              },
            }),
            results: [],
          });
        }
        return bNoRaceReset.snapshot();
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    resetPolicy: async body => {
      resetOrder.push({ reset: body });
      return { ok: true };
    },
    scenario,
    backend: 'http',
    policyBase: 'http://127.0.0.1:8771',
    policyPort: 8771,
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_norace_reset',
    pollIntervalMs: 1,
  });
  assert.equal(resNoRace.outcome, 'victory');
  assert.equal(resetOrder.filter(x => typeof x === 'object').length, 1, 'resetPolicy must only run once during post-disarm cleanup');
  assert.equal(resetOrder[0], 'arm');
  assert.equal(resetOrder[1], 'disarm');
  assert.deepEqual(resetOrder[2], { reset: { session: 's-norace', activation_id: resNoRace.activation_id } });

  // 21. External dst_stop disarm returning a 1-step disarmed_by_bridge receipt with confirmed
  //     dead targets MUST stay stopped_by_agent (never promoted to victory)!
  const bExtStopDead = new GameBridge();
  bExtStopDead.exchange({ session: 's-extdead', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  const resExtStopDead = await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return bExtStopDead.setDemoRecord(args);
      if (name === 'dst_native_rl_mode') {
        const res = bExtStopDead.setNativeRlMode(args);
        if (args.active) {
          const stopJob = bExtStopDead.command('stop', {});
          bExtStopDead.exchange({
            session: 's-extdead',
            seq: 2,
            lifecycle: 'in_game',
            observation: {
              ...baseLiveObs({
                active: false,
                completed_bridge_receipt: {
                  seq: 1,
                  activation_id: res.activation_id,
                  handoff_reason: 'disarmed_by_bridge',
                  targets_confirmed_dead: ['505'],
                  steps: 1,
                  actions_dispatched: 1,
                },
              }),
              mobs: [{ target_id: '505', prefab: 'spider', dead: true }],
            },
            results: [{ id: stopJob.id, status: 'succeeded', result: { stopped: true } }],
          });
        }
        return res;
      }
      if (name === 'dst_observe') return bExtStopDead.snapshot();
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_ext_stop_dead',
    pollIntervalMs: 1,
  });
  assert.equal(resExtStopDead.outcome, 'stopped_by_agent', 'external stop receipt with dead target must stay stopped_by_agent, never victory');
  assert.equal(resExtStopDead.cancelled_by_operator, true);
  assert.equal(resExtStopDead.operator_stop_reason, 'stopped_by_agent');

  // 22. Demo recording ownership: (a) if another recording starts between obs0 and trial arming,
  //     require_idle refuses to overwrite it and cleanup leaves it active; (b) if another recording
  //     replaces the trial's recording mid-trial, expected_run_id prevents cleanup from stopping it!
  const bRecRace = new GameBridge();
  bRecRace.exchange({ session: 's-recrace', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let recPolls = 0;
  await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return bRecRace.setDemoRecord(args);
      if (name === 'dst_native_rl_mode') {
        const res = bRecRace.setNativeRlMode(args);
        if (args.active) {
          // Another client starts a recording right before the trial acquires the recorder!
          bRecRace.setDemoRecord({ active: true, run_id: 'other-human-rec', source: 'human', hz: 20, schema: 'arena' });
        }
        return res;
      }
      if (name === 'dst_observe') {
        recPolls += 1;
        if (recPolls === 2) {
          bRecRace.exchange({
            session: 's-recrace',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs({
              active: false,
              completed_bridge_receipt: {
                seq: 1,
                activation_id: bRecRace.nativeRlMode.activation_id,
                handoff_reason: 'targets_defeated',
                targets_confirmed_dead: ['505'],
                steps: 3,
              },
            }),
            results: [],
          });
        }
        return bRecRace.snapshot();
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_rec_race',
    pollIntervalMs: 1,
  });
  assert.equal(bRecRace.demoRecord.active, true, 'pre-existing recording started after obs0 must NOT be overwritten or stopped by trial');
  assert.equal(bRecRace.demoRecord.run_id, 'other-human-rec');

  const bRecReplaced = new GameBridge();
  bRecReplaced.exchange({ session: 's-recrep', seq: 1, lifecycle: 'in_game', observation: baseLiveObs(), results: [] });
  let repPolls = 0;
  await executeLiveTrialCase({
    callTool: async (name, args = {}) => {
      if (name === 'dst_demo_record') return bRecReplaced.setDemoRecord(args);
      if (name === 'dst_native_rl_mode') return bRecReplaced.setNativeRlMode(args);
      if (name === 'dst_observe') {
        repPolls += 1;
        if (repPolls === 2) {
          // Another recording replaces the trial recording mid-combat!
          bRecReplaced.setDemoRecord({ active: true, run_id: 'newer-other-rec', source: 'bot', hz: 20, schema: 'arena' });
          bRecReplaced.exchange({
            session: 's-recrep',
            seq: 2,
            lifecycle: 'in_game',
            observation: baseLiveObs({
              active: false,
              completed_bridge_receipt: {
                seq: 1,
                activation_id: bRecReplaced.nativeRlMode.activation_id,
                handoff_reason: 'targets_defeated',
                targets_confirmed_dead: ['505'],
                steps: 3,
              },
            }),
            results: [],
          });
        }
        return bRecReplaced.snapshot();
      }
      throw new Error(`Unexpected tool ${name}`);
    },
    scenario,
    backend: 'lua',
    timeoutSec: 5,
    outDir: '/tmp',
    stamp: 'test_rec_replaced',
    pollIntervalMs: 1,
  });
  assert.equal(bRecReplaced.demoRecord.active, true, 'newer recording replacing trial recording must NOT be stopped by trial cleanup');
  assert.equal(bRecReplaced.demoRecord.run_id, 'newer-other-rec');
});
