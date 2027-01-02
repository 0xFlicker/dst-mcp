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
return "OK"
`;
    const rc = lauxlib.luaL_dostring(L, to_luastring(script));
    assert.equal(rc, lua.LUA_OK, rc === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(L, -1)));
  } finally {
    lua.lua_close(L);
  }
});
