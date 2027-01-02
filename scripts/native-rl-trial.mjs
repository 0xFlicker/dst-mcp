#!/usr/bin/env node
/**
 * Manifest-driven Live-Trial Champion Suite runner for `dst_native_v1.2`.
 *
 * Supports Overworld, Caves, and Ancient Guardian champion trials against a live
 * Steam DST client + MCP bridge (with Lag Compensation OFF strictly enforced),
 * plus a `--dry-run` inspection mode and a deterministic `--mock-e2e` integration
 * mode that exercises REAL `serve.py` + `libdst_rl` + `native_rl_host.lua` +
 * `recorder.lua` + `GameBridge` + `dst-viewer convert` end-to-end.
 */
import { spawn, spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { mkdir, readdir, stat, writeFile } from 'node:fs/promises';
import net from 'node:net';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import fengari from 'fengari';
import { GameBridge } from '../src/bridge.mjs';

const REPO_ROOT = fileURLToPath(new URL('../', import.meta.url));
const DEFAULT_PYTHON = existsSync(join(REPO_ROOT, '.local/venv/bin/python'))
  ? join(REPO_ROOT, '.local/venv/bin/python')
  : 'python3';
const DEFAULT_VIEWER_BIN = join(
  REPO_ROOT,
  'sim/dst-rust-sim/target/release',
  process.platform === 'win32' ? 'dst-viewer.exe' : 'dst-viewer',
);

export const CHAMPION_SUITES = {
  overworld: {
    shard: 'overworld',
    defaultCheckpoint: join(REPO_ROOT, '.local/native_rl_models/overworld.pt'),
    scenarios: [
      {
        name: 'spider', shard: 'overworld', task_mode: 'fight_clear', timeout_seconds: 90,
        required_mobs: [{ prefabs: ['spider'], min_count: 1 }],
        description: '1x spider basic melee kite & 0-hit check',
      },
      {
        name: 'spider_warrior', shard: 'overworld', task_mode: 'fight_clear', timeout_seconds: 120,
        required_mobs: [
          { prefabs: ['spider'], min_count: 2 },
          { prefabs: ['spider_warrior'], min_count: 1 },
        ],
        description: '2x spider + 1x spider_warrior leap dodge & group kiting',
      },
      {
        name: 'tallbird', shard: 'overworld', task_mode: 'fight_clear', timeout_seconds: 120,
        required_mobs: [{ prefabs: ['tallbird'], min_count: 1 }],
        description: '1x tallbird hit-and-run timing',
      },
      {
        name: 'beefalo_pair', shard: 'overworld', task_mode: 'fight_clear', timeout_seconds: 180,
        required_mobs: [{ prefabs: ['beefalo'], min_count: 2 }],
        description: '2x beefalo herd split & social aggro pull',
      },
      {
        name: 'tallbird_night', shard: 'overworld', task_mode: 'fight_clear', timeout_seconds: 150,
        required_mobs: [{ prefabs: ['tallbird'], min_count: 1 }],
        required_phase: 'night',
        description: 'Night lighting, torch/lantern swap & combat under light',
      },
      {
        name: 'forage_survive_day1', shard: 'overworld', task_mode: 'forage_survive', timeout_seconds: 300,
        required_mobs: [],
        description: '5-min day1 forage, tool/torch craft & night survival',
      },
    ],
  },
  caves: {
    shard: 'caves',
    defaultCheckpoint: join(REPO_ROOT, '.local/native_rl_models/caves.pt'),
    scenarios: [
      {
        name: 'cave_spiders', shard: 'caves', task_mode: 'fight_clear', timeout_seconds: 120,
        required_mobs: [{ prefabs: ['spider_hider', 'spider_spitter', 'spider_dropper'], min_count: 1 }],
        description: 'Cave spiders underground darkness & lantern management',
      },
      {
        name: 'worm_wave', shard: 'caves', task_mode: 'fight_clear', timeout_seconds: 180,
        required_mobs: [{ prefabs: ['worm'], min_count: 3 }],
        description: '3x depths worm multi-target dark kiting',
      },
      {
        name: 'monkey_pack', shard: 'caves', task_mode: 'defend_only', timeout_seconds: 150,
        required_mobs: [{ prefabs: ['monkey'], min_count: 3 }],
        description: '3x nightmare monkey evade/defend & chasm awareness',
      },
      {
        name: 'caves_light_survival', shard: 'caves', task_mode: 'forage_survive', timeout_seconds: 180,
        required_mobs: [],
        description: 'Caves partial lantern + lightbulb ADDFUEL & Charlie survival',
      },
    ],
  },
  ancient_guardian: {
    shard: 'caves',
    defaultCheckpoint: join(REPO_ROOT, '.local/native_rl_models/ag.pt'),
    scenarios: [
      {
        name: 'ancient_guardian',
        shard: 'caves',
        task_mode: 'target_mobs',
        timeout_seconds: 240,
        required_mobs: [{ prefabs: ['minotaur'], min_count: 1 }],
        designate_target_prefab: 'minotaur',
        description: 'Ruins Labyrinth Ancient Guardian pillar-bait, tentacle dodge & kill',
      },
    ],
  },
};

export function normalizeObservedShard(rawShard) {
  if (typeof rawShard !== 'string' || !rawShard.trim()) return null;
  const s = rawShard.trim().toLowerCase();
  if (s === 'surface' || s === 'master' || s === 'overworld') return 'overworld';
  if (s === 'caves' || s === 'cave') return 'caves';
  return null;
}

export function computeFileSha256(filePath) {
  return createHash('sha256').update(readFileSync(filePath)).digest('hex');
}

export function verifyPolicyHealthForScenario(health, scenario, expectedCheckpoint = null, expectedSha256 = null, specialist = null) {
  if (!health || health.ok !== true) {
    throw new Error(`Policy /health is not ready for scenario ${scenario.name}`);
  }
  if (health.schema_version !== 'dst_native_v1.2' || !health.libdst_rl_loaded
    || health.obs_dim !== 2347 || health.mask_dim !== 2250) {
    throw new Error(`Policy /health contract mismatch for ${scenario.name}: ${JSON.stringify(health)}`);
  }
  const targetSpec = (specialist && specialist !== 'auto')
    ? specialist
    : (scenario.suite === 'ancient_guardian' ? 'ag' : scenario.shard);
  const specMap = health.specialists && typeof health.specialists === 'object' ? health.specialists : null;
  let activeEntry = null;
  let resolvedSpecialist = targetSpec ?? null;
  if (specMap) {
    if (targetSpec && Object.hasOwn(specMap, targetSpec)) {
      activeEntry = specMap[targetSpec];
      resolvedSpecialist = targetSpec;
    } else if (specialist && specialist !== 'auto') {
      throw new Error(
        `Policy server for ${scenario.name} does not have requested specialist ${JSON.stringify(specialist)} loaded (loaded: ${Object.keys(specMap).join(', ') || 'none'}).`,
      );
    } else if (Object.keys(specMap).length === 1) {
      const [onlyKey] = Object.keys(specMap);
      activeEntry = specMap[onlyKey];
      resolvedSpecialist = onlyKey;
    } else {
      throw new Error(
        `Policy server for ${scenario.name} does not have specialist ${JSON.stringify(targetSpec)} loaded (loaded: ${Object.keys(specMap).join(', ') || 'none'}).`,
      );
    }
  }
  const actualCheckpoint = activeEntry?.checkpoint ?? health.checkpoint;
  const actualSha256 = activeEntry?.checkpoint_sha256 ?? health.checkpoint_sha256;
  if (typeof actualCheckpoint !== 'string' || !actualCheckpoint.trim()
    || typeof actualSha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(actualSha256)) {
    throw new Error(
      `Policy /health for ${scenario.name} is missing verified checkpoint path or 64-hex checkpoint_sha256.`,
    );
  }
  if (health.shard && health.shard !== 'auto' && health.shard !== scenario.shard) {
    throw new Error(
      `Policy server shard (${health.shard}) does not match scenario ${scenario.name} shard (${scenario.shard}).`,
    );
  }
  const reqCheckpoint = expectedCheckpoint ?? scenario.defaultCheckpoint;
  if (reqCheckpoint && resolve(String(actualCheckpoint)) !== resolve(String(reqCheckpoint))) {
    throw new Error(
      `Policy server checkpoint (${actualCheckpoint}) for specialist ${resolvedSpecialist ?? 'default'} does not match required checkpoint (${reqCheckpoint}) for ${scenario.name}.`,
    );
  }
  let reqSha = null;
  if (expectedSha256 !== null && expectedSha256 !== undefined) {
    if (typeof expectedSha256 !== 'string' || !/^[0-9a-f]{64}$/i.test(expectedSha256)) {
      throw new Error(`Invalid expectedSha256 for ${scenario.name}; expected 64-hex SHA-256 digest.`);
    }
    reqSha = expectedSha256.toLowerCase();
  } else if (reqCheckpoint && existsSync(reqCheckpoint)) {
    reqSha = computeFileSha256(reqCheckpoint).toLowerCase();
  } else {
    throw new Error(
      `Cannot verify checkpoint SHA-256 for ${scenario.name}: ${reqCheckpoint ?? 'checkpoint'} not found on disk (pass --expected-sha256 to verify an external server).`,
    );
  }
  if (actualSha256.toLowerCase() !== reqSha) {
    throw new Error(
      `Policy server checkpoint_sha256 (${actualSha256}) for specialist ${resolvedSpecialist ?? 'default'} does not match expected SHA-256 (${reqSha}) for ${scenario.name}.`,
    );
  }
  return {
    specialist: resolvedSpecialist,
    checkpoint: actualCheckpoint,
    checkpoint_sha256: actualSha256.toLowerCase(),
  };
}

export function verifyLiveScenarioPreconditions(obs, scenario) {
  if (!obs?.connected || obs.lifecycle !== 'in_game') {
    throw new Error(
      `Live scenario ${scenario.name} requires a connected in_game DST client (got connected=${obs?.connected}, lifecycle=${obs?.lifecycle}).`,
    );
  }
  if (obs.observation?.player?.movement_prediction !== false) {
    throw new Error(
      `Refusing to start ${scenario.name} without confirmed Lag Compensation OFF (movement_prediction=${JSON.stringify(obs.observation?.player?.movement_prediction)}).`,
    );
  }
  const observedShard = normalizeObservedShard(obs.observation?.world?.shard);
  if (observedShard !== scenario.shard) {
    throw new Error(
      `Live world shard (${obs.observation?.world?.shard ?? 'unknown'}) does not match scenario ${scenario.name} shard (${scenario.shard}).`,
    );
  }
  if (scenario.required_phase) {
    const rawPhase = obs.observation?.world?.phase;
    const normPhase = typeof rawPhase === 'string' ? rawPhase.trim().toLowerCase() : null;
    if (normPhase !== scenario.required_phase) {
      throw new Error(
        `Scenario ${scenario.name} requires world phase "${scenario.required_phase}" (observed "${rawPhase ?? 'unknown'}").`,
      );
    }
  }
  // Deduplicate visible living mobs/targets by target_id so double-listed entities cannot inflate counts.
  const dedup = new Map();
  let anonIdx = 0;
  for (const list of [obs.observation?.mobs, obs.observation?.targets]) {
    if (!Array.isArray(list)) continue;
    for (const m of list) {
      if (!m || m.dead) continue;
      const key = m.target_id !== undefined && m.target_id !== null
        ? `id:${String(m.target_id)}`
        : `anon:${anonIdx++}`;
      if (!dedup.has(key)) dedup.set(key, m);
    }
  }
  const visibleLiving = [...dedup.values()];

  const encounterTargetIds = [];
  const encounterPositions = [];
  for (const req of scenario.required_mobs ?? []) {
    const wanted = new Set(req.prefabs);
    const matched = visibleLiving.filter(m => wanted.has(m.prefab));
    if (matched.length < req.min_count) {
      throw new Error(
        `Scenario ${scenario.name} requires >= ${req.min_count} live [${req.prefabs.join('|')}] in observation; observed ${matched.length}.`,
      );
    }
    for (const m of matched) {
      if (m.target_id !== undefined && m.target_id !== null) encounterTargetIds.push(String(m.target_id));
      if (Number.isFinite(m.x) && Number.isFinite(m.z)) encounterPositions.push([m.x, m.z]);
    }
  }

  const targetIds = [];
  if (scenario.designate_target_prefab) {
    const matches = visibleLiving.filter(
      m => m.prefab === scenario.designate_target_prefab && m.target_id !== undefined && m.target_id !== null,
    );
    if (matches.length === 0) {
      throw new Error(
        `Scenario ${scenario.name} requires a live designated ${scenario.designate_target_prefab} with target_id; none observed.`,
      );
    }
    for (const m of matches) targetIds.push(String(m.target_id));
  }
  return {
    observedShard,
    targetIds: [...new Set(targetIds)],
    encounterTargetIds: [...new Set([...targetIds, ...encounterTargetIds])],
    encounterPositions,
  };
}

export function parseArgs(argv) {
  const opts = {
    suite: 'overworld',
    scenarios: [],
    backend: 'http',
    specialist: null,
    checkpoint: null,
    expectedSha256: null,
    policyUrl: null,
    bridgeUrl: 'http://127.0.0.1:8766',
    outDir: null,
    hz: 10,
    timeout: null,
    python: DEFAULT_PYTHON,
    viewerBin: DEFAULT_VIEWER_BIN,
    dryRun: false,
    mockE2E: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${arg}`);
      return argv[++i];
    };
    if (arg === '--suite') opts.suite = next();
    else if (arg === '--scenario') opts.scenarios.push(...next().split(',').map(s => s.trim()).filter(Boolean));
    else if (arg === '--backend') opts.backend = next().trim().toLowerCase();
    else if (arg === '--specialist') opts.specialist = next().trim().toLowerCase();
    else if (arg === '--checkpoint') opts.checkpoint = resolve(next());
    else if (arg === '--expected-sha256') opts.expectedSha256 = next().trim();
    else if (arg === '--policy-url') opts.policyUrl = next().replace(/\/+$/, '');
    else if (arg === '--bridge-url') opts.bridgeUrl = next().replace(/\/+$/, '');
    else if (arg === '--out-dir') opts.outDir = resolve(next());
    else if (arg === '--hz') opts.hz = Math.min(20, Math.max(5, Number(next())));
    else if (arg === '--timeout') opts.timeout = Math.min(600, Math.max(5, Number(next())));
    else if (arg === '--python') opts.python = next();
    else if (arg === '--viewer-bin') opts.viewerBin = resolve(next());
    else if (arg === '--dry-run') opts.dryRun = true;
    else if (arg === '--mock-e2e') opts.mockE2E = true;
    else if (arg === '--help' || arg === '-h') opts.help = true;
    else throw new Error(`Unknown argument: ${arg}`);
  }
  return opts;
}

export function resolveScenarios(suite, scenarioFilters = []) {
  const suites = suite === 'all' ? Object.keys(CHAMPION_SUITES) : [suite];
  const entries = [];
  for (const s of suites) {
    if (!Object.hasOwn(CHAMPION_SUITES, s)) {
      throw new Error(`Unknown suite ${JSON.stringify(s)}; expected one of ${Object.keys(CHAMPION_SUITES).join(', ')}, all`);
    }
    for (const sc of CHAMPION_SUITES[s].scenarios) {
      entries.push({ ...sc, suite: s, defaultCheckpoint: CHAMPION_SUITES[s].defaultCheckpoint });
    }
  }
  if (!scenarioFilters.length) return entries;
  const wanted = new Set(scenarioFilters);
  const filtered = entries.filter(sc => wanted.has(sc.name));
  const missing = [...wanted].filter(name => !filtered.some(sc => sc.name === name));
  if (missing.length) {
    throw new Error(`Unknown scenario(s) for suite ${suite}: ${missing.join(', ')}`);
  }
  return filtered;
}

async function allocateFreeLoopbackPort() {
  return await new Promise((resolvePort, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close(err => (err ? reject(err) : resolvePort(port)));
    });
  });
}

async function fetchJson(url, { method = 'GET', body = null, timeoutMs = 5000 } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      method,
      headers: body !== null ? { 'Content-Type': 'application/json' } : undefined,
      body: body !== null ? JSON.stringify(body) : undefined,
      signal: controller.signal,
    });
    const text = await res.text();
    let data = null;
    try { data = JSON.parse(text); } catch { data = { raw: text }; }
    return { status: res.status, ok: res.ok, data };
  } finally {
    clearTimeout(timer);
  }
}

async function waitForPolicyHealth(baseUrl, timeoutMs = 20000) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = null;
  while (Date.now() < deadline) {
    try {
      const res = await fetchJson(`${baseUrl}/health`, { timeoutMs: 2000 });
      if (res.ok && res.data?.ok === true) return res.data;
      lastErr = new Error(`HTTP ${res.status}: ${JSON.stringify(res.data)}`);
    } catch (err) {
      lastErr = err;
    }
    await new Promise(r => setTimeout(r, 150));
  }
  throw new Error(`Policy server at ${baseUrl}/health did not become ready: ${lastErr?.message ?? 'timeout'}`);
}

export async function spawnPolicyServer({
  python = DEFAULT_PYTHON,
  checkpoint,
  specialist = null,
  shard = 'auto',
  port,
  telemetryDir = null,
  device = 'cpu',
  ticksPerStep = 3,
}) {
  const resolvedPort = port ?? (await allocateFreeLoopbackPort());
  const ckptFlag = specialist === 'ag'
    ? '--ag-checkpoint'
    : (specialist === 'caves'
      ? '--caves-checkpoint'
      : (specialist === 'overworld' ? '--overworld-checkpoint' : '--checkpoint'));
  const args = [
    '-m', 'sim.native_train.serve',
    ckptFlag, checkpoint,
    '--host', '127.0.0.1',
    '--port', String(resolvedPort),
    '--shard', shard,
    '--device', device,
    '--ticks-per-step', String(ticksPerStep),
  ];
  if (telemetryDir) args.push('--telemetry-dir', telemetryDir);

  const stderrLines = [];
  const child = spawn(python, args, {
    cwd: REPO_ROOT,
    stdio: ['ignore', 'pipe', 'pipe'],
  });
  child.stderr.on('data', chunk => {
    stderrLines.push(chunk.toString('utf8'));
    if (stderrLines.length > 40) stderrLines.shift();
  });
  const baseUrl = `http://127.0.0.1:${resolvedPort}`;
  try {
    const health = await waitForPolicyHealth(baseUrl, 25000);
    return {
      child,
      port: resolvedPort,
      baseUrl,
      health,
      stop: async () => {
        if (child.exitCode === null && !child.killed) {
          child.kill('SIGTERM');
          await new Promise(r => {
            const t = setTimeout(() => { try { child.kill('SIGKILL'); } catch {} r(); }, 3000);
            child.once('exit', () => { clearTimeout(t); r(); });
          });
        }
      },
    };
  } catch (err) {
    try { child.kill('SIGKILL'); } catch {}
    throw new Error(`${err.message}\nserve.py stderr:\n${stderrLines.join('')}`);
  }
}

export async function runConvertToDstReplay({ viewerBin = DEFAULT_VIEWER_BIN, tracePath, outputPath }) {
  if (!existsSync(viewerBin)) {
    throw new Error(`dst-viewer binary not found at ${viewerBin}`);
  }
  await mkdir(dirname(outputPath), { recursive: true });
  const res = spawnSync(viewerBin, ['convert', '--in', tracePath, '--out', outputPath], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    timeout: 30000,
  });
  if (res.status !== 0) {
    throw new Error(`dst-viewer convert failed (exit ${res.status}): ${res.stderr || res.stdout}`);
  }
  const replayStat = await stat(outputPath);
  const stem = outputPath.replace(/\.dstreplay$/, '').split('/').pop();
  const siblings = await readdir(dirname(outputPath));
  const sidecarName = siblings.find(f => f.startsWith(`${stem}.`) && f.endsWith('.rl.jsonl.zst')) ?? null;
  const sidecarPath = sidecarName ? join(dirname(outputPath), sidecarName) : null;
  const sidecarBytes = sidecarPath ? (await stat(sidecarPath)).size : 0;
  return {
    dstreplay_path: outputPath,
    dstreplay_bytes: replayStat.size,
    telemetry_sidecar_path: sidecarPath,
    telemetry_sidecar_bytes: sidecarBytes,
    stdout: res.stdout.trim(),
  };
}

function createTempCheckpoint(python, outPath) {
  const code = `
import sys
from pathlib import Path
from sim.native_train.model import DstNativeV1ActorCritic, ModelConfig, save_checkpoint
m = DstNativeV1ActorCritic(ModelConfig(d_model=64, n_layers=1, n_heads=2, gru_dim=64))
save_checkpoint(Path(sys.argv[1]), m, training_state={"step": 1})
`;
  const res = spawnSync(python, ['-c', code, outPath], { cwd: REPO_ROOT, encoding: 'utf8', timeout: 30000 });
  if (res.status !== 0) {
    throw new Error(`Failed to synthesize mock checkpoint: ${res.stderr || res.stdout}`);
  }
}

/**
 * Deterministic end-to-end verification using REAL:
 *  - `sim/native_train/serve.py` + `libdst_rl` C-ABI `dst_encode_client_snapshot_json`
 *  - `mod/scripts/dst_mcp/native_rl_host.lua` + `mod/scripts/dst_mcp/recorder.lua` in Fengari Lua
 *  - `src/bridge.mjs` (`GameBridge.setNativeRlMode`, Lag Comp OFF gate, session/disarm)
 *  - `dst-viewer convert` -> compact `.dstreplay` + companion `.rl.jsonl.zst`
 */
export async function runMockE2E({
  outDir,
  suite = 'overworld',
  scenarios = [],
  checkpoint = null,
  python = DEFAULT_PYTHON,
  viewerBin = DEFAULT_VIEWER_BIN,
  hz = 10,
  steps = 6,
} = {}) {
  const targetDir = outDir ? resolve(outDir) : join(REPO_ROOT, '.local/live-trials/mock-e2e');
  await mkdir(targetDir, { recursive: true });
  const selected = resolveScenarios(suite, scenarios);
  const scenario = selected[0];

  let ckptPath = checkpoint;
  if (!ckptPath) {
    if (existsSync(scenario.defaultCheckpoint)) {
      ckptPath = scenario.defaultCheckpoint;
    } else {
      ckptPath = join(targetDir, 'mock_v12_ckpt.pt');
      createTempCheckpoint(python, ckptPath);
    }
  }

  const telemetryDir = join(targetDir, 'serve-telemetry');
  const srv = await spawnPolicyServer({
    python,
    checkpoint: ckptPath,
    shard: scenario.shard,
    telemetryDir,
    device: 'cpu',
  });

  try {
    if (srv.health.schema_version !== 'dst_native_v1.2' || !srv.health.libdst_rl_loaded
      || srv.health.obs_dim !== 2347 || srv.health.mask_dim !== 2250) {
      throw new Error(`Policy /health contract mismatch: ${JSON.stringify(srv.health)}`);
    }

    // Verify GameBridge Lag Compensation OFF gate & dst_native_rl_mode lifecycle.
    let fakeNow = 1_700_000_000_000;
    const bridge = new GameBridge({ clock: () => fakeNow });
    const baseObs = {
      world: { shard: scenario.shard === 'caves' ? 'caves' : 'surface', id: 'mock-world-1' },
      player: {
        x: 0, z: 0, controls_enabled: true, movement_prediction: true,
        health: { current: 150, max: 150 },
      },
      inventory: { equipped: {}, items: [] },
      mobs: [],
      targets: [],
    };
    bridge.exchange({ session: 'mock-s1', seq: 1, lifecycle: 'in_game', observation: baseObs, results: [] });

    let lagCompBlocked = false;
    try {
      bridge.setNativeRlMode({ active: true, port: srv.port, hz, task_mode: scenario.task_mode });
    } catch (err) {
      lagCompBlocked = /Lag Compensation/i.test(err.message);
    }
    if (!lagCompBlocked) {
      throw new Error('GameBridge failed to reject dst_native_rl_mode when Lag Compensation is ON');
    }

    // Flip Lag Compensation OFF and arm native_rl + demo recording!
    fakeNow += 100;
    bridge.exchange({
      session: 'mock-s1',
      seq: 2,
      lifecycle: 'in_game',
      observation: { ...baseObs, player: { ...baseObs.player, movement_prediction: false } },
      results: [],
    });
    const runId = `mock_${scenario.name}`;
    bridge.setDemoRecord({ active: true, run_id: runId, source: 'bot', hz: 20, schema: 'arena' });
    const armed = bridge.setNativeRlMode({
      active: true,
      port: srv.port,
      hz,
      task_mode: scenario.task_mode,
      target_ids: ['999'],
      timeout_seconds: 60,
      expected_session: 'mock-s1',
    });
    if (!armed.active || !armed.activation_id) {
      throw new Error('GameBridge failed to arm native_rl_mode with Lag Compensation OFF');
    }

    // Execute REAL native_rl_host.lua + recorder.lua inside Fengari Lua, calling REAL serve.py /act!
    const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
    const L = lauxlib.luaL_newstate();
    lualib.luaL_openlibs(L);

    const pendingHttp = [];
    const uploadedFrames = [];
    const recordedRpcs = [];

    try {
      const hostSource = readFileSync(join(REPO_ROOT, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8');
      const recorderSource = readFileSync(join(REPO_ROOT, 'mod/scripts/dst_mcp/recorder.lua'), 'utf8');

      const luaDriver = `
local function json_escape(s)
  return s:gsub('\\\\', '\\\\\\\\'):gsub('"', '\\\\"'):gsub('\\n', '\\\\n'):gsub('\\r', '\\\\r'):gsub('\\t', '\\\\t')
end
local function is_array(t)
  local n = 0
  for k, _ in pairs(t) do
    if type(k) ~= "number" or k < 1 or math.floor(k) ~= k then return false end
    if k > n then n = k end
  end
  return n == #t
end
local function encode_val(v)
  local tv = type(v)
  if tv == "nil" then return "null"
  elseif tv == "boolean" then return v and "true" or "false"
  elseif tv == "number" then
    if v ~= v or v == math.huge or v == -math.huge then return "0" end
    return tostring(v)
  elseif tv == "string" then return '"' .. json_escape(v) .. '"'
  elseif tv == "table" then
    if next(v) == nil then return "[]" end
    if is_array(v) then
      local out = {}
      for i = 1, #v do out[i] = encode_val(v[i]) end
      return "[" .. table.concat(out, ",") .. "]"
    else
      local out = {}
      for k, val in pairs(v) do
        if val ~= nil then
          out[#out + 1] = '"' .. json_escape(tostring(k)) .. '":' .. encode_val(val)
        end
      end
      return "{" .. table.concat(out, ",") .. "}"
    end
  end
  return "null"
end

-- Simple JS bridge placeholders populated from Node
MOCK_HTTP_QUEUE = {}
MOCK_HTTP_CBS = {}
MOCK_DEMO_BATCHES = {}
MOCK_RPCS = {}
local sim_t = 0.0
local function now() return sim_t end

local function make_ent(opts)
  local tags = {}
  for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
  local ent = {
    GUID = opts.guid,
    prefab = opts.prefab,
    Network = {},
    entity = {
      GetParent = function() return nil end,
      IsVisible = function() return true end,
    },
    Transform = {
      GetWorldPosition = function() return opts.x or 0, 0, opts.z or 0 end,
      GetRotation = function() return opts.rot or 0 end,
    },
    Physics = { GetRadius = function() return opts.radius or 0.5 end },
    AnimState = {
      GetCurrentAnimationFrame = function() return opts.frame or 0 end,
      IsCurrentAnimation = function(_, n) return n == (opts.anim or "idle_loop") end,
    },
    Light = opts.light_r and {
      IsEnabled = function() return true end,
      GetCalculatedRadius = function() return opts.light_r end,
    } or nil,
    IsValid = function() return true end,
    HasTag = function(_, tg) return tags[tg] == true end,
    replica = opts.replica or {},
    components = opts.components or {},
  }
  return ent
end

local px, pz = 0.0, 0.0
local player = make_ent({
  guid = 1, prefab = "wilson", x = 0, z = 0, rot = 0, anim = "idle_loop",
  tags = {"player", "character"},
  components = { playercontroller = { locomotor = nil } },
})
player.Transform.GetWorldPosition = function() return px, 0, pz end
player.GetTemperature = function() return 25.0 end
player.LightWatcher = { IsInLight = function() return true end, GetLightValue = function() return 1.0 end }
player.CanSeePointOnMiniMap = function(_, wx, _, wz) return (wx - px)^2 + (wz - pz)^2 <= 24*24 end

local axe = make_ent({
  guid = 10, prefab = "axe", tags = {"_equippable", "CHOP_tool"},
  replica = {
    equippable = { EquipSlot = function() return "hands" end, ShouldPreventUnequipping = function() return false end, IsRestricted = function() return false end },
    inventoryitem = { classified = { percentused = { value = function() return 80 end } } },
  },
})
local spider = make_ent({
  guid = 999, prefab = "spider", x = 4.5, z = -1.0, rot = 180, anim = "atk", frame = 5, radius = 0.5,
  tags = {"_combat", "monster", "hostile", "attack"},
  replica = { combat = { GetTarget = function() return player end } },
})
local twig = make_ent({
  guid = 200, prefab = "twigs", x = 2.0, z = 2.0, radius = 0.25,
  tags = {"_inventoryitem", "BURNABLE_fuel"},
  replica = { inventoryitem = { CanBePickedUp = function() return true end } },
})

player.replica = {
  health = { GetCurrent = function() return 150 end, Max = function() return 150 end },
  hunger = { GetCurrent = function() return 140 end, Max = function() return 150 end },
  sanity = { GetCurrent = function() return 190 end, Max = function() return 200 end },
  moisture = { GetMoisturePercent = function() return 0.0 end },
  inventory = {
    GetEquippedItem = function(_, slot) if slot == "hands" then return axe end return nil end,
    GetItems = function() return {} end,
    GetNumSlots = function() return 15 end,
    GetActiveItem = function() return nil end,
    IsHeavyLifting = function() return false end,
  },
  builder = {
    IsBusy = function() return false end,
    KnowsRecipe = function(_, name) return name == "torch" end,
    CanBuild = function(_, name) return name == "torch" end,
  },
}

GLOBAL = {
  pcall = pcall, pairs = pairs, ipairs = ipairs, type = type,
  tostring = tostring, tonumber = tonumber, math = math, table = table,
  walltime = function() return sim_t end,
  APP_VERSION = 768999,
  EQUIPSLOTS = { HANDS = "hands", HEAD = "head", BODY = "body" },
  ACTIONS = {
    ATTACK = { code = 1, id = "ATTACK" },
    PICKUP = { code = 2, id = "PICKUP" },
    EQUIP = { code = 3, id = "EQUIP" },
    UNEQUIP = { code = 4, id = "UNEQUIP" },
    EAT = { code = 5, id = "EAT" },
    BUILD = { code = 6, id = "BUILD" },
  },
  RPC = {
    DirectWalking = "DirectWalking",
    StopWalking = "StopWalking",
    LeftClick = "LeftClick",
    RightClick = "RightClick",
    UseItemFromInvTile = "UseItemFromInvTile",
    DropItemFromInvTile = "DropItemFromInvTile",
    ControllerUseItemOnItemFromInvTile = "ControllerUseItemOnItemFromInvTile",
    ControllerUseItemOnSceneFromInvTile = "ControllerUseItemOnSceneFromInvTile",
    MakeRecipeFromMenu = "MakeRecipeFromMenu",
  },
  AllRecipes = {
    torch = { name = "torch", rpc_id = 42, sortkey = 1, ingredients = {1, 2} },
  },
  Ents = { [1] = player, [10] = axe, [200] = twig, [999] = spider },
  ThePlayer = player,
  TheNet = { GetSessionIdentifier = function() return "mock-world-1" end },
  TheWorld = {
    HasTag = function(_, tg) return tg == "cave" and MOCK_IS_CAVES end,
    state = { isday = not MOCK_IS_CAVES, isdusk = false, isnight = MOCK_IS_CAVES, timeinphase = 0.25, cycles = 1, season = "autumn", israining = false },
    Map = {
      IsPassableAtPoint = function() return true end,
      GetTileAtPoint = function() return 6 end,
    },
    GroundCreep = { OnCreep = function() return false end },
  },
  RoadManager = { IsOnRoad = function() return false end },
  TheSim = {
    FindEntities = function() return { player, spider, twig } end,
    GetLightAtPoint = function() return 1.0 end,
    QueryServer = function(_, url, cb, method, payload)
      if url:find("/demo", 1, true) then
        MOCK_DEMO_BATCHES[#MOCK_DEMO_BATCHES + 1] = payload
        if cb then cb("{}", true, 200) end
      else
        local id = #MOCK_HTTP_QUEUE + 1
        MOCK_HTTP_QUEUE[id] = { id = id, url = url, payload = payload }
        MOCK_HTTP_CBS[id] = cb
      end
    end,
  },
  CanEntitySeePoint = function() return true end,
  TheGlobalInstance = {
    DoStaticPeriodicTask = function(_, period, fn)
      local task = { period = period, fn = fn, cancelled = false }
      task.Cancel = function(self) self.cancelled = true end
      return task
    end,
  },
  SendRPCToServer = function(rpc, a, b, c)
    MOCK_RPCS[#MOCK_RPCS + 1] = tostring(rpc)
    if rpc == "DirectWalking" and type(a) == "number" and type(b) == "number" then
      px = px + a * 0.4
      pz = pz + b * 0.4
    end
  end,
  json = {
    encode_compliant = encode_val,
    decode = function(s) return NODE_JSON_DECODE(s) end,
  },
}

local native_rl = {}
local demo_rec = { active = false, run_id = nil, source = "bot", hz = 20, seq = 0, buffer = {}, rpcs = {}, ghost_frames = 0 }
local host = assert(load(HOST_SRC, "@native_rl_host.lua"))()
host.bind({
  G = GLOBAL, session = "mock-s1", now = now, lifecycle = function() return "in_game" end,
  report_error = function(e) error("report_error: " .. tostring(e)) end,
  stop_player = function() end,
  native_rl = native_rl,
  http_url_valid = function(u) return type(u) == "string" and u:find("^http://127%.0%.0%.1:%d+/act$") ~= nil end,
  native_rl_default_url = function(p) return "http://127.0.0.1:" .. tostring(p or 8771) .. "/act" end,
  http_post_act = function(url, payload, cb) GLOBAL.TheSim:QueryServer(url, cb, "POST", payload) end,
})
assert(load(RECORDER_SRC, "@recorder.lua"))()
DST_MCP_Recorder(demo_rec, "mock-s1", now, function() return "in_game" end,
  function() return { items = {}, counts = {}, equipped = {} } end,
  function() return nil end, { combat_species = {} },
  function(e) error("recorder_error: " .. tostring(e)) end, nil, native_rl)

MOCK_ARM = function(url, act_id, mode, run_id)
  demo_rec.sync({ active = true, run_id = run_id, source = "bot", hz = 20, schema = "arena" })
  native_rl.sync({ active = true, url = url, hz = 10, task_mode = mode, activation_id = act_id, target_ids = {"999"}, timeout_seconds = 60 })
end
MOCK_STEP_BEGIN = function()
  sim_t = sim_t + 0.1
  native_rl.tick()
end
MOCK_DELIVER_HTTP = function(id, body, ok, code)
  local cb = MOCK_HTTP_CBS[id]
  MOCK_HTTP_CBS[id] = nil
  if cb then cb(body, ok, code) end
  if demo_rec.task and demo_rec.task.fn then demo_rec.task.fn() end
end
MOCK_FINISH = function()
  native_rl.stop("mock_complete")
  demo_rec.sync({ active = false })
  return encode_val(native_rl.snapshot())
end
`;

      // Provide JSON.parse bridge from JS into Lua
      function pushJsToLua(Lstate, val) {
        if (val === null || val === undefined) {
          lua.lua_pushnil(Lstate);
        } else if (typeof val === 'boolean') {
          lua.lua_pushboolean(Lstate, val);
        } else if (typeof val === 'number') {
          lua.lua_pushnumber(Lstate, val);
        } else if (typeof val === 'string') {
          lua.lua_pushstring(Lstate, to_luastring(val));
        } else if (Array.isArray(val)) {
          lua.lua_createtable(Lstate, val.length, 0);
          for (let i = 0; i < val.length; i++) {
            pushJsToLua(Lstate, val[i]);
            lua.lua_rawseti(Lstate, -2, i + 1);
          }
        } else if (typeof val === 'object') {
          lua.lua_newtable(Lstate);
          for (const [k, v] of Object.entries(val)) {
            if (v === undefined) continue;
            lua.lua_pushstring(Lstate, to_luastring(k));
            pushJsToLua(Lstate, v);
            lua.lua_settable(Lstate, -3);
          }
        } else {
          lua.lua_pushnil(Lstate);
        }
      }

      lua.lua_pushboolean(L, scenario.shard === 'caves');
      lua.lua_setglobal(L, to_luastring('MOCK_IS_CAVES'));
      lua.lua_pushstring(L, to_luastring(hostSource));
      lua.lua_setglobal(L, to_luastring('HOST_SRC'));
      lua.lua_pushstring(L, to_luastring(recorderSource));
      lua.lua_setglobal(L, to_luastring('RECORDER_SRC'));
      lua.lua_pushcfunction(L, Lstate => {
        const s = to_jsstring(lauxlib.luaL_checkstring(Lstate, 1));
        pushJsToLua(Lstate, JSON.parse(s));
        return 1;
      });
      lua.lua_setglobal(L, to_luastring('NODE_JSON_DECODE'));

      const initRc = lauxlib.luaL_dostring(L, to_luastring(luaDriver));
      if (initRc !== lua.LUA_OK) {
        throw new Error(`Lua mock driver init failed: ${to_jsstring(lua.lua_tolstring(L, -1))}`);
      }

      // Arm in Lua
      lua.lua_getglobal(L, to_luastring('MOCK_ARM'));
      lua.lua_pushstring(L, to_luastring(`${srv.baseUrl}/act`));
      lua.lua_pushstring(L, to_luastring(armed.activation_id));
      lua.lua_pushinteger(L, armed.task_mode);
      lua.lua_pushstring(L, to_luastring(runId));
      if (lua.lua_pcall(L, 4, 0, 0) !== lua.LUA_OK) {
        throw new Error(`MOCK_ARM failed: ${to_jsstring(lua.lua_tolstring(L, -1))}`);
      }

      // Step N ticks, posting each real Lua snapshot to REAL serve.py /act!
      let delivered = 0;
      for (let s = 0; s < steps; s++) {
        lua.lua_getglobal(L, to_luastring('MOCK_STEP_BEGIN'));
        if (lua.lua_pcall(L, 0, 0, 0) !== lua.LUA_OK) {
          throw new Error(`MOCK_STEP_BEGIN failed: ${to_jsstring(lua.lua_tolstring(L, -1))}`);
        }
        lua.lua_getglobal(L, to_luastring('MOCK_HTTP_QUEUE'));
        const qlen = lua.lua_rawlen(L, -1);
        for (let idx = delivered + 1; idx <= qlen; idx++) {
          lua.lua_rawgeti(L, -1, idx);
          lua.lua_getfield(L, -1, to_luastring('url'));
          const reqUrl = to_jsstring(lua.lua_tolstring(L, -1));
          lua.lua_pop(L, 1);
          lua.lua_getfield(L, -1, to_luastring('payload'));
          const reqPayload = to_jsstring(lua.lua_tolstring(L, -1));
          lua.lua_pop(L, 2);
          pendingHttp.push({ idx, url: reqUrl, payload: reqPayload });
        }
        lua.lua_pop(L, 1);

        while (pendingHttp.length > 0) {
          const req = pendingHttp.shift();
          const res = await fetchJson(req.url, { method: 'POST', body: JSON.parse(req.payload), timeoutMs: 10000 });
          if (!res.ok || res.data?.ok !== true) {
            throw new Error(`serve.py /act failed on step ${s}: HTTP ${res.status} ${JSON.stringify(res.data)}`);
          }
          delivered = req.idx;
          lua.lua_getglobal(L, to_luastring('MOCK_DELIVER_HTTP'));
          lua.lua_pushinteger(L, req.idx);
          lua.lua_pushstring(L, to_luastring(JSON.stringify(res.data)));
          lua.lua_pushboolean(L, true);
          lua.lua_pushinteger(L, res.status);
          if (lua.lua_pcall(L, 4, 0, 0) !== lua.LUA_OK) {
            throw new Error(`MOCK_DELIVER_HTTP failed: ${to_jsstring(lua.lua_tolstring(L, -1))}`);
          }
        }
      }

      // Finish and read final snapshot + uploaded demo batches + RPCs
      lua.lua_getglobal(L, to_luastring('MOCK_FINISH'));
      if (lua.lua_pcall(L, 0, 1, 0) !== lua.LUA_OK) {
        throw new Error(`MOCK_FINISH failed: ${to_jsstring(lua.lua_tolstring(L, -1))}`);
      }
      const finalSnap = JSON.parse(to_jsstring(lua.lua_tolstring(L, -1)));
      lua.lua_pop(L, 1);

      lua.lua_getglobal(L, to_luastring('MOCK_DEMO_BATCHES'));
      const bCount = lua.lua_rawlen(L, -1);
      for (let i = 1; i <= bCount; i++) {
        lua.lua_rawgeti(L, -1, i);
        const batch = JSON.parse(to_jsstring(lua.lua_tolstring(L, -1)));
        lua.lua_pop(L, 1);
        for (const f of batch.frames ?? []) uploadedFrames.push(f);
      }
      lua.lua_pop(L, 1);

      lua.lua_getglobal(L, to_luastring('MOCK_RPCS'));
      const rCount = lua.lua_rawlen(L, -1);
      for (let i = 1; i <= rCount; i++) {
        lua.lua_rawgeti(L, -1, i);
        recordedRpcs.push(to_jsstring(lua.lua_tolstring(L, -1)));
        lua.lua_pop(L, 1);
      }
      lua.lua_pop(L, 1);

      // Reset serve.py session to flush serve.py's own .rl.jsonl.zst sidecar too
      const rstRes = await fetchJson(`${srv.baseUrl}/reset`, {
        method: 'POST',
        body: { session: 'mock-s1', activation_id: armed.activation_id },
      });

      // Write captured live recorder frames to JSONL & convert via REAL dst-viewer convert!
      const tracePath = join(targetDir, `${runId}.jsonl`);
      await writeFile(tracePath, uploadedFrames.map(f => JSON.stringify(f)).join('\n') + '\n', 'utf8');
      const dstreplayOut = join(targetDir, `${runId}.dstreplay`);
      const convertReport = await runConvertToDstReplay({ viewerBin, tracePath, outputPath: dstreplayOut });

      // Disarm on bridge and verify clean receipt
      fakeNow += 100;
      bridge.exchange({
        session: 'mock-s1',
        seq: 3,
        lifecycle: 'in_game',
        observation: {
          ...baseObs,
          player: { ...baseObs.player, movement_prediction: false },
          native_rl: finalSnap,
        },
        results: [],
      });
      const bridgeSnap = bridge.snapshot();

      const framesWithRl = uploadedFrames.filter(f => f.policy && f.action && f.rl_policy).length;
      const scoreboard = {
        mode: 'mock_e2e',
        schema_version: srv.health.schema_version,
        suite,
        checkpoint: srv.health.checkpoint,
        checkpoint_sha256: srv.health.checkpoint_sha256,
        lag_compensation_off_enforced: lagCompBlocked,
        bridge_disarmed_on_receipt: bridgeSnap.native_rl_mode.active === false,
        trials: [
          {
            scenario: scenario.name,
            shard: scenario.shard,
            task_mode: scenario.task_mode,
            outcome: 'mock_verified',
            steps: finalSnap.step,
            actions_dispatched: finalSnap.actions_dispatched,
            rpcs_emitted: recordedRpcs.length,
            hits_taken: finalSnap.hits_taken,
            damage_taken: finalSnap.damage_taken,
            charlie_verified: finalSnap.charlie_telemetry_available === true,
            charlie_hits: finalSnap.charlie_telemetry_available === true ? (finalSnap.charlie_hits ?? 0) : null,
            rtt_last_ms: finalSnap.rtt_last_ms,
            rtt_max_ms: finalSnap.rtt_max_ms,
            recorded_frames: uploadedFrames.length,
            recorded_rl_frames: framesWithRl,
            trace_path: tracePath,
            dstreplay_path: convertReport.dstreplay_path,
            dstreplay_bytes: convertReport.dstreplay_bytes,
            telemetry_sidecar_path: convertReport.telemetry_sidecar_path,
            telemetry_sidecar_bytes: convertReport.telemetry_sidecar_bytes,
            serve_flushed_telemetry: rstRes.data?.flushed_telemetry ?? [],
            coherence_ok:
              finalSnap.step === steps
              && framesWithRl === steps
              && convertReport.dstreplay_bytes > 0
              && convertReport.telemetry_sidecar_bytes > 0,
          },
        ],
      };
      const scoreboardPath = join(targetDir, 'scoreboard.json');
      await writeFile(scoreboardPath, JSON.stringify(scoreboard, null, 2) + '\n', 'utf8');
      if (!scoreboard.trials[0].coherence_ok) {
        throw new Error(`Mock E2E coherence check failed: ${JSON.stringify(scoreboard.trials[0])}`);
      }
      return { scoreboard, scoreboardPath };
    } finally {
      lua.lua_close(L);
    }
  } finally {
    await srv.stop();
  }
}

export function matchActivationReceipt(nrl, activationId) {
  if (!nrl || !activationId) return null;
  if (nrl.completed_bridge_receipt?.activation_id === activationId) return nrl.completed_bridge_receipt;
  if (nrl.last_receipt?.activation_id === activationId) return nrl.last_receipt;
  return null;
}

function isCurrentActivationLagCompInvalid(obs, activationId) {
  const bridgeMode = obs?.native_rl_mode;
  if (
    activationId
    && bridgeMode?.last_disarmed_activation_id === activationId
    && bridgeMode?.last_disarmed_reason === 'lag_compensation_not_confirmed_off'
  ) {
    return true;
  }
  const nrl = obs?.observation?.native_rl;
  const supersededByActive = Boolean(nrl?.active === true && nrl?.activation_id && nrl.activation_id !== activationId);
  const supersededByReceipt = Boolean(nrl?.last_receipt?.activation_id && nrl.last_receipt.activation_id !== activationId);
  if (supersededByActive || supersededByReceipt) return false;
  return obs?.lifecycle === 'in_game' && obs?.observation?.player?.movement_prediction !== false;
}

function classifyMatchedReceiptOutcome(
  receipt,
  {
    isCombatTrial,
    trackedIds,
    confirmedDeadIds,
    currentOutcome = null,
    lagCompInvalid = false,
    confirmedDeadBeforeFirstStep = false,
    runnerInitiatedCleanup = false,
    externalDisarmOutcome = null,
  },
) {
  const hr = receipt.handoff_reason ?? 'completed';
  if (hr === 'player_dead' || hr === 'player_died' || hr === 'Player has no health') {
    return 'death';
  }
  if (
    hr === 'lag_compensation_not_confirmed_off'
    || currentOutcome === 'aborted_lag_compensation_not_off'
    || (lagCompInvalid && ['disarmed_by_bridge', 'init_failed', 'targets_defeated', 'guardian_killed', 'threats_cleared', 'completed', 'timeout'].includes(hr))
  ) {
    return 'aborted_lag_compensation_not_off';
  }
  if (hr === 'disarmed_by_bridge' && !runnerInitiatedCleanup) {
    return externalDisarmOutcome ?? 'disarmed_by_bridge';
  }
  if (['targets_defeated', 'guardian_killed', 'threats_cleared', 'disarmed_by_bridge', 'completed', 'timeout'].includes(hr)) {
    if (isCombatTrial) {
      if (Array.isArray(receipt.targets_confirmed_dead)) {
        for (const did of receipt.targets_confirmed_dead) {
          if (trackedIds.has(String(did))) confirmedDeadIds.add(String(did));
        }
      }
      if (confirmedDeadIds.size >= trackedIds.size) {
        if (confirmedDeadBeforeFirstStep) {
          return 'target_died_before_policy_step';
        }
        const receiptSteps = Number(receipt.steps);
        const receiptActions = Number(receipt.actions_dispatched);
        const receiptRan = (Number.isFinite(receiptSteps) && receiptSteps > 0)
          || (Number.isFinite(receiptActions) && receiptActions > 0);
        return receiptRan ? 'victory' : 'target_died_before_policy_step';
      }
      if (['targets_defeated', 'guardian_killed'].includes(hr)) return 'unconfirmed_targets';
    }
    if (hr === 'disarmed_by_bridge' && currentOutcome) return currentOutcome;
    return hr;
  }
  return hr;
}

export function isOperatorCancellationOutcome(outcome) {
  if (typeof outcome !== 'string') return false;
  return outcome === 'stopped_by_hud'
    || outcome === 'revoked_manual_takeover'
    || outcome === 'revoked'
    || outcome === 'stopped_by_agent'
    || outcome === 'toggled_off'
    || outcome === 'passive_guard_off'
    || outcome === 'stopped_by_user'
    || outcome === 'rearmed'
    || outcome === 'ownership_changed'
    || outcome === 'session_changed'
    || outcome.startsWith('cancelled_');
}

function isExternalDisarmHandoffReason(handoffReason) {
  if (typeof handoffReason !== 'string') return false;
  return handoffReason === 'disarmed_by_bridge'
    || isOperatorCancellationOutcome(handoffReason);
}

function detectGuardStopOutcome(nrl, baselineGuardStopSeq, activationId) {
  if (!nrl || typeof nrl !== 'object') return null;
  const obsGuardStopSeq = Number(nrl.guard_stop_seq) || 0;
  if (obsGuardStopSeq > baselineGuardStopSeq) {
    const reason = typeof nrl.guard_stop_reason === 'string' && nrl.guard_stop_reason.trim()
      ? nrl.guard_stop_reason.trim()
      : 'stopped_by_hud';
    if (reason === 'stopped_by_hud') return 'stopped_by_hud';
    if (reason === 'revoked') return 'revoked_manual_takeover';
    return `cancelled_${reason}`;
  }
  if (activationId && nrl.revoked_activation_id === activationId) {
    if (nrl.revoked_status === 'failed') return null;
    if (
      nrl.revoked_status === 'cancelled'
      || /manual|takeover|hud/i.test(String(nrl.revoked_reason ?? ''))
    ) {
      return 'revoked_manual_takeover';
    }
    return null;
  }
  return null;
}

function classifyBridgeDisarmReason(reason) {
  if (typeof reason !== 'string' || !reason.trim()) return 'disarmed_by_bridge';
  const clean = reason.trim();
  if (clean === 'stop_requested') return 'stopped_by_agent';
  if (clean === 'manual_disarm') return 'disarmed_by_bridge';
  if (clean === 'rearmed') return 'rearmed';
  if (clean === 'ownership_changed') return 'ownership_changed';
  if (clean === 'session_changed') return 'session_changed';
  if (clean === 'manual_takeover_or_session_mismatch' || clean === 'revoked') return 'revoked_manual_takeover';
  if (clean === 'stopped_by_hud') return 'stopped_by_hud';
  if (clean === 'disabled') return 'disarmed_by_bridge';
  return null;
}

export async function executeLiveTrialCase({
  callTool,
  scenario,
  backend = 'http',
  specialist = null,
  policyBase,
  policyPort,
  hz = 10,
  timeoutSec,
  outDir,
  viewerBin = DEFAULT_VIEWER_BIN,
  stamp,
  pollIntervalMs = 500,
  initialObs = null,
  expectedSession: suiteExpectedSession = null,
  baselineGuardStopSeq: suiteBaselineGuardStopSeq = null,
  baselineBridgeStopSeq: suiteBaselineBridgeStopSeq = null,
  resetPolicy = async (body = {}) => (policyBase ? fetchJson(`${policyBase}/reset`, { method: 'POST', body }) : null),
}) {
  const obs0 = initialObs ?? await callTool('dst_observe', { raw: true });
  const obs0GuardStopSeq = Number(obs0.observation?.native_rl?.guard_stop_seq) || 0;
  const obs0BridgeStopSeq = Number(obs0.native_rl_mode?.bridge_stop_seq) || 0;
  const obs0LagCompOff = typeof obs0.observation?.player?.movement_prediction === 'boolean'
    ? (obs0.observation.player.movement_prediction === false)
    : null;
  if (suiteExpectedSession !== null && obs0.session !== suiteExpectedSession) {
    return {
      scenario: scenario.name,
      shard: scenario.shard,
      task_mode: scenario.task_mode,
      session: obs0.session ?? null,
      target_ids: [],
      activation_id: null,
      disarm_error: null,
      receipt_matched: false,
      outcome: 'session_changed',
      cancelled_by_operator: true,
      operator_stop_reason: 'session_changed',
      aborted_before_arm: true,
      lag_compensation_off: obs0LagCompOff === false ? false : null,
      final_guard_stop_seq: obs0GuardStopSeq,
      final_bridge_stop_seq: obs0BridgeStopSeq,
      steps: null,
      actions_dispatched: null,
      hits_taken: null,
      damage_taken: null,
      charlie_verified: false,
      charlie_hits: null,
      rtt_last_ms: null,
      rtt_max_ms: null,
      duration_s: 0,
      trace_path: null,
      dstreplay_path: null,
      telemetry_sidecar_path: null,
    };
  }
  if (suiteBaselineGuardStopSeq !== null && obs0GuardStopSeq > suiteBaselineGuardStopSeq) {
    const preStopOutcome = detectGuardStopOutcome(
      obs0.observation?.native_rl,
      suiteBaselineGuardStopSeq,
      null,
    ) ?? 'stopped_by_hud';
    return {
      scenario: scenario.name,
      shard: scenario.shard,
      task_mode: scenario.task_mode,
      session: obs0.session ?? null,
      target_ids: [],
      activation_id: null,
      disarm_error: null,
      receipt_matched: false,
      outcome: preStopOutcome,
      cancelled_by_operator: true,
      operator_stop_reason: preStopOutcome,
      aborted_before_arm: true,
      lag_compensation_off: obs0LagCompOff === false ? false : null,
      final_guard_stop_seq: obs0GuardStopSeq,
      final_bridge_stop_seq: obs0BridgeStopSeq,
      steps: null,
      actions_dispatched: null,
      hits_taken: null,
      damage_taken: null,
      charlie_verified: false,
      charlie_hits: null,
      rtt_last_ms: null,
      rtt_max_ms: null,
      duration_s: 0,
      trace_path: null,
      dstreplay_path: null,
      telemetry_sidecar_path: null,
    };
  }
  if (suiteBaselineBridgeStopSeq !== null && obs0BridgeStopSeq > suiteBaselineBridgeStopSeq) {
    return {
      scenario: scenario.name,
      shard: scenario.shard,
      task_mode: scenario.task_mode,
      session: obs0.session ?? null,
      target_ids: [],
      activation_id: null,
      disarm_error: null,
      receipt_matched: false,
      outcome: 'stopped_by_agent',
      cancelled_by_operator: true,
      operator_stop_reason: 'stopped_by_agent',
      aborted_before_arm: true,
      lag_compensation_off: obs0LagCompOff === false ? false : null,
      final_guard_stop_seq: obs0GuardStopSeq,
      final_bridge_stop_seq: obs0BridgeStopSeq,
      steps: null,
      actions_dispatched: null,
      hits_taken: null,
      damage_taken: null,
      charlie_verified: false,
      charlie_hits: null,
      rtt_last_ms: null,
      rtt_max_ms: null,
      duration_s: 0,
      trace_path: null,
      dstreplay_path: null,
      telemetry_sidecar_path: null,
    };
  }
  const { targetIds, encounterTargetIds } = verifyLiveScenarioPreconditions(obs0, scenario);

  const runId = `nrl_${backend}_${scenario.name}_${stamp}`.slice(0, 80);
  let demoArmed = false;
  let armed = null;
  let lastObs = obs0;
  const trackedIds = new Set(encounterTargetIds);
  const confirmedDeadIds = new Set();
  const isCombatTrial = trackedIds.size > 0;

  let outcome = isCombatTrial ? 'timeout' : 'survived';
  let externalDisarmReason = null;
  let activationRan = false;
  let confirmedDeadBeforeFirstStep = false;
  const preflightGuardStopSeq = suiteBaselineGuardStopSeq !== null
    ? suiteBaselineGuardStopSeq
    : obs0GuardStopSeq;
  const preflightBridgeStopSeq = suiteBaselineBridgeStopSeq !== null
    ? suiteBaselineBridgeStopSeq
    : obs0BridgeStopSeq;
  const startedAt = Date.now();

  let disarmError = null;
  try {
    // Acquire exclusive trial ownership FIRST (require_idle + stop/session fences) BEFORE
    // touching shared resources (policy server recurrent state or arena demo recording).
    const armArgs = {
      active: true,
      backend,
      hz,
      task_mode: scenario.task_mode,
      target_ids: targetIds.length > 0 ? targetIds : encounterTargetIds,
      timeout_seconds: timeoutSec,
      expected_session: obs0.session,
      expected_guard_stop_seq: preflightGuardStopSeq,
      expected_bridge_stop_seq: preflightBridgeStopSeq,
      require_idle: true,
    };
    if (backend !== 'lua') armArgs.port = policyPort;
    if (specialist) armArgs.specialist = specialist;
    try {
      armed = await callTool('dst_native_rl_mode', armArgs);
    } catch (err) {
      const msg = err?.message ?? String(err);
      if (/Operator stop or manual takeover occurred before arming native_rl/i.test(msg)) {
        const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
        if (postStopObs) lastObs = postStopObs;
        outcome = detectGuardStopOutcome(
          lastObs.observation?.native_rl,
          preflightGuardStopSeq,
          null,
        ) ?? 'stopped_by_hud';
        externalDisarmReason = outcome;
      } else if (/Operator stop occurred before arming native_rl/i.test(msg)) {
        const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
        if (postStopObs) lastObs = postStopObs;
        outcome = 'stopped_by_agent';
        externalDisarmReason = 'stopped_by_agent';
      } else if (/The client session changed before arming native_rl/i.test(msg)) {
        const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
        if (postStopObs) lastObs = postStopObs;
        outcome = 'session_changed';
        externalDisarmReason = 'session_changed';
      } else if (/Another native_rl encounter owns the client/i.test(msg)) {
        const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
        if (postStopObs) lastObs = postStopObs;
        outcome = 'ownership_changed';
        externalDisarmReason = 'ownership_changed';
      } else {
        throw err;
      }
    }
    const armedAckSeq = Number(armed?.ack_guard_stop_seq) || 0;
    const armedBridgeStopSeq = Number(armed?.bridge_stop_seq) || 0;

    if (externalDisarmReason !== null) {
      // Rejected atomically by bridge before arming due to intervening operator stop or ownership.
    } else if (armedAckSeq > preflightGuardStopSeq) {
      // Belt-and-suspenders fallback when a custom test double did not enforce expected_guard_stop_seq.
      const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
      if (postStopObs) lastObs = postStopObs;
      outcome = detectGuardStopOutcome(
        lastObs.observation?.native_rl,
        preflightGuardStopSeq,
        armed?.activation_id,
      ) ?? 'stopped_by_hud';
      externalDisarmReason = outcome;
    } else if (armedBridgeStopSeq > preflightBridgeStopSeq) {
      const postStopObs = await callTool('dst_observe', { raw: true }).catch(() => null);
      if (postStopObs) lastObs = postStopObs;
      outcome = 'stopped_by_agent';
      externalDisarmReason = 'stopped_by_agent';
    } else {
      // Ownership acquired. Do NOT call resetPolicy here — Lua sends reset_hidden=true on step 0
      // for each unique activation_id, so a concurrent /reset would race step 0's recurrent state.
      // Acquire arena recording atomically only if the bridge recorder is idle.
      try {
        await callTool('dst_demo_record', {
          active: true,
          run_id: runId,
          source: 'bot',
          hz: 20,
          schema: 'arena',
          require_idle: true,
        });
        demoArmed = true;
      } catch (err) {
        if (!/Another demo recording is already active/i.test(err?.message ?? String(err))) {
          throw err;
        }
      }
      const baselineGuardStopSeq = preflightGuardStopSeq;
      while (Date.now() - startedAt < (timeoutSec + 5) * 1000) {
        await new Promise(r => setTimeout(r, pollIntervalMs));
        lastObs = await callTool('dst_observe', { raw: true });
        const nrl = lastObs.observation?.native_rl;
        const polledReceipt = matchActivationReceipt(nrl, armed.activation_id);
        if (polledReceipt) {
          const polledBridgeMode = lastObs.native_rl_mode;
          const polledBridgeDisarm = (
            polledBridgeMode
            && typeof polledBridgeMode === 'object'
            && polledBridgeMode.last_disarmed_activation_id === armed.activation_id
          )
            ? classifyBridgeDisarmReason(polledBridgeMode.last_disarmed_reason)
            : null;
          outcome = classifyMatchedReceiptOutcome(polledReceipt, {
            isCombatTrial,
            trackedIds,
            confirmedDeadIds,
            lagCompInvalid: isCurrentActivationLagCompInvalid(lastObs, armed.activation_id),
            runnerInitiatedCleanup: false,
            externalDisarmOutcome: polledBridgeDisarm,
          });
          if (
            outcome !== 'aborted_lag_compensation_not_off'
            && isExternalDisarmHandoffReason(polledReceipt.handoff_reason)
          ) {
            externalDisarmReason = polledBridgeDisarm ?? polledReceipt.handoff_reason;
          }
          break;
        }
        const cancelledOutcome = detectGuardStopOutcome(nrl, baselineGuardStopSeq, armed.activation_id);
        if (cancelledOutcome) {
          outcome = cancelledOutcome;
          externalDisarmReason = cancelledOutcome;
          break;
        }
        if (obs0.session && lastObs.session && lastObs.session !== obs0.session) {
          outcome = 'session_changed';
          externalDisarmReason = 'session_changed';
          break;
        }
        if (nrl?.active === true && nrl?.activation_id && armed?.activation_id && nrl.activation_id !== armed.activation_id) {
          outcome = 'rearmed';
          externalDisarmReason = 'rearmed';
          break;
        }
        const bridgeMode = lastObs.native_rl_mode;
        if (
          bridgeMode
          && typeof bridgeMode === 'object'
          && armed?.activation_id
          && bridgeMode.last_disarmed_activation_id === armed.activation_id
        ) {
          if (bridgeMode.last_disarmed_reason === 'lag_compensation_not_confirmed_off') {
            outcome = 'aborted_lag_compensation_not_off';
            break;
          }
          if (bridgeMode.last_disarmed_reason === 'lifecycle_or_observation_changed') {
            outcome = lastObs.lifecycle === 'ghost' ? 'death' : 'lifecycle_or_observation_changed';
            break;
          }
          const bridgeCancel = classifyBridgeDisarmReason(bridgeMode.last_disarmed_reason);
          if (bridgeCancel) {
            outcome = bridgeCancel;
            externalDisarmReason = bridgeCancel;
            break;
          }
        }
        if (
          bridgeMode
          && typeof bridgeMode === 'object'
          && Number(bridgeMode.bridge_stop_seq) > preflightBridgeStopSeq
        ) {
          outcome = 'stopped_by_agent';
          externalDisarmReason = 'stopped_by_agent';
          break;
        }
        if (lastObs.lifecycle !== 'in_game') {
          outcome = lastObs.lifecycle === 'ghost' ? 'death' : `lifecycle_${lastObs.lifecycle}`;
          break;
        }
        if (lastObs.observation?.player?.movement_prediction !== false) {
          outcome = 'aborted_lag_compensation_not_off';
          break;
        }
        if (isCombatTrial) {
          const obsAll = [
            ...(Array.isArray(lastObs.observation?.mobs) ? lastObs.observation.mobs : []),
            ...(Array.isArray(lastObs.observation?.targets) ? lastObs.observation.targets : []),
          ];
          for (const ent of obsAll) {
            if (!ent) continue;
            const eid = ent.target_id !== undefined && ent.target_id !== null ? String(ent.target_id) : null;
            if (eid && trackedIds.has(eid)
              && (ent.dead === true || ent.is_dead === true || ent.corpse === true)) {
              confirmedDeadIds.add(eid);
            }
          }
          const nrlMatchesActivation = Boolean(nrl && armed?.activation_id && nrl.activation_id === armed.activation_id);
          if (nrlMatchesActivation) {
            if ((Number(nrl.step) || 0) > 0 || (Number(nrl.actions_dispatched) || 0) > 0) {
              activationRan = true;
            }
            if (Array.isArray(nrl.targets_confirmed_dead)) {
              for (const did of nrl.targets_confirmed_dead) {
                if (trackedIds.has(String(did))) confirmedDeadIds.add(String(did));
              }
            }
          }
          if (confirmedDeadIds.size >= trackedIds.size) {
            if (activationRan) {
              outcome = 'victory';
            } else {
              const hasExplicitZeroCounters = nrlMatchesActivation
                && (nrl.step !== undefined || nrl.actions_dispatched !== undefined)
                && (Number(nrl.step) || 0) === 0
                && (Number(nrl.actions_dispatched) || 0) === 0;
              if (!nrlMatchesActivation || hasExplicitZeroCounters) {
                confirmedDeadBeforeFirstStep = true;
              }
              outcome = 'target_died_before_policy_step';
            }
            break;
          }
        }
      }
    }
  } finally {
    // Strictly activation-scoped disarm ONLY; never fall back to an unscoped disarm that
    // could revoke a newer activation owning the client.
    if (armed?.activation_id) {
      await callTool('dst_native_rl_mode', {
        active: false,
        expected_activation_id: armed.activation_id,
      }).catch(err => {
        disarmError = err?.message ?? String(err);
      });
    }
    if (demoArmed) {
      await callTool('dst_demo_record', { active: false, expected_run_id: runId }).catch(() => {});
    }
    if (armed?.activation_id) {
      await resetPolicy({ session: obs0.session, activation_id: armed.activation_id }).catch(() => {});
    }
  }

  const finalBaselineGuardStopSeq = preflightGuardStopSeq;
  const cancelledBeforeReceipt = externalDisarmReason !== null
    || isOperatorCancellationOutcome(outcome)
    || Boolean(detectGuardStopOutcome(
      lastObs.observation?.native_rl,
      finalBaselineGuardStopSeq,
      armed?.activation_id,
    ));

  // When the loop exits before the client's next exchange heartbeat delivers a matching receipt
  // (e.g., victory, timeout, death), briefly poll dst_observe({ raw: true }) after disarming
  // so the activation-matched receipt (completed_bridge_receipt or last_receipt) is captured.
  if (
    armed?.activation_id
    && disarmError === null
    && !cancelledBeforeReceipt
    && !matchActivationReceipt(lastObs.observation?.native_rl, armed.activation_id)
  ) {
    const receiptDelayMs = Math.min(pollIntervalMs, 250);
    for (let attempt = 0; attempt < 4; attempt++) {
      await new Promise(r => setTimeout(r, receiptDelayMs));
      const polled = await callTool('dst_observe', { raw: true }).catch(() => null);
      if (!polled) continue;
      lastObs = polled;
      if (matchActivationReceipt(polled.observation?.native_rl, armed.activation_id)) {
        break;
      }
      if (detectGuardStopOutcome(polled.observation?.native_rl, finalBaselineGuardStopSeq, armed.activation_id)) {
        break;
      }
    }
  }

  const finalNrl = lastObs.observation?.native_rl;
  const matchedReceipt = matchActivationReceipt(finalNrl, armed?.activation_id);
  const freshStopAfterPreflight = detectGuardStopOutcome(
    finalNrl,
    finalBaselineGuardStopSeq,
    armed?.activation_id,
  );
  let ownershipStopReason = null;
  if (disarmError && /different native_rl activation owns the client/i.test(disarmError)) {
    ownershipStopReason = 'ownership_changed';
  } else if (disarmError && /session changed/i.test(disarmError)) {
    ownershipStopReason = 'session_changed';
  } else if (obs0.session && lastObs.session && lastObs.session !== obs0.session) {
    ownershipStopReason = 'session_changed';
  } else if (finalNrl?.active === true && finalNrl?.activation_id && armed?.activation_id && finalNrl.activation_id !== armed.activation_id) {
    ownershipStopReason = 'ownership_changed';
  }
  if (matchedReceipt) {
    const runnerInitiatedCleanup = externalDisarmReason === null && !isOperatorCancellationOutcome(outcome);
    outcome = classifyMatchedReceiptOutcome(matchedReceipt, {
      isCombatTrial,
      trackedIds,
      confirmedDeadIds,
      currentOutcome: outcome,
      lagCompInvalid: isCurrentActivationLagCompInvalid(lastObs, armed?.activation_id),
      confirmedDeadBeforeFirstStep,
      runnerInitiatedCleanup,
      externalDisarmOutcome: externalDisarmReason,
    });
    // Post-cleanup `disarmed_by_bridge` is expected from the runner's own `finally` disarm;
    // only non-cleanup operator cancellations (e.g. `rearmed`, `stopped_by_hud`, `revoked`,
    // `stopped_by_agent`) arriving after cleanup should trigger operator cancellation.
    if (isOperatorCancellationOutcome(matchedReceipt.handoff_reason) && externalDisarmReason === null) {
      externalDisarmReason = matchedReceipt.handoff_reason;
    }
  } else if (freshStopAfterPreflight) {
    outcome = freshStopAfterPreflight;
  } else if (ownershipStopReason && (outcome === 'timeout' || outcome === 'survived')) {
    outcome = ownershipStopReason;
  }
  const finalBridgeStopSeq = Math.max(
    preflightBridgeStopSeq,
    Number(lastObs.native_rl_mode?.bridge_stop_seq) || 0,
  );
  const operatorStopReason = externalDisarmReason
    ?? freshStopAfterPreflight
    ?? (finalBridgeStopSeq > preflightBridgeStopSeq ? 'stopped_by_agent' : null)
    ?? ownershipStopReason
    ?? (isOperatorCancellationOutcome(outcome) ? outcome : null);
  const charlieVerified = matchedReceipt?.charlie_telemetry_available === true;
  const rawTrace = demoArmed ? join(REPO_ROOT, '.local/human-demos', `${runId}.jsonl`) : null;
  let convertReport = null;
  if (rawTrace && existsSync(rawTrace) && existsSync(viewerBin)) {
    convertReport = await runConvertToDstReplay({
      viewerBin,
      tracePath: rawTrace,
      outputPath: join(outDir, `${runId}.dstreplay`),
    });
  }
  const abortedBeforeArm = armed === null && operatorStopReason !== null;
  const activationLagCompViolation = outcome === 'aborted_lag_compensation_not_off'
    || obs0LagCompOff === false
    || isCurrentActivationLagCompInvalid(lastObs, armed?.activation_id);
  const trialLagCompOff = activationLagCompViolation
    ? false
    : (!abortedBeforeArm && obs0LagCompOff === true ? true : null);
  return {
    scenario: scenario.name,
    shard: scenario.shard,
    task_mode: scenario.task_mode,
    session: lastObs.session ?? obs0.session ?? null,
    target_ids: targetIds,
    activation_id: armed?.activation_id ?? null,
    disarm_error: disarmError,
    receipt_matched: matchedReceipt !== null,
    outcome,
    cancelled_by_operator: operatorStopReason !== null,
    operator_stop_reason: operatorStopReason,
    aborted_before_arm: abortedBeforeArm,
    lag_compensation_off: trialLagCompOff,
    final_guard_stop_seq: Math.max(
      preflightGuardStopSeq,
      Number(finalNrl?.guard_stop_seq) || 0,
    ),
    final_bridge_stop_seq: finalBridgeStopSeq,
    steps: matchedReceipt ? (matchedReceipt.steps ?? 0) : null,
    actions_dispatched: matchedReceipt ? (matchedReceipt.actions_dispatched ?? 0) : null,
    hits_taken: matchedReceipt ? (matchedReceipt.hits_taken ?? 0) : null,
    damage_taken: matchedReceipt ? (matchedReceipt.damage_taken ?? 0) : null,
    charlie_verified: charlieVerified,
    charlie_hits: charlieVerified ? (matchedReceipt.charlie_hits ?? 0) : null,
    rtt_last_ms: matchedReceipt?.rtt_last_ms ?? null,
    rtt_max_ms: matchedReceipt?.rtt_max_ms ?? null,
    duration_s: Number(((Date.now() - startedAt) / 1000).toFixed(2)),
    trace_path: rawTrace && existsSync(rawTrace) ? rawTrace : null,
    dstreplay_path: convertReport?.dstreplay_path ?? null,
    telemetry_sidecar_path: convertReport?.telemetry_sidecar_path ?? null,
  };
}

export async function runLiveTrialSuite(opts) {
  const scenarios = resolveScenarios(opts.suite, opts.scenarios);
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const outDir = opts.outDir ?? join(REPO_ROOT, '.local/live-trials', `${opts.suite}_${stamp}`);
  const primaryCheckpoint = opts.checkpoint ?? scenarios[0].defaultCheckpoint;

  if (opts.dryRun) {
    const plan = {
      mode: 'dry_run',
      suite: opts.suite,
      checkpoint: primaryCheckpoint,
      checkpoint_exists: existsSync(primaryCheckpoint),
      policy_url: opts.policyUrl ?? 'http://127.0.0.1:8771',
      bridge_url: opts.bridgeUrl,
      viewer_bin: opts.viewerBin,
      viewer_bin_exists: existsSync(opts.viewerBin),
      hz: opts.hz,
      out_dir: outDir,
      lag_compensation_required: 'OFF',
      scenarios: scenarios.map(s => ({
        name: s.name,
        shard: s.shard,
        checkpoint: opts.checkpoint ?? s.defaultCheckpoint,
        task_mode: s.task_mode,
        timeout_seconds: opts.timeout ?? s.timeout_seconds,
        description: s.description,
      })),
    };
    return { plan };
  }

  if (opts.mockE2E) {
    return await runMockE2E({
      outDir,
      suite: opts.suite,
      scenarios: opts.scenarios,
      checkpoint: opts.checkpoint,
      python: opts.python,
      viewerBin: opts.viewerBin,
      hz: opts.hz,
    });
  }

  await mkdir(outDir, { recursive: true });
  let spawnedSrv = null;
  let activeKey = null;
  const useCustomCallTool = typeof opts.callTool === 'function';
  const client = useCustomCallTool ? null : new Client({ name: 'dst-native-rl-trial', version: '0.1.0' });
  const transport = useCustomCallTool ? null : new StreamableHTTPClientTransport(new URL(`${opts.bridgeUrl}/mcp`));
  const trials = [];
  const checkpointsUsed = {};
  let abortedReason = null;
  let suiteSession = null;
  let suiteGuardStopSeq = null;
  let suiteBridgeStopSeq = null;

  try {
    if (!useCustomCallTool) await client.connect(transport);
    const callTool = useCustomCallTool
      ? opts.callTool
      : async (name, args = {}) => {
        const res = await client.callTool({ name, arguments: args });
        if (res.isError) {
          throw new Error(`MCP ${name} failed: ${JSON.stringify(res.structuredContent ?? res.content)}`);
        }
        return res.structuredContent ?? res;
      };

    // Capture the initial session and stop baselines BEFORE spawning/checking any policy server
    // so an operator stop or reconnect during startup cannot be adopted as the new baseline.
    const initObs = await callTool('dst_observe', { raw: true });
    suiteSession = initObs?.session ?? null;
    suiteGuardStopSeq = Number(initObs?.observation?.native_rl?.guard_stop_seq) || 0;
    suiteBridgeStopSeq = Number(initObs?.native_rl_mode?.bridge_stop_seq) || 0;

    for (let scIdx = 0; scIdx < scenarios.length; scIdx++) {
      const sc = scenarios[scIdx];
      let preScenarioObs = scIdx === 0 ? initObs : null;
      if (scIdx > 0) {
        const betweenObs = await callTool('dst_observe', { raw: true });
        preScenarioObs = betweenObs;
        if (suiteSession !== null && betweenObs?.session !== suiteSession) {
          abortedReason = 'session_changed';
          break;
        }
        const betweenStop = detectGuardStopOutcome(
          betweenObs?.observation?.native_rl,
          suiteGuardStopSeq ?? 0,
          null,
        );
        if (betweenStop) {
          abortedReason = betweenStop;
          break;
        }
        if (
          suiteBridgeStopSeq !== null
          && (Number(betweenObs?.native_rl_mode?.bridge_stop_seq) || 0) > suiteBridgeStopSeq
        ) {
          abortedReason = 'stopped_by_agent';
          break;
        }
      }
      const useLua = opts.backend === 'lua';
      const targetSpecialist = (opts.specialist && opts.specialist !== 'auto')
        ? opts.specialist
        : (sc.suite === 'ancient_guardian' ? 'ag' : sc.shard);
      const requiredCheckpoint = opts.checkpoint ?? sc.defaultCheckpoint;
      let policyBase = useLua ? null : opts.policyUrl;
      let health = null;
      let verifiedSpec = null;

      if (!useLua) {
        if (policyBase) {
          health = await waitForPolicyHealth(policyBase, 5000);
          verifiedSpec = verifyPolicyHealthForScenario(health, sc, requiredCheckpoint, opts.expectedSha256, targetSpecialist);
        } else {
          const wantedKey = `${resolve(requiredCheckpoint)}::${sc.shard}::${targetSpecialist}`;
          if (!spawnedSrv || activeKey !== wantedKey) {
            if (spawnedSrv) {
              await spawnedSrv.stop();
              spawnedSrv = null;
              activeKey = null;
            }
            spawnedSrv = await spawnPolicyServer({
              python: opts.python,
              checkpoint: requiredCheckpoint,
              specialist: targetSpecialist,
              shard: sc.shard,
              telemetryDir: join(outDir, 'serve-telemetry'),
            });
            activeKey = wantedKey;
          }
          policyBase = spawnedSrv.baseUrl;
          health = spawnedSrv.health;
          verifiedSpec = verifyPolicyHealthForScenario(health, sc, requiredCheckpoint, opts.expectedSha256, targetSpecialist);
        }
      }

      checkpointsUsed[sc.name] = useLua
        ? { backend: 'lua', specialist: targetSpecialist, shard: sc.shard }
        : {
          backend: opts.backend,
          specialist: verifiedSpec?.specialist ?? targetSpecialist,
          checkpoint: verifiedSpec?.checkpoint ?? health.checkpoint,
          checkpoint_sha256: verifiedSpec?.checkpoint_sha256 ?? health.checkpoint_sha256,
          shard: health.shard,
        };
      const policyPort = policyBase ? Number(new URL(policyBase).port || 8771) : undefined;
      // When HTTP policy preparation ran (!useLua), force executeLiveTrialCase to fetch a fresh
      // post-prep observation and compare it against the pre-prep stop/session baselines.
      const trial = await executeLiveTrialCase({
        callTool,
        scenario: sc,
        backend: opts.backend,
        specialist: opts.specialist ?? (sc.suite === 'ancient_guardian' ? 'ag' : null),
        policyBase,
        policyPort,
        hz: opts.hz,
        timeoutSec: opts.timeout ?? sc.timeout_seconds,
        outDir,
        viewerBin: opts.viewerBin,
        stamp,
        initialObs: useLua ? preScenarioObs : null,
        expectedSession: suiteSession,
        baselineGuardStopSeq: suiteGuardStopSeq,
        baselineBridgeStopSeq: suiteBridgeStopSeq,
        ...(opts.pollIntervalMs !== undefined ? { pollIntervalMs: opts.pollIntervalMs } : {}),
        ...(typeof opts.resetPolicy === 'function' ? { resetPolicy: opts.resetPolicy } : {}),
      });
      if (suiteSession === null && trial.session) {
        suiteSession = trial.session;
      }
      if (
        Number.isInteger(trial.final_guard_stop_seq)
        && (suiteSession === null || trial.session === suiteSession)
      ) {
        suiteGuardStopSeq = suiteGuardStopSeq === null
          ? trial.final_guard_stop_seq
          : Math.max(suiteGuardStopSeq, trial.final_guard_stop_seq);
      }
      if (
        Number.isInteger(trial.final_bridge_stop_seq)
        && (suiteSession === null || trial.session === suiteSession)
      ) {
        suiteBridgeStopSeq = suiteBridgeStopSeq === null
          ? trial.final_bridge_stop_seq
          : Math.max(suiteBridgeStopSeq, trial.final_bridge_stop_seq);
      }
      if (trial.aborted_before_arm) {
        abortedReason = trial.operator_stop_reason ?? trial.outcome;
        if (trials.length === 0) {
          trials.push({
            ...trial,
            backend: opts.backend,
            specialist: verifiedSpec?.specialist ?? targetSpecialist,
            checkpoint: verifiedSpec?.checkpoint ?? 'pure_lua_distilled',
            checkpoint_sha256: verifiedSpec?.checkpoint_sha256 ?? null,
          });
        }
        break;
      }
      trials.push({
        ...trial,
        backend: opts.backend,
        specialist: verifiedSpec?.specialist ?? targetSpecialist,
        checkpoint: verifiedSpec?.checkpoint ?? 'pure_lua_distilled',
        checkpoint_sha256: verifiedSpec?.checkpoint_sha256 ?? null,
      });
      if (trial.cancelled_by_operator || isOperatorCancellationOutcome(trial.outcome)) {
        abortedReason = trial.operator_stop_reason ?? trial.outcome;
        break;
      }
    }

    const firstMeta = checkpointsUsed[scenarios[0].name] ?? {};
    const executedTrials = trials.filter(t => !t.aborted_before_arm);
    const initLagCompOff = typeof initObs?.observation?.player?.movement_prediction === 'boolean'
      ? (initObs.observation.player.movement_prediction === false)
      : null;
    const anyLagCompViolation = initLagCompOff === false
      || trials.some(t => t.outcome === 'aborted_lag_compensation_not_off' || t.lag_compensation_off === false);
    const scoreboardLagCompOff = anyLagCompViolation
      ? false
      : (executedTrials.length > 0 && executedTrials.every(t => t.lag_compensation_off === true)
        ? true
        : null);
    const scoreboard = {
      mode: 'live',
      schema_version: 'dst_native_v1.2',
      suite: opts.suite,
      checkpoint: firstMeta.checkpoint ?? primaryCheckpoint,
      checkpoint_sha256: firstMeta.checkpoint_sha256 ?? null,
      checkpoints_by_scenario: checkpointsUsed,
      lag_compensation_off: scoreboardLagCompOff,
      aborted_by_operator: abortedReason !== null,
      aborted_reason: abortedReason,
      planned_scenarios: scenarios.length,
      completed_scenarios: executedTrials.length,
      trials,
    };
    const scoreboardPath = join(outDir, 'scoreboard.json');
    await writeFile(scoreboardPath, JSON.stringify(scoreboard, null, 2) + '\n', 'utf8');
    return { scoreboard, scoreboardPath };
  } finally {
    if (client) await client.close().catch(() => {});
    if (spawnedSrv) await spawnedSrv.stop();
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    console.log(
      'Usage: node scripts/native-rl-trial.mjs [--suite overworld|caves|ancient_guardian|all] '
      + '[--scenario name] [--checkpoint path] [--policy-url http://127.0.0.1:8771] '
      + '[--out-dir path] [--hz 10] [--timeout sec] [--dry-run] [--mock-e2e]',
    );
    return;
  }
  const result = await runLiveTrialSuite(opts);
  console.log(JSON.stringify(result, null, 2));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch(err => {
    console.error(`native-rl-trial failed: ${err.message}`);
    process.exitCode = 1;
  });
}
