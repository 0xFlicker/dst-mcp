import { spawn, execFileSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { cp, lstat, mkdir, readdir, rename, rm } from 'node:fs/promises';
import { existsSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { withRecorder } from '../src/obs.mjs';
import { claimServerStorage } from './server-controller.mjs';

export const DEFAULT_RL_CKPT = '.local/train/ppo/gru256_v7_dagger_r2/best.pt';
const ALLOWED_LOCAL_PORTS = new Set([10999, 11000]);

const sleep = ms => new Promise(r => setTimeout(r, ms));

function samePath(a, b) {
  if (!a || !b) return false;
  const ra = resolve(a);
  const rb = resolve(b);
  return process.platform === 'win32' ? ra.toLowerCase() === rb.toLowerCase() : ra === rb;
}

function deviceMatches(actual, requested) {
  const req = String(requested ?? 'auto').trim().toLowerCase();
  if (!req || req === 'auto') return true;
  const act = String(actual ?? '').trim().toLowerCase();
  return act === req || act.startsWith(`${req}:`);
}

export function readExpectedSimLocks(repoRoot = process.cwd()) {
  const initPath = resolve(repoRoot, 'sim/train/__init__.py');
  const src = readFileSync(initPath, 'utf8');
  const parseHex = name => {
    const m = src.match(new RegExp(`${name}\\s*(?::\\s*int)?\\s*=\\s*0x([0-9a-fA-F_]+)`));
    if (!m) throw new Error(`Could not parse ${name} from ${initPath}`);
    return `0x${m[1].replace(/_/g, '').toLowerCase().padStart(16, '0')}`;
  };
  return {
    expectedObsSchemaHash: parseHex('EXPECTED_OBS_SCHEMA_HASH'),
    expectedEngineFingerprint: parseHex('EXPECTED_ENGINE_FINGERPRINT'),
  };
}

export function readExpectedAgLuaWeightsSha256(repoRoot = process.cwd()) {
  const weightsPath = resolve(repoRoot, 'mod/scripts/dst_mcp/ag_lua_weights.lua');
  if (!existsSync(weightsPath)) throw new Error(`Missing AG pure-Lua weights bundle: ${weightsPath}`);
  const src = readFileSync(weightsPath, 'utf8');
  const m = src.match(/weights_sha256\s*=\s*"([0-9a-fA-F]{64})"/);
  if (!m) throw new Error(`Could not parse weights_sha256 from ${weightsPath}`);
  return m[1].toLowerCase();
}

export function verifyPolicyHealth(
  health,
  {
    ckptPath,
    expectedCkptSha256 = null,
    expectedFingerprint = null,
    expectedObsSchemaHash = null,
    deterministic,
    device = 'cpu',
  } = {},
) {
  if (!health || health.ok !== true) throw new Error('Policy server health check returned an invalid response.');
  if (typeof health.engine_fingerprint !== 'string' || typeof health.obs_schema_hash !== 'string') {
    throw new Error('Policy server health payload is missing engine_fingerprint or obs_schema_hash.');
  }
  if (expectedObsSchemaHash && health.obs_schema_hash.toLowerCase() !== expectedObsSchemaHash.toLowerCase()) {
    throw new Error(`Policy server obs_schema_hash mismatch: got ${health.obs_schema_hash}, expected ${expectedObsSchemaHash}.`);
  }
  if (expectedFingerprint && health.engine_fingerprint.toLowerCase() !== expectedFingerprint.toLowerCase()) {
    throw new Error(`Policy server engine_fingerprint mismatch: got ${health.engine_fingerprint}, expected ${expectedFingerprint}.`);
  }
  const actualCkpt = health.ckpt_resolved ?? health.ckpt;
  if (ckptPath && !samePath(actualCkpt, ckptPath)) {
    throw new Error(`Policy server already loaded a different checkpoint (${actualCkpt}); expected ${resolve(ckptPath)}.`);
  }
  if (expectedCkptSha256 && health.ckpt_sha256 !== expectedCkptSha256) {
    throw new Error(`Policy server checkpoint digest mismatch: loaded ${health.ckpt_sha256 ?? 'none'}, expected ${expectedCkptSha256}.`);
  }
  if (typeof deterministic === 'boolean' && health.deterministic !== deterministic) {
    throw new Error(`Policy server sampling mismatch: deterministic=${health.deterministic}, requested=${deterministic}.`);
  }
  if (!deviceMatches(health.device, device)) {
    throw new Error(`Policy server device mismatch: running on ${health.device}, requested ${device}.`);
  }
  return health;
}

export function verifyArenaSession(obs, { expectedWorldId = null, nativeCavesStatus = null, requireNativeStatus = false } = {}) {
  if (!obs || obs.connected !== true) return { ok: false, reason: 'Client is not connected to MCP bridge.' };
  if (obs.lifecycle !== 'in_game') return { ok: false, reason: `Lifecycle is ${obs.lifecycle ?? 'unknown'}, expected in_game.` };
  const view = obs.observation ?? {};
  if (view.observation_failed) return { ok: false, reason: 'Client reported observation_failed.' };
  const caps = view.adapter?.capabilities;
  if (!Array.isArray(caps) || !caps.includes('rl_policy')) {
    return { ok: false, reason: `Installed adapter (${view.adapter?.version ?? 'unknown'}) lacks rl_policy capability.` };
  }
  if (view.world?.shard !== 'caves') {
    return { ok: false, reason: `Unexpected shard ${view.world?.shard ?? 'unknown'}; expected local caves arena.` };
  }
  if (view.connection && (view.connection.host !== '127.0.0.1' || !ALLOWED_LOCAL_PORTS.has(view.connection.port))) {
    return { ok: false, reason: `Unexpected server endpoint ${view.connection.host}:${view.connection.port}; expected owned local cluster.` };
  }
  if (expectedWorldId) {
    if (!view.world?.id || String(view.world.id) !== String(expectedWorldId)) {
      return { ok: false, reason: `Client world_id=${view.world?.id ?? 'none'} does not match owned Caves world_id=${expectedWorldId}.` };
    }
  }
  if (requireNativeStatus && !nativeCavesStatus) {
    return { ok: false, reason: 'Owned Caves server status is unavailable; refusing to arm without live shard verification.' };
  }
  if (nativeCavesStatus) {
    if (nativeCavesStatus.players !== 1) {
      return { ok: false, reason: `Owned Caves server reports players=${nativeCavesStatus.players}, expected 1.` };
    }
    if (nativeCavesStatus.world_id && String(view.world?.id ?? '') !== String(nativeCavesStatus.world_id)) {
      return { ok: false, reason: `Client world_id=${view.world?.id ?? 'none'} differs from native Caves world_id=${nativeCavesStatus.world_id}.` };
    }
    if (nativeCavesStatus.prefab && nativeCavesStatus.prefab !== 'wilson') {
      return { ok: false, reason: `Owned Caves server survivor is ${nativeCavesStatus.prefab}, expected wilson.` };
    }
  }
  if (!expectedWorldId && !nativeCavesStatus && !view.connection) {
    return { ok: false, reason: 'Cannot verify server ownership without native cluster status or local connection metadata.' };
  }
  const player = view.player;
  if (!player || player.prefab !== 'wilson') {
    return { ok: false, reason: `Unexpected survivor ${player?.prefab ?? 'none'}; expected restored wilson.` };
  }
  if (player.controls_enabled !== true) {
    return { ok: false, reason: 'Wilson controls are not yet enabled.' };
  }
  if (!Number.isFinite(player.health?.current) || player.health.current <= 0) {
    return { ok: false, reason: `Wilson is not alive (hp=${player.health?.current}).` };
  }
  if (player.movement_prediction === true) {
    return { ok: false, fatal: true, reason: 'Lag Compensation (movement_prediction) is ON; must remain OFF.' };
  }
  return { ok: true };
}

export function detectGuardianKillOrChest(obs, agSeenAlive) {
  const view = obs?.observation ?? {};
  const ag = view.mobs?.find(m => m.prefab === 'minotaur')
    ?? view.threats?.find(m => m.prefab === 'minotaur')
    ?? null;
  const chestStruct = view.structures?.find(s => s.prefab === 'minotaurchest') ?? null;
  const hasChest = Boolean(
    chestStruct
    || view.targets?.some(t => t.prefab === 'minotaurchest')
    || view.loot?.some(l => l.prefab === 'minotaurchest')
  );
  const chestOpened = Boolean(chestStruct?.opened === true);
  const nowAlive = Boolean(ag && !ag.dead);
  const killed = Boolean(ag?.dead || (agSeenAlive && hasChest) || chestOpened);
  return { ag, hasChest, chestOpened, agSeenAlive: agSeenAlive || nowAlive, killed };
}

export function checkInferenceProgress({ policyExited = false, health, lastSteps, lastProgressMs, nowMs, stallMs = 10000 }) {
  if (policyExited) {
    return { ok: false, reason: 'Live policy server process exited unexpectedly during the trial.' };
  }
  const curSteps = typeof health?.episode_steps === 'number' ? health.episode_steps : null;
  if (curSteps !== null && curSteps > lastSteps) {
    return { ok: true, lastSteps: curSteps, lastProgressMs: nowMs };
  }
  if ((nowMs - lastProgressMs) >= stallMs) {
    return {
      ok: false,
      reason: health
        ? `Live policy inference stalled at episode_steps=${curSteps ?? 'unknown'} for ${((nowMs - lastProgressMs) / 1000).toFixed(1)}s.`
        : `Live policy server stopped responding to /health for ${((nowMs - lastProgressMs) / 1000).toFixed(1)}s.`,
    };
  }
  return { ok: true, lastSteps, lastProgressMs };
}

export function verifyShutdownOutcome({ exitCode, timedOut, shutdownResult }) {
  if (timedOut) return { ok: false, reason: 'Dedicated server shutdown timed out before process exit.' };
  if (exitCode !== 0) return { ok: false, reason: `Dedicated server exited with non-zero code=${exitCode}.` };
  if (!shutdownResult || shutdownResult.saved !== true) {
    return { ok: false, reason: 'Dedicated server did not confirm saved=true on shutdown.' };
  }
  const master = shutdownResult.shards?.Master;
  const caves = shutdownResult.shards?.Caves;
  if (master?.saved !== true || caves?.saved !== true) {
    return { ok: false, reason: `Incomplete shard save confirmation (Master=${master?.saved}, Caves=${caves?.saved}).` };
  }
  return { ok: true, master, caves };
}

async function rejectLinks(path) {
  const info = await lstat(path);
  if (info.isSymbolicLink()) throw new Error(`Refusing symbolic link in save path: ${path}`);
  if (info.isDirectory()) {
    for (const entry of await readdir(path)) await rejectLinks(join(path, entry));
  }
}

export async function restoreArenaSave({
  storageRoot,
  checkpointDir,
  liveSaveDir,
  runId,
  stamp,
  checkRunningServers = () => false,
}) {
  if (!existsSync(checkpointDir)) throw new Error(`Missing immutable checkpoint: ${checkpointDir}`);
  for (const shard of ['Master', 'Caves']) {
    const shardDir = join(checkpointDir, 'AgentDev', shard);
    if (!existsSync(shardDir)) throw new Error(`Checkpoint missing ${shard} shard directory: ${shardDir}`);
  }
  await rejectLinks(checkpointDir);
  await mkdir(storageRoot, { recursive: true, mode: 0o700 });

  const lease = await claimServerStorage(storageRoot);
  const stagingDir = join(storageRoot, `dst-dev.staging-${runId}-${stamp}`);
  const archiveRoot = join(storageRoot, 'rl-trial-archives');
  const archiveDir = join(archiveRoot, `${runId}-prev-${stamp}`);
  let archivedPrev = false;

  try {
    if (checkRunningServers()) throw new Error('A dedicated server process is already running! Stop it first.');
    await lease.assertOwned();
    await rm(stagingDir, { recursive: true, force: true });
    await cp(checkpointDir, stagingDir, { recursive: true, force: false, errorOnExist: true });

    if (existsSync(liveSaveDir)) {
      await rejectLinks(liveSaveDir);
      await mkdir(archiveRoot, { recursive: true, mode: 0o700 });
      await rename(liveSaveDir, archiveDir);
      archivedPrev = true;
    }

    await lease.assertOwned();
    try {
      await rename(stagingDir, liveSaveDir);
    } catch (error) {
      if (archivedPrev && !existsSync(liveSaveDir) && existsSync(archiveDir)) {
        await rename(archiveDir, liveSaveDir).catch(() => {});
      }
      throw error;
    }
    return { archiveDir: archivedPrev ? archiveDir : null };
  } catch (error) {
    await rm(stagingDir, { recursive: true, force: true }).catch(() => {});
    throw error;
  } finally {
    await lease.release();
  }
}

function runningServers() {
  if (process.platform !== 'win32') return false;
  try {
    const out = execFileSync('powershell.exe', ['-NoProfile', '-Command',
      '(Get-Process -Name dontstarve_dedicated_server_nullrenderer_x64 -ErrorAction SilentlyContinue).Count'], { encoding: 'utf8' }).trim();
    return Number(out) > 0;
  } catch { return false; }
}

async function httpOk(url, timeoutMs = 3000) {
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
    return r.ok;
  } catch { return false; }
}

async function getJson(url, timeoutMs = 3000) {
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(timeoutMs) });
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

async function runCli() {
  const args = process.argv.slice(2);
  const flag = name => args.includes(name);
  const opt = (name, def = null) => {
    const i = args.indexOf(name);
    return i >= 0 && args[i + 1] ? args[i + 1] : def;
  };

  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  const backend = (opt('--backend', 'lua') || 'lua').trim().toLowerCase();
  if (!['lua', 'rl'].includes(backend)) {
    throw new Error(`Unsupported --backend ${backend}; use lua (default, 15 Hz pure-Lua) or rl (HTTP 127.0.0.1:8767).`);
  }
  const ckpt = opt('--ckpt', DEFAULT_RL_CKPT);
  const label = opt('--label', `rl-${stamp}`);
  const runId = label.replace(/[^A-Za-z0-9._-]/g, '-').slice(0, 80);
  const policyPort = Math.round(Number(opt('--policy-port', '8767')) || 8767);
  const defaultHz = backend === 'lua' ? '15' : '10';
  const policyHz = Math.min(20, Math.max(5, Math.round(Number(opt('--policy-hz', defaultHz)) || Number(defaultHz))));
  const demoHz = Math.min(30, Math.max(5, Math.round(Number(opt('--demo-hz', '20')) || 20)));
  const maxSecs = Math.max(30, Number(opt('--max-secs', '900')) || 900);
  const device = opt('--device', 'cpu');
  const stochastic = flag('--stochastic');
  const noObs = flag('--no-obs');
  const noRestore = flag('--no-restore');
  const keepClient = flag('--keep-client');

  const root = process.cwd();
  const ckptAbs = resolve(root, ckpt);
  const storageRoot = resolve(root, '.local/guardian-fight-01');
  const checkpoint = resolve(root, '.local/guardian-fight-checkpoint/dst-dev');
  const liveSave = resolve(storageRoot, 'dst-dev');
  const demoFile = resolve(root, '.local/human-demos', `${runId}.jsonl`);
  const pyExe = existsSync(resolve(root, '.local/venv/Scripts/python.exe'))
    ? resolve(root, '.local/venv/Scripts/python.exe')
    : 'python';
  const bridgeUrl = 'http://127.0.0.1:8766';
  const policyUrl = `http://127.0.0.1:${policyPort}`;

  async function callMcp(name, toolArgs = {}) {
    const client = new Client({ name: 'run-rl-arena', version: '1.0.0' });
    const transport = new StreamableHTTPClientTransport(new URL(`${bridgeUrl}/mcp`));
    await client.connect(transport);
    try {
      const res = await client.callTool({ name, arguments: toolArgs });
      if (res.isError) {
        const msg = res.structuredContent?.error ?? res.content?.[0]?.text ?? `${name} failed`;
        throw new Error(`${name}: ${msg}`);
      }
      return res.structuredContent ?? res;
    } finally {
      await client.close();
    }
  }

  let bridgeProc = null;
  let policyProc = null;
  let serverProc = null;
  const pendingServerOps = new Map();
  let shutdownResult = null;
  let obsStarted = false;
  let demoArmed = false;
  let rlArmed = false;
  let shuttingDown = false;
  let finalOutcome = 'aborted';

  function serverOp(op, timeoutMs = 15000) {
    if (!serverProc || serverProc.exitCode !== null) {
      return Promise.reject(new Error('Dedicated server process is not running.'));
    }
    const id = `${op}-${randomUUID().slice(0, 8)}`;
    return new Promise((resolveOp, rejectOp) => {
      const timer = setTimeout(() => {
        pendingServerOps.delete(id);
        rejectOp(new Error(`Server operation ${op} timed out after ${timeoutMs}ms.`));
      }, timeoutMs);
      pendingServerOps.set(id, {
        resolve: value => { clearTimeout(timer); resolveOp(value); },
        reject: err => { clearTimeout(timer); rejectOp(err); },
      });
      try {
        serverProc.stdin.write(`${JSON.stringify({ id, op })}\n`);
      } catch (err) {
        clearTimeout(timer);
        pendingServerOps.delete(id);
        rejectOp(err);
      }
    });
  }

  async function cleanup(exitCode = 0) {
    if (shuttingDown) return;
    shuttingDown = true;
    let finalExitCode = exitCode;
    console.log(`\n[rl-arena] Shutting down (outcome=${finalOutcome})...`);
    try {
      if ((rlArmed || demoArmed) && await httpOk(`${bridgeUrl}/health`, 2500)) {
        if (rlArmed) {
          await callMcp('dst_rl_policy', { active: false }).catch(() => {});
          rlArmed = false;
        }
        if (demoArmed) {
          await callMcp('dst_demo_record', { active: false }).catch(() => {});
          demoArmed = false;
          await sleep(700);
          const st = await getJson(`${bridgeUrl}/demo/status`, 2500);
          const rs = st?.runs?.find(r => r.run_id === runId);
          if (rs) console.log(`[rl-arena] Saved ${rs.frames} frames (${rs.rpcs} RPCs) -> ${demoFile}`);
        }
      }
      if (backend === 'rl' && (policyProc || rlArmed)) {
        const ph = await getJson(`${policyUrl}/health`, 2500);
        if (ph) console.log(`[rl-arena] Policy stats: steps=${ph.total_steps} last_lat=${ph.last_latency_ms}ms verbs=${JSON.stringify(ph.verb_counts)}`);
      }
    } catch (e) { console.error('[rl-arena] Stop warning:', e.message); }

    if (obsStarted) {
      try {
        const stop = await withRecorder(call => call('StopRecord'));
        console.log(`[rl-arena] OBS stopped: ${stop.outputPath ?? 'saved'}`);
      } catch (e) { console.error('[rl-arena] OBS stop warning:', e.message); }
    }

    if (serverProc) {
      if (serverProc.exitCode === null) {
        console.log('[rl-arena] Saving & shutting down dedicated server...');
        const waitRes = await new Promise(resolveExit => {
          let done = false;
          const timer = setTimeout(() => {
            if (!done) { done = true; resolveExit({ exitCode: null, timedOut: true }); }
          }, 35000);
          serverProc.once('exit', code => {
            clearTimeout(timer);
            if (!done) { done = true; resolveExit({ exitCode: code, timedOut: false }); }
          });
          try {
            serverProc.stdin.write('{"id":"rl-shutdown","op":"shutdown"}\n');
          } catch {
            clearTimeout(timer);
            if (!done) { done = true; resolveExit({ exitCode: serverProc.exitCode, timedOut: true }); }
          }
        });
        const check = verifyShutdownOutcome({ exitCode: waitRes.exitCode, timedOut: waitRes.timedOut, shutdownResult });
        if (!check.ok) {
          console.error(`[rl-arena] ERROR: Dedicated server shutdown unverified: ${check.reason}`);
          finalExitCode = 1;
        } else {
          console.log(`[rl-arena] Dedicated server saved & exited cleanly (Master=${check.master.saved}, Caves=${check.caves.saved}).`);
        }
      } else {
        const check = verifyShutdownOutcome({ exitCode: serverProc.exitCode, timedOut: false, shutdownResult });
        if (!check.ok) {
          console.error(`[rl-arena] ERROR: Dedicated server stopped without verified save: ${check.reason}`);
          finalExitCode = 1;
        }
      }
    }

    if (policyProc && policyProc.exitCode === null) {
      policyProc.kill('SIGINT');
      await sleep(300);
      if (policyProc.exitCode === null) policyProc.kill();
    }
    if (bridgeProc && bridgeProc.exitCode === null) {
      bridgeProc.kill('SIGINT');
      await sleep(400);
      if (bridgeProc.exitCode === null) bridgeProc.kill();
    }
    if (!keepClient && process.platform === 'win32') {
      // Leave client open only if --keep-client; otherwise leave it at menu or let caller close.
    }
    if (finalExitCode === 0) {
      console.log('[rl-arena] Clean shutdown complete.');
    } else {
      console.error(`[rl-arena] Shutdown finished with errors (exitCode=${finalExitCode}).`);
    }
    process.exit(finalExitCode);
  }

  process.on('SIGINT', () => { void cleanup(0); });
  process.on('SIGTERM', () => { void cleanup(0); });

  try {
    // 1. Validate sim locks; start/verify live HTTP policy server ONLY when --backend rl.
    const { expectedObsSchemaHash, expectedEngineFingerprint } = readExpectedSimLocks(root);
    if (backend === 'rl') {
      if (!existsSync(ckptAbs)) throw new Error(`Checkpoint not found: ${ckptAbs}`);
      const expectedCkptSha256 = createHash('sha256').update(readFileSync(ckptAbs)).digest('hex');
      const verifyOpts = {
        ckptPath: ckptAbs,
        expectedCkptSha256,
        expectedFingerprint: expectedEngineFingerprint,
        expectedObsSchemaHash,
        deterministic: !stochastic,
        device,
      };

      const existingPolicy = await getJson(`${policyUrl}/health`, 2500);
      let ph0;
      if (existingPolicy) {
        ph0 = verifyPolicyHealth(existingPolicy, verifyOpts);
        console.log(`[rl-arena] Reusing verified policy server on :${policyPort} (sha256=${expectedCkptSha256.slice(0, 12)})`);
      } else {
        const pyArgs = ['-u', '-m', 'sim.train.live_policy', '--ckpt', ckptAbs, '--port', String(policyPort), '--device', device];
        if (stochastic) pyArgs.push('--stochastic');
        console.log(`[rl-arena] Starting live RL policy server (${ckpt}, port=${policyPort}, device=${device}, det=${!stochastic})...`);
        policyProc = spawn(pyExe, pyArgs, { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
        let policyErr = '';
        policyProc.stdout.on('data', d => process.stdout.write(d));
        policyProc.stderr.on('data', d => { policyErr += d.toString(); process.stderr.write(`[policy-err] ${d}`); });
        for (let i = 0; i < 60 && !(await httpOk(`${policyUrl}/health`, 1500)); i++) {
          if (policyProc.exitCode !== null) break;
          await sleep(250);
        }
        const startedHealth = await getJson(`${policyUrl}/health`, 2500);
        if (!startedHealth) {
          throw new Error(`Live policy server failed to start (exit=${policyProc.exitCode}): ${policyErr.trim().slice(-400)}`);
        }
        ph0 = verifyPolicyHealth(startedHealth, verifyOpts);
      }
      console.log(`[rl-arena] Policy ready: arch=${ph0.arch} hidden=${ph0.hidden_dim} device=${ph0.device} fp=${ph0.engine_fingerprint}`);
    } else {
      console.log(`[rl-arena] Using zero-IPC in-client pure-Lua AG runtime (${policyHz} Hz, no :${policyPort} Python server).`);
    }

    // 2. Archive previous save under storage lease and restore immutable Day 9.74 checkpoint.
    if (!noRestore) {
      console.log('[rl-arena] Archiving prior save under storage lease and restoring Day 9.74 checkpoint...');
      const restored = await restoreArenaSave({
        storageRoot,
        checkpointDir: checkpoint,
        liveSaveDir: liveSave,
        runId,
        stamp,
        checkRunningServers: runningServers,
      });
      if (restored.archiveDir) console.log(`[rl-arena] Archived previous arena save -> ${restored.archiveDir}`);
    }

    // 3. Ensure local MCP bridge is running.
    if (!(await httpOk(`${bridgeUrl}/health`, 2000))) {
      console.log('[rl-arena] Starting local MCP bridge on 127.0.0.1:8766 ...');
      bridgeProc = spawn(process.execPath, ['src/server.mjs'], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
      for (let i = 0; i < 40 && !(await httpOk(`${bridgeUrl}/health`, 1500)); i++) await sleep(250);
      if (!(await httpOk(`${bridgeUrl}/health`, 2000))) throw new Error('MCP bridge failed to start');
    }

    // 4. Start isolated Master + Caves dedicated server.
    console.log('[rl-arena] Starting isolated Master + Caves dedicated server...');
    serverProc = spawn(process.execPath, ['scripts/server-start.mjs'], {
      cwd: root,
      env: { ...process.env, DST_STORAGE_ROOT: storageRoot },
      stdio: ['pipe', 'pipe', 'pipe'],
    });
    let stdoutBuf = '';
    const captureServerLine = line => {
      const trimmed = line.trim();
      if (!trimmed) return;
      const stoppedPrefix = 'DST cave cluster stopped: ';
      const idx = trimmed.indexOf(stoppedPrefix);
      if (idx >= 0) {
        try { shutdownResult = JSON.parse(trimmed.slice(idx + stoppedPrefix.length)); } catch {}
        return;
      }
      if (trimmed.startsWith('{')) {
        try {
          const msg = JSON.parse(trimmed);
          if (msg.id === 'rl-shutdown' && msg.ok === true && msg.result) shutdownResult = msg.result;
          if (msg.id && pendingServerOps.has(msg.id)) {
            const pending = pendingServerOps.get(msg.id);
            pendingServerOps.delete(msg.id);
            if (msg.ok) pending.resolve(msg.result);
            else pending.reject(new Error(msg.error ?? `Server op ${msg.id} failed`));
          }
        } catch {}
      }
    };
    await new Promise((resolveReady, rejectReady) => {
      const timer = setTimeout(() => rejectReady(new Error('Dedicated server startup timed out')), 90000);
      let ready = false;
      serverProc.stdout.on('data', chunk => {
        const text = chunk.toString();
        stdoutBuf += text;
        let nl;
        while ((nl = stdoutBuf.indexOf('\n')) >= 0) {
          const line = stdoutBuf.slice(0, nl);
          stdoutBuf = stdoutBuf.slice(nl + 1);
          captureServerLine(line);
          if (!ready && line.includes('DST cave cluster ready')) {
            ready = true;
            clearTimeout(timer);
            resolveReady();
          }
        }
      });
      serverProc.stderr.on('data', d => process.stderr.write(`[server] ${d}`));
      serverProc.once('exit', code => {
        clearTimeout(timer);
        for (const pending of pendingServerOps.values()) pending.reject(new Error(`Dedicated server exited code=${code}`));
        pendingServerOps.clear();
        if (!ready) rejectReady(new Error(`Server exited early code=${code}`));
      });
    });
    const initialNative = await serverOp('status');
    const expectedCavesWorldId = initialNative?.Caves?.world_id;
    if (!expectedCavesWorldId) throw new Error('Owned Caves server did not report a world_id.');
    console.log(`[rl-arena] Dedicated server ready! Caves world_id=${expectedCavesWorldId}`);

    // 5. Connect Steam DST client & verify compatible adapter.
    let obsConn = await callMcp('dst_observe');
    if (!obsConn.connected) {
      console.log('[rl-arena] Launching Steam DST client (Lag Compensation OFF)...');
      if (process.platform === 'win32') {
        spawn('powershell.exe', ['-NoProfile', '-Command', 'Start-Process "steam://rungameid/322330"'], { stdio: 'ignore' });
      }
      for (let i = 0; i < 120; i++) {
        await sleep(1000);
        obsConn = await callMcp('dst_observe');
        if (obsConn.connected) break;
      }
    }
    if (!obsConn.connected) throw new Error('DST client did not connect to MCP bridge.');
    const caps = obsConn.observation?.adapter?.capabilities;
    if (!Array.isArray(caps) || !caps.includes('rl_policy')) {
      throw new Error(`Installed DST mod adapter (${obsConn.observation?.adapter?.version ?? 'unknown'}) lacks rl_policy capability; run node scripts/install-mod.mjs.`);
    }
    console.log(`[rl-arena] Connected! Adapter=${obsConn.observation?.adapter?.version} lifecycle=${obsConn.lifecycle} prediction=${obsConn.observation?.player?.movement_prediction}`);

    if (obsConn.lifecycle === 'frontend') {
      console.log('[rl-arena] Joining local checkpoint server (127.0.0.1:10999)...');
      await callMcp('dst_join', { host: '127.0.0.1', port: 10999 });
    } else if (obsConn.lifecycle === 'in_game') {
      const liveNative = await serverOp('status');
      const preCheck = verifyArenaSession(obsConn, {
        expectedWorldId: expectedCavesWorldId,
        nativeCavesStatus: liveNative?.Caves ?? null,
        requireNativeStatus: true,
      });
      if (!preCheck.ok) {
        throw new Error(`Client is already in_game in an unverified world (${preCheck.reason}); disconnect to main menu before running.`);
      }
    } else if (!['loading', 'connecting'].includes(obsConn.lifecycle)) {
      throw new Error(`Unexpected client lifecycle ${obsConn.lifecycle}; return DST to main menu before running.`);
    }

    // 6. Positively verify client joined OUR launched Caves shard with restored living Wilson before arming RL!
    let verifiedObs = null;
    let lastReason = 'Timed out waiting for restored Wilson in owned local Caves arena.';
    for (let i = 0; i < 120; i++) {
      const o = await callMcp('dst_observe');
      const nativeStatus = o.lifecycle === 'in_game' ? await serverOp('status').catch(() => null) : null;
      const check = verifyArenaSession(o, {
        expectedWorldId: expectedCavesWorldId,
        nativeCavesStatus: nativeStatus?.Caves ?? null,
        requireNativeStatus: true,
      });
      if (check.ok) {
        verifiedObs = o;
        break;
      }
      if (check.fatal) throw new Error(check.reason);
      lastReason = check.reason;
      await sleep(500);
    }
    if (!verifiedObs) {
      throw new Error(`Refusing to arm RL in unverified session: ${lastReason}`);
    }
    const vp = verifiedObs.observation.player;
    console.log(`[rl-arena] Verified Wilson in owned Caves world ${expectedCavesWorldId}! pos=(${vp.x?.toFixed(1)}, ${vp.z?.toFixed(1)}) hp=${vp.health?.current} prediction=${vp.movement_prediction}`);

    // 7. Arm passive 20 Hz demo recorder (source="bot") and optional OBS.
    await callMcp('dst_demo_record', { active: true, run_id: runId, source: 'bot', hz: demoHz });
    demoArmed = true;
    console.log(`[rl-arena] Passive ${demoHz} Hz recording ARMED (source=bot) -> ${demoFile}`);

    if (!noObs) {
      try {
        await withRecorder(call => call('StartRecord'));
        obsStarted = true;
        console.log('[rl-arena] OBS recording started.');
      } catch (e) {
        console.log(`[rl-arena] OBS not started (${e.message}); continuing without OBS.`);
      }
    }

    // 8. Reset policy hidden state (HTTP) or verify in-client Lua AG schema locks, then arm RL executor!
    if (backend === 'rl') {
      const rstResp = await fetch(`${policyUrl}/reset`, {
        method: 'POST',
        body: '{}',
        signal: AbortSignal.timeout(3000),
      });
      if (!rstResp.ok) throw new Error(`Policy server /reset failed (HTTP ${rstResp.status})`);
    } else {
      const vcaps = verifiedObs.observation?.adapter?.capabilities ?? [];
      if (!vcaps.includes('ag_lua')) {
        throw new Error(`Installed adapter (${verifiedObs.observation?.adapter?.version ?? 'unknown'}) lacks ag_lua capability; run node scripts/install-mod.mjs.`);
      }
      const agLua = verifiedObs.observation?.rl_policy?.lua;
      if (!agLua?.ready) {
        throw new Error(`In-client pure-Lua AG runtime is not ready: ${agLua?.error ?? 'missing ag_lua_runtime/weights'}`);
      }
      if (String(agLua.obs_schema_hash ?? '').toLowerCase() !== expectedObsSchemaHash.toLowerCase()) {
        throw new Error(`In-client AG obs_schema_hash mismatch: got ${agLua.obs_schema_hash}, expected ${expectedObsSchemaHash}.`);
      }
      if (String(agLua.engine_fingerprint ?? '').toLowerCase() !== expectedEngineFingerprint.toLowerCase()) {
        throw new Error(`In-client AG engine_fingerprint mismatch: got ${agLua.engine_fingerprint}, expected ${expectedEngineFingerprint}.`);
      }
      const expectedWeightsSha = readExpectedAgLuaWeightsSha256(root);
      if (String(agLua.weights_sha256 ?? '').toLowerCase() !== expectedWeightsSha) {
        throw new Error(`In-client AG weights_sha256 mismatch: got ${agLua.weights_sha256 ?? 'none'}, expected ${expectedWeightsSha}; reinstall mod and restart DST.`);
      }
      console.log(`[rl-arena] In-client AG Lua verified: sha256=${String(agLua.weights_sha256 ?? '').slice(0, 12)} load_ms=${agLua.load_ms} fp=${agLua.engine_fingerprint}`);
    }
    await callMcp('dst_rl_policy', {
      active: true,
      backend,
      ...(backend === 'rl' ? { port: policyPort } : {}),
      hz: policyHz,
      expected_session: verifiedObs.session,
    });
    rlArmed = true;
    console.log(`[rl-arena] >>> LIVE RL POLICY ARMED (backend=${backend}, ${policyHz} Hz, session=${verifiedObs.session}, Lag Comp OFF) <<<`);

    const startedAt = Date.now();
    let agSeenAlive = false;
    let agKillAt = null;
    let disconnectedSince = null;
    let lastPolicySteps = 0;
    let lastProgressMs = startedAt;
    let lastLogAt = 0;
    while (!shuttingDown) {
      await sleep(1500);
      const [o, st, phRaw] = await Promise.all([
        callMcp('dst_observe').catch(() => null),
        getJson(`${bridgeUrl}/demo/status`, 2500),
        backend === 'rl' ? getJson(`${policyUrl}/health`, 2500) : Promise.resolve(null),
      ]);
      const ph = backend === 'rl'
        ? phRaw
        : (o?.observation?.rl_policy ? {
            episode_steps: o.observation.rl_policy.step ?? 0,
            last_move: o.observation.rl_policy.last_move ?? 0,
            last_verb_name: String(o.observation.rl_policy.last_verb ?? 0),
            last_latency_ms: o.observation.rl_policy.rtt?.last_ms ?? 0,
          } : null);
      const nowMs = Date.now();
      const elapsed = (nowMs - startedAt) / 1000;
      const p = o?.observation?.player;
      const det = detectGuardianKillOrChest(o, agSeenAlive);
      agSeenAlive = det.agSeenAlive;
      const ag = det.ag;
      const rs = st?.active_stats;

      if (nowMs - lastLogAt >= 2900) {
        lastLogAt = nowMs;
        const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
        const ss = String(Math.floor(elapsed % 60)).padStart(2, '0');
        const agStr = agKillAt !== null
          ? (det.hasChest ? 'DEAD+CHEST' : 'DEAD')
          : ag ? `${Math.hypot(ag.x - p.x, ag.z - p.z).toFixed(1)}u` : 'none';
        console.log(
          `[rl-arena ${mm}:${ss}] lc=${o?.lifecycle} HP=${Math.round(p?.health?.current ?? 0)} San=${Math.round(p?.sanity?.current ?? 0)} `
          + `AG=${agStr} `
          + `| steps=${ph?.episode_steps ?? 0} last=${ph?.last_move ?? 0}/${ph?.last_verb_name ?? 'NONE'} lat=${ph?.last_latency_ms ?? 0}ms `
          + `| frames=${rs?.frames ?? 0} rpcs=${rs?.rpcs ?? 0}`
        );
      }

      if (!o || o.lifecycle === 'disconnected' || !o.connected) {
        disconnectedSince ??= nowMs;
        if ((nowMs - disconnectedSince) >= 30000) {
          finalOutcome = 'disconnected';
          console.error('[rl-arena] Client remained disconnected for 30s — aborting cleanly.');
          await cleanup(1);
          return;
        }
        continue;
      }
      disconnectedSince = null;

      if (o.rl_policy?.active === false && o.lifecycle === 'in_game' && (p?.health?.current ?? 0) > 0) {
        finalOutcome = 'disarmed_externally';
        rlArmed = false;
        console.log('[rl-arena] RL policy disarmed externally (e.g. manual operator takeover) — stopping trial.');
        await cleanup(0);
        return;
      }

      if (o.lifecycle === 'ghost' || (o.lifecycle === 'in_game' && (p?.health?.current ?? 1) <= 0)) {
        finalOutcome = 'wilson_died';
        console.log('[rl-arena] Wilson died — stopping trial cleanly.');
        await sleep(1200);
        await cleanup(0);
        return;
      }
      const prog = checkInferenceProgress({
        policyExited: Boolean(policyProc && policyProc.exitCode !== null),
        health: ph,
        lastSteps: lastPolicySteps,
        lastProgressMs,
        nowMs,
      });
      if (!prog.ok) {
        finalOutcome = 'inference_stalled';
        console.error(`[rl-arena] ERROR: ${prog.reason}`);
        await cleanup(1);
        return;
      }
      lastPolicySteps = prog.lastSteps;
      lastProgressMs = prog.lastProgressMs;
      if (det.chestOpened) {
        finalOutcome = 'ag_killed_chest_opened';
        console.log('[rl-arena] >>> ANCIENT GUARDIAN KILLED AND LARGE ORNATE CHEST OPENED LIVE BY RL MODEL! <<<');
        await sleep(1200);
        await cleanup(0);
        return;
      }
      if (det.killed && agKillAt === null) {
        agKillAt = nowMs;
        console.log('[rl-arena] >>> ANCIENT GUARDIAN KILLED LIVE BY RL MODEL! Waiting up to 35s for chest open... <<<');
      }
      if (agKillAt !== null && (nowMs - agKillAt) / 1000 >= 35) {
        finalOutcome = 'ag_killed_chest_not_opened';
        console.log('[rl-arena] Post-kill chest window elapsed without confirmed container open.');
        await cleanup(0);
        return;
      }
      if (elapsed >= maxSecs) {
        finalOutcome = 'timeout';
        console.log(`[rl-arena] Reached max duration (${maxSecs}s) — stopping cleanly.`);
        await cleanup(0);
        return;
      }
    }
  } catch (err) {
    console.error('[rl-arena] Fatal:', err.message);
    finalOutcome = 'error';
    await cleanup(1);
  }
}

if (process.argv[1] && samePath(process.argv[1], fileURLToPath(import.meta.url))) {
  void runCli();
}
