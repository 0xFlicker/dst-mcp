#!/usr/bin/env node
import express from 'express';
import { spawn } from 'node:child_process';
import { appendFile, mkdir, readFile, rm, writeFile } from 'node:fs/promises';
import { join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { randomUUID } from 'node:crypto';
import { parseArgs } from 'node:util';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { localRoot, projectRoot } from './paths.mjs';
import { startGameServer, verifyTrialManifest } from './server-controller.mjs';
import { isEvadeScenario, scenarios, trialArmors, trialWeapons, validateOperation } from './server-operations.mjs';
import { hasExpectedSpeciesMultiset, rlScenarioTimeoutSeconds, verifyLuaPolicy } from './combat-trial.mjs';

export const defaultInteractiveStorage = join(localRoot, 'combat-trials', 'rl-ab-02');
export const defaultDemoDir = join(localRoot, 'human-demos');
export const defaultTrialLogPath = join(defaultDemoDir, 'trial_log.jsonl');
export const defaultArenaStatePath = join(defaultDemoDir, 'interactive-arena.json');
export const defaultBridgePort = 8766;
export const defaultControlPort = 8770;
export const allowedControlOps = Object.freeze([
  'status', 'trial_resume', 'trial_interactive_reset', 'trial_spawn', 'trial_score', 'trial_end', 'shutdown',
]);
export const nightKitScenarios = new Set(['tallbird_night', 'lightninggoat_night', 'lightninggoat_charged_night']);

const sleep = ms => new Promise(r => setTimeout(r, ms));
const safeId = s => String(s).replace(/[^A-Za-z0-9._-]/g, '-');

export function interactiveDemoRunId({ mode = 'human', scenario, weapon = 'axe', tryNum = 1 }) {
  if (!['human', 'ai'].includes(mode)) throw new Error('Mode must be human or ai.');
  if (!Object.hasOwn(scenarios, scenario)) throw new Error(`Unknown scenario: ${scenario}`);
  if (!trialWeapons.includes(weapon)) throw new Error(`Unsupported weapon: ${weapon}`);
  if (!Number.isInteger(tryNum) || tryNum < 1) throw new Error('Try number must be a positive integer.');
  const raw = `${mode}-${safeId(scenario)}-${safeId(weapon)}-try${tryNum}`;
  const trimmed = raw.slice(0, 80);
  if (!/^[A-Za-z0-9._-]{1,80}$/.test(trimmed)) throw new Error(`Invalid demo run_id: ${trimmed}`);
  return trimmed;
}

export async function nextTryNumber(logPath, { mode = 'human', scenario, weapon = 'axe' }) {
  let text = '';
  try {
    text = await readFile(logPath, 'utf8');
  } catch (err) {
    if (err.code === 'ENOENT') return 1;
    throw err;
  }
  let maxTry = 0;
  for (const line of text.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const row = JSON.parse(trimmed);
      if (row.mode === mode && row.scenario === scenario && (row.weapon ?? 'axe') === weapon && Number.isInteger(row.try)) {
        if (row.try > maxTry) maxTry = row.try;
      }
    } catch { /* ignore malformed historical lines */ }
  }
  return maxTry + 1;
}

export function buildTrialLogEntry({
  round = {},
  observed = null,
  serverScore = null,
  demoStats = null,
  demoPath = null,
  verdict = 'keep',
  note = '',
}) {
  if (!['keep', 'retry', 'discard'].includes(verdict)) throw new Error('Verdict must be keep, retry, or discard.');
  const scenario = round.scenario ?? 'unknown';
  const requiredKills = round.required_kills ?? (Object.hasOwn(scenarios, scenario) ? scenarios[scenario].length : null);
  const player = observed?.observation?.player ?? null;
  const equipped = observed?.observation?.inventory?.equipped ?? {};
  const armorPrefab = round.armor ?? 'armorwood';
  const armorSlot = armorPrefab === 'footballhat' ? equipped.head : equipped.body;
  const hp = Number.isFinite(player?.health?.current) ? Number(player.health.current.toFixed(1)) : null;
  const armorPct = Number.isFinite(armorSlot?.percent) ? Number(armorSlot.percent.toFixed(3)) : null;
  const weaponPct = Number.isFinite(equipped.hands?.perish_percent ?? equipped.hands?.percent)
    ? Number((equipped.hands.perish_percent ?? equipped.hands.percent).toFixed(3))
    : null;
  const playerDead = Boolean(serverScore?.player_dead || observed?.lifecycle === 'ghost' || hp === 0);
  const kills = Number.isFinite(serverScore?.kills) ? serverScore.kills : null;
  const hits = Number.isFinite(serverScore?.hits) ? serverScore.hits : null;
  const damage = Number.isFinite(serverScore?.damage) ? Number(serverScore.damage.toFixed(1)) : null;
  const elapsedS = Number.isFinite(serverScore?.elapsed) ? Number(serverScore.elapsed.toFixed(1)) : null;
  const receipt = observed?.observation?.combat_rl?.last_receipt ?? null;
  const outcome = playerDead
    ? 'death'
    : (requiredKills != null && kills != null && kills >= requiredKills)
      ? 'win'
      : 'incomplete';
  return {
    at: new Date().toISOString(),
    scenario,
    mode: round.mode ?? 'human',
    weapon: round.weapon ?? 'axe',
    armor: armorPrefab,
    try: round.try ?? 1,
    verdict,
    note: note || '',
    round_id: round.round_id ?? null,
    outcome,
    wilson_hp: hp,
    armor_prefab: armorSlot?.prefab ?? armorPrefab,
    armor_pct: armorPct,
    weapon_prefab: equipped.hands?.prefab ?? round.weapon ?? null,
    weapon_pct: weaponPct,
    kills,
    required_kills: requiredKills,
    hits,
    damage,
    elapsed_s: elapsedS,
    player_dead: playerDead,
    combat_rl_receipt: round.mode === 'ai' ? receipt : null,
    demo_run_id: round.demo_run_id ?? null,
    demo_path: demoPath ? relative(projectRoot, demoPath).replace(/\\/g, '/') : null,
    demo_frames: demoStats?.frames ?? null,
    demo_rpcs: demoStats?.rpcs ?? null,
  };
}

export function formatFinishSummary(entry) {
  const hp = entry.wilson_hp != null ? `${entry.wilson_hp}/150` : '?';
  const armor = entry.armor_pct != null ? `${Math.round(entry.armor_pct * 100)}%` : 'broken/0%';
  const kills = `${entry.kills ?? '?'}/${entry.required_kills ?? '?'}`;
  const hits = entry.hits ?? '?';
  const dmg = entry.damage != null ? entry.damage : '?';
  const t = entry.elapsed_s != null ? `${entry.elapsed_s}s` : '?';
  const demo = entry.demo_path
    ? ` | demo=${entry.demo_path} (${entry.demo_frames ?? 0}f, ${entry.demo_rpcs ?? 0} rpcs)`
    : '';
  const note = entry.note ? ` | note="${entry.note}"` : '';
  return `[finish] ${entry.mode} ${entry.scenario} (${entry.weapon}) #${entry.try} [${entry.verdict}] ${String(entry.outcome).toUpperCase()} | HP=${hp} armor=${armor} kills=${kills} hits=${hits} dmg=${dmg} t=${t}${demo}${note}`;
}

export function createArenaControlApp({ manifest, server, bridgePort = defaultBridgePort, controlPort = defaultControlPort, onStop }) {
  const app = express();
  app.disable('x-powered-by');
  let activeRound = null;
  let roundEvents = [];

  server.on('trial', event => {
    roundEvents.push({ at: new Date().toISOString(), event });
    if (roundEvents.length > 500) roundEvents = roundEvents.slice(-500);
  });

  app.use((req, res, next) => {
    const allowedHosts = [`127.0.0.1:${controlPort}`, `localhost:${controlPort}`];
    if ((req.headers.host && !allowedHosts.includes(req.headers.host)) || req.headers.origin) {
      return res.status(403).json({ error: 'Only local, non-browser clients are allowed.' });
    }
    next();
  });

  app.get('/health', (_req, res) => {
    res.json({
      ok: !server.exited && !server.stopping,
      run_id: manifest.run_id,
      storage_root: manifest.storage_root,
      baseline: manifest.baseline?.player ?? null,
      bridge_port: bridgePort,
      control_port: controlPort,
      active_round: activeRound,
      server_exited: Boolean(server.exited),
    });
  });

  app.get('/round', (_req, res) => {
    res.json({ active_round: activeRound, events: roundEvents });
  });

  app.post('/round', express.json({ limit: '64kb' }), (req, res) => {
    activeRound = req.body?.active_round ?? null;
    if (req.body?.clear_events === true) roundEvents = [];
    res.json({ ok: true, active_round: activeRound });
  });

  app.post('/op', express.json({ limit: '64kb' }), async (req, res) => {
    try {
      const body = req.body;
      if (!body || typeof body !== 'object' || Array.isArray(body)) {
        return res.status(400).json({ error: 'Request body must be a JSON object.' });
      }
      if (!allowedControlOps.includes(body.op)) {
        return res.status(400).json({ error: `Unsupported interactive control operation: ${body.op}` });
      }
      const opReq = {
        ...body,
        id: body.id ?? randomUUID(),
        ...(body.op.startsWith('trial_') ? { run_id: manifest.run_id } : {}),
      };
      validateOperation(opReq, { trial: true });
      const result = await server.request(opReq, { timeoutMs: 30_000 });
      res.json({ ok: true, result });
    } catch (err) {
      res.status(400).json({ ok: false, error: err.message });
    }
  });

  app.post('/stop', (_req, res) => {
    res.json({ ok: true, stopping: true });
    if (onStop) setTimeout(() => { void onStop(); }, 50);
  });

  return app;
}

async function fetchJson(url, opts = {}) {
  const res = await fetch(url, { signal: AbortSignal.timeout(opts.timeoutMs ?? 35_000), ...opts });
  const text = await res.text();
  let data;
  try { data = JSON.parse(text); } catch { data = { raw: text }; }
  if (!res.ok) throw new Error(data?.error ?? `HTTP ${res.status} from ${url}`);
  return data;
}

async function isHttpOk(url) {
  try {
    const res = await fetch(url, { signal: AbortSignal.timeout(2_000) });
    return res.ok;
  } catch {
    return false;
  }
}

async function withMcpClient(bridgePort, fn) {
  const client = new Client({ name: 'dst-interactive-trial', version: '1.0.0' });
  const transport = new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${bridgePort}/mcp`));
  await client.connect(transport);
  try {
    const call = async (name, args = {}) => {
      const res = await client.callTool({ name, arguments: args }, undefined, { timeout: 30_000 });
      const value = res.structuredContent ?? res;
      if (value?.error || res.isError) throw new Error(`${name}: ${value?.error ?? JSON.stringify(value)}`);
      return value;
    };
    return await fn(call);
  } finally {
    await client.close();
  }
}

async function runStartArena({ storageRoot, controlPort, bridgePort, autoJoin }) {
  const controlUrl = `http://127.0.0.1:${controlPort}`;
  const bridgeUrl = `http://127.0.0.1:${bridgePort}`;
  if (await isHttpOk(`${controlUrl}/health`) && await isHttpOk(`${bridgeUrl}/health`)) {
    const health = await fetchJson(`${controlUrl}/health`);
    const obs = await withMcpClient(bridgePort, call => call('dst_observe')).catch(() => null);
    console.log(JSON.stringify({
      stage: 'already_running',
      control_url: controlUrl,
      bridge_url: bridgeUrl,
      server_address: '127.0.0.1:10999',
      run_id: health.run_id,
      client_connected: Boolean(obs?.connected),
      lifecycle: obs?.lifecycle ?? 'disconnected',
      adapter: obs?.observation?.adapter?.version ?? null,
    }));
    return;
  }

  let ownedBridge = null;
  if (!(await isHttpOk(`${bridgeUrl}/health`))) {
    if (bridgePort !== defaultBridgePort) {
      throw new Error(`MCP bridge is not running on port ${bridgePort}; start it first or use default port ${defaultBridgePort}.`);
    }
    console.log(`[interactive] Starting local MCP bridge on ${bridgeUrl} ...`);
    ownedBridge = spawn(process.execPath, ['src/server.mjs'], {
      cwd: projectRoot,
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    ownedBridge.stderr.on('data', d => process.stderr.write(`[bridge] ${d}`));
    for (let i = 0; i < 40 && !(await isHttpOk(`${bridgeUrl}/health`)); i++) await sleep(250);
    if (!(await isHttpOk(`${bridgeUrl}/health`))) {
      ownedBridge.kill('SIGTERM');
      throw new Error(`MCP bridge failed to start on ${bridgeUrl}.`);
    }
    console.log(`[interactive] MCP bridge ready on ${bridgeUrl}`);
  } else {
    console.log(`[interactive] Reusing running MCP bridge on ${bridgeUrl}`);
  }

  const manifest = await verifyTrialManifest(storageRoot);
  console.log(`[interactive] Starting isolated trial server (${manifest.run_id}) from ${storageRoot} on 127.0.0.1:10999 ...`);
  const server = await startGameServer({
    storageRoot,
    trial: true,
    onLog: msg => console.log(`[server] ${msg}`),
  });

  await mkdir(defaultDemoDir, { recursive: true, mode: 0o700 });
  let evalWrites = Promise.resolve();
  server.on('trial', event => {
    evalWrites = evalWrites.then(() =>
      appendFile(join(defaultDemoDir, 'interactive-evaluator.jsonl'), JSON.stringify({ at: new Date().toISOString(), event }) + '\n', { mode: 0o600 })
    ).catch(() => {});
  });

  let listener = null;
  let shuttingDown = false;
  const shutdown = async () => {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log('[interactive] Shutting down arena host cleanly...');
    try {
      if (await isHttpOk(`${bridgeUrl}/health`)) {
        await withMcpClient(bridgePort, async call => {
          await call('dst_demo_record', { active: false }).catch(() => {});
          await call('dst_combat_mode', { active: false, ambush_armed: false }).catch(() => {});
        }).catch(() => {});
      }
    } catch { /* ignore */ }
    if (listener) await new Promise(r => listener.close(() => r()));
    await rm(defaultArenaStatePath, { force: true }).catch(() => {});
    const exit = await server.shutdown();
    await evalWrites;
    if (ownedBridge && ownedBridge.exitCode === null) {
      ownedBridge.kill('SIGINT');
      await sleep(500);
    }
    console.log(`[interactive] Arena host stopped (server exit=${exit.code ?? 'none'}, baseline_restored=${exit.baseline_restored === true}).`);
    process.exit(exit.code === 0 && !exit.error ? 0 : 1);
  };

  process.on('SIGINT', () => { void shutdown(); });
  process.on('SIGTERM', () => { void shutdown(); });

  try {
    await server.ready;
  } catch (err) {
    if (ownedBridge && ownedBridge.exitCode === null) ownedBridge.kill('SIGINT');
    throw err;
  }

  const app = createArenaControlApp({ manifest, server, bridgePort, controlPort, onStop: shutdown });
  listener = await new Promise((resolveListen, rejectListen) => {
    const srv = app.listen(controlPort, '127.0.0.1', () => resolveListen(srv));
    srv.on('error', rejectListen);
  });

  await writeFile(defaultArenaStatePath, JSON.stringify({
    control_url: controlUrl,
    bridge_url: bridgeUrl,
    server_address: '127.0.0.1:10999',
    storage_root: manifest.storage_root,
    run_id: manifest.run_id,
    pid: process.pid,
    started_at: new Date().toISOString(),
    baseline: manifest.baseline?.player ?? null,
  }, null, 2) + '\n', { mode: 0o600 });

  const obs = await withMcpClient(bridgePort, call => call('dst_observe')).catch(() => null);
  if (autoJoin && obs?.connected && obs.lifecycle === 'frontend') {
    console.log('[interactive] Steam client at main menu; issuing dst_join 127.0.0.1:10999 ...');
    await withMcpClient(bridgePort, call => call('dst_join', { host: '127.0.0.1', port: 10999 })).catch(e => {
      console.log(`[interactive] Auto-join skipped (${e.message}); join 127.0.0.1:10999 manually.`);
    });
  }

  console.log(JSON.stringify({
    stage: 'arena_ready',
    control_url: controlUrl,
    bridge_url: bridgeUrl,
    server_address: '127.0.0.1:10999',
    run_id: manifest.run_id,
    baseline: manifest.baseline?.player ?? null,
    client_connected: Boolean(obs?.connected),
    lifecycle: obs?.lifecycle ?? 'disconnected',
    adapter: obs?.observation?.adapter?.version ?? null,
  }));
  console.log('[interactive] Ready! Join 127.0.0.1:10999 in Steam DST, then run: node scripts/interactive-trial.mjs spawn --scenario werepig --mode human --record');

  server.exit.then(() => {
    if (!shuttingDown) {
      console.error('[interactive] Dedicated server exited unexpectedly.');
      void shutdown();
    }
  });
}

async function runSpawn({
  scenario, mode, weapon, armor, tryNum, record, distance, bearing, hz, controlPort, bridgePort,
}) {
  if (!Object.hasOwn(scenarios, scenario)) {
    throw new Error(`Unknown scenario "${scenario}". Available: ${Object.keys(scenarios).join(', ')}`);
  }
  if (!['human', 'ai'].includes(mode)) throw new Error('--mode must be human or ai.');
  if (!trialWeapons.includes(weapon)) throw new Error('--weapon must be axe, spear, or hambat.');
  if (!trialArmors.includes(armor)) throw new Error('--armor must be armorwood or footballhat.');
  if (!Number.isFinite(distance) || distance < 10 || distance > 24) throw new Error('--distance must be 10–24.');
  if (!Number.isFinite(bearing) || bearing < 0 || bearing >= 360) throw new Error('--bearing must be 0–359.');

  const controlUrl = `http://127.0.0.1:${controlPort}`;
  const health = await fetchJson(`${controlUrl}/health`).catch(e => {
    throw new Error(`Arena host is not running on ${controlUrl} (${e.message}). Run "node scripts/interactive-trial.mjs start-arena" first.`);
  });
  if (!health.ok) throw new Error('Arena host server is not healthy.');

  const resolvedTry = tryNum ?? await nextTryNumber(defaultTrialLogPath, { mode, scenario, weapon });
  const demoRunId = record ? interactiveDemoRunId({ mode, scenario, weapon, tryNum: resolvedTry }) : null;
  const baseline = health.baseline ?? {};
  const prefabs = scenarios[scenario];

  await withMcpClient(bridgePort, async call => {
    // 1. Disarm any prior recording/AI/action cleanly.
    await call('dst_demo_record', { active: false }).catch(() => {});
    await call('dst_combat_mode', { active: false, ambush_armed: false }).catch(() => {});
    let state = await call('dst_observe');
    if (!state.connected) throw new Error('Steam DST client is not connected to MCP bridge (127.0.0.1:8766).');
    if (state.lifecycle === 'frontend') {
      throw new Error('Steam DST client is at the main menu. Join 127.0.0.1:10999 first (manual join or dst_join).');
    }
    if (!['in_game', 'ghost'].includes(state.lifecycle)) {
      throw new Error(`Steam DST client must be in_game or ghost (currently: ${state.lifecycle}).`);
    }
    if (state.active_action || state.active_task || state.active_play) {
      await call('dst_stop', {}).catch(() => {});
      await sleep(250);
    }

    // 2. Reset arena & Wilson cleanly in-place via typed server-operations.mjs.
    const resetOp = {
      op: 'trial_interactive_reset',
      weapon,
      armor,
      ...(Number.isFinite(baseline.x) && Number.isFinite(baseline.z) ? { x: baseline.x, z: baseline.z } : {}),
    };
    const reset1 = await fetchJson(`${controlUrl}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(resetOp),
    });
    if (reset1.result?.revived) {
      const rezDeadline = Date.now() + 12_000;
      while (Date.now() < rezDeadline) {
        await sleep(250);
        state = await call('dst_observe');
        if (state.lifecycle === 'in_game' && state.observation?.player?.controls_enabled && !state.observation.player.spawn_protected) break;
      }
      if (state.lifecycle !== 'in_game') throw new Error('Wilson did not finish reviving from ghost within 12s.');
      await fetchJson(`${controlUrl}/op`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(resetOp),
      });
    }

    // Wait briefly for day phase, full HP, and fresh weapon/armor replication before spawning.
    const readyDeadline = Date.now() + 5_000;
    while (Date.now() < readyDeadline) {
      state = await call('dst_observe');
      const p = state.observation?.player;
      const eq = state.observation?.inventory?.equipped;
      const eqArmor = armor === 'footballhat' ? eq?.head : eq?.body;
      if (state.lifecycle === 'in_game'
        && (p?.health?.current ?? 0) >= 149
        && state.observation?.world?.phase === 'day'
        && eq?.hands?.prefab === weapon
        && eqArmor?.prefab === armor) {
        break;
      }
      await sleep(120);
    }

    // 3. Spawn the exact fixture via server-operations.mjs trial_spawn.
    const roundId = `it-${safeId(scenario)}-t${resolvedTry}-${randomUUID().slice(0, 6)}`.slice(0, 95);
    const spawned = await fetchJson(`${controlUrl}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        op: 'trial_spawn',
        round_id: roundId,
        scenario,
        distance,
        bearing,
        weapon,
        armor,
      }),
    });

    // 4. Wait for spawned target(s) + night/eyebrella kit replication on client.
    const repDeadline = Date.now() + 8_000;
    let replicatedTargets = [];
    let replicatedOk = false;
    while (Date.now() < repDeadline) {
      await sleep(120);
      state = await call('dst_observe');
      const obs = state.observation ?? {};
      const phaseOk = !nightKitScenarios.has(scenario) || obs.world?.phase === 'night';
      const headOk = scenario !== 'lightninggoat_charged_night' || obs.inventory?.equipped?.head?.prefab === 'eyebrellahat';
      if (scenario === 'frankenpig_house') {
        const hasHouse = (obs.targets ?? []).some(t => t.prefab === 'pighouse' && t.action === 'HAMMER');
        const hasHammer = obs.inventory?.equipped?.hands?.prefab === 'hammer';
        if (hasHouse && hasHammer) { replicatedOk = true; break; }
        continue;
      }
      const map = new Map();
      for (const t of [...(obs.mobs ?? []), ...(obs.targets ?? [])]) {
        if (!prefabs.includes(t.prefab) || t.dead === true || t.target_id == null) continue;
        if (scenario === 'werepig' && t.werepig !== true) continue;
        if (Number.isFinite(t.distance) && t.distance <= 34 && !map.has(String(t.target_id))) {
          map.set(String(t.target_id), t);
        }
      }
      replicatedTargets = [...map.values()].sort((a, b) => a.distance - b.distance);
      if (phaseOk && headOk && hasExpectedSpeciesMultiset(replicatedTargets, prefabs)) {
        replicatedOk = true;
        break;
      }
    }
    if (!replicatedOk) {
      throw new Error(`Fixture ${scenario} spawned on server but did not fully replicate on client within 8s.`);
    }

    // 5. Arm passive 20 Hz combat_v2 demo recorder if --record is enabled.
    if (record && demoRunId) {
      await call('dst_demo_record', {
        active: true,
        run_id: demoRunId,
        source: mode === 'ai' ? 'bot' : 'human',
        hz,
        schema: 'combat',
      });
    }

    // 6. Arm AI r5_v4b if --mode ai, or keep human 100% in control if --mode human.
    let activationId = null;
    if (mode === 'ai') {
      await verifyLuaPolicy(state.observation?.combat_rl?.lua, {
        shard: state.observation?.world?.shard,
        requirePinnedWeights: true,
      });
      const targetIds = replicatedTargets.map(t => String(t.target_id)).slice(0, 16);
      const modeArgs = isEvadeScenario(scenario)
        ? { active: true, mode: 'evade_and_escape', flee_bearing: (bearing + 180) % 360 }
        : { active: true, mode: 'engage_target', target_ids: targetIds };
      const armed = await call('dst_combat_mode', {
        ...modeArgs,
        allow_heal: false,
        allow_craft: true,
        allow_panflute: true,
        preserve_backpack: false,
        ambush_armed: false,
        combat_backend: 'lua',
        hz: 15,
        timeout_seconds: rlScenarioTimeoutSeconds(scenario),
        expected_session: state.session,
      });
      activationId = armed.activation_id ?? null;
    } else {
      await call('dst_combat_mode', { active: false, ambush_armed: false });
    }

    const activeRound = {
      scenario,
      mode,
      weapon,
      armor,
      try: resolvedTry,
      round_id: roundId,
      demo_run_id: demoRunId,
      record: Boolean(record),
      hz,
      distance,
      bearing,
      required_kills: prefabs.length,
      activation_id: activationId,
      started_at: new Date().toISOString(),
      targets: spawned.result?.targets ?? [],
    };
    await fetchJson(`${controlUrl}/round`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ active_round: activeRound, clear_events: true }),
    });

    const kitDesc = scenario === 'lightninggoat_charged_night'
      ? `${weapon}+${armor}+eyebrellahat+lantern+torch (night)`
      : nightKitScenarios.has(scenario)
        ? `${weapon}+${armor}+lantern+torch (night)`
        : scenario === 'worm_wave'
          ? `${weapon}+${armor}+lantern+torch`
          : scenario === 'marotter'
            ? `${weapon}+${armor}+2xmeat`
            : scenario === 'frankenpig_house'
              ? `hammer+${weapon}+spear+${armor}`
              : `${weapon}+${armor}`;
    const recDesc = demoRunId ? ` | rec=.local/human-demos/${demoRunId}.jsonl (${hz}Hz combat_v2)` : '';
    const who = mode === 'human' ? 'YOU HAVE 100% MANUAL CONTROL!' : `AI combat_lua ARMED (act=${activationId})`;
    console.log(`[spawn] ${mode} ${scenario} #${resolvedTry} d=${distance}u kit=${kitDesc}${recDesc} — ${who}`);
  });
}

async function runFinish({ scenarioArg, tryArg, note, verdict, controlPort, bridgePort }) {
  if (!['keep', 'retry', 'discard'].includes(verdict)) throw new Error('--verdict must be keep, retry, or discard.');
  const controlUrl = `http://127.0.0.1:${controlPort}`;
  const bridgeUrl = `http://127.0.0.1:${bridgePort}`;

  const roundInfo = await fetchJson(`${controlUrl}/round`).catch(() => ({ active_round: null }));
  const active = roundInfo.active_round ?? {};
  const round = {
    ...active,
    ...(scenarioArg ? { scenario: scenarioArg } : {}),
    ...(tryArg != null ? { try: tryArg } : {}),
  };
  if (!round.scenario) throw new Error('No active interactive round found; pass --scenario <name> explicitly.');

  let observed = null;
  await withMcpClient(bridgePort, async call => {
    await call('dst_demo_record', { active: false }).catch(() => {});
    await call('dst_combat_mode', { active: false, ambush_armed: false }).catch(() => {});
    await sleep(450); // Allow final 20 Hz demo batch to flush to /demo.
    observed = await call('dst_observe').catch(() => null);
  }).catch(() => {});

  let demoStats = null;
  if (round.demo_run_id) {
    const st = await fetchJson(`${bridgeUrl}/demo/status`).catch(() => null);
    demoStats = st?.runs?.find(r => r.run_id === round.demo_run_id) ?? null;
  }

  let serverScore = null;
  if (round.round_id) {
    const sc = await fetchJson(`${controlUrl}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ op: 'trial_score', round_id: round.round_id }),
    }).catch(() => null);
    serverScore = sc?.result ?? null;
    await fetchJson(`${controlUrl}/op`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ op: 'trial_end', round_id: round.round_id }),
    }).catch(() => {});
  }

  await fetchJson(`${controlUrl}/round`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ active_round: null }),
  }).catch(() => {});

  const demoPath = round.demo_run_id ? join(defaultDemoDir, `${round.demo_run_id}.jsonl`) : null;
  const entry = buildTrialLogEntry({
    round,
    observed,
    serverScore,
    demoStats,
    demoPath,
    verdict,
    note,
  });

  await mkdir(defaultDemoDir, { recursive: true, mode: 0o700 });
  await appendFile(defaultTrialLogPath, JSON.stringify(entry) + '\n', { mode: 0o600 });
  console.log(formatFinishSummary(entry));
  return entry;
}

async function runStatus({ controlPort, bridgePort }) {
  const controlUrl = `http://127.0.0.1:${controlPort}`;
  const bridgeUrl = `http://127.0.0.1:${bridgePort}`;
  const [arena, bridgeHealth, obs] = await Promise.all([
    fetchJson(`${controlUrl}/health`).catch(e => ({ ok: false, error: e.message })),
    fetchJson(`${bridgeUrl}/health`).catch(e => ({ ok: false, error: e.message })),
    withMcpClient(bridgePort, call => call('dst_observe')).catch(() => null),
  ]);
  let recent = [];
  try {
    const lines = (await readFile(defaultTrialLogPath, 'utf8')).trim().split('\n').filter(Boolean);
    recent = lines.slice(-5).map(l => JSON.parse(l));
  } catch { /* no log yet */ }
  console.log(JSON.stringify({
    arena,
    bridge: bridgeHealth,
    client: obs ? {
      connected: obs.connected,
      lifecycle: obs.lifecycle,
      adapter: obs.observation?.adapter?.version ?? null,
      hp: obs.observation?.player?.health?.current ?? null,
      phase: obs.observation?.world?.phase ?? null,
      equipped: obs.observation?.inventory?.equipped ?? null,
      demo_record: obs.demo_record ?? null,
      combat_rl_active: Boolean(obs.observation?.combat_rl?.active),
      mobs: (obs.observation?.mobs ?? []).map(m => ({ id: m.target_id, prefab: m.prefab, dist: m.distance, dead: m.dead })),
    } : null,
    recent_trials: recent,
  }, null, 2));
}

async function runStopArena({ controlPort }) {
  const controlUrl = `http://127.0.0.1:${controlPort}`;
  const res = await fetchJson(`${controlUrl}/stop`, { method: 'POST' });
  console.log(JSON.stringify(res));
}

export function parseInteractiveArgs(argv) {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      storage: { type: 'string', default: defaultInteractiveStorage },
      'control-port': { type: 'string', default: String(defaultControlPort) },
      'bridge-port': { type: 'string', default: String(defaultBridgePort) },
      'auto-join': { type: 'boolean', default: false },
      scenario: { type: 'string' },
      mode: { type: 'string', default: 'human' },
      weapon: { type: 'string', default: 'axe' },
      armor: { type: 'string', default: 'armorwood' },
      try: { type: 'string' },
      record: { type: 'boolean', default: false },
      distance: { type: 'string', default: '12' },
      bearing: { type: 'string', default: '0' },
      hz: { type: 'string', default: '20' },
      note: { type: 'string', default: '' },
      verdict: { type: 'string', default: 'keep' },
    },
  });
  const command = positionals[0];
  const controlPort = Number(values['control-port']);
  const bridgePort = Number(values['bridge-port']);
  if (!Number.isInteger(controlPort) || controlPort < 1024 || controlPort > 65535) throw new Error('Invalid --control-port.');
  if (!Number.isInteger(bridgePort) || bridgePort < 1024 || bridgePort > 65535) throw new Error('Invalid --bridge-port.');
  const tryNum = values.try !== undefined ? Number(values.try) : null;
  if (tryNum !== null && (!Number.isInteger(tryNum) || tryNum < 1)) throw new Error('--try must be a positive integer.');
  const hz = Math.min(30, Math.max(5, Math.round(Number(values.hz) || 20)));
  return {
    command,
    storageRoot: resolve(values.storage),
    controlPort,
    bridgePort,
    autoJoin: values['auto-join'],
    scenario: values.scenario,
    mode: values.mode,
    weapon: values.weapon,
    armor: values.armor,
    tryNum,
    record: values.record,
    distance: Number(values.distance),
    bearing: Number(values.bearing),
    hz,
    note: values.note,
    verdict: values.verdict,
  };
}

async function main() {
  const parsed = parseInteractiveArgs(process.argv.slice(2));
  if (parsed.command === 'start-arena') {
    await runStartArena(parsed);
  } else if (parsed.command === 'spawn') {
    if (!parsed.scenario) throw new Error('Supply --scenario <name> for spawn.');
    await runSpawn(parsed);
  } else if (parsed.command === 'finish') {
    await runFinish({
      scenarioArg: parsed.scenario,
      tryArg: parsed.tryNum,
      note: parsed.note,
      verdict: parsed.verdict,
      controlPort: parsed.controlPort,
      bridgePort: parsed.bridgePort,
    });
  } else if (parsed.command === 'status') {
    await runStatus(parsed);
  } else if (parsed.command === 'stop-arena') {
    await runStopArena(parsed);
  } else {
    throw new Error('Usage: node scripts/interactive-trial.mjs <start-arena|spawn|finish|status|stop-arena> [options]');
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  main().catch(err => {
    console.error(`[interactive] Error: ${err.message}`);
    process.exitCode = 1;
  });
}
