import { spawn, execFileSync } from 'node:child_process';
import { cp, rm } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { withRecorder } from '../src/obs.mjs';

const args = process.argv.slice(2);
const flag = name => args.includes(name);
const opt = (name, def = null) => {
  const i = args.indexOf(name);
  return i >= 0 && args[i + 1] ? args[i + 1] : def;
};

const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
const label = opt('--label', `human-${stamp}`);
const runId = label.replace(/[^A-Za-z0-9._-]/g, '-').slice(0, 80);
const manualJoin = flag('--manual-join');
const noObs = flag('--no-obs');
const noRestore = flag('--no-restore');
const hz = Math.min(30, Math.max(5, Number(opt('--hz', '20')) || 20));

const root = process.cwd();
const storageRoot = resolve(root, '.local/guardian-fight-01');
const checkpoint = resolve(root, '.local/guardian-fight-checkpoint/dst-dev');
const liveSave = resolve(storageRoot, 'dst-dev');
const demoFile = resolve(root, '.local/human-demos', `${runId}.jsonl`);
const bridgeUrl = 'http://127.0.0.1:8766';

const sleep = ms => new Promise(r => setTimeout(r, ms));

async function bridgeHealthy() {
  try {
    const r = await fetch(`${bridgeUrl}/health`);
    return r.ok;
  } catch { return false; }
}

async function callMcp(name, toolArgs = {}) {
  const client = new Client({ name: 'play-arena', version: '1.0.0' });
  const transport = new StreamableHTTPClientTransport(new URL(`${bridgeUrl}/mcp`));
  await client.connect(transport);
  try {
    const res = await client.callTool({ name, arguments: toolArgs });
    return res.structuredContent ?? res;
  } finally {
    await client.close();
  }
}

async function demoStatus() {
  try {
    const r = await fetch(`${bridgeUrl}/demo/status`);
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

function runningServers() {
  if (process.platform !== 'win32') return false;
  try {
    const out = execFileSync('powershell.exe', ['-NoProfile', '-Command',
      '(Get-Process -Name dontstarve_dedicated_server_nullrenderer_x64 -ErrorAction SilentlyContinue).Count'], { encoding: 'utf8' }).trim();
    return Number(out) > 0;
  } catch { return false; }
}

let bridgeProc = null;
let serverProc = null;
let obsStarted = false;
let shuttingDown = false;

async function cleanup() {
  if (shuttingDown) return;
  shuttingDown = true;
  console.log('\n[arena] Finishing recording & saving cleanly...');
  try {
    if (await bridgeHealthy()) {
      await callMcp('dst_demo_record', { active: false });
      await sleep(700);
      const st = await demoStatus();
      const runStats = st?.runs?.find(r => r.run_id === runId);
      if (runStats) {
        console.log(`[arena] Saved ${runStats.frames} frames (${runStats.rpcs} client RPCs) -> ${demoFile}`);
      } else {
        console.log(`[arena] Demo path: ${demoFile}`);
      }
    }
  } catch (e) { console.error('[arena] Demo stop warning:', e.message); }

  if (obsStarted) {
    try {
      const stop = await withRecorder(call => call('StopRecord'));
      console.log(`[arena] OBS stopped: ${stop.outputPath ?? 'saved'}`);
    } catch (e) { console.error('[arena] OBS stop warning:', e.message); }
  }

  if (serverProc && serverProc.exitCode === null) {
    console.log('[arena] Saving & shutting down dedicated server...');
    await new Promise(resolveExit => {
      const timer = setTimeout(resolveExit, 20000);
      serverProc.once('exit', code => { clearTimeout(timer); console.log(`[arena] Dedicated server exited code=${code}`); resolveExit(); });
      try { serverProc.stdin.write('{"op":"shutdown"}\n'); } catch { resolveExit(); }
    });
  }

  if (bridgeProc && bridgeProc.exitCode === null) {
    bridgeProc.kill('SIGINT');
    await sleep(500);
  }
  console.log('[arena] Clean shutdown complete.');
  process.exit(0);
}

process.on('SIGINT', () => { void cleanup(); });
process.on('SIGTERM', () => { void cleanup(); });

async function main() {
  if (!noRestore) {
    if (!existsSync(checkpoint)) throw new Error(`Missing immutable checkpoint: ${checkpoint}`);
    if (runningServers()) throw new Error('A dedicated server is already running! Stop it before restoring the checkpoint.');
    console.log('[arena] Restoring Day 9.74 checkpoint -> .local/guardian-fight-01/dst-dev ...');
    await rm(liveSave, { recursive: true, force: true });
    await cp(checkpoint, liveSave, { recursive: true });
  }

  if (!(await bridgeHealthy())) {
    console.log('[arena] Starting local MCP bridge on 127.0.0.1:8766 ...');
    bridgeProc = spawn(process.execPath, ['src/server.mjs'], { cwd: root, stdio: ['ignore', 'pipe', 'pipe'] });
    for (let i = 0; i < 40 && !(await bridgeHealthy()); i++) await sleep(250);
    if (!(await bridgeHealthy())) throw new Error('MCP bridge failed to start on 127.0.0.1:8766');
  }

  console.log('[arena] Starting isolated Master + Caves dedicated server...');
  serverProc = spawn(process.execPath, ['scripts/server-start.mjs'], {
    cwd: root,
    env: { ...process.env, DST_STORAGE_ROOT: storageRoot },
    stdio: ['pipe', 'pipe', 'pipe'],
  });

  await new Promise((resolveReady, rejectReady) => {
    const timer = setTimeout(() => rejectReady(new Error('Dedicated server startup timed out')), 90000);
    let buf = '';
    serverProc.stdout.on('data', chunk => {
      const text = chunk.toString();
      buf += text;
      if (buf.includes('DST cave cluster ready')) { clearTimeout(timer); resolveReady(); }
    });
    serverProc.stderr.on('data', chunk => process.stderr.write(`[server] ${chunk}`));
    serverProc.once('exit', code => { clearTimeout(timer); rejectReady(new Error(`Server exited early with code=${code}`)); });
  });
  console.log('[arena] Dedicated server ready!');

  const obs0 = await callMcp('dst_observe');
  if (!obs0.connected) {
    console.log('[arena] Launching Steam DST client (Lag Compensation OFF)...');
    if (process.platform === 'win32') {
      spawn('powershell.exe', ['-NoProfile', '-Command', 'Start-Process "steam://rungameid/322330"'], { stdio: 'ignore' });
    }
    for (let i = 0; i < 120; i++) {
      await sleep(1000);
      const o = await callMcp('dst_observe');
      if (o.connected) break;
    }
  }
  const obsConn = await callMcp('dst_observe');
  if (!obsConn.connected) throw new Error('DST client did not connect to MCP bridge.');
  console.log(`[arena] Connected! Adapter=${obsConn.observation?.adapter?.version} lifecycle=${obsConn.lifecycle}`);

  await callMcp('dst_demo_record', { active: true, run_id: runId, source: 'human', hz });
  console.log(`[arena] Passive ${hz} Hz human recorder ARMED -> ${demoFile}`);

  if (!noObs) {
    try {
      await withRecorder(call => call('StartRecord'));
      obsStarted = true;
      console.log('[arena] OBS recording started.');
    } catch (e) {
      console.log(`[arena] OBS not started (${e.message}); continuing without OBS.`);
    }
  }

  if (!manualJoin && obsConn.lifecycle === 'frontend') {
    console.log('[arena] Auto-joining local checkpoint server (127.0.0.1:10999)...');
    try {
      await callMcp('dst_join', { host: '127.0.0.1', port: 10999 });
    } catch (e) {
      console.log(`[arena] Auto-join skipped (${e.message}); dismiss any DST popup or join 127.0.0.1:10999 manually — recording stays armed!`);
    }
  }

  console.log('[arena] ================================================================');
  console.log('[arena] YOU HAVE 100% MANUAL CONTROL (bot is DISARMED / PASSIVE ONLY).');
  console.log('[arena] Play normally, defeat the Ancient Guardian, and loot the chest!');
  console.log('[arena] Press Ctrl+C here when finished to flush, save, and shut down.');
  console.log('[arena] ================================================================');

  const startedAt = Date.now();
  let agKilledAnnounced = false;
  let deathAnnounced = false;
  while (!shuttingDown) {
    await sleep(5000);
    const [o, st] = await Promise.all([callMcp('dst_observe').catch(() => null), demoStatus()]);
    const p = o?.observation?.player;
    const ag = o?.observation?.mobs?.find(m => m.prefab === 'minotaur')
      ?? o?.observation?.threats?.find(m => m.prefab === 'minotaur');
    const rs = st?.active_stats;
    const elapsed = Math.round((Date.now() - startedAt) / 1000);
    const mm = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const ss = String(elapsed % 60).padStart(2, '0');
    if ((o?.lifecycle === 'in_game' || o?.lifecycle === 'ghost') && p) {
      console.log(`[arena ${mm}:${ss}] HP=${Math.round(p.health?.current ?? 0)} San=${Math.round(p.sanity?.current ?? 0)} AG=${ag ? (ag.dead ? 'DEAD' : `dist=${Math.hypot(ag.x - p.x, ag.z - p.z).toFixed(1)}`) : 'out_of_view'} | frames=${rs?.frames ?? 0} rpcs=${rs?.rpcs ?? 0}`);
      if (ag?.dead && !agKilledAnnounced) { agKilledAnnounced = true; console.log('[arena] >>> ANCIENT GUARDIAN DEFEATED! Loot the horn/key/chest, then press Ctrl+C when done! <<<'); }
      if ((o?.lifecycle === 'ghost' || (p.health?.current ?? 1) <= 0) && !deathAnnounced) { deathAnnounced = true; console.log('[arena] >>> Wilson died — press Ctrl+C to save trace & exit (or restart for another try). <<<'); }
    } else {
      console.log(`[arena ${mm}:${ss}] lifecycle=${o?.lifecycle ?? 'disconnected'} | frames=${rs?.frames ?? 0} rpcs=${rs?.rpcs ?? 0}`);
    }
  }
}

main().catch(async err => {
  console.error('[arena] Fatal:', err.message);
  await cleanup();
});
