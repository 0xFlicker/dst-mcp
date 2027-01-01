#!/usr/bin/env node
/**
 * Zero-dependency deterministic MP4/WebM cinematic replay video exporter.
 *
 * Drives `dst-viewer`'s `/cinematic?export=1` WebGL2 2.5D renderer via raw
 * loopback Chrome DevTools Protocol (CDP) WebSocket (`globalThis.WebSocket`),
 * stepping `window.__dstCine.renderAt(floatTick)` deterministically and piping
 * lossless PNG frames directly into local `ffmpeg`.
 */

import { spawn, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');

const BUILTIN_RIG_PRESETS = new Set([
  'dst_classic',
  'boss_duo_drama',
  'orbit_showcase',
  'low_angle_action',
]);

function printUsage() {
  console.log(`DST Cinematic 2.5D Deterministic Video Exporter

Usage:
  node scripts/export-cinematic.mjs \\
    --replay <path/to/replay.dstreplay> \\
    --out <path/to/out.mp4|out.webm> \\
    [--assets-dir .local/textures] \\
    [--width 1920 --height 1080 --fps 60] \\
    [--start-tick 0 --end-tick 600] \\
    [--rig <preset-or-rig.json>] \\
    [--hud full|clean|hidden] [--minimap on|off] \\
    [--rings on|off] [--damage-numbers on|off] \\
    [--lighting dst|bright] \\
    [--crf <n>] [--viewer-bin <path>] [--chrome-bin <path>] [--ffmpeg-bin <path>] \\
    [--url <http://127.0.0.1:port>] \\
    [--dry-run] [--self-test]

Built-in rig presets:
  dst_classic | boss_duo_drama | orbit_showcase | low_angle_action
`);
}

function parseBoolFlag(val, flagName) {
  const s = String(val ?? '').toLowerCase();
  if (['on', 'true', '1', 'yes'].includes(s)) return true;
  if (['off', 'false', '0', 'no'].includes(s)) return false;
  throw new Error(`Invalid boolean value for ${flagName}: "${val}" (expected on|off)`);
}

export function parseArgs(argv) {
  const opts = {
    replay: null,
    out: null,
    assetsDir: null,
    width: 1920,
    height: 1080,
    fps: 60,
    startTick: null,
    endTick: null,
    rig: null,
    hud: 'clean',
    minimap: false,
    rings: false,
    damageNumbers: true,
    lighting: 'dst',
    crf: null,
    viewerBin: null,
    chromeBin: null,
    ffmpegBin: null,
    url: null,
    dryRun: false,
    selfTest: false,
    help: false,
  };

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${a}`);
      return argv[++i];
    };
    switch (a) {
      case '-h':
      case '--help':
        opts.help = true;
        break;
      case '--replay':
        opts.replay = path.resolve(next());
        break;
      case '--out':
        opts.out = path.resolve(next());
        break;
      case '--assets-dir':
        opts.assetsDir = path.resolve(next());
        break;
      case '--width':
        opts.width = Number.parseInt(next(), 10);
        break;
      case '--height':
        opts.height = Number.parseInt(next(), 10);
        break;
      case '--fps':
        opts.fps = Number.parseFloat(next());
        break;
      case '--start-tick':
        opts.startTick = Number.parseFloat(next());
        break;
      case '--end-tick':
        opts.endTick = Number.parseFloat(next());
        break;
      case '--rig':
        opts.rig = next();
        break;
      case '--hud':
        opts.hud = next().toLowerCase();
        break;
      case '--minimap':
        opts.minimap = parseBoolFlag(next(), '--minimap');
        break;
      case '--rings':
        opts.rings = parseBoolFlag(next(), '--rings');
        break;
      case '--damage-numbers':
        opts.damageNumbers = parseBoolFlag(next(), '--damage-numbers');
        break;
      case '--lighting':
        opts.lighting = next().toLowerCase();
        break;
      case '--crf':
        opts.crf = Number.parseInt(next(), 10);
        break;
      case '--viewer-bin':
        opts.viewerBin = path.resolve(next());
        break;
      case '--chrome-bin':
        opts.chromeBin = next();
        break;
      case '--ffmpeg-bin':
        opts.ffmpegBin = next();
        break;
      case '--url':
        opts.url = next().replace(/\/+$/, '');
        break;
      case '--dry-run':
        opts.dryRun = true;
        break;
      case '--self-test':
        opts.selfTest = true;
        break;
      default:
        throw new Error(`Unknown argument: ${a}`);
    }
  }

  if (!['full', 'clean', 'hidden'].includes(opts.hud)) {
    throw new Error(`Invalid --hud value "${opts.hud}" (expected full|clean|hidden)`);
  }
  if (!['dst', 'bright'].includes(opts.lighting)) {
    throw new Error(`Invalid --lighting value "${opts.lighting}" (expected dst|bright)`);
  }
  if (!Number.isInteger(opts.width) || opts.width < 64 || opts.width > 7680 || opts.width % 2 !== 0) {
    throw new Error(`Invalid --width ${opts.width} (expected even integer in 64..7680)`);
  }
  if (!Number.isInteger(opts.height) || opts.height < 64 || opts.height > 4320 || opts.height % 2 !== 0) {
    throw new Error(`Invalid --height ${opts.height} (expected even integer in 64..4320)`);
  }
  if (!Number.isFinite(opts.fps) || opts.fps <= 0 || opts.fps > 120) {
    throw new Error(`Invalid --fps ${opts.fps} (expected 1..120)`);
  }
  return opts;
}

function commandExists(bin) {
  if (!bin) return false;
  if (bin.includes(path.sep) || bin.includes('/')) {
    return fs.existsSync(bin);
  }
  const res = spawnSync(process.platform === 'win32' ? 'where' : 'which', [bin], {
    stdio: 'ignore',
  });
  return res.status === 0;
}

function resolveChromeBin(explicit) {
  const candidates = [
    explicit,
    process.env.CHROME_BIN,
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    'google-chrome',
    'google-chrome-stable',
    'chromium',
    'chromium-browser',
  ].filter(Boolean);
  for (const c of candidates) {
    if (commandExists(c)) return c;
  }
  return null;
}

function resolveFfmpegBin(explicit) {
  const candidates = [explicit, process.env.FFMPEG_BIN, 'ffmpeg'].filter(Boolean);
  for (const c of candidates) {
    if (commandExists(c)) return c;
  }
  return null;
}

function resolveViewerBin(explicit) {
  const candidates = [
    explicit,
    path.join(REPO_ROOT, 'sim/dst-rust-sim/target/release/dst-viewer'),
    path.join(REPO_ROOT, 'sim/dst-rust-sim/target/debug/dst-viewer'),
  ].filter(Boolean);
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  return null;
}

function resolveRig(rigArg) {
  if (!rigArg) return null;
  if (BUILTIN_RIG_PRESETS.has(rigArg)) {
    return { kind: 'preset', value: rigArg };
  }
  const fullPath = path.resolve(rigArg);
  if (!fs.existsSync(fullPath)) {
    throw new Error(`Rig preset or JSON file not found: "${rigArg}"`);
  }
  const raw = fs.readFileSync(fullPath, 'utf8');
  const parsed = JSON.parse(raw);
  if (!parsed || typeof parsed !== 'object') {
    throw new Error(`Rig JSON must be an object: ${fullPath}`);
  }
  return { kind: 'json', value: parsed, path: fullPath };
}

function getFreePort() {
  return new Promise((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((err) => (err ? reject(err) : resolve(port)));
    });
  });
}

function sleep(ms, signal) {
  if (signal?.aborted) return Promise.reject(abortError(signal));
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(abortError(signal));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function abortError(signal) {
  if (signal?.reason instanceof Error) return signal.reason;
  return new Error(signal?.reason ? String(signal.reason) : 'Operation aborted');
}

function raceWithAbort(promise, signal) {
  if (!signal) return promise;
  if (signal.aborted) {
    promise.catch(() => {});
    return Promise.reject(abortError(signal));
  }
  return new Promise((resolve, reject) => {
    const onAbort = () => reject(abortError(signal));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (v) => { signal.removeEventListener('abort', onAbort); resolve(v); },
      (e) => { signal.removeEventListener('abort', onAbort); reject(e); },
    );
  });
}

async function terminateProcess(proc, label) {
  const isDone = () => !proc || proc.exitCode !== null || proc.signalCode !== null;
  if (isDone()) return;
  try {
    proc.kill('SIGTERM');
  } catch (_) {
    return;
  }
  const deadline = Date.now() + 2500;
  while (!isDone() && Date.now() < deadline) {
    await sleep(40);
  }
  if (!isDone()) {
    try {
      proc.kill('SIGKILL');
    } catch (_) {}
    const killDeadline = Date.now() + 500;
    while (!isDone() && Date.now() < killDeadline) {
      await sleep(25);
    }
    if (label) {
      console.error(`[export] forced kill on ${label}`);
    }
  }
}

export async function startViewerServer(viewerBin, replayPath, assetsDir, { onSpawn, signal } = {}) {
  if (signal?.aborted) throw abortError(signal);
  const args = ['serve', '--replay', replayPath, '--port', '0'];
  if (assetsDir && fs.existsSync(assetsDir)) {
    args.push('--assets-dir', assetsDir);
  }
  const proc = spawn(viewerBin, args, { stdio: ['ignore', 'pipe', 'pipe'] });
  // Attach immediate error listener so spawn failures never throw uncaught 'error' events.
  let spawnErr = null;
  const onImmediateErr = (err) => { spawnErr = err; };
  proc.on('error', onImmediateErr);
  if (typeof onSpawn === 'function') onSpawn(proc);

  let stderrBuf = '';
  try {
    const baseUrl = await new Promise((resolve, reject) => {
      if (spawnErr) {
        reject(spawnErr);
        return;
      }
      if (signal?.aborted) {
        reject(abortError(signal));
        return;
      }
      const cleanup = () => {
        clearTimeout(timer);
        proc.stderr?.off('data', onChunk);
        proc.stdout?.off('data', onChunk);
        proc.off('exit', onExit);
        proc.off('error', onErr);
        signal?.removeEventListener('abort', onAbort);
      };
      const onAbort = () => {
        cleanup();
        reject(abortError(signal));
      };
      const timer = setTimeout(() => {
        cleanup();
        reject(new Error(`Timed out waiting for dst-viewer startup.\nstderr:\n${stderrBuf}`));
      }, 15_000);
      const onChunk = (chunk) => {
        stderrBuf += chunk.toString('utf8');
        const m = stderrBuf.match(/http:\/\/127\.0\.0\.1:(\d+)/);
        if (m) {
          cleanup();
          resolve(`http://127.0.0.1:${m[1]}`);
        }
      };
      const onExit = (code) => {
        cleanup();
        reject(new Error(`dst-viewer exited prematurely (code=${code}).\n${stderrBuf}`));
      };
      const onErr = (err) => {
        cleanup();
        reject(err);
      };
      proc.stderr.on('data', onChunk);
      proc.stdout.on('data', onChunk);
      proc.once('exit', onExit);
      proc.once('error', onErr);
      signal?.addEventListener('abort', onAbort, { once: true });
    });

    // Verify loopback endpoint responds (abort-aware)
    const metaResp = await fetch(`${baseUrl}/api/meta`, { signal });
    if (!metaResp.ok) {
      throw new Error(`dst-viewer /api/meta returned HTTP ${metaResp.status}`);
    }
    return { proc, baseUrl };
  } catch (err) {
    await terminateProcess(proc, 'dst-viewer');
    throw err;
  }
}

async function waitForChromeWsUrl(cdpPort, chromeProc, chromeErrPromise, getChromeStderr, signal) {
  const deadline = Date.now() + 15_000;
  let lastErr = '';
  while (Date.now() < deadline) {
    if (signal?.aborted) throw abortError(signal);
    if (chromeProc.exitCode !== null || chromeProc.signalCode !== null) {
      const tail = typeof getChromeStderr === 'function' ? getChromeStderr() : '';
      throw new Error(
        `Headless Chrome exited prematurely (code=${chromeProc.exitCode}, sig=${chromeProc.signalCode})${tail ? `\nstderr:\n${tail}` : ''}`,
      );
    }
    try {
      const resp = await raceWithAbort(
        Promise.race([
          fetch(`http://127.0.0.1:${cdpPort}/json/list`, { signal }),
          chromeErrPromise,
        ]),
        signal,
      );
      if (resp && resp.ok) {
        const targets = await resp.json();
        const page = targets.find((t) => t.type === 'page' && t.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }
    } catch (e) {
      if (signal?.aborted) throw abortError(signal);
      if (e?.code === 'ENOENT' || e?.code === 'EACCES') throw e;
      lastErr = e.message;
    }
    await sleep(120, signal);
  }
  const tail = typeof getChromeStderr === 'function' ? getChromeStderr() : '';
  throw new Error(
    `Timed out connecting to Chrome CDP on port ${cdpPort}: ${lastErr}${tail ? `\nstderr:\n${tail}` : ''}`,
  );
}

class CdpClient {
  constructor(ws) {
    this.ws = ws;
    this.nextId = 1;
    this.pending = new Map();
    this.events = new Map(); // method -> Set<{ handler, reject, timer, signal, onAbort }>
    this.closed = false;

    const failAll = (reason) => {
      if (this.closed) return;
      this.closed = true;
      const err = new Error(reason);
      for (const { reject, timer, signal, onAbort } of this.pending.values()) {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        reject(err);
      }
      this.pending.clear();
      for (const set of this.events.values()) {
        for (const entry of set) {
          clearTimeout(entry.timer);
          entry.signal?.removeEventListener('abort', entry.onAbort);
          entry.reject(err);
        }
        set.clear();
      }
      this.events.clear();
    };

    ws.addEventListener('message', (ev) => {
      let msg;
      try {
        msg = JSON.parse(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString('utf8'));
      } catch (_) {
        return;
      }
      if (msg.id != null && this.pending.has(msg.id)) {
        const { resolve, reject, timer, signal, onAbort } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        if (msg.error) {
          reject(new Error(`CDP ${msg.error.code}: ${msg.error.message}`));
        } else {
          resolve(msg.result);
        }
      } else if (msg.method && this.events.has(msg.method)) {
        const listeners = [...this.events.get(msg.method)];
        for (const entry of listeners) entry.handler(msg.params);
      }
    });

    ws.addEventListener('close', () => failAll('CDP WebSocket closed unexpectedly'));
    ws.addEventListener('error', (err) => failAll(`CDP WebSocket error: ${err?.message || 'socket error'}`));
  }

  static connect(wsUrl, signal) {
    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(abortError(signal));
        return;
      }
      if (typeof WebSocket !== 'function') {
        reject(new Error('Node global WebSocket is unavailable (requires Node >= 22)'));
        return;
      }
      const ws = new WebSocket(wsUrl);
      const cleanup = () => {
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
      };
      const onAbort = () => {
        cleanup();
        try { ws.close(); } catch (_) {}
        reject(abortError(signal));
      };
      const timer = setTimeout(() => {
        cleanup();
        try { ws.close(); } catch (_) {}
        reject(new Error('CDP WebSocket open timeout'));
      }, 10_000);
      signal?.addEventListener('abort', onAbort, { once: true });
      ws.addEventListener('open', () => {
        cleanup();
        resolve(new CdpClient(ws));
      }, { once: true });
      ws.addEventListener('error', (err) => {
        cleanup();
        reject(new Error(`CDP WebSocket error: ${err?.message || 'connection failed'}`));
      }, { once: true });
    });
  }

  send(method, params = {}, timeoutMs = 30_000, signal = null) {
    if (this.closed) return Promise.reject(new Error(`CDP WebSocket already closed (${method})`));
    if (signal?.aborted) return Promise.reject(abortError(signal));
    return new Promise((resolve, reject) => {
      const id = this.nextId++;
      const onAbort = () => {
        this.pending.delete(id);
        clearTimeout(timer);
        reject(abortError(signal));
      };
      const timer = setTimeout(() => {
        this.pending.delete(id);
        signal?.removeEventListener('abort', onAbort);
        reject(new Error(`CDP timeout on ${method}`));
      }, timeoutMs);
      signal?.addEventListener('abort', onAbort, { once: true });
      this.pending.set(id, { resolve, reject, timer, signal, onAbort });
      try {
        this.ws.send(JSON.stringify({ id, method, params }));
      } catch (err) {
        this.pending.delete(id);
        clearTimeout(timer);
        signal?.removeEventListener('abort', onAbort);
        reject(err);
      }
    });
  }

  onceEvent(method, timeoutMs = 20_000, signal = null) {
    if (this.closed) return Promise.reject(new Error(`CDP WebSocket already closed waiting for ${method}`));
    if (signal?.aborted) return Promise.reject(abortError(signal));
    return new Promise((resolve, reject) => {
      const entry = { handler: null, reject, timer: null, signal, onAbort: null };
      const remove = () => {
        clearTimeout(entry.timer);
        signal?.removeEventListener('abort', entry.onAbort);
        this.events.get(method)?.delete(entry);
      };
      entry.onAbort = () => {
        remove();
        reject(abortError(signal));
      };
      entry.timer = setTimeout(() => {
        remove();
        reject(new Error(`CDP event timeout waiting for ${method}`));
      }, timeoutMs);
      entry.handler = (params) => {
        remove();
        resolve(params);
      };
      signal?.addEventListener('abort', entry.onAbort, { once: true });
      if (!this.events.has(method)) this.events.set(method, new Set());
      this.events.get(method).add(entry);
    });
  }

  async evalJson(expression, awaitPromise = true, signal = null) {
    const res = await this.send('Runtime.evaluate', {
      expression,
      awaitPromise,
      returnByValue: true,
    }, 30_000, signal);
    if (res.exceptionDetails) {
      const desc = res.exceptionDetails.exception?.description || res.exceptionDetails.text || 'JS exception';
      throw new Error(`Page evaluation error: ${desc}`);
    }
    return res.result?.value;
  }

  close() {
    try {
      this.ws.close();
    } catch (_) {}
  }
}

function buildFfmpegArgs(outPath, fps, crfOverride) {
  const ext = path.extname(outPath).toLowerCase();
  const base = [
    '-y',
    '-loglevel', 'error',
    '-f', 'image2pipe',
    '-vcodec', 'png',
    '-framerate', String(fps),
    '-i', '-',
  ];
  if (ext === '.webm') {
    const crf = crfOverride ?? 28;
    return [
      ...base,
      '-c:v', 'libvpx-vp9',
      '-crf', String(crf),
      '-b:v', '0',
      '-pix_fmt', 'yuv420p',
      '-row-mt', '1',
      outPath,
    ];
  }
  const crf = crfOverride ?? 17;
  return [
    ...base,
    '-c:v', 'libx264',
    '-preset', 'medium',
    '-crf', String(crf),
    '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart',
    outPath,
  ];
}

async function writeChunk(stream, buf, signal) {
  if (signal?.aborted) throw abortError(signal);
  if (stream.write(buf)) return;
  await new Promise((resolve, reject) => {
    const cleanup = () => {
      stream.off('drain', onDrain);
      stream.off('error', onErr);
      stream.off('close', onClose);
      signal?.removeEventListener('abort', onAbort);
    };
    const onDrain = () => { cleanup(); resolve(); };
    const onErr = (err) => { cleanup(); reject(err); };
    const onClose = () => { cleanup(); reject(new Error('ffmpeg stdin closed while writing frame')); };
    const onAbort = () => { cleanup(); reject(abortError(signal)); };
    stream.once('drain', onDrain);
    stream.once('error', onErr);
    stream.once('close', onClose);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

async function runSelfTest(opts) {
  const chrome = resolveChromeBin(opts.chromeBin);
  const ffmpeg = resolveFfmpegBin(opts.ffmpegBin);
  const viewer = resolveViewerBin(opts.viewerBin);
  const freePort = await getFreePort();
  const hasWs = typeof WebSocket === 'function';
  const result = {
    nodeVersion: process.version,
    globalWebSocket: hasWs,
    freeLoopbackPort: freePort,
    chromeBin: chrome,
    ffmpegBin: ffmpeg,
    viewerBin: viewer,
    defaultAssetsDir: fs.existsSync(path.join(REPO_ROOT, '.local/textures'))
      ? path.join(REPO_ROOT, '.local/textures')
      : null,
    builtinRigPresets: [...BUILTIN_RIG_PRESETS],
    ok: Boolean(hasWs && freePort > 0 && chrome && ffmpeg),
  };
  console.log(JSON.stringify(result, null, 2));
  if (!result.ok) {
    process.exitCode = 1;
  }
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help) {
    printUsage();
    return;
  }
  if (opts.selfTest) {
    await runSelfTest(opts);
    return;
  }

  if (!opts.url && !opts.replay) {
    throw new Error('Either --replay <file.dstreplay> or --url <http://127.0.0.1:port> is required');
  }
  if (!opts.out) {
    throw new Error('--out <output.mp4|output.webm> is required');
  }
  if (opts.replay && !fs.existsSync(opts.replay)) {
    throw new Error(`Replay file not found: ${opts.replay}`);
  }

  const assetsDir = opts.assetsDir ?? (
    fs.existsSync(path.join(REPO_ROOT, '.local/textures'))
      ? path.join(REPO_ROOT, '.local/textures')
      : null
  );
  const chromeBin = resolveChromeBin(opts.chromeBin);
  const ffmpegBin = resolveFfmpegBin(opts.ffmpegBin);
  const viewerBin = opts.url ? null : resolveViewerBin(opts.viewerBin);
  const rigSpec = resolveRig(opts.rig);

  if (!chromeBin) throw new Error('Chrome/Chromium binary not found (set --chrome-bin or CHROME_BIN)');
  if (!ffmpegBin) throw new Error('ffmpeg binary not found on PATH (set --ffmpeg-bin or FFMPEG_BIN)');
  if (!opts.url && !viewerBin) {
    throw new Error('dst-viewer binary not found (build with cargo build --release -p dst-viewer or pass --viewer-bin)');
  }

  const plan = {
    replay: opts.replay,
    url: opts.url,
    out: opts.out,
    assetsDir,
    width: opts.width,
    height: opts.height,
    fps: opts.fps,
    startTick: opts.startTick,
    endTick: opts.endTick,
    hud: opts.hud,
    minimap: opts.minimap,
    rings: opts.rings,
    damageNumbers: opts.damageNumbers,
    lighting: opts.lighting,
    rig: rigSpec?.kind === 'preset' ? rigSpec.value : rigSpec?.path ?? null,
    viewerBin,
    chromeBin,
    ffmpegBin,
    ffmpegArgs: buildFfmpegArgs(opts.out, opts.fps, opts.crf),
  };

  if (opts.dryRun) {
    console.log(JSON.stringify(plan, null, 2));
    return;
  }

  let viewerProc = null;
  let chromeProc = null;
  let ffmpegProc = null;
  let cdp = null;
  let chromeProfileDir = null;
  const abortCtrl = new AbortController();
  const { signal } = abortCtrl;

  const onSignal = (sig) => {
    console.error(`\n[export] received ${sig}, cancelling immediately and cleaning up...`);
    abortCtrl.abort(new Error(`Export interrupted by ${sig}`));
  };
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);

  try {
    fs.mkdirSync(path.dirname(opts.out), { recursive: true });

    // 1. Start or connect to dst-viewer (register child immediately upon spawn)
    let baseUrl = opts.url;
    if (!baseUrl) {
      const started = await startViewerServer(viewerBin, opts.replay, assetsDir, {
        onSpawn: (p) => { viewerProc = p; },
        signal,
      });
      viewerProc = started.proc;
      baseUrl = started.baseUrl;
      console.error(`[export] dst-viewer listening at ${baseUrl}`);
    }

    // 2. Launch headless Chrome on a fresh loopback CDP port (immediate 'error' handler)
    const cdpPort = await getFreePort();
    chromeProfileDir = fs.mkdtempSync(path.join(os.tmpdir(), 'dst-cine-chrome-'));
    const chromeArgs = [
      '--headless=new',
      `--remote-debugging-port=${cdpPort}`,
      '--remote-debugging-address=127.0.0.1',
      `--user-data-dir=${chromeProfileDir}`,
      `--window-size=${opts.width},${opts.height}`,
      '--force-device-scale-factor=1',
      '--enable-webgl',
      '--use-gl=angle',
      '--ignore-gpu-blocklist',
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-dev-shm-usage',
      '--mute-audio',
      'about:blank',
    ];
    chromeProc = spawn(chromeBin, chromeArgs, { stdio: ['ignore', 'ignore', 'pipe'] });
    const MAX_CHROME_STDERR_BYTES = 16 * 1024;
    let chromeStderrBuf = '';
    chromeProc.stderr?.on('data', (chunk) => {
      chromeStderrBuf += chunk.toString('utf8');
      if (chromeStderrBuf.length > MAX_CHROME_STDERR_BYTES) {
        chromeStderrBuf = chromeStderrBuf.slice(-MAX_CHROME_STDERR_BYTES);
      }
    });
    const chromeErrPromise = new Promise((_, reject) => {
      chromeProc.once('error', (err) => reject(new Error(`Chrome spawn error: ${err.message}`)));
    });
    chromeErrPromise.catch(() => {});

    const wsUrl = await waitForChromeWsUrl(cdpPort, chromeProc, chromeErrPromise, () => chromeStderrBuf, signal);
    cdp = await CdpClient.connect(wsUrl, signal);

    await cdp.send('Page.enable', {}, 30_000, signal);
    await cdp.send('Runtime.enable', {}, 30_000, signal);
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: opts.width,
      height: opts.height,
      deviceScaleFactor: 1,
      mobile: false,
    }, 30_000, signal);

    const loadDone = cdp.onceEvent('Page.loadEventFired', 25_000, signal);
    // Observe loadDone eagerly so a failing Page.navigate never strands an unhandled rejection.
    loadDone.catch(() => {});
    await Promise.all([
      cdp.send('Page.navigate', { url: `${baseUrl}/cinematic?export=1&lighting=${encodeURIComponent(opts.lighting)}` }, 30_000, signal),
      loadDone,
    ]);

    // 3. Wait for cinematic viewer ready + configure HUD and camera rig
    const initState = await cdp.evalJson(
      `window.__dstCine ? window.__dstCine.ready.then(() => window.__dstCine.getState()) : Promise.reject(new Error('window.__dstCine missing (is /cinematic mounted?)'))`,
      true,
      signal,
    );

    await cdp.evalJson(
      `(() => {
        window.__dstCine.setHud(${JSON.stringify({
          mode: opts.hud,
          minimap: opts.minimap,
          tacticalRings: opts.rings,
          damageNumbers: opts.damageNumbers,
        })});
        window.__dstCine.setLighting?.(${JSON.stringify(opts.lighting)});
        return true;
      })()`,
      true,
      signal,
    );

    if (rigSpec) {
      const argLiteral = JSON.stringify(rigSpec.value);
      await cdp.evalJson(`(() => { window.__dstCine.loadRig(${argLiteral}); return true; })()`, true, signal);
    }

    const tickRateHz = initState.tickRateHz || 30;
    const minTick = initState.minTick ?? 0;
    const maxTick = initState.maxTick ?? Math.max(0, (initState.totalTicks || 1) - 1);
    const startTick = opts.startTick != null ? Math.max(minTick, Math.min(maxTick, opts.startTick)) : minTick;
    const endTick = opts.endTick != null ? Math.max(startTick, Math.min(maxTick, opts.endTick)) : maxTick;
    const ticksPerFrame = tickRateHz / opts.fps;
    const totalFrames = Math.max(1, Math.floor((endTick - startTick) / ticksPerFrame) + 1);

    console.error(
      `[export] rendering ${totalFrames} frames (${opts.width}x${opts.height} @ ${opts.fps}fps) ticks [${startTick}..${endTick}] -> ${opts.out}`
    );

    // 4. Spawn ffmpeg PNG-pipe encoder with immediate 'error' + eager exit observation
    const ffArgs = buildFfmpegArgs(opts.out, opts.fps, opts.crf);
    ffmpegProc = spawn(ffmpegBin, ffArgs, { stdio: ['pipe', 'ignore', 'pipe'] });
    let ffErr = '';
    let ffEarlyFailure = null;
    ffmpegProc.stderr.on('data', (d) => { ffErr += d.toString('utf8'); });
    ffmpegProc.stdin.on('error', (err) => {
      if (!ffEarlyFailure) ffEarlyFailure = new Error(`ffmpeg stdin error: ${err.message}`);
    });
    const ffExit = new Promise((resolve, reject) => {
      ffmpegProc.once('error', (err) => {
        const wrapped = new Error(`ffmpeg spawn error: ${err.message}`);
        if (!ffEarlyFailure) ffEarlyFailure = wrapped;
        reject(wrapped);
      });
      ffmpegProc.once('exit', (code, sig) => {
        if (code !== 0 && !ffEarlyFailure) {
          ffEarlyFailure = new Error(`ffmpeg exited early (code=${code}, sig=${sig}):\n${ffErr}`);
        }
        resolve(code);
      });
    });
    // Eagerly observe ffExit so an early spawn failure before await ffExit is never unhandled.
    ffExit.catch(() => {});

    // 5. Deterministic frame capture loop
    const tStart = Date.now();
    for (let i = 0; i < totalFrames; i++) {
      if (signal.aborted) throw abortError(signal);
      if (ffEarlyFailure) throw ffEarlyFailure;
      const ft = Math.min(endTick, startTick + i * ticksPerFrame);
      await cdp.evalJson(`window.__dstCine.renderAt(${ft.toFixed(6)})`, true, signal);
      if (ffEarlyFailure) throw ffEarlyFailure;
      const shot = await cdp.send('Page.captureScreenshot', {
        format: 'png',
        fromSurface: true,
      }, 30_000, signal);
      const pngBuf = Buffer.from(shot.data, 'base64');
      await writeChunk(ffmpegProc.stdin, pngBuf, signal);

      if ((i + 1) % 30 === 0 || i + 1 === totalFrames) {
        const elapsed = Math.max(0.01, (Date.now() - tStart) / 1000);
        const rate = (i + 1) / elapsed;
        const pct = (((i + 1) / totalFrames) * 100).toFixed(1);
        console.error(`[export] frame ${i + 1}/${totalFrames} (${pct}%) tick=${ft.toFixed(1)} · ${rate.toFixed(1)} fps`);
      }
    }

    ffmpegProc.stdin.end();
    const code = await raceWithAbort(ffExit, signal);
    if (code !== 0) {
      throw new Error(`ffmpeg failed with exit code ${code}:\n${ffErr}`);
    }
    const stat = fs.statSync(opts.out);
    console.error(`[export] done -> ${opts.out} (${(stat.size / (1024 * 1024)).toFixed(2)} MiB)`);
  } finally {
    process.off('SIGINT', onSignal);
    process.off('SIGTERM', onSignal);
    if (cdp) cdp.close();
    if (ffmpegProc && ffmpegProc.exitCode === null) {
      try { ffmpegProc.stdin.destroy(); } catch (_) {}
      await terminateProcess(ffmpegProc, 'ffmpeg');
    }
    await terminateProcess(chromeProc, 'chrome');
    await terminateProcess(viewerProc, 'dst-viewer');
    if (chromeProfileDir) {
      try {
        fs.rmSync(chromeProfileDir, { recursive: true, force: true, maxRetries: 5, retryDelay: 100 });
      } catch (_) {}
    }
  }
}

if (path.resolve(process.argv[1] || '') === __filename) {
  main().catch((err) => {
    console.error(`[export] error: ${err.message || err}`);
    process.exit(1);
  });
}
