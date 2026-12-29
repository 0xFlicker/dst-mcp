import { Expedition, TraceRotator } from './expedition.mjs';
import { Oracle, startMapService } from './oracle.mjs';
import express from 'express';
import { mkdir, appendFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { z } from 'zod';
import { GameBridge } from './bridge.mjs';
import { createMcp } from './tools.mjs';
import { computeRuntimeBuild } from './runtime-build.mjs';
import { NavigationStore } from './navigation-store.mjs';
import { periodicSnapshots } from './snapshots.mjs';

const port = 8766;
const runtimeBuild = await computeRuntimeBuild();
const runtime = fileURLToPath(new URL('../.local/bridge/', import.meta.url));
const demoDir = fileURLToPath(new URL('../.local/human-demos/', import.meta.url));
const expeditionsDir = fileURLToPath(new URL('../.local/expeditions/', import.meta.url));
await mkdir(runtime, { recursive: true, mode: 0o700 });
let demoDirReady = false;
let demoQueue = Promise.resolve();
const demoStats = new Map();
const navigationStore = await NavigationStore.open(`${runtime}/navigation.json`, { onError(error) {
  console.error(`Map memory write failed; stopping bridge: ${error.message}`);
  process.exit(1);
} });
const traceRotator = new TraceRotator({
  bridgeDir: runtime,
  onError(error) {
    console.error(`Trace write failed; stopping bridge: ${error.message}`);
    process.exit(1);
  },
});
let lastExpedition;
const bridge = new GameBridge({
  runtimeBuild,
  navigationStore,
  expeditionsDir,
  onTraceRotate: runId => traceRotator.rotate(runId),
  startExpedition(config, build, now) {
    lastExpedition = new Expedition(demoDir, config, build, now);
    return lastExpedition;
  },
  trace(entry) {
    traceRotator.write(entry);
  },
});
bridge.oracle = new Oracle();
const app = express();
app.disable('x-powered-by');
app.use((req, res, next) => {
  if (![`127.0.0.1:${port}`, `localhost:${port}`].includes(req.headers.host) || req.headers.origin) {
    return res.status(403).json({ error: 'Only local, non-browser clients are allowed.' });
  }
  next();
});
const resultSchema = z.object({
  id: z.string().max(128), status: z.enum(['succeeded', 'failed', 'cancelled']),
  result: z.unknown().optional(), error: z.string().optional(),
});
const exchangeSchema = z.object({
  session: z.string().min(1).max(128), seq: z.number().int().nonnegative(),
  lifecycle: z.string().min(1).max(64), observation: z.record(z.string(), z.unknown()),
  results: z.array(resultSchema).max(200),
});
app.post('/exchange', express.text({ type: '*/*', limit: '256kb' }), (req, res) => {
  try {
    const data = exchangeSchema.parse(JSON.parse(req.body));
    res.json(bridge.exchange(data));
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});

const demoBatchSchema = z.object({
  run_id: z.string().regex(/^[A-Za-z0-9._-]{1,80}$/),
  source: z.enum(['human', 'bot']).default('human'),
  session: z.string().min(1).max(128).optional(),
  frames: z.array(z.record(z.string(), z.unknown())).max(200),
});
app.post('/demo', express.text({ type: '*/*', limit: '512kb' }), async (req, res) => {
  try {
    const batch = demoBatchSchema.parse(JSON.parse(req.body));
    if (batch.frames.length > 0) {
      const recordedAt = new Date().toISOString();
      let rpcCount = 0;
      const lines = batch.frames.map(frame => {
        if (Array.isArray(frame.rpcs)) {
          rpcCount += frame.rpcs.length;
          // Generic RPC arguments can include free text (e.g. chat). Keep typed gameplay fields.
          if (frame.schema === 'expedition') {
            for (const rpc of frame.rpcs) if (rpc) delete rpc.args;
          }
        }
        return JSON.stringify({ recorded_at: recordedAt, run_id: batch.run_id, source: batch.source, session: batch.session ?? null, ...frame });
      }).join('\n') + '\n';
      const cur = demoStats.get(batch.run_id) ?? { run_id: batch.run_id, source: batch.source, frames: 0, rpcs: 0, last_at: null };
      demoStats.set(batch.run_id, cur);
      const written = demoQueue.then(async () => {
        if (!demoDirReady) {
          await mkdir(demoDir, { recursive: true, mode: 0o700 });
          demoDirReady = true;
        }
        await appendFile(`${demoDir}/${batch.run_id}.jsonl`, lines, { mode: 0o600 });
      });
      demoQueue = written.catch(error => {
        cur.error = error.message;
        console.error('Demo write failed:', error.message);
      });
      await written;
      if (lastExpedition?.id === batch.run_id) lastExpedition.committed(batch.session, batch.frames);
      cur.frames += batch.frames.length;
      cur.rpcs += rpcCount;
      cur.last_at = recordedAt;
    }
    res.json({ ok: true, accepted: batch.frames.length });
  } catch (error) {
    res.status(400).json({ error: error.message });
  }
});
app.get('/demo/status', (_req, res) => {
  const activeRun = bridge.demoRecord.run_id;
  res.json({
    demo_record: bridge.demoRecord,
    active_stats: activeRun ? (demoStats.get(activeRun) ?? { run_id: activeRun, source: bridge.demoRecord.source, frames: 0, rpcs: 0, last_at: null }) : null,
    expedition: lastExpedition && { run_id: lastExpedition.id, ...lastExpedition.stats },
    runs: [...demoStats.values()],
  });
});

app.post('/mcp', express.json({ limit: '256kb' }), async (req, res) => {
  const server = createMcp(bridge);
  const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
  res.on('close', () => { void transport.close(); void server.close(); });
  try {
    await server.connect(transport);
    await transport.handleRequest(req, res, req.body);
  } catch (error) {
    console.error(`MCP request failed: ${error.message}`);
    if (!res.headersSent) res.status(500).json({ error: 'MCP request failed' });
  }
});
app.get('/mcp', (_req, res) => res.status(405).json({ error: 'This server uses stateless MCP POST requests.' }));
app.delete('/mcp', (_req, res) => res.status(405).json({ error: 'This server has no persistent MCP transport sessions.' }));
app.get('/oracle/status', (_req, res) => {
  const slot = bridge.oracle.slot;
  res.json({ selected: bridge.observation.map_oracle?.selected_target, backend: bridge.observation.map_oracle?.backend, pending: slot?.pending, error: slot?.error, tiles: slot?.tiles });
});
app.get('/health', (_req, res) => res.json({ ok: true, connected: bridge.snapshot().connected, trace_path: traceRotator.filePath }));
const snapshot = periodicSnapshots(bridge, { onError(error) {
  console.error(`DST periodic snapshot: ${error.message}`);
} });
const snapshotTimer = setInterval(snapshot, 5000).unref();
let mapService;
const listener = app.listen(port, '127.0.0.1', async () => {
  console.log(`DST MCP ready at http://127.0.0.1:${port}/mcp`);
  mapService = await startMapService();
});
listener.on('error', error => { console.error(error.message); process.exitCode = 1; });
let shuttingDown = false;
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => {
  if (shuttingDown) return;
  shuttingDown = true;
  clearInterval(snapshotTimer);
  mapService?.kill();
  listener.close(async () => {
    try {
      bridge.decisions.flushPending('bridge_shutdown');
      await Promise.all([traceRotator.close(), bridge.decisions.flush(), demoQueue, lastExpedition?.pending, navigationStore.close()]);
      process.exit(0);
    } catch (error) {
      console.error(`Bridge shutdown failed: ${error.message}`);
      process.exit(1);
    }
  });
});
