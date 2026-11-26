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
await mkdir(runtime, { recursive: true, mode: 0o700 });
const navigationStore = await NavigationStore.open(`${runtime}/navigation.json`, { onError(error) {
  console.error(`Map memory write failed; stopping bridge: ${error.message}`);
  process.exit(1);
} });
let logQueue = Promise.resolve();
let traceFailed = false;
const bridge = new GameBridge({ runtimeBuild, navigationStore, trace(entry) {
  logQueue = logQueue.then(() => appendFile(`${runtime}/trace.jsonl`, JSON.stringify({ at: new Date().toISOString(), ...entry }) + '\n', { mode: 0o600 }));
  logQueue.catch(error => {
    if (!traceFailed) {
      traceFailed = true;
      console.error(`Trace write failed; stopping bridge: ${error.message}`);
      process.exit(1);
    }
  });
} });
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
app.get('/health', (_req, res) => res.json({ ok: true, connected: bridge.snapshot().connected }));
const snapshot = periodicSnapshots(bridge, { onError(error) {
  console.error(`DST periodic snapshot: ${error.message}`);
} });
const snapshotTimer = setInterval(snapshot, 5000).unref();
const listener = app.listen(port, '127.0.0.1', () => console.log(`DST MCP ready at http://127.0.0.1:${port}/mcp`));
listener.on('error', error => { console.error(error.message); process.exitCode = 1; });
let shuttingDown = false;
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => {
  if (shuttingDown) return;
  shuttingDown = true;
  clearInterval(snapshotTimer);
  listener.close(async () => {
    try {
      await Promise.all([logQueue, navigationStore.close()]);
      process.exit(0);
    } catch (error) {
      console.error(`Bridge shutdown failed: ${error.message}`);
      process.exit(1);
    }
  });
});
