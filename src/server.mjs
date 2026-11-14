import express from 'express';
import { mkdir, appendFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { StreamableHTTPServerTransport } from '@modelcontextprotocol/sdk/server/streamableHttp.js';
import { z } from 'zod';
import { GameBridge } from './bridge.mjs';

const port = 8766;
const runtime = fileURLToPath(new URL('../.local/bridge/', import.meta.url));
await mkdir(runtime, { recursive: true, mode: 0o700 });
let logQueue = Promise.resolve();
let traceFailed = false;
const bridge = new GameBridge({ trace(entry) {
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

function output(value, isError = false) {
  return { content: [{ type: 'text', text: JSON.stringify(value) }], structuredContent: value, ...(isError ? { isError } : {}) };
}

function createMcp() {
  const server = new McpServer({ name: 'dst-mcp', version: '0.1.0' });
  const register = (name, description, inputSchema, handler) => server.registerTool(name, { description, inputSchema }, async args => {
    try { return output(await handler(args)); }
    catch (error) { return output({ error: error.message }, true); }
  });
  register('dst_observe', 'Read the latest DST client state, nearby harvest targets, inventory, and current action. Check connected and age_ms before acting.', {}, () => bridge.snapshot());
  register('dst_join', 'Join the local development game. Requires DST at the authenticated main menu. Poll dst_action_status until connected.', {
    host: z.enum(['127.0.0.1', 'localhost']).default('127.0.0.1'),
    port: z.number().int().min(1).max(65535).default(10999),
    password: z.string().max(128).optional(),
  }, args => bridge.command('join', args));
  register('dst_select_character', 'Select Wilson when the native character-selection lobby is open. Existing survivors cannot be replaced.', {
    character: z.literal('wilson').default('wilson'),
  }, args => bridge.command('select_character', args));
  register('dst_move_to', 'Walk normally to world coordinates. Does not teleport. Check action status for arrival or obstruction timeout.', {
    x: z.number().finite().min(-10000).max(10000), z: z.number().finite().min(-10000).max(10000),
  }, args => bridge.command('move_to', args));
  register('dst_harvest', 'Walk to and pick one observed sapling, grass tuft, or carrot (or corresponding loose item). Success requires inventory gain.', {
    target_id: z.string().regex(/^\d+$/),
  }, args => bridge.command('harvest', args));
  register('dst_stop', 'Cancel the current action and stop the player.', {}, () => bridge.command('stop', {}));
  register('dst_action_status', 'Read a command result; optionally wait up to 30 seconds for completion. Game actions continue between MCP calls.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0),
  }, async ({ id, wait_ms }) => {
    const deadline = Date.now() + wait_ms;
    let action;
    do {
      action = bridge.action(id);
      if (['succeeded', 'failed', 'cancelled'].includes(action.status) || Date.now() >= deadline) break;
      await new Promise(resolve => setTimeout(resolve, 100));
    } while (true);
    return { action, state: bridge.snapshot() };
  });
  return server;
}

app.post('/mcp', express.json({ limit: '256kb' }), async (req, res) => {
  const server = createMcp();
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
const listener = app.listen(port, '127.0.0.1', () => console.log(`DST MCP ready at http://127.0.0.1:${port}/mcp`));
listener.on('error', error => { console.error(error.message); process.exitCode = 1; });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => listener.close(async () => {
  await logQueue;
  process.exit(0);
}));
