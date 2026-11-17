import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { mkdir, open } from 'node:fs/promises';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';
import { validateOperation } from './server-operations.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function evidence(path, value) {
  const handle = await open(path, 'wx', 0o600);
  try { await handle.writeFile(JSON.stringify(value, null, 2) + '\n'); await handle.sync(); }
  finally { await handle.close(); }
}

export function verifyProgressionRestoration(before, restored, checkpoint) {
  if (!restored.connected || restored.session === before.session) throw new Error('A new connected client world session is required after rollback.');
  if (!['in_game', 'ghost'].includes(restored.lifecycle)) throw new Error('Rollback did not restore the existing survivor; fresh character selection is forbidden.');
  if (!before.observation?.player?.prefab || restored.observation?.player?.prefab !== before.observation.player.prefab) throw new Error('Restored survivor does not match the prior character.');
  if (restored.observation.world?.day !== checkpoint.day || restored.observation.world?.phase !== checkpoint.phase) throw new Error('Client clock differs from the selected native checkpoint.');
  return { session: restored.session, lifecycle: restored.lifecycle, player: restored.observation.player, world: restored.observation.world };
}

// Only the owned native launcher's JSONL interface calls this module. It does
// not expose arbitrary source or an administrative network endpoint.
const operations = new WeakMap();
export function progressionOperation(server, input, options = {}) {
  const request = validateOperation({ ...input, id: input?.id ?? randomUUID() });
  let known = operations.get(server);
  if (!known) { known = new Map(); operations.set(server, known); }
  const fingerprint = JSON.stringify(request), old = known.get(request.id);
  if (old) return old.fingerprint === fingerprint ? old.promise : Promise.reject(new Error('Operation id was reused with different arguments.'));
  const promise = executeProgressionOperation(server, request, options);
  known.set(request.id, { fingerprint, promise });
  return promise;
}

async function executeProgressionOperation(server, request, { client: suppliedClient, timeoutMs = 120_000 } = {}) {
  if (request.op !== 'rollback') return { id: request.id, result: await server.request(request) };
  if (server.trialManifest) throw new Error('Progression restoration is separate from manifested combat trials.');
  const client = suppliedClient ?? new Client({ name: 'dst-progression-rollback', version: '1.0.0' });
  let archive;
  const call = async (name, args = {}) => {
    const value = await client.callTool({ name, arguments: args });
    if (value.isError || value.structuredContent?.error || !value.structuredContent) throw new Error(`${name}: ${value.structuredContent?.error ?? 'client action failed'}`);
    return value.structuredContent;
  };
  const action = async (name, args = {}) => {
    const started = await call(name, args);
    if (!started.id) throw new Error(`${name} returned no action identity.`);
    const until = Date.now() + Math.min(timeoutMs, 90_000);
    while (Date.now() < until) {
      const value = await call('dst_action_status', { id: started.id, wait_ms: 1000 });
      if (terminal.has(value.action?.status)) {
        if (value.action.status !== 'succeeded') throw new Error(`${name}: ${value.action.error ?? value.action.status}`);
        return value;
      }
    }
    throw new Error(`${name} did not complete before the restoration timeout.`);
  };
  try {
    if (!suppliedClient) await client.connect(new StreamableHTTPClientTransport(new URL('http://127.0.0.1:8766/mcp')));
    const available = await server.request({ op: 'snapshots' });
    const checkpoint = available.snapshots.find(item => item.snapshot_id === request.snapshot_id);
    if (available.world_id !== request.world_id || !checkpoint) throw new Error('The selected world and snapshot are no longer available.');
    const before = await call('dst_observe');
    if (!before.connected || !before.session || !['in_game', 'ghost'].includes(before.lifecycle)) throw new Error('Progression rollback needs an observed existing survivor to verify restoration.');
    if (before.active_action || before.active_task || before.active_play || before.observation.local_control?.encounter?.active) await action('dst_stop');
    archive = join(server.storageRoot, 'rollback-evidence', request.id);
    await mkdir(archive, { recursive: true, mode: 0o700 });
    await evidence(join(archive, 'before.json'), { at: new Date().toISOString(), request, checkpoint, client: before });
    // ServerController archives the complete owned save subtree before the
    // fixed template truncates snapshots or invokes the native reset.
    const acknowledgment = await server.request(request);
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const restored = await call('dst_observe');
      if (restored.connected && restored.lifecycle === 'character_select') throw new Error('Rollback reached fresh character selection; refusing to replace the survivor.');
      if (restored.connected && restored.lifecycle === 'frontend') {
        await action('dst_join', { host: '127.0.0.1', port: 10999 });
        continue;
      }
      if (restored.connected && restored.session !== before.session && ['in_game', 'ghost'].includes(restored.lifecycle)) {
        const verified = verifyProgressionRestoration(before, restored, checkpoint);
        const native = await server.request({ op: 'status' });
        if (native.world_id !== request.world_id || native.day !== verified.world.day || native.phase !== verified.world.phase) throw new Error('Restored client and owned native server disagree.');
        const result = { ...acknowledgment, state: 'restored', checkpoint, verified, archive };
        await evidence(join(archive, 'restored.json'), { at: new Date().toISOString(), ...result });
        return { id: request.id, result };
      }
      await sleep(500);
    }
    throw new Error('Native reset was requested, but actual client restoration was not verified within the deadline.');
  } catch (error) {
    if (archive) await evidence(join(archive, 'failure.json'), { at: new Date().toISOString(), request, error: error.message });
    throw error;
  } finally { if (!suppliedClient) await client.close(); }
}
