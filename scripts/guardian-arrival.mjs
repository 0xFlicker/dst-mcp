import { randomUUID } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { ErrorCode, McpError } from '@modelcontextprotocol/sdk/types.js';
import { expeditionStock } from './expedition-stock.mjs';

export function verifiedGuardian(state, worldId) {
  const observation = state.observation;
  if (!state.connected || !state.session || state.lifecycle !== 'in_game'
    || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms > 750
    || observation?.observation_failed || observation?.world?.shard !== 'caves'
    || observation.world.id !== worldId || !(observation.player?.health?.current > 0)) return null;
  return observation.mobs?.find(mob => mob.prefab === 'minotaur' && mob.target_id
    && mob.dead === false && mob.guardian_approach === true) ?? null;
}

// The launcher owns the actual shard processes and supplies their native world
// identity. Neither a map marker nor a world ID supplied by the actor can arm it.
export async function watchGuardianArrival(server, { call, signal, onArrival, onReadTimeout = () => {} }) {
  if (!server.shards || server.shards.length !== 2) throw new Error('Guardian arrival requires an owned paired cave cluster.');
  const { Caves } = await server.request({ op: 'status' });
  if (!Caves?.world_id) throw new Error('The owned Caves shard did not report its world identity.');
  let readTimedOut = false;
  while (!signal.aborted && !server.stopping) {
    let state;
    try {
      state = await call('dst_observe');
      readTimedOut = false;
    } catch (error) {
      if (!(error instanceof McpError) || error.code !== ErrorCode.RequestTimeout) throw error;
      if (!readTimedOut && !signal.aborted && !server.stopping) onReadTimeout(error);
      readTimedOut = true;
    }
    const guardian = state && verifiedGuardian(state, Caves.world_id);
    if (guardian && !signal.aborted && !server.stopping) {
      const stop = await call('dst_stop', { expected_session: state.session });
      if (!stop.id) throw new Error('The native stop request returned no action ID.');
      // One exchange can dispatch a stop and the next can deliver its
      // receipt. Keep listening during shutdown without delaying the save.
      const receipt = call('dst_action_status', { id: stop.id, wait_ms: 1500 })
        .catch(error => ({ error: error.message }));
      await Promise.race([receipt, delay(300, null, { ref: false })]);
      const result = await server.request({ op: 'shutdown', id: `guardian-${stop.id}` });
      const acknowledgment = await receipt;
      const { player, world, inventory } = state.observation;
      const arrival = { session: state.session, observation_seq: state.observation_seq, stock: expeditionStock(state.observation),
        player, world, guardian, equipment: inventory?.equipped, stop: acknowledgment.action ?? acknowledgment, result };
      await onArrival(arrival);
      if (!result.saved || !result.shards?.Master?.snapshot || !result.shards?.Caves?.snapshot) {
        throw new Error('The Guardian was sighted but the paired save is unconfirmed.');
      }
      return arrival;
    }
    await delay(125, undefined, { signal }).catch(error => {
      if (error.name !== 'AbortError') throw error;
    });
  }
}

export async function runGuardianArrivalWatch(server) {
  const client = new Client({ name: 'dst-guardian-arrival', version: '1.0.0' });
  const controller = new AbortController();
  void server.exit.then(() => controller.abort());
  const call = async (name, args = {}) => {
    const { isError, structuredContent } = await client.callTool({ name, arguments: args }, undefined, { timeout: 2000 });
    if (isError || !structuredContent) throw new Error(`${name}: ${structuredContent?.error ?? 'client request failed'}`);
    return structuredContent;
  };
  try {
    await client.connect(new StreamableHTTPClientTransport(new URL('http://127.0.0.1:8766/mcp')));
    return await watchGuardianArrival(server, {
      call,
      signal: controller.signal,
      onReadTimeout(error) { console.error(`Guardian arrival observation timed out; continuing to watch: ${error.message}`); },
      async onArrival(arrival) {
        const file = join(server.storageRoot, `guardian-arrival-${randomUUID()}.json`);
        await writeFile(file, JSON.stringify(arrival, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
        console.log(JSON.stringify({ op: 'guardian_arrival', evidence: file, saved: arrival.result.saved, shards: arrival.result.shards }));
      },
    });
  } finally {
    await client.close();
  }
}
