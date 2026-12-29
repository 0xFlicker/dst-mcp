import { randomUUID } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { ErrorCode, McpError } from '@modelcontextprotocol/sdk/types.js';
import { expeditionStock } from './expedition-stock.mjs';
import { archiveSaveState } from './server-controller.mjs';

export const DEFAULT_DAY_CAP = 15;

const CHEST_LOOT_PREFABS = [
  'yellowstaff', 'ruinshat', 'armorruins', 'yellowamulet', 'ruins_bat',
  'orangestaff', 'orangeamulet', 'greenstaff', 'atrium_key',
  'support_pillar_scaffold_blueprint', 'chesspiece_minotaur_sketch',
  'thulecite', 'thulecite_pieces', 'greengem', 'yellowgem', 'orangegem',
];

export function parseGuardianMode(args = []) {
  if (!args.length) return null;
  if (args.length === 1) {
    if (args[0] === '--guardian-arrival') return 'arrival';
    if (args[0] === '--guardian-checkpoint') return 'checkpoint';
    if (args[0] === '--guardian-kill') return 'kill';
  }
  throw new Error('Usage: server-start.mjs [--guardian-arrival | --guardian-checkpoint | --guardian-kill]');
}

function ownedWorldMatch(observation, worldIds) {
  const id = observation?.world?.id;
  if (!id) return false;
  if (typeof worldIds === 'string') return id === worldIds;
  return Boolean(worldIds && (id === worldIds.Master || id === worldIds.Caves));
}

function stockCount(observation, prefab) {
  const inv = observation?.inventory;
  return (inv?.counts?.[prefab] ?? 0) + (inv?.beard?.counts?.[prefab] ?? 0);
}

export function verifiedGuardian(state, worldId) {
  const observation = state.observation;
  if (!state.connected || !state.session || state.lifecycle !== 'in_game'
    || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms > 750
    || observation?.observation_failed || observation?.world?.shard !== 'caves'
    || observation.world.id !== worldId || !(observation.player?.health?.current > 0)) return null;
  return observation.mobs?.find(mob => mob.prefab === 'minotaur' && mob.target_id
    && mob.dead === false && mob.guardian_approach === true) ?? null;
}

export function verifiedDeath(state, worldIds) {
  const observation = state?.observation;
  if (!state?.connected || !state.session
    || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms > 750
    || observation?.observation_failed || !ownedWorldMatch(observation, worldIds)) return false;
  return state.lifecycle === 'ghost' || observation.player?.health?.current === 0;
}

export function verifiedDayCapExceeded(state, worldIds, dayCap = DEFAULT_DAY_CAP) {
  const observation = state?.observation;
  if (!state?.connected || !state.session || state.lifecycle !== 'in_game'
    || !Number.isFinite(state.age_ms) || state.age_ms < 0 || state.age_ms > 750
    || observation?.observation_failed || !ownedWorldMatch(observation, worldIds)) return false;
  return Number.isFinite(observation.world?.day) && observation.world.day >= dayCap;
}

function snapshotChestLoot(observation) {
  return Object.fromEntries(CHEST_LOOT_PREFABS.map(p => [p, stockCount(observation, p)]));
}

async function stopAndShutdown(server, call, state, prefix) {
  let stopResult = null;
  let stopId = randomUUID().slice(0, 8);
  if (state?.session) {
    try {
      const stop = await call('dst_stop', { expected_session: state.session });
      if (stop?.id) {
        stopId = stop.id;
        const receipt = call('dst_action_status', { id: stop.id, wait_ms: 1500 })
          .catch(error => ({ error: error.message }));
        await Promise.race([receipt, delay(300, null, { ref: false })]);
        const result = await server.request({ op: 'shutdown', id: `${prefix}-${stopId}` });
        const acknowledgment = await receipt;
        return { stop: acknowledgment.action ?? acknowledgment, result };
      }
    } catch (error) {
      stopResult = { error: error.message };
    }
  }
  const result = await server.request({ op: 'shutdown', id: `${prefix}-${stopId}` });
  return { stop: stopResult, result };
}

// The launcher owns the actual shard processes and supplies their native world
// identity. Neither a map marker nor a world ID supplied by the actor can arm it.
export async function watchGuardianArrival(server, {
  call,
  signal,
  mode = 'arrival',
  dayCap = DEFAULT_DAY_CAP,
  archiveOnFailure = true,
  onArrival,
  onCheckpoint,
  onReadTimeout = () => {},
}) {
  if (!['arrival', 'checkpoint', 'kill'].includes(mode)) {
    throw new Error(`Unsupported guardian watch mode: ${mode}`);
  }
  if (!server.shards || server.shards.length !== 2) throw new Error('Guardian arrival requires an owned paired cave cluster.');
  const status = await server.request({ op: 'status' });
  const cavesWorldId = status?.Caves?.world_id;
  const masterWorldId = status?.Master?.world_id ?? null;
  if (!cavesWorldId) throw new Error('The owned Caves shard did not report its world identity.');
  const ownedWorlds = { Master: masterWorldId, Caves: cavesWorldId };

  let readTimedOut = false;
  let agCheckpoint = null;
  let agCheckpointAttempted = false;
  let agKilled = false;
  let hornPickedUp = false;
  let chestSeen = false;
  let chestOpened = false;
  let chestLootBaseline = null;
  let chestLootGained = false;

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

    if (state && !signal.aborted && !server.stopping) {
      const guardian = verifiedGuardian(state, cavesWorldId);

      // Original --guardian-arrival behavior: stop and save immediately on sighting.
      if (mode === 'arrival') {
        if (guardian) {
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
          const arrival = {
            session: state.session, observation_seq: state.observation_seq, stock: expeditionStock(state.observation),
            player, world, guardian, equipment: inventory?.equipped, stop: acknowledgment.action ?? acknowledgment, result,
          };
          await onArrival?.(arrival);
          if (!result.saved || !result.shards?.Master?.snapshot || !result.shards?.Caves?.snapshot) {
            throw new Error('The Guardian was sighted but the paired save is unconfirmed.');
          }
          return arrival;
        }
      } else {
        // --guardian-checkpoint / --guardian-kill mode:
        // 1. Archive paired ag_contact checkpoint on first AG sighting and keep running.
        if (guardian && !agCheckpointAttempted) {
          agCheckpointAttempted = true;
          const cpId = `ag-contact-${randomUUID().slice(0, 8)}`;
          agCheckpoint = await server.request({ op: 'checkpoint', id: cpId, label: 'ag_contact' });
          chestLootBaseline = snapshotChestLoot(state.observation);
          await onCheckpoint?.({
            mode,
            milestone: 'ag_contact',
            session: state.session,
            observation_seq: state.observation_seq,
            world: state.observation.world,
            player: state.observation.player,
            guardian,
            stock: expeditionStock(state.observation),
            checkpoint: agCheckpoint,
          });
        }

        const obs = state.observation;
        const freshCaves = state.connected && state.lifecycle === 'in_game'
          && Number.isFinite(state.age_ms) && state.age_ms >= 0 && state.age_ms <= 750
          && !obs?.observation_failed && obs?.world?.shard === 'caves' && obs.world.id === cavesWorldId;

        if (freshCaves) {
          const chest = obs.structures?.find(s => s.prefab === 'minotaurchest');
          const deadBoss = obs.mobs?.some(m => m.prefab === 'minotaur' && m.dead === true);
          const rlReason = obs.rl_policy?.last_receipt?.reason;
          if (deadBoss || chest || rlReason === 'guardian_killed' || rlReason === 'chest_spawned'
            || stockCount(obs, 'minotaurhorn') > 0) {
            agKilled = true;
          }
          if (stockCount(obs, 'minotaurhorn') > 0) hornPickedUp = true;
          if (chest) {
            if (!chestSeen) {
              chestSeen = true;
              chestLootBaseline ??= snapshotChestLoot(obs);
            }
            if (chest.opened === true) chestOpened = true;
          }
          if (chestSeen && chestLootBaseline) {
            for (const prefab of CHEST_LOOT_PREFABS) {
              if (stockCount(obs, prefab) > (chestLootBaseline[prefab] ?? 0)) {
                chestLootGained = true;
                break;
              }
            }
          }
          const lootingInProgress = obs.active_command?.verb === 'loot_container';
          if (agKilled && hornPickedUp && (chestOpened || chestLootGained) && !lootingInProgress) {
            const { stop, result } = await stopAndShutdown(server, call, state, 'guardian-kill');
            const summary = {
              mode,
              outcome: 'completed',
              session: state.session,
              observation_seq: state.observation_seq,
              world: obs.world,
              player: obs.player,
              stock: expeditionStock(obs),
              ag_contact_checkpoint: agCheckpoint,
              ag_killed: true,
              horn_picked_up: true,
              chest_looted: true,
              yellowstaff_obtained: stockCount(obs, 'yellowstaff') > 0,
              stop,
              result,
            };
            await onArrival?.(summary);
            if (!result.saved || !result.shards?.Master?.snapshot || !result.shards?.Caves?.snapshot) {
              throw new Error('Guardian kill completed but the paired save is unconfirmed.');
            }
            return summary;
          }
        }

        // 2. Clean paired shutdown + failure archival on Wilson death.
        if (verifiedDeath(state, ownedWorlds)) {
          const { stop, result } = await stopAndShutdown(server, call, state, 'guardian-death');
          let failedArchivePath = null;
          if (archiveOnFailure && server.clusterPath && server.storageRoot) {
            failedArchivePath = await archiveSaveState(
              server.clusterPath,
              join(server.storageRoot, 'failed-branches', `death-${randomUUID().slice(0, 8)}`),
              { kind: 'expedition-death', mode, world: obs.world, ag_contact_checkpoint: agCheckpoint?.checkpoint_id ?? null },
              { paired: true },
            );
          }
          const summary = {
            mode,
            outcome: 'death',
            session: state.session,
            observation_seq: state.observation_seq,
            world: obs.world,
            player: obs.player,
            stock: expeditionStock(obs),
            ag_contact_checkpoint: agCheckpoint,
            ag_killed: agKilled,
            failed_archive_path: failedArchivePath,
            stop,
            result,
          };
          await onArrival?.(summary);
          return summary;
        }

        // 3. Enforce Day 15 abort cap cleanly with paired save & shutdown.
        if (verifiedDayCapExceeded(state, ownedWorlds, dayCap)) {
          const { stop, result } = await stopAndShutdown(server, call, state, 'guardian-day-cap');
          const summary = {
            mode,
            outcome: 'day_15_cap_abort',
            day_cap: dayCap,
            session: state.session,
            observation_seq: state.observation_seq,
            world: obs.world,
            player: obs.player,
            stock: expeditionStock(obs),
            ag_contact_checkpoint: agCheckpoint,
            ag_killed: agKilled,
            stop,
            result,
          };
          await onArrival?.(summary);
          if (!result.saved || !result.shards?.Master?.snapshot || !result.shards?.Caves?.snapshot) {
            throw new Error('Day cap abort triggered but the paired save is unconfirmed.');
          }
          return summary;
        }
      }
    }

    await delay(125, undefined, { signal }).catch(error => {
      if (error.name !== 'AbortError') throw error;
    });
  }
}

export async function runGuardianArrivalWatch(server, { mode = 'arrival', dayCap = DEFAULT_DAY_CAP } = {}) {
  const client = new Client({ name: 'dst-guardian-arrival', version: '1.0.0' });
  const controller = new AbortController();
  void server.exit.then(() => controller.abort());
  const call = async (name, args = {}) => {
    const callArgs = name === 'dst_observe' && args.raw === undefined ? { ...args, raw: true } : args;
    const { isError, structuredContent } = await client.callTool({ name, arguments: callArgs }, undefined, { timeout: 2000 });
    if (isError || !structuredContent) throw new Error(`${name}: ${structuredContent?.error ?? 'client request failed'}`);
    return structuredContent;
  };
  try {
    await client.connect(new StreamableHTTPClientTransport(new URL('http://127.0.0.1:8766/mcp')));
    return await watchGuardianArrival(server, {
      call,
      signal: controller.signal,
      mode,
      dayCap,
      onReadTimeout(error) { console.error(`Guardian arrival observation timed out; continuing to watch: ${error.message}`); },
      async onCheckpoint(record) {
        const file = join(server.storageRoot, `guardian-checkpoint-${randomUUID()}.json`);
        await writeFile(file, JSON.stringify(record, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
        console.log(JSON.stringify({
          op: 'guardian_checkpoint', mode, milestone: record.milestone,
          checkpoint_id: record.checkpoint?.checkpoint_id, evidence: file,
        }));
      },
      async onArrival(arrival) {
        const prefix = mode === 'arrival' ? 'guardian-arrival' : `guardian-${arrival.outcome ?? mode}`;
        const file = join(server.storageRoot, `${prefix}-${randomUUID()}.json`);
        await writeFile(file, JSON.stringify(arrival, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
        console.log(JSON.stringify({
          op: mode === 'arrival' ? 'guardian_arrival' : 'guardian_run_end',
          mode, outcome: arrival.outcome ?? 'arrival',
          evidence: file, saved: arrival.result?.saved, shards: arrival.result?.shards,
        }));
      },
    });
  } finally {
    await client.close();
  }
}
