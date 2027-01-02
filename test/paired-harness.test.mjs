import assert from 'node:assert/strict';
import test from 'node:test';
import { EventEmitter } from 'node:events';
import { PassThrough, Writable } from 'node:stream';
import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import {
  archiveSaveState,
  capturePairedCheckpoint,
  restorePairedCheckpointOnDisk,
  saveHashes,
  ServerController,
  verifyPairedArchive,
} from '../scripts/server-controller.mjs';
import {
  CaveCluster,
  listPairedCheckpoints,
  readProgressionState,
  resolvePairedCheckpoint,
} from '../scripts/server-caves.mjs';
import { progressionOperation, verifyPairedRestoration } from '../scripts/server-progression.mjs';
import { CONTROL_MARKER } from '../scripts/server-operations.mjs';
import {
  parseGuardianMode,
  verifiedDayCapExceeded,
  verifiedDeath,
  watchGuardianArrival,
} from '../scripts/guardian-arrival.mjs';
import { convertTraceToReplay, parseRecordArgs } from '../scripts/record-expedition.mjs';
import { expeditionStock } from '../scripts/expedition-stock.mjs';
import { analyzeTrace, resolveTracePath } from '../scripts/behavior-runner.mjs';

async function createPairedFixture(t) {
  const storageRoot = await mkdtemp(join(tmpdir(), 'dst-paired-'));
  t.after(() => rm(storageRoot, { recursive: true, force: true }));
  const clusterPath = join(storageRoot, 'dst-dev', 'AgentDev');
  await mkdir(join(clusterPath, 'Master', 'save', 'session', 'M01'), { recursive: true });
  await mkdir(join(clusterPath, 'Caves', 'save', 'session', 'C01'), { recursive: true });
  await writeFile(join(clusterPath, 'cluster_token.txt'), 'super-secret-token');
  await writeFile(join(clusterPath, 'Master', 'saveindex'), 'master-index-v1');
  await writeFile(join(clusterPath, 'Master', 'save', 'session', 'M01', '0000000001'), 'master-world-v1');
  await writeFile(join(clusterPath, 'Caves', 'saveindex'), 'caves-index-v1');
  await writeFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'caves-world-v1');
  return { storageRoot, clusterPath };
}

function makeFakePairedCluster(storageRoot, clusterPath, { masterWorldId = 'm-world', cavesWorldId = 'c-world', day = 4 } = {}) {
  const makeShard = (shard, port) => {
    const child = new EventEmitter();
    const writes = [];
    child.pid = shard === 'Master' ? 1001 : 1002;
    child.stdout = new PassThrough();
    child.stderr = new PassThrough();
    child.stdin = new Writable({
      write(chunk, _enc, done) {
        const text = chunk.toString();
        writes.push(text);
        if (text.trim() === 'c_shutdown(true)') {
          setImmediate(async () => {
            const rel = `session/${shard === 'Master' ? 'M01' : 'C01'}/0000000009`;
            const base = join(clusterPath, shard, 'save', rel);
            await mkdir(join(clusterPath, shard, 'save', `session/${shard === 'Master' ? 'M01' : 'C01'}`), { recursive: true });
            await writeFile(base, `${shard}-shutdown-world`);
            await writeFile(`${base}.meta`, `${shard}-shutdown-meta`);
            child.stdout.write(`Serializing world: ${rel}\n`);
            child.emit('exit', 0, null);
          });
        } else {
          const match = /local q=json\.decode\(\[=+\[(.*?)\]=+\]\)/.exec(text);
          if (match) {
            const q = JSON.parse(match[1]);
            const worldId = shard === 'Master' ? masterWorldId : cavesWorldId;
            let result = { world_id: worldId, day, phase: 'day', season: 'autumn', players: shard === 'Caves' ? 1 : 0, prefab: shard === 'Caves' ? 'wilson' : null, ghost: false, health: 150, main_slots_used: 1, hands: 'hambat' };
            if (q.op === 'checkpoint' || q.op === 'snapshots') {
              result = { world_id: worldId, snapshots: [{ snapshot_id: 12, day, phase: 'day', season: 'autumn', is_current: true }] };
            }
            setImmediate(() => {
              child.stdout.write(`${CONTROL_MARKER}${JSON.stringify({ id: q.id, ok: true, result })}\n`);
            });
          }
        }
        done();
      },
    });
    child.kill = () => child.emit('exit', null, 'SIGTERM');
    const server = new ServerController({ child, output: new PassThrough(), storageRoot, clusterPath, paired: true, shard, port });
    return { server, child, writes };
  };
  const master = makeShard('Master', 10999);
  const caves = makeShard('Caves', 11000);
  let released = false;
  const cluster = new CaveCluster(master.server, caves.server, { release: async () => { released = true; } }, () => {});
  master.child.stdout.write('Online Server Started on port: 10999\nTelling Client our new session identifier:\nWorld 2(Caves) is now connected\n');
  caves.child.stdout.write('Online Server Started on port: 11000\nTelling Client our new session identifier:\nWorld 1(Master) is now connected\n');
  return { cluster, master, caves, isReleased: () => released };
}

test('archiveSaveState archives both Master and Caves with SHA-256 verification and excludes token', async t => {
  const { storageRoot, clusterPath } = await createPairedFixture(t);
  const archiveDir = join(storageRoot, 'paired-archive');
  await archiveSaveState(clusterPath, archiveDir, { kind: 'failure-evidence' });
  const manifest = JSON.parse(await readFile(join(archiveDir, 'rollback.json'), 'utf8'));
  assert.equal(manifest.paired, true);
  assert.equal(manifest.verified, true);
  assert.ok(manifest.shards.Master['save/session/M01/0000000001']);
  assert.ok(manifest.shards.Caves['save/session/C01/0000000001']);
  assert.equal(await readFile(join(archiveDir, 'Master', 'save', 'session', 'M01', '0000000001'), 'utf8'), 'master-world-v1');
  assert.equal(await readFile(join(archiveDir, 'Caves', 'save', 'session', 'C01', '0000000001'), 'utf8'), 'caves-world-v1');
  await assert.rejects(readFile(join(archiveDir, 'cluster_token.txt')), /ENOENT/);
  await verifyPairedArchive(archiveDir);

  // Tampering with Caves archive triggers SHA-256 mismatch.
  await writeFile(join(archiveDir, 'Caves', 'saveindex'), 'corrupted');
  await assert.rejects(verifyPairedArchive(archiveDir), /Caves SHA-256 hash mismatch/);

  // Symlink inside Caves save is rejected.
  const link = join(clusterPath, 'Caves', 'save', 'bad-link');
  if (process.platform === 'win32') await symlink(archiveDir, link, 'junction');
  else await symlink(join(clusterPath, 'cluster_token.txt'), link, 'file');
  await assert.rejects(archiveSaveState(clusterPath, join(storageRoot, 'bad-archive'), {}), /symbolic links/);
});

test('paired checkpoint and rollback archive failed branch first, restore both shards, and separate assisted retries', async t => {
  const { storageRoot, clusterPath } = await createPairedFixture(t);
  const { cluster } = makeFakePairedCluster(storageRoot, clusterPath, { day: 5 });
  await cluster.ready;

  // Initial state is uninterrupted.
  const initialState = await readProgressionState(storageRoot);
  assert.equal(initialState.uninterrupted_valid, true);
  assert.equal(initialState.current_attempt.is_restored, false);
  assert.equal(initialState.current_attempt.classification, 'uninterrupted');

  // Create labeled paired checkpoints: cave_descent and ag_contact.
  const cp1 = await cluster.request({ id: 'cp-descent', op: 'checkpoint', label: 'cave_descent' });
  assert.equal(cp1.label, 'cave_descent');
  assert.equal(cp1.verified, true);
  assert.ok(cp1.shards.Master.files['save/session/M01/0000000001']);
  assert.ok(cp1.shards.Caves.files['save/session/C01/0000000001']);

  // Mutate live world to Day 6 AG contact state and capture second checkpoint.
  await writeFile(join(clusterPath, 'Master', 'save', 'session', 'M01', '0000000001'), 'master-ag-contact');
  await writeFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'caves-ag-contact');
  const cp2 = await cluster.request({ id: 'cp-ag', op: 'checkpoint', label: 'ag_contact' });
  assert.equal(cp2.label, 'ag_contact');
  assert.equal((await listPairedCheckpoints(storageRoot)).length, 2);
  assert.equal((await resolvePairedCheckpoint(storageRoot, { label: 'ag_contact' })).checkpoint_id, cp2.checkpoint_id);

  // Mutate live world to a failed branch (death in AG fight).
  await writeFile(join(clusterPath, 'Master', 'save', 'session', 'M01', '0000000001'), 'master-failed-branch');
  await writeFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'caves-failed-branch');

  // Roll back to ag_contact via progressionOperation (archives failed branch first, restores both shards).
  const rb = await progressionOperation(cluster, {
    id: 'rb-ag-1',
    op: 'rollback',
    checkpoint: 'ag_contact',
    attempt_id: 'attempt-2-ag-retry',
    reason: 'Wilson died in P2',
  });
  const res = rb.result;
  assert.equal(res.state, 'restored');
  assert.equal(res.paired, true);
  assert.equal(res.attempt_id, 'attempt-2-ag-retry');
  assert.equal(res.is_restored, true);
  assert.equal(res.classification, 'assisted_retry');
  assert.equal(res.parent_checkpoint, cp2.checkpoint_id);
  assert.equal(res.verified, true);
  assert.ok(res.failed_archive_path);

  // Failed branch is preserved in archive (both Master and Caves) with SHA-256 verification.
  await verifyPairedArchive(res.failed_archive_path);
  assert.equal(await readFile(join(res.failed_archive_path, 'Master', 'save', 'session', 'M01', '0000000001'), 'utf8'), 'master-failed-branch');
  assert.equal(await readFile(join(res.failed_archive_path, 'Caves', 'save', 'session', 'C01', '0000000001'), 'utf8'), 'caves-failed-branch');

  // Live cluster matches ag_contact checkpoint on BOTH Master and Caves, and token is untouched.
  assert.equal(await readFile(join(clusterPath, 'Master', 'save', 'session', 'M01', '0000000001'), 'utf8'), 'master-ag-contact');
  assert.equal(await readFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'utf8'), 'caves-ag-contact');
  assert.equal(await readFile(join(clusterPath, 'cluster_token.txt'), 'utf8'), 'super-secret-token');

  // Progression state permanently marks uninterrupted_valid=false and records assisted_retry metadata.
  const afterState = await readProgressionState(storageRoot);
  assert.equal(afterState.uninterrupted_valid, false);
  assert.equal(afterState.rollbacks, 1);
  assert.equal(afterState.current_attempt.attempt_id, 'attempt-2-ag-retry');
  assert.equal(afterState.current_attempt.is_restored, true);
  assert.equal(afterState.current_attempt.classification, 'assisted_retry');
  assert.equal(afterState.current_attempt.parent_checkpoint, cp2.checkpoint_id);
  assert.equal(afterState.current_attempt.failed_archive_path, res.failed_archive_path);
  assert.equal(afterState.attempts.length, 1);
  assert.equal(afterState.attempts[0].classification, 'uninterrupted');
  assert.equal(afterState.attempts[0].failed_archive_path, res.failed_archive_path);

  // Second consecutive rollback to earlier cave_descent checkpoint preserves second failed branch too.
  await writeFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'caves-second-failure');
  const { cluster: cluster2 } = makeFakePairedCluster(storageRoot, clusterPath, { day: 6 });
  await cluster2.ready;
  const rb2 = await progressionOperation(cluster2, { id: 'rb-descent-2', op: 'rollback', label: 'cave_descent' });
  assert.equal(rb2.result.parent_checkpoint, cp1.checkpoint_id);
  assert.equal(await readFile(join(rb2.result.failed_archive_path, 'Caves', 'save', 'session', 'C01', '0000000001'), 'utf8'), 'caves-second-failure');
  assert.equal(await readFile(join(clusterPath, 'Caves', 'save', 'session', 'C01', '0000000001'), 'utf8'), 'caves-world-v1');
  const afterSecond = await readProgressionState(storageRoot);
  assert.equal(afterSecond.rollbacks, 2);
  assert.equal(afterSecond.uninterrupted_valid, false);
  assert.equal(afterSecond.attempts.length, 2);
  assert.equal(afterSecond.current_attempt.attempt_number, 3);
  assert.equal(afterSecond.current_attempt.is_restored, true);
});

test('paired rollback fails fast before shutdown if immutable checkpoint is tampered', async t => {
  const { storageRoot, clusterPath } = await createPairedFixture(t);
  const { cluster } = makeFakePairedCluster(storageRoot, clusterPath, { day: 4 });
  await cluster.ready;
  const cp = await cluster.request({ id: 'cp-1', op: 'checkpoint', label: 'pre_rollback' });
  await writeFile(join(cp.path, 'Caves', 'saveindex'), 'tampered-checkpoint');
  await assert.rejects(cluster.request({ id: 'rb-tampered', op: 'rollback', checkpoint: 'pre_rollback' }), /Caves SHA-256 hash mismatch/);
  assert.equal(cluster.stopping, undefined);
  await cluster.shutdown();
});

test('paired progressionOperation verifies living restored survivor after restart and rejects ghost/character_select', async t => {
  const { storageRoot, clusterPath } = await createPairedFixture(t);
  const { cluster } = makeFakePairedCluster(storageRoot, clusterPath, { day: 6 });
  await cluster.ready;
  const cp = await cluster.request({ id: 'cp-ag', op: 'checkpoint', label: 'ag_contact' });

  const oldClientObs = {
    connected: true, session: 'old-sess', lifecycle: 'in_game',
    active_task: { id: 't1' },
    observation: {
      world: { id: 'c-world', shard: 'caves', day: 6, phase: 'day' },
      player: { prefab: 'wilson', controls_enabled: true, health: { current: 20 } },
      inventory: { main_free_slots: 14, items: [{ prefab: 'hambat', location: 'equipped' }, { prefab: 'carrot', location: 'inventory' }], equipped: { hands: { prefab: 'hambat' } }, counts: { hambat: 1, carrot: 1 } },
    },
  };
  const restoredClientObs = {
    connected: true, session: 'new-sess', lifecycle: 'in_game',
    observation: {
      world: { id: 'c-world', shard: 'caves', day: 6, phase: 'day' },
      player: { prefab: 'wilson', controls_enabled: true, health: { current: 150 } },
      inventory: { main_free_slots: 14, items: [{ prefab: 'carrot', location: 'inventory' }], equipped: { hands: { prefab: 'hambat' } }, counts: { hambat: 1, carrot: 1 } },
    },
  };

  let stopped = false;
  let stopArgs = null;
  let joined = false;
  let reads = 0;
  const client = {
    async callTool({ name, arguments: args }) {
      if (name === 'dst_stop') { stopped = true; stopArgs = args; return { structuredContent: { id: 'stop-1' } }; }
      if (name === 'dst_action_status') return { structuredContent: { action: { status: 'succeeded' } } };
      if (name === 'dst_join') { joined = true; return { structuredContent: { id: 'join-1' } }; }
      if (name === 'dst_observe') {
        reads += 1;
        if (reads === 1) return { structuredContent: oldClientObs };
        if (reads === 2) return { structuredContent: { connected: true, session: 'menu', lifecycle: 'frontend', observation: {} } };
        return { structuredContent: restoredClientObs };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };

  let restarted;
  const out = await progressionOperation(cluster, { id: 'rb-live', op: 'rollback', checkpoint: 'ag_contact' }, {
    client,
    async restartServer() {
      restarted = makeFakePairedCluster(storageRoot, clusterPath, { day: 6 }).cluster;
      return restarted;
    },
  });
  assert.equal(stopped, true);
  assert.deepEqual(stopArgs, { expected_session: 'old-sess' });
  assert.equal(joined, true);
  assert.equal(out.result.verified.shard, 'Caves');
  assert.equal(out.result.verified.session, 'new-sess');
  assert.equal(out.result.is_restored, true);
  assert.equal(out.result.parent_checkpoint, cp.checkpoint_id);
  await restarted.shutdown();

  // Paired rollback must refuse to stop an unrelated client world.
  let foreignStopped = false;
  const foreignClient = {
    async callTool({ name }) {
      if (name === 'dst_stop') { foreignStopped = true; return { structuredContent: { id: 'bad-stop' } }; }
      if (name === 'dst_observe') {
        return {
          structuredContent: {
            connected: true, session: 'foreign-sess', lifecycle: 'in_game',
            observation: {
              world: { id: 'personal-world', shard: 'surface', day: 99, phase: 'day' },
              native_rl: { active: true },
            },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-foreign', op: 'rollback', checkpoint: 'ag_contact' }, { client: foreignClient }),
    /does not belong to the selected paired checkpoint/,
  );
  assert.equal(foreignStopped, false, 'rollback must not call dst_stop on an unrelated world');

  // Paired rollback must fail closed if a checkpoint lacks shard world IDs while an in-game client is connected.
  const noMetaCluster = makeFakePairedCluster(storageRoot, clusterPath, { day: 6 }).cluster;
  await noMetaCluster.ready;
  const emptyCp = await noMetaCluster.request({ id: 'cp-nometa', op: 'checkpoint', label: 'no_world_ids' });
  const cpManifestPath = join(storageRoot, 'paired-checkpoints', emptyCp.checkpoint_id, 'checkpoint.json');
  const cpManifest = JSON.parse(await readFile(cpManifestPath, 'utf8'));
  cpManifest.shards.Master.world_id = null;
  cpManifest.shards.Caves.world_id = null;
  await writeFile(cpManifestPath, JSON.stringify(cpManifest, null, 2));
  await assert.rejects(
    progressionOperation(noMetaCluster, { id: 'rb-nometa', op: 'rollback', checkpoint: emptyCp.checkpoint_id }, { client: foreignClient }),
    /does not belong to the selected paired checkpoint/,
  );
  assert.equal(foreignStopped, false, 'rollback must fail closed when checkpoint lacks shard world IDs');

  // Paired rollback must refuse to proceed while startup/play automation is armed at frontend/character_select.
  const startupClient = {
    async callTool({ name }) {
      if (name === 'dst_observe') {
        return {
          structuredContent: {
            connected: true, session: 'menu-sess', lifecycle: 'frontend',
            active_play: { id: 'play-startup', status: 'running' },
            observation: {},
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-startup-armed', op: 'rollback', checkpoint: 'ag_contact' }, { client: startupClient }),
    /Active bridge automation, startup, or client encounter/,
  );

  // Paired rollback must also refuse while disconnected/stale observation still shows an active client encounter.
  const detachedEncounterClient = {
    async callTool({ name }) {
      if (name === 'dst_observe') {
        return {
          structuredContent: {
            connected: false, session: 'stale-sess', lifecycle: 'in_game',
            observation: {
              world: { id: 'c-world', shard: 'caves', day: 6, phase: 'day' },
              native_rl: { active: true },
            },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-detached-enc', op: 'rollback', checkpoint: 'ag_contact' }, { client: detachedEncounterClient }),
    /Active bridge automation, startup, or client encounter/,
  );

  // Armed native_rl_mode (pending activation or ambush_armed guard between encounters) must also trigger scoped stop or refuse rollback when disconnected.
  const armedGuardDisconnectedClient = {
    async callTool({ name }) {
      if (name === 'dst_observe') {
        return {
          structuredContent: {
            connected: false, session: 'stale-sess', lifecycle: 'in_game',
            native_rl_mode: { active: false, ambush_armed: true },
            observation: { world: { id: 'c-world', shard: 'caves', day: 6, phase: 'day' } },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-armed-guard', op: 'rollback', checkpoint: 'ag_contact' }, { client: armedGuardDisconnectedClient }),
    /Active bridge automation, startup, or client encounter/,
  );

  // Paired rollback must require raw observation (no fallback to terse summary that omits native_rl fields).
  const rawFailClient = {
    async callTool({ name, arguments: args }) {
      if (name === 'dst_observe' && args?.raw === true) {
        return { isError: true, structuredContent: { error: 'raw_observe_unavailable' } };
      }
      throw new Error(`Unexpected fallback tool call ${name} ${JSON.stringify(args)}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-raw-required', op: 'rollback', checkpoint: 'ag_contact' }, { client: rawFailClient }),
    /raw_observe_unavailable/,
  );

  // Retained local defense ownership (autonomy.keep_defense / local_control.armed / owner_id after cave walk)
  // must also be blocked when disconnected instead of slipping past rollback checks.
  const retainedDefenseClient = {
    async callTool({ name }) {
      if (name === 'dst_observe') {
        return {
          structuredContent: {
            connected: false, session: 'stale-sess', lifecycle: 'in_game',
            autonomy: { keep_defense: true, owner_id: 'cave-walk-owner' },
            observation: {
              world: { id: 'c-world', shard: 'caves', day: 6, phase: 'day' },
              local_control: { armed: true, owner_id: 'cave-walk-owner', encounter: null },
            },
          },
        };
      }
      throw new Error(`Unexpected tool ${name}`);
    },
  };
  await assert.rejects(
    progressionOperation(cluster, { id: 'rb-retained-defense', op: 'rollback', checkpoint: 'ag_contact' }, { client: retainedDefenseClient }),
    /Active bridge automation, startup, or client encounter/,
  );
  await noMetaCluster.shutdown();

  // Direct unit checks on verifyPairedRestoration safety rejections.
  const native = {
    Master: { world_id: 'm-world', day: 6, phase: 'day', players: 0, ghost: false },
    Caves: { world_id: 'c-world', day: 6, phase: 'day', players: 1, prefab: 'wilson', ghost: false, health: 150, main_slots_used: 1, hands: 'hambat' },
  };
  assert.throws(() => verifyPairedRestoration(oldClientObs, { ...restoredClientObs, lifecycle: 'character_select' }, cp, native), /fresh character/);
  assert.throws(() => verifyPairedRestoration(oldClientObs, { ...restoredClientObs, lifecycle: 'ghost' }, cp, { ...native, Caves: { ...native.Caves, ghost: true } }), /restored a ghost/);
});

test('guardian checkpoint/kill mode archives ag_contact, continues through kill + loot, enforces Day 15 cap & archives death', async t => {
  assert.equal(parseGuardianMode([]), null);
  assert.equal(parseGuardianMode(['--guardian-arrival']), 'arrival');
  assert.equal(parseGuardianMode(['--guardian-checkpoint']), 'checkpoint');
  assert.equal(parseGuardianMode(['--guardian-kill']), 'kill');
  assert.throws(() => parseGuardianMode(['--unknown']), /Usage/);

  const saved = { saved: true, shards: { Master: { snapshot: 'm-snap' }, Caves: { snapshot: 'c-snap' } } };
  const agMob = { prefab: 'minotaur', target_id: '42', dead: false, guardian_approach: true };
  const baseObs = (overrides = {}) => ({
    connected: true, session: 's1', lifecycle: 'in_game', age_ms: 80,
    observation: {
      world: { shard: 'caves', id: 'c-world', day: 6, phase: 'day' },
      player: { health: { current: 150 }, hunger: { current: 120 }, sanity: { current: 100 } },
      inventory: { counts: { hambat: 1 }, items: [{ prefab: 'hambat', location: 'equipped', weapon_damage: 59 }] },
      mobs: [], structures: [], ...overrides,
    },
  });

  // Case 1: --guardian-kill checkpoints at AG contact, waits through loot_container, completes after horn + chest loot.
  const ops = [];
  const server = {
    shards: [{}, {}],
    async request(req) {
      ops.push({ op: req.op, label: req.label });
      if (req.op === 'status') return { Master: { world_id: 'm-world' }, Caves: { world_id: 'c-world' } };
      if (req.op === 'checkpoint') return { checkpoint_id: 'ag_contact-001', label: req.label, verified: true };
      if (req.op === 'shutdown') return saved;
      throw new Error(`Unexpected op ${req.op}`);
    },
  };
  const frames = [
    baseObs({ mobs: [agMob] }), // Sighting -> takes ag_contact checkpoint, keeps going!
    baseObs({ mobs: [{ ...agMob, dead: true }], structures: [{ prefab: 'minotaurchest', opened: false }] }), // Killed, not looted yet
    baseObs({
      active_command: { id: 'loot1', verb: 'loot_container' },
      structures: [{ prefab: 'minotaurchest', opened: true }],
      inventory: { counts: { minotaurhorn: 1, yellowstaff: 1 }, items: [{ prefab: 'yellowstaff', location: 'inventory' }] },
    }), // Still looting -> must NOT shut down mid-loot!
    baseObs({
      structures: [{ prefab: 'minotaurchest', opened: true }],
      inventory: { counts: { minotaurhorn: 1, yellowstaff: 1 }, items: [{ prefab: 'yellowstaff', location: 'inventory' }] },
    }), // Looting done -> clean stop + paired shutdown!
  ];
  let cpRecorded = null;
  const runResult = await watchGuardianArrival(server, {
    mode: 'kill',
    signal: new AbortController().signal,
    async call(name) {
      if (name === 'dst_observe') return frames.shift() ?? frames.at(-1);
      if (name === 'dst_stop') return { id: 'stop-end' };
      return { action: { status: 'succeeded' } };
    },
    async onCheckpoint(rec) { cpRecorded = rec; },
    async onArrival() {},
  });
  assert.equal(cpRecorded.milestone, 'ag_contact');
  assert.equal(cpRecorded.checkpoint.checkpoint_id, 'ag_contact-001');
  assert.equal(runResult.outcome, 'completed');
  assert.equal(runResult.ag_killed, true);
  assert.equal(runResult.horn_picked_up, true);
  assert.equal(runResult.chest_looted, true);
  assert.equal(runResult.yellowstaff_obtained, true);
  assert.deepEqual(ops, [
    { op: 'status', label: undefined },
    { op: 'checkpoint', label: 'ag_contact' },
    { op: 'shutdown', label: undefined },
  ]);

  // Case 2: Day 15 abort cap triggers clean paired save & shutdown.
  assert.equal(verifiedDayCapExceeded(baseObs({ world: { shard: 'caves', id: 'c-world', day: 14 } }), { Caves: 'c-world' }, 15), false);
  assert.equal(verifiedDayCapExceeded(baseObs({ world: { shard: 'caves', id: 'c-world', day: 15 } }), { Caves: 'c-world' }, 15), true);
  const capRes = await watchGuardianArrival(server, {
    mode: 'checkpoint',
    dayCap: 15,
    signal: new AbortController().signal,
    async call(name) {
      if (name === 'dst_observe') return baseObs({ world: { shard: 'caves', id: 'c-world', day: 15, phase: 'day' } });
      if (name === 'dst_stop') return { id: 'stop-cap' };
      return { action: { status: 'succeeded' } };
    },
    async onArrival() {},
  });
  assert.equal(capRes.outcome, 'day_15_cap_abort');
  assert.equal(capRes.day_cap, 15);

  // Case 3: Wilson death triggers paired shutdown + paired Master/Caves failure archival.
  const { storageRoot, clusterPath } = await createPairedFixture(t);
  const deathServer = {
    shards: [{}, {}], storageRoot, clusterPath,
    async request(req) {
      if (req.op === 'status') return { Master: { world_id: 'm-world' }, Caves: { world_id: 'c-world' } };
      if (req.op === 'shutdown') return saved;
      throw new Error(`Unexpected op ${req.op}`);
    },
  };
  const ghostState = { ...baseObs(), lifecycle: 'ghost', observation: { ...baseObs().observation, player: { health: { current: 0 } } } };
  assert.equal(verifiedDeath(ghostState, { Caves: 'c-world' }), true);
  const deathRes = await watchGuardianArrival(deathServer, {
    mode: 'kill',
    signal: new AbortController().signal,
    async call(name) {
      if (name === 'dst_observe') return ghostState;
      if (name === 'dst_stop') return { id: 'stop-death' };
      return { action: { status: 'succeeded' } };
    },
    async onArrival() {},
  });
  assert.equal(deathRes.outcome, 'death');
  assert.ok(deathRes.failed_archive_path);
  await verifyPairedArchive(deathRes.failed_archive_path);
});

test('record-expedition supports --source bot|human and safe non-interactive defaults', () => {
  assert.equal(parseRecordArgs(['--source', 'bot'], { env: {}, isTTY: true }).source, 'bot');
  assert.equal(parseRecordArgs(['--source', 'human'], { env: {}, isTTY: false }).source, 'human');
  assert.equal(parseRecordArgs([], { env: {}, isTTY: false }).source, 'bot');
  assert.equal(parseRecordArgs(['--non-interactive'], { env: {}, isTTY: true }).source, 'bot');
  assert.equal(parseRecordArgs([], { env: {}, isTTY: true }).source, 'human');
  assert.equal(parseRecordArgs([], { env: { DST_RECORD_SOURCE: 'bot' }, isTTY: true }).source, 'bot');
  assert.equal(parseRecordArgs(['--source', 'bot', '--run-id', 'pilot-01', '--hz', '15'], { env: {} }).hz, 15);
  assert.throws(() => parseRecordArgs(['--source', 'alien'], { env: {} }), /Invalid --source/);
  assert.throws(() => parseRecordArgs(['--hz', '60'], { env: {} }), /--hz/);
  assert.throws(() => parseRecordArgs(['--url', 'http://example.com:8766'], { env: {} }), /loopback/);
  assert.equal(parseRecordArgs([], { env: {}, isTTY: false }).convert, 'auto');
  assert.equal(parseRecordArgs(['--convert'], { env: {}, isTTY: false }).convert, true);
  assert.equal(parseRecordArgs(['--no-convert'], { env: {}, isTTY: false }).convert, false);
});

test('convertTraceToReplay invokes dst-viewer convert safely and skips when binary absent in auto mode', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dst-convert-hook-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const trace = join(dir, 'demo-01.jsonl');
  await writeFile(trace, '{"sim_t":0}\n');
  const fakeBin = join(dir, 'dst-viewer');
  const skipped = convertTraceToReplay('demo-01', { demoDir: dir, viewerBin: fakeBin, force: false });
  assert.equal(skipped.converted, false);
  assert.equal(skipped.skipped, 'viewer_missing');
  assert.throws(() => convertTraceToReplay('demo-01', { demoDir: dir, viewerBin: fakeBin, force: true }), /dst-viewer binary/);
  await writeFile(fakeBin, '#!/bin/sh\n');
  let captured = null;
  const ok = convertTraceToReplay('demo-01', {
    demoDir: dir,
    viewerBin: fakeBin,
    force: true,
    exec: (bin, args) => {
      captured = { bin, args };
      return 'converted demo-01';
    },
  });
  assert.equal(ok.converted, true);
  assert.equal(captured.bin, fakeBin);
  assert.deepEqual(captured.args, ['convert', '--in', trace, '--out', join(dir, 'demo-01.dstreplay')]);
});

test('expeditionStock reports AG-rush kit, supplies, and sanitized beard items without leaking IDs', () => {
  const stock = expeditionStock({
    player: { health: { current: 145 }, hunger: { current: 110 }, sanity: { current: 80 } },
    inventory: {
      counts: {
        molehat: 1, wormlight: 1, yellowamulet: 1, yellowstaff: 1,
        ruins_bat: 1, ruinshat: 1, armorruins: 1, minotaurhorn: 1,
        panflute: 1, goldnugget: 7, mole: 2,
      },
      beard: {
        counts: { meat: 4, blue_cap: 3 },
        items: [{ item_id: 'secret-beard-id', prefab: 'meat', count: 4, perish_percent: 0.9 }],
      },
      items: [
        { item_id: 'secret-hat', prefab: 'molehat', location: 'equipped', percent: 0.8 },
        { item_id: 'secret-staff', prefab: 'yellowstaff', location: 'inventory', percent: 1.0 },
        { item_id: 'secret-amulet', prefab: 'yellowamulet', location: 'inventory', percent: 0.95 },
        { item_id: 'secret-flute', prefab: 'panflute', location: 'inventory', percent: 0.9 },
      ],
    },
  });
  for (const key of ['molehat', 'wormlight', 'yellowamulet', 'yellowstaff', 'ruins_bat', 'ruinshat', 'armorruins', 'minotaurhorn', 'panflute', 'goldnugget', 'mole']) {
    assert.ok(stock.supplies[key] > 0, `expected supply ${key}`);
  }
  assert.equal(stock.supplies.meat, 4);
  assert.equal(stock.beard.counts.meat, 4);
  assert.equal(stock.beard.items[0].prefab, 'meat');
  assert.equal(stock.kit.length, 4);
  assert.doesNotMatch(JSON.stringify(stock), /secret-/);
});

test('behavior-runner resolves trace.latest.json and scores full AG expedition milestones + uninterrupted vs assisted_retry', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'dst-trace-rot-'));
  t.after(() => rm(dir, { recursive: true, force: true }));
  await mkdir(join(dir, 'traces'), { recursive: true });
  const rotatedPath = join(dir, 'traces', 'pilot-01.jsonl');
  const at = ms => new Date(Date.UTC(2026, 11, 29) + ms).toISOString();
  const obs = (ms, { day = 1, time = 0.1, shard = 'surface', session = 's1', hp = 150, hunger = 120, in_light = true, counts = {}, terrain = {}, structures = [], mobs = [], native_rl = null } = {}) => ({
    at: at(ms), event: 'observation', session, lifecycle: 'in_game',
    observation: {
      world: { day, time, phase: 'day', shard, id: `${shard}-secret-world` },
      player: { name: 'secret-player', x: 10, z: 10, health: { current: hp }, hunger: { current: hunger }, sanity: { current: 150 }, controls_enabled: true, in_light },
      inventory: { counts, items: Object.entries(counts).map(([prefab, count]) => ({ item_id: 'secret', prefab, count, location: 'inventory' })) },
      terrain, structures, mobs, ...(native_rl ? { native_rl } : {}),
    },
  });
  const rows = [
    { at: at(0), event: 'interests_updated', action: 'set', items: ['goldnugget'], pois: ['ancient_altar'], recipes: [] },
    { at: at(50), event: 'decision_logged', decision_id: 'd1', tag: 'opening', goal: 'surface_kit' },
    obs(100, { day: 1, counts: { pickaxe: 1, axe: 1, torch: 1 } }),
    obs(600, { day: 2, counts: { pickaxe: 1, axe: 1, lantern: 1, footballhat: 1, hambat: 1, goldnugget: 6 } }),
    obs(1100, { day: 3, shard: 'caves', session: 's2', counts: { goldenpickaxe: 1, goldenaxe: 1, lantern: 1, footballhat: 1, hambat: 1, goldnugget: 6 } }),
    obs(1600, { day: 4, shard: 'caves', session: 's2', terrain: { terrain_type: 'TILES' }, structures: [{ prefab: 'ancient_altar' }], counts: { yellowamulet: 1, ruins_bat: 1, lantern: 1, footballhat: 1 } }),
    obs(2100, { day: 5, shard: 'caves', session: 's2', terrain: { terrain_type: 'BRICK' }, structures: [{ prefab: 'dropperweb' }], hunger: 10, in_light: false, hp: 130 }),
    obs(2600, { day: 5, shard: 'caves', session: 's2', mobs: [{ prefab: 'minotaur', target_id: 'boss', dead: false, guardian_approach: true }], hp: 110 }),
    { at: at(2700), event: 'native_rl_mode', native_rl_mode: { active: true, specialist: 'ag' } },
    obs(3100, { day: 6, shard: 'caves', session: 's2', native_rl: { active: true, specialist: 'ag' }, mobs: [{ prefab: 'minotaur', target_id: 'boss', dead: false, guardian_approach: true }] }),
    { at: at(3400), event: 'native_rl_handoff', receipt: { handoff_reason: 'guardian_killed', outcome: 'won' } },
    obs(3600, { day: 6, shard: 'caves', session: 's2', counts: { minotaurhorn: 1 }, structures: [{ prefab: 'minotaurchest', opened: false }] }),
    { at: at(3700), event: 'command', id: 'loot-1', verb: 'loot_container', args: { target_id: 'secret-chest' } },
    { at: at(3800), event: 'action_result', action: { id: 'loot-1', verb: 'loot_container', status: 'succeeded', result: { prefab: 'minotaurchest', looted: [{ prefab: 'yellowstaff', count: 1 }, { prefab: 'ruinshat', count: 1 }] } } },
    obs(4100, { day: 6, shard: 'caves', session: 's2', counts: { minotaurhorn: 1, yellowstaff: 1, ruinshat: 1 }, structures: [{ prefab: 'minotaurchest', opened: true }] }),
  ];
  await writeFile(rotatedPath, rows.map(r => JSON.stringify(r)).join('\n') + '\n');
  await writeFile(join(dir, 'trace.latest.json'), JSON.stringify({
    version: 1, run_id: 'pilot-01', path: rotatedPath, relative_path: 'traces/pilot-01.jsonl', part: 1,
  }));

  assert.equal(resolveTracePath({ bridgeDir: dir }), rotatedPath);
  const report = analyzeTrace({ bridgeDir: dir, tier: 'live' });
  const { expedition, execution } = report;
  assert.equal(execution.by_verb.loot_container.succeeded, 1);
  assert.equal(expedition.classification, 'uninterrupted');
  assert.equal(expedition.uninterrupted, true);
  assert.equal(expedition.milestones.surface_ready.day, 2);
  assert.equal(expedition.milestones.cave_entry_committed.day, 3);
  assert.equal(expedition.milestones.ruins_entered.day, 4);
  assert.equal(expedition.milestones.labyrinth_accessed.day, 5);
  assert.equal(expedition.milestones.ag_contact.day, 5);
  assert.equal(expedition.milestones.ag_contact.connected, true);
  assert.equal(expedition.milestones.ag_engaged.day, 5);
  assert.equal(expedition.milestones.ag_killed.day, 6);
  assert.equal(expedition.milestones.horn_picked_up.day, 6);
  assert.equal(expedition.milestones.minotaurchest_looted.day, 6);
  assert.deepEqual(expedition.milestones.minotaurchest_looted.looted_prefabs, ['yellowstaff', 'ruinshat']);
  assert.equal(expedition.milestones.yellowstaff_obtained.day, 6);
  assert.equal(expedition.day_15_cap_abort.triggered, false);
  assert.equal(expedition.opportunistic_crafts.yellowamulet.day, 4);
  assert.equal(expedition.opportunistic_crafts.ruins_bat.day, 4);
  assert.equal(expedition.opportunistic_crafts.ruinshat.day, 6);
  assert.equal(expedition.metrics.first_gold_day, 2);
  assert.equal(expedition.metrics.food_crisis_events, 1);
  assert.equal(expedition.metrics.light_crisis_events, 1);
  assert.equal(expedition.metrics.damage_taken, 40);
  assert.equal(expedition.metrics.hits_taken, 2);
  assert.equal(expedition.metrics.decisions_logged, 1);
  assert.equal(expedition.metrics.interests_updates, 1);
  assert.equal(expedition.metrics.rl_policy_activations, 1);
  assert.doesNotMatch(JSON.stringify(report), /secret/);

  // Same trace with restored progressionState is classified strictly as assisted_retry.
  const assisted = analyzeTrace({
    bridgeDir: dir,
    progressionState: {
      uninterrupted_valid: false,
      rollbacks: 1,
      current_attempt: { attempt_number: 2, is_restored: true, parent_checkpoint: 'ag_contact-001' },
    },
  });
  assert.equal(assisted.expedition.classification, 'assisted_retry');
  assert.equal(assisted.expedition.uninterrupted, false);
  assert.equal(assisted.expedition.has_rollback, true);
  assert.equal(assisted.expedition.progression.parent_checkpoint, 'ag_contact-001');

  // Day 15 cap abort without AG kill is flagged.
  const capTrace = join(dir, 'cap.jsonl');
  await writeFile(capTrace, [
    obs(100, { day: 14, shard: 'caves', session: 's1' }),
    obs(600, { day: 15, shard: 'caves', session: 's1' }),
  ].map(r => JSON.stringify(r)).join('\n') + '\n');
  const capReport = analyzeTrace({ trace: capTrace });
  assert.equal(capReport.expedition.day_15_cap_abort.triggered, true);
  assert.equal(capReport.expedition.day_15_cap_abort.day, 15);
});
