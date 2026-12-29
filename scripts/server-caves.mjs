import { EventEmitter } from 'node:events';
import { lstat, mkdir, readFile, readdir, rename, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { randomUUID } from 'node:crypto';
import { capturePairedCheckpoint, restorePairedCheckpointOnDisk, verifyPairedArchive } from './server-controller.mjs';

const idPattern = /^[A-Za-z0-9_-]{1,100}$/;
const labelPattern = /^[A-Za-z0-9_-]{1,80}$/;

export function validatePairedOperation(input) {
  if (!input || typeof input !== 'object' || Array.isArray(input)) throw new Error('Supply a typed paired server operation.');
  const q = { ...input };
  if (!idPattern.test(q.id ?? '')) throw new Error('Operation id must contain 1–100 letters, digits, underscores or dashes.');
  const fields = {
    status: [],
    snapshots: [],
    shutdown: [],
    checkpoint: ['label', 'milestone'],
    rollback: ['checkpoint', 'checkpoint_id', 'label', 'world_id', 'snapshot_id', 'attempt_id', 'reason'],
  }[q.op];
  if (!fields) throw new Error(`Unsupported paired cave cluster operation: ${q.op}`);
  for (const key of Object.keys(q)) {
    if (!['id', 'op', ...fields].includes(key)) throw new Error(`Unexpected ${q.op} field: ${key}`);
  }
  if (q.op === 'checkpoint') {
    const label = q.label ?? q.milestone;
    if (label !== undefined && !labelPattern.test(label)) {
      throw new Error('Paired checkpoint label must contain 1–80 letters, digits, underscores or dashes.');
    }
    if (label !== undefined) q.label = label;
    delete q.milestone;
  }
  if (q.op === 'rollback') {
    const named = q.checkpoint_id ?? q.checkpoint ?? q.label;
    if (named !== undefined && !labelPattern.test(named)) {
      throw new Error('Paired rollback checkpoint selector must contain 1–80 letters, digits, underscores or dashes.');
    }
    if (named === undefined) {
      if (!idPattern.test(q.world_id ?? '') || !Number.isInteger(q.snapshot_id) || q.snapshot_id <= 0) {
        throw new Error('Paired rollback requires a named checkpoint/label or an observed world_id and positive snapshot_id.');
      }
    }
    if (q.attempt_id !== undefined && !idPattern.test(q.attempt_id)) {
      throw new Error('Rollback attempt_id must contain 1–100 letters, digits, underscores or dashes.');
    }
    if (q.reason !== undefined && (typeof q.reason !== 'string' || q.reason.length > 500)) {
      throw new Error('Rollback reason must be a string of at most 500 characters.');
    }
  }
  return q;
}

export async function readProgressionState(storageRoot) {
  const root = resolve(storageRoot);
  const file = join(root, 'progression-state.json');
  const info = await lstat(file).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (!info) {
    return {
      version: 1,
      storage_root: root,
      uninterrupted_valid: true,
      rollbacks: 0,
      current_attempt: {
        attempt_id: 'attempt-1',
        attempt_number: 1,
        is_restored: false,
        classification: 'uninterrupted',
        parent_checkpoint: null,
        parent_label: null,
        failed_archive_path: null,
      },
      attempts: [],
      checkpoints: [],
    };
  }
  if (!info.isFile() || info.isSymbolicLink()) throw new Error('Progression state must be a regular file.');
  const state = JSON.parse(await readFile(file, 'utf8'));
  if (state.storage_root && resolve(state.storage_root) !== root) {
    throw new Error('Progression state does not match this owned storage directory.');
  }
  return state;
}

export async function writeProgressionState(storageRoot, state) {
  const root = resolve(storageRoot);
  await mkdir(root, { recursive: true, mode: 0o700 });
  const file = join(root, 'progression-state.json');
  const info = await lstat(file).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (info && (!info.isFile() || info.isSymbolicLink())) throw new Error('Progression state path refuses symbolic links.');
  const temp = join(root, `.progression-state.${randomUUID()}.tmp`);
  await writeFile(temp, JSON.stringify({ ...state, version: 1, storage_root: root }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  await rename(temp, file);
  return state;
}

export async function listPairedCheckpoints(storageRoot) {
  const root = resolve(storageRoot);
  const dir = join(root, 'paired-checkpoints');
  const info = await lstat(dir).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (!info) return [];
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error('Paired checkpoints root must be a real directory.');
  const entries = (await readdir(dir)).sort();
  const checkpoints = [];
  for (const name of entries) {
    const entryDir = join(dir, name);
    const entryInfo = await lstat(entryDir);
    if (!entryInfo.isDirectory() || entryInfo.isSymbolicLink()) continue;
    const manifestPath = join(entryDir, 'checkpoint.json');
    const manifestInfo = await lstat(manifestPath).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (!manifestInfo || !manifestInfo.isFile() || manifestInfo.isSymbolicLink()) continue;
    const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
    if (manifest.kind === 'dst-paired-checkpoint' && resolve(manifest.storage_root) === root) {
      checkpoints.push({ ...manifest, path: entryDir });
    }
  }
  checkpoints.sort((a, b) => String(a.created_at ?? '').localeCompare(String(b.created_at ?? ''))
    || String(a.checkpoint_id).localeCompare(String(b.checkpoint_id)));
  return checkpoints;
}

export async function resolvePairedCheckpoint(storageRoot, selector = {}) {
  const checkpoints = await listPairedCheckpoints(storageRoot);
  const exactId = selector.checkpoint_id ?? selector.checkpoint;
  if (exactId) {
    const exact = checkpoints.find(cp => cp.checkpoint_id === exactId);
    if (exact) return exact;
  }
  const label = selector.label ?? selector.checkpoint;
  if (label) {
    const byLabel = checkpoints.findLast(cp => cp.label === label);
    if (byLabel) return byLabel;
  }
  if (selector.world_id && Number.isInteger(selector.snapshot_id)) {
    const bySnap = checkpoints.findLast(cp =>
      (cp.shards?.Master?.world_id === selector.world_id && cp.shards?.Master?.snapshot_id === selector.snapshot_id)
      || (cp.shards?.Caves?.world_id === selector.world_id && cp.shards?.Caves?.snapshot_id === selector.snapshot_id));
    if (bySnap) return bySnap;
  }
  throw new Error(`Paired checkpoint not found for selector: ${JSON.stringify({
    checkpoint: selector.checkpoint ?? selector.checkpoint_id ?? selector.label ?? null,
    world_id: selector.world_id ?? null,
    snapshot_id: selector.snapshot_id ?? null,
  })}`);
}

function latestShardMeta(result) {
  const snap = Array.isArray(result?.snapshots) ? result.snapshots[0] : null;
  return {
    world_id: result?.world_id ?? null,
    snapshot_id: snap?.snapshot_id ?? null,
    day: snap?.day ?? null,
    phase: snap?.phase ?? null,
    season: snap?.season ?? null,
  };
}

// Both native processes share one storage lease. Losing either process ends
// the run, including during startup and while the player is migrating.
export class CaveCluster extends EventEmitter {
  constructor(master, caves, lease, onLog) {
    super();
    this.storageRoot = master.storageRoot;
    this.clusterPath = master.clusterPath;
    this.master = master;
    this.caves = caves;
    this.lease = lease;
    this.shards = [master, caves];
    this.operations = new Map();
    this.queue = Promise.resolve();
    this.ready = Promise.all(this.shards.map(shard => shard.ready)).then(() => {
      onLog('DST cave cluster ready; Master and Caves have connected to each other.');
      return this;
    });
    this.ready.catch(error => {
      onLog(`Cave cluster could not become ready: ${error.message}`);
      this.shutdown();
    });
    for (const shard of this.shards) {
      shard.on('control_error', error => this.emit('control_error', error));
      shard.exit.then(() => this.shutdown());
    }
    this.exit = Promise.all(this.shards.map(shard => shard.exit)).then(async ([Master, Caves]) => {
      const saved = Master.saved === true && Caves.saved === true;
      const result = { code: saved ? 0 : 1, saved, shards: { Master, Caves } };
      try { await lease.release(); }
      catch (error) { result.code = 1; result.error = error.message; }
      onLog(`DST cave cluster stopped: ${JSON.stringify(result)}`);
      return result;
    });
  }

  shutdown() {
    if (!this.stopping) {
      this.stopping = true;
      for (const shard of this.shards) shard.shutdown();
    }
    return this.exit;
  }

  request(input) {
    let q;
    try { q = validatePairedOperation({ ...input, id: input?.id ?? randomUUID() }); }
    catch (error) { return Promise.reject(error); }
    if (q.op === 'shutdown') return this.shutdown();
    const fingerprint = JSON.stringify(q);
    const previous = this.operations.get(q.id);
    if (previous) {
      return previous.fingerprint === fingerprint
        ? previous.promise
        : Promise.reject(new Error('Operation id was reused with different arguments.'));
    }
    const promise = this.queue.then(() => this.#execute(q));
    this.queue = promise.catch(() => {});
    this.operations.set(q.id, { fingerprint, promise });
    while (this.operations.size > 512) this.operations.delete(this.operations.keys().next().value);
    return promise;
  }

  async #execute(q) {
    if (q.op === 'status' || q.op === 'snapshots') {
      await this.ready;
      const [Master, Caves] = await Promise.all(this.shards.map(shard => shard.request({ id: q.id, op: q.op })));
      return { Master, Caves };
    }
    if (q.op === 'checkpoint') {
      await this.ready;
      const [Master, Caves] = await Promise.all(this.shards.map(shard => shard.request({ id: q.id, op: 'checkpoint' })));
      const existing = await listPairedCheckpoints(this.storageRoot);
      const base = q.label ?? 'checkpoint';
      let seqNum = existing.length + 1;
      while (existing.some(cp => cp.checkpoint_id === `${base}-${String(seqNum).padStart(3, '0')}`)) seqNum += 1;
      const checkpointId = `${base}-${String(seqNum).padStart(3, '0')}`;
      const captured = await capturePairedCheckpoint({
        storageRoot: this.storageRoot,
        clusterPath: this.clusterPath,
        checkpointId,
        label: q.label ?? null,
        operationId: q.id,
        metadata: { Master: latestShardMeta(Master), Caves: latestShardMeta(Caves) },
      });
      const state = await readProgressionState(this.storageRoot);
      state.checkpoints = [...(state.checkpoints ?? []), {
        checkpoint_id: captured.checkpoint_id,
        label: captured.label,
        path: captured.path,
        created_at: captured.created_at,
        attempt_id: state.current_attempt.attempt_id,
        is_restored_attempt: state.current_attempt.is_restored,
        Master: latestShardMeta(Master),
        Caves: latestShardMeta(Caves),
      }];
      await writeProgressionState(this.storageRoot, state);
      return {
        checkpoint_id: captured.checkpoint_id,
        label: captured.label,
        path: captured.path,
        created_at: captured.created_at,
        Master,
        Caves,
        shards: captured.shards,
        verified: true,
        progression: state,
      };
    }
    if (q.op === 'rollback') {
      const target = await resolvePairedCheckpoint(this.storageRoot, q);
      // Verify immutable checkpoint integrity BEFORE stopping the live cluster.
      await verifyPairedArchive(target.path, {
        Master: target.shards?.Master?.files,
        Caves: target.shards?.Caves?.files,
      });
      const shutdown = await this.shutdown();
      const state = await readProgressionState(this.storageRoot);
      const nextAttemptNumber = (state.attempts?.length ?? 0) + 2;
      const attemptId = q.attempt_id ?? `attempt-${nextAttemptNumber}-${randomUUID().slice(0, 8)}`;
      const failedArchiveDir = join(this.storageRoot, 'failed-branches', `${state.current_attempt.attempt_id}-${q.id}`);
      const restored = await restorePairedCheckpointOnDisk({
        storageRoot: this.storageRoot,
        clusterPath: this.clusterPath,
        checkpointId: target.checkpoint_id,
        failedArchiveDir,
        request: {
          operation_id: q.id,
          attempt_id: attemptId,
          parent_checkpoint: target.checkpoint_id,
          parent_label: target.label ?? null,
          reason: q.reason ?? null,
        },
      });
      const restoredAt = new Date().toISOString();
      const closedAttempt = {
        ...state.current_attempt,
        ended_at: restoredAt,
        outcome: 'rolled_back',
        failed_archive_path: restored.failed_archive_path,
        rolled_back_to: target.checkpoint_id,
        reason: q.reason ?? null,
      };
      const nextAttempt = {
        attempt_id: attemptId,
        attempt_number: nextAttemptNumber,
        is_restored: true,
        classification: 'assisted_retry',
        parent_checkpoint: target.checkpoint_id,
        parent_label: target.label ?? null,
        failed_archive_path: restored.failed_archive_path,
        restored_at: restoredAt,
        operation_id: q.id,
        reason: q.reason ?? null,
      };
      const nextState = {
        ...state,
        uninterrupted_valid: false,
        rollbacks: (state.rollbacks ?? 0) + 1,
        current_attempt: nextAttempt,
        attempts: [...(state.attempts ?? []), closedAttempt],
      };
      await writeProgressionState(this.storageRoot, nextState);
      return {
        state: 'restored',
        paired: true,
        attempt_id: attemptId,
        is_restored: true,
        classification: 'assisted_retry',
        parent_checkpoint: target.checkpoint_id,
        parent_label: target.label ?? null,
        failed_archive_path: restored.failed_archive_path,
        checkpoint: target,
        shards: restored.shards,
        failed_shards: restored.failed_shards,
        shutdown,
        verified: true,
        progression: nextState,
      };
    }
    throw new Error(`Unsupported paired cave cluster operation: ${q.op}`);
  }
}
