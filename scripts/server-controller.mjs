import { spawn } from 'node:child_process';
import { createWriteStream, constants } from 'node:fs';
import { access, cp, lstat, mkdir, open, readFile, readdir, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { join, resolve, sep } from 'node:path';
import { createHash, randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { localRoot, resolveGamePaths } from './paths.mjs';
import { ConsoleMessages, operationConsoleRecords, validateOperation } from './server-operations.mjs';
import { CaveCluster } from './server-caves.mjs';

export async function verifyTrialManifest(storageRoot) {
  const root = resolve(storageRoot), info = await lstat(root);
  if (!info.isDirectory() || info.isSymbolicLink()) throw new Error('Trial storage must be a real directory.');
  const file = join(root, 'trial-manifest.json'), entry = await lstat(file);
  if (!entry.isFile() || entry.isSymbolicLink()) throw new Error('Trial manifest must be a regular file.');
  const manifest = JSON.parse(await readFile(file, 'utf8'));
  if (manifest.kind !== 'dst-combat-trial' || manifest.version !== 1 || manifest.storage_root !== root
    || !/^[A-Za-z0-9_-]{1,100}$/.test(manifest.run_id ?? '')) throw new Error('Trial manifest does not match this storage directory.');
  return manifest;
}

async function ownedDirectories(root, segments, create = false) {
  let path = root;
  for (const name of segments) {
    path = join(path, name);
    if (create) await mkdir(path, { mode: 0o700 }).catch(error => { if (error.code !== 'EEXIST') throw error; });
    const info = await lstat(path);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error(`Owned save path must contain real directories: ${path}`);
  }
  return path;
}

export async function claimServerStorage(storageRoot) {
  const path = join(storageRoot, 'server-owner.json'), identity = randomUUID();
  let file;
  try { file = await open(path, 'wx', 0o600); }
  catch (error) { if (error.code === 'EEXIST') throw new Error(`This storage already has a server owner: ${path}. Do not remove the lock until that process and its native child are confirmed stopped.`); throw error; }
  try { await file.writeFile(JSON.stringify({ id: identity, pid: process.pid, started_at: new Date().toISOString() }) + '\n'); await file.sync(); }
  finally { await file.close(); }
  const assertOwned = async () => {
    const info = await lstat(path);
    if (!info.isFile() || info.isSymbolicLink() || JSON.parse(await readFile(path, 'utf8')).id !== identity) throw new Error('Server storage ownership changed; refusing lifecycle writes.');
  };
  return { assertOwned, async release() { await assertOwned(); await unlink(path); } };
}

async function rejectLinks(path) {
  const info = await lstat(path);
  if (info.isSymbolicLink()) throw new Error(`Save archive refuses symbolic links: ${path}`);
  if (info.isDirectory()) for (const name of await readdir(path)) await rejectLinks(join(path, name));
}

export async function archiveSaveState(clusterPath, archiveRoot, request = {}, { paired } = {}) {
  const root = resolve(archiveRoot);
  const cluster = resolve(clusterPath);
  if (root === cluster || root.startsWith(cluster + sep)) throw new Error('Rollback archives must be outside the live cluster.');
  const masterDir = await ownedDirectories(cluster, ['Master']);
  let isPaired = paired;
  if (isPaired === undefined) {
    const cavesPath = join(cluster, 'Caves');
    const cavesInfo = await lstat(cavesPath).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (cavesInfo) {
      if (!cavesInfo.isDirectory() || cavesInfo.isSymbolicLink()) throw new Error(`Owned save path must contain real directories: ${cavesPath}`);
      const checks = await Promise.all(['save', 'saveindex'].map(name =>
        lstat(join(cavesPath, name)).catch(error => { if (error.code === 'ENOENT') return null; throw error; })));
      isPaired = checks.some(Boolean);
    } else {
      isPaired = false;
    }
  }
  await mkdir(root, { recursive: true, mode: 0o700 });
  const copyShard = async (sourceDir, destDir, label) => {
    let copied = 0;
    const before = await saveHashes(sourceDir);
    await mkdir(destDir, { recursive: true, mode: 0o700 });
    for (const name of ['save', 'saveindex']) {
      const source = join(sourceDir, name);
      const info = await lstat(source).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
      if (!info) continue;
      await rejectLinks(source);
      await cp(source, join(destDir, name), { recursive: true, errorOnExist: true, force: false });
      copied += 1;
    }
    if (!copied) throw new Error(`No owned ${label.toLowerCase()} save state was found to archive; rollback refused.`);
    const verified = await saveHashes(destDir);
    if (!sameHashes(before, verified)) throw new Error(`${label} archive SHA-256 verification failed; source changed or copy is corrupt.`);
    return { copied, files: verified };
  };
  if (!isPaired) {
    const master = await copyShard(masterDir, root, 'Master');
    await writeFile(join(root, 'rollback.json'), JSON.stringify({
      at: new Date().toISOString(), ...request, paired: false, copied: master.copied, verified: true,
      shards: { Master: master.files },
    }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    return root;
  }
  const cavesDir = await ownedDirectories(cluster, ['Caves']);
  const master = await copyShard(masterDir, join(root, 'Master'), 'Master');
  const caves = await copyShard(cavesDir, join(root, 'Caves'), 'Caves');
  await writeFile(join(root, 'rollback.json'), JSON.stringify({
    at: new Date().toISOString(), ...request, paired: true, copied: master.copied + caves.copied, verified: true,
    shards: { Master: master.files, Caves: caves.files },
  }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  return root;
}

export async function saveHashes(root) {
  const hashes = {};
  const walk = async (path, name) => {
    const info = await lstat(path);
    if (info.isSymbolicLink()) throw new Error('Trial save handling refuses symbolic links.');
    if (info.isDirectory()) {
      for (const child of (await readdir(path)).sort()) await walk(join(path, child), `${name}/${child}`);
    } else if (info.isFile()) hashes[name] = createHash('sha256').update(await readFile(path)).digest('hex');
    else throw new Error('Trial save handling requires regular files and directories.');
  };
  for (const name of ['save', 'saveindex']) {
    const path = join(root, name);
    const found = await lstat(path).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (found) await walk(path, name);
  }
  if (!Object.keys(hashes).length) throw new Error('No trial save files were found.');
  return hashes;
}

export function sameHashes(actual, expected) {
  return JSON.stringify(actual) === JSON.stringify(expected);
}

const checkpointIdPattern = /^[A-Za-z0-9_-]{1,80}$/;

export async function verifyPairedArchive(archiveRoot, expectedShards = null) {
  const root = resolve(archiveRoot);
  const masterDir = await ownedDirectories(root, ['Master']);
  const cavesDir = await ownedDirectories(root, ['Caves']);
  let expected = expectedShards;
  if (!expected) {
    const manifestFile = await readFile(join(root, 'checkpoint.json'), 'utf8')
      .catch(() => readFile(join(root, 'rollback.json'), 'utf8'));
    const parsed = JSON.parse(manifestFile);
    expected = {
      Master: parsed.shards?.Master?.files ?? parsed.shards?.Master,
      Caves: parsed.shards?.Caves?.files ?? parsed.shards?.Caves,
    };
  }
  if (!expected?.Master || !expected?.Caves) throw new Error('Paired archive manifest is missing Master or Caves SHA-256 hashes.');
  const actualMaster = await saveHashes(masterDir);
  const actualCaves = await saveHashes(cavesDir);
  if (!sameHashes(actualMaster, expected.Master)) throw new Error('Paired archive Master SHA-256 hash mismatch.');
  if (!sameHashes(actualCaves, expected.Caves)) throw new Error('Paired archive Caves SHA-256 hash mismatch.');
  return { Master: actualMaster, Caves: actualCaves };
}

export async function capturePairedCheckpoint({ storageRoot, clusterPath, checkpointId, label = null, operationId = null, metadata = {} }) {
  const root = resolve(storageRoot);
  const cluster = resolve(clusterPath ?? join(root, 'dst-dev', 'AgentDev'));
  if (!checkpointIdPattern.test(checkpointId ?? '')) throw new Error('Paired checkpoint id must contain 1–80 letters, digits, underscores or dashes.');
  if (label != null && !checkpointIdPattern.test(label)) throw new Error('Paired checkpoint label must contain 1–80 letters, digits, underscores or dashes.');
  await ownedDirectories(root, []);
  await ownedDirectories(cluster, ['Master']);
  await ownedDirectories(cluster, ['Caves']);
  const checkpointsRoot = await ownedDirectories(root, ['paired-checkpoints'], true);
  const targetDir = join(checkpointsRoot, checkpointId);
  const exists = await lstat(targetDir).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (exists) throw new Error(`Paired checkpoint already exists: ${checkpointId}`);
  const createdAt = new Date().toISOString();
  await archiveSaveState(cluster, targetDir, {
    kind: 'paired-checkpoint', checkpoint_id: checkpointId, label, operation_id: operationId,
  }, { paired: true });
  const rollbackManifest = JSON.parse(await readFile(join(targetDir, 'rollback.json'), 'utf8'));
  const verified = await verifyPairedArchive(targetDir, rollbackManifest.shards);
  const manifest = {
    version: 1,
    kind: 'dst-paired-checkpoint',
    storage_root: root,
    cluster_path: cluster,
    checkpoint_id: checkpointId,
    label,
    operation_id: operationId,
    created_at: createdAt,
    metadata,
    shards: {
      Master: { ...(metadata.Master ?? {}), files: verified.Master },
      Caves: { ...(metadata.Caves ?? {}), files: verified.Caves },
    },
  };
  await writeFile(join(targetDir, 'checkpoint.json'), JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  return { ...manifest, path: targetDir };
}

export async function restorePairedCheckpointOnDisk({ storageRoot, clusterPath, checkpointId, failedArchiveDir, request = {}, holdLease = true }) {
  const root = resolve(storageRoot);
  const cluster = resolve(clusterPath ?? join(root, 'dst-dev', 'AgentDev'));
  if (!checkpointIdPattern.test(checkpointId ?? '')) throw new Error('Paired checkpoint id is required for rollback.');
  const lease = holdLease ? await claimServerStorage(root) : null;
  try {
    const checkpointDir = await ownedDirectories(root, ['paired-checkpoints', checkpointId]);
    const manifestPath = join(checkpointDir, 'checkpoint.json');
    const manifestStat = await lstat(manifestPath);
    if (!manifestStat.isFile() || manifestStat.isSymbolicLink()) throw new Error('Paired checkpoint manifest must be a regular file.');
    const manifest = JSON.parse(await readFile(manifestPath, 'utf8'));
    if (manifest.kind !== 'dst-paired-checkpoint' || manifest.version !== 1
      || manifest.storage_root !== root || manifest.checkpoint_id !== checkpointId) {
      throw new Error('Paired checkpoint manifest does not match this owned storage directory.');
    }
    const expected = await verifyPairedArchive(checkpointDir, {
      Master: manifest.shards?.Master?.files,
      Caves: manifest.shards?.Caves?.files,
    });
    const liveMaster = await ownedDirectories(cluster, ['Master']);
    const liveCaves = await ownedDirectories(cluster, ['Caves']);
    const failedHashes = {
      Master: await saveHashes(liveMaster),
      Caves: await saveHashes(liveCaves),
    };
    const archiveTarget = resolve(failedArchiveDir ?? join(root, 'failed-branches', `${checkpointId}-${randomUUID()}`));
    if (archiveTarget === cluster || archiveTarget.startsWith(cluster + sep)) {
      throw new Error('Failed-branch archive must be outside the live cluster.');
    }
    await mkdir(archiveTarget, { recursive: true, mode: 0o700 });
    const archiveMaster = await ownedDirectories(archiveTarget, ['Master'], true);
    const archiveCaves = await ownedDirectories(archiveTarget, ['Caves'], true);
    for (const [shardName, sourceDir, destDir] of [['Master', liveMaster, archiveMaster], ['Caves', liveCaves, archiveCaves]]) {
      for (const name of ['save', 'saveindex']) {
        const source = join(sourceDir, name);
        const info = await lstat(source).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
        if (!info) continue;
        await rejectLinks(source);
        await rename(source, join(destDir, name));
      }
      const archived = await saveHashes(destDir);
      if (!sameHashes(archived, failedHashes[shardName])) {
        throw new Error(`Failed-branch ${shardName} archive SHA-256 verification failed; paired restoration stopped.`);
      }
    }
    await writeFile(join(archiveTarget, 'rollback.json'), JSON.stringify({
      at: new Date().toISOString(), ...request, kind: 'failed-branch-archive', paired: true,
      parent_checkpoint: checkpointId, verified: true, shards: failedHashes,
    }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    for (const [shardName, liveDir] of [['Master', liveMaster], ['Caves', liveCaves]]) {
      const srcDir = join(checkpointDir, shardName);
      for (const name of ['save', 'saveindex']) {
        const source = join(srcDir, name);
        const info = await lstat(source).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
        if (!info) continue;
        await cp(source, join(liveDir, name), { recursive: true, force: false, errorOnExist: true });
      }
      const restored = await saveHashes(liveDir);
      if (!sameHashes(restored, expected[shardName])) {
        throw new Error(`Restored ${shardName} save SHA-256 hashes differ from paired checkpoint ${checkpointId}.`);
      }
    }
    await writeFile(join(archiveTarget, 'restoration.json'), JSON.stringify({
      at: new Date().toISOString(), checkpoint_id: checkpointId, label: manifest.label ?? null,
      failed_shards: failedHashes, restored_shards: expected, verified: true,
    }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    return {
      checkpoint_id: checkpointId,
      label: manifest.label ?? null,
      checkpoint_path: checkpointDir,
      checkpoint: manifest,
      failed_archive_path: archiveTarget,
      failed_shards: failedHashes,
      shards: expected,
      verified: true,
    };
  } finally {
    await lease?.release();
  }
}

export async function captureTrialBaseline(manifest) {
  await verifyTrialManifest(manifest.storage_root);
  if (!manifest.baseline?.world_id || !Number.isInteger(manifest.baseline.snapshot_id)) throw new Error('A completed native checkpoint is required before capturing its immutable baseline.');
  const source = await ownedDirectories(manifest.storage_root, ['dst-dev', 'AgentDev', 'Master']);
  const target = join(manifest.storage_root, 'prepared-baseline');
  const before = await saveHashes(source);
  await mkdir(target, { mode: 0o700 });
  await archiveSaveState(join(manifest.storage_root, 'dst-dev', 'AgentDev'), target, { kind: 'prepared-trial-baseline', world_id: manifest.baseline.world_id, snapshot_id: manifest.baseline.snapshot_id });
  const copied = await saveHashes(target);
  if (!sameHashes(before, copied) || !sameHashes(before, await saveHashes(source))) throw new Error('Trial baseline changed while being captured; no baseline was accepted.');
  await writeFile(join(target, 'hashes.json'), JSON.stringify(copied, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  return { files: copied, snapshot_id: manifest.baseline.snapshot_id };
}

export async function restoreTrialBaselineAfterExit(storageRoot) {
  const manifest = await verifyTrialManifest(storageRoot);
  if (!manifest.baseline) return { baseline_restored: false, reason: 'No prepared checkpoint exists yet.' };
  if (!manifest.baseline.saved_state?.files) throw new Error('Prepared trial baseline has no verified immutable save copy.');
  const baseline = await ownedDirectories(storageRoot, ['prepared-baseline']);
  const master = await ownedDirectories(storageRoot, ['dst-dev', 'AgentDev', 'Master']);
  const baselineHashes = await saveHashes(baseline);
  if (!sameHashes(baselineHashes, manifest.baseline.saved_state.files)) throw new Error('Immutable trial baseline hash mismatch; terminal saves were left untouched.');
  const terminalHashes = await saveHashes(master);
  const terminalArchive = await ownedDirectories(storageRoot, ['terminal-saves', randomUUID()], true);
  // The native process has exited. Moving its owned save subtrees preserves
  // every terminal save before any prepared state is copied back.
  for (const name of ['save', 'saveindex']) {
    const source = join(master, name);
    const found = await lstat(source).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (found) await rename(source, join(terminalArchive, name));
  }
  if (!sameHashes(await saveHashes(terminalArchive), terminalHashes)) throw new Error('Terminal trial archive verification failed; baseline restoration stopped.');
  for (const name of ['save', 'saveindex']) {
    const source = join(baseline, name);
    const found = await lstat(source).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (found) await cp(source, join(master, name), { recursive: true, force: false, errorOnExist: true });
  }
  if (!sameHashes(await saveHashes(master), baselineHashes)) throw new Error('Restored trial save hashes differ from the prepared checkpoint.');
  manifest.baseline.snapshot_id = manifest.baseline.saved_state.snapshot_id;
  await writeFile(join(storageRoot, 'trial-manifest.json'), JSON.stringify(manifest, null, 2) + '\n', { mode: 0o600 });
  await writeFile(join(terminalArchive, 'restoration.json'), JSON.stringify({ at: new Date().toISOString(), terminal: terminalHashes, restored: baselineHashes, snapshot_id: manifest.baseline.snapshot_id }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  return { baseline_restored: true, terminal_archive: terminalArchive };
}

export class ServerController extends EventEmitter {
  constructor({ child, output, storageRoot, clusterPath, trialManifest, lease, shard = 'Master', port = 10999, paired = false, onLog = () => {} }) {
    super(); Object.assign(this, { child, output, storageRoot, clusterPath, trialManifest, lease, shard, onLog });
    const logPath = join(clusterPath, shard, 'launcher.log');
    const peerName = shard === 'Master' ? 'Caves' : 'Master';
    const peerReady = new RegExp(`World \\d+\\(${peerName}\\) is now connected`);
    this.peerConnected = !paired;
    this.operations = new Map(); this.pending = new Map(); this.queue = Promise.resolve();
    this.exited = false; this.stopping = false; this.readinessTail = ''; this.networkStarted = false; this.worldLoaded = false;
    this.ready = new Promise((resolveReady, rejectReady) => { this.resolveReady = resolveReady; this.rejectReady = rejectReady; });
    this.ready.catch(() => {}); // Readiness may be awaited after the child emits its first event.
    this.exit = new Promise(resolveExit => { this.resolveExit = resolveExit; });
    this.parser = new ConsoleMessages(packet => this.accept(packet), event => this.emit('trial', event));
    this.readyTimer = setTimeout(() => this.rejectReady(new Error(`${shard} did not report readiness. Inspect its private launcher log.`)), paired ? 240_000 : 90_000);
    this.readyTimer.unref();
    const capture = chunk => {
      output.write(chunk);
      const text = this.readinessTail + chunk.toString('utf8');
      this.readinessTail = text.slice(-1024);
      this.networkStarted ||= text.includes(`Online Server Started on port: ${port}`);
      this.worldLoaded ||= text.includes('Telling Client our new session identifier:');
      this.peerConnected ||= peerReady.test(text);
      if (paired && this.stopping) {
        const saveText = (this.shutdownTail ?? '') + chunk.toString('utf8');
        this.shutdownTail = saveText.slice(-256);
        const saved = /Serializing world:\s*(session\/[A-Fa-f\d]+\/\d+)(?=\s)/.exec(saveText);
        if (saved) this.savedSessionFile = saved[1];
      }
      if (!this.announced && this.networkStarted && this.worldLoaded && this.peerConnected) {
        this.announced = true; clearTimeout(this.readyTimer);
        this.onLog(`DST ${paired ? shard + ' shard' : 'server'} ready; pid=${child.pid}; address=127.0.0.1:${port}; log=${logPath}`);
        this.resolveReady(this); this.emit('ready');
      }
      try { this.parser.push(chunk); } catch (error) { this.abortPending(error); this.emit('control_error', error); }
    };
    child.stdout.on('data', capture); child.stderr.on('data', capture);
    child.once('spawn', () => onLog(`Starting DST ${shard}; pid=${child.pid}; log=${logPath}`));
    child.once('error', async error => {
      this.rejectReady(error); this.abortPending(error);
      if (!child.pid) {
        this.exited = true; clearTimeout(this.readyTimer); output.end();
        try { await this.lease?.release(); } catch (releaseError) { error = new Error(`${error.message}; ${releaseError.message}`); }
        this.resolveExit({ code: null, signal: null, saved: false, error: error.message });
      }
    });
    child.once('exit', async (code, signal) => {
      this.exited = true; clearTimeout(this.readyTimer); clearTimeout(this.forceStopTimer); output.end();
      const result = { code, signal, saved: this.stopping && code === 0 ? true : null };
      if (paired && result.saved) {
        try {
          if (this.forcedStop || !this.savedSessionFile) throw new Error(`${shard} did not serialize a world on graceful shutdown.`);
          const file = join(clusterPath, shard, 'save', this.savedSessionFile);
          for (const path of [file, file + '.meta']) {
            const info = await lstat(path);
            if (!info.isFile() || !info.size) throw new Error(`${shard} snapshot is missing world data or metadata.`);
          }
          result.snapshot = this.savedSessionFile;
        } catch (error) { result.saved = false; result.error = error.message; }
      }
      this.rejectReady(new Error(`Server exited before readiness: ${code ?? signal}`));
      this.abortPending(new Error(`Server exited: ${code ?? signal}`));
      onLog(`DST server exited; code=${code ?? 'none'}; signal=${signal ?? 'none'}`);
      // Even a pre-readiness authentication failure can write save/profile.
      // Actual child exit plus the exclusive lease, rather than readiness,
      // authorizes archival/restoration of this owned trial's terminal files.
      if (this.trialManifest) {
        try {
          if (!this.lease) throw new Error('Trial has no exclusive storage owner; baseline restoration refused.');
          await this.lease.assertOwned();
          Object.assign(result, await restoreTrialBaselineAfterExit(this.storageRoot));
          onLog(result.baseline_restored ? 'Terminal trial saves archived; immutable prepared checkpoint restored and hash-verified.' : 'Trial stopped before baseline preparation; native saves retained.');
        } catch (error) { result.error = error.message; onLog(`Trial baseline restoration failed: ${error.message}`); }
      }
      try { await this.lease?.release(); } catch (error) { result.error = `${result.error ?? 'Storage lock release failed'}; ${error.message}`; }
      this.resolveExit(result); this.emit('exit', result);
    });
  }

  accept(packet) {
    const entry = this.pending.get(packet.id);
    if (!entry) return;
    if (typeof packet.ok !== 'boolean') entry.reject(new Error('Server control response lacks success status.'));
    else if (packet.ok) entry.resolve(packet.result);
    else entry.reject(new Error(`Server ${entry.op} failed: ${packet.error ?? 'unknown native error'}`));
    clearTimeout(entry.timer); this.pending.delete(packet.id);
  }

  abortPending(error) {
    for (const item of this.pending.values()) { clearTimeout(item.timer); item.reject(error); }
    this.pending.clear();
  }

  sendRecord(record, request, timeoutMs) {
    return new Promise((resolveResult, rejectResult) => {
      const timer = setTimeout(() => {
        this.pending.delete(record.id);
        const reason = record.id === request.id ? 'outcome is unknown. Do not retry with a new id.' : 'the operation was not dispatched.';
        rejectResult(new Error(`Server ${request.op} acknowledgment timed out; ${reason}`));
      }, timeoutMs);
      this.pending.set(record.id, { op: request.op, resolve: resolveResult, reject: rejectResult, timer });
      this.child.stdin.write(record.source + '\n', error => {
        if (!error) return;
        clearTimeout(timer); this.pending.delete(record.id); rejectResult(error);
      });
    });
  }

  request(input, { timeoutMs = 30_000 } = {}) {
    const request = validateOperation({ ...input, id: input?.id ?? randomUUID() }, { trial: Boolean(this.trialManifest) });
    if (request.run_id && request.run_id !== this.trialManifest?.run_id) return Promise.reject(new Error('Trial operation run_id differs from the verified manifest.'));
    const fingerprint = JSON.stringify(request), previous = this.operations.get(request.id);
    if (previous) return previous.fingerprint === fingerprint ? previous.promise : Promise.reject(new Error('Operation id was reused with different arguments.'));
    delete request.prefabs;
    const promise = this.queue.then(async () => {
      if (this.exited || this.stopping && request.op !== 'shutdown') throw new Error('The owned server is not accepting operations.');
      if (request.op === 'rollback' && !this.trialManifest) await archiveSaveState(this.clusterPath, join(this.storageRoot, 'rollback-evidence', request.id), request);
      if (request.op === 'shutdown') { this.stopping = true; this.armShutdownTimeout(); }
      let result;
      for (const record of operationConsoleRecords(request, { trial: Boolean(this.trialManifest) })) {
        if (this.exited || (this.stopping && request.op !== 'shutdown')) throw new Error('The owned server stopped before the operation was dispatched.');
        result = await this.sendRecord(record, request, timeoutMs);
      }
      this.emit('operation', { request, result }); return result;
    });
    this.queue = promise.catch(() => {});
    this.operations.set(request.id, { fingerprint, promise });
    while (this.operations.size > 512) this.operations.delete(this.operations.keys().next().value);
    return promise;
  }

  async shutdown() {
    if (this.exited) return this.exit;
    if (!this.stopping) {
      this.onLog(this.trialManifest ? 'Stopping trial server; terminal saves will be archived before restoring its prepared baseline.' : 'Saving and stopping DST server.');
      this.stopping = true;
      this.child.stdin.write(`c_shutdown(${this.trialManifest ? 'false' : 'true'})\n`);
      this.armShutdownTimeout();
    }
    return this.exit;
  }

  armShutdownTimeout() {
    if (this.forceStopTimer) return;
    this.forceStopTimer = setTimeout(() => { this.forcedStop = true; this.onLog('Graceful shutdown timed out; sending SIGTERM. A clean save is not confirmed.'); this.child.kill('SIGTERM'); }, 15_000);
    this.forceStopTimer.unref();
  }
}

export async function startGameServer({ storageRoot = process.env.DST_STORAGE_ROOT ?? localRoot, trial = false, onLog = console.log } = {}) {
  storageRoot = resolve(storageRoot);
  const trialManifest = trial ? await verifyTrialManifest(storageRoot) : null;
  await ownedDirectories(storageRoot, ['dst-dev', 'AgentDev', 'Master']);
  const lease = await claimServerStorage(storageRoot);
  try {
  if (trialManifest?.baseline) {
    await ownedDirectories(storageRoot, ['prepared-baseline']);
    const expected = trialManifest.baseline.saved_state?.files;
    if (!expected || !sameHashes(await saveHashes(join(storageRoot, 'prepared-baseline')), expected)
      || !sameHashes(await saveHashes(join(storageRoot, 'dst-dev', 'AgentDev', 'Master')), expected)) throw new Error('Trial storage does not match its verified prepared baseline; startup refused.');
  }
  if (!trial) {
    const found = await stat(join(storageRoot, 'trial-manifest.json')).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
    if (found) throw new Error('Use the combat trial runner for manifested trial storage.');
  }
  const clusterPath = join(storageRoot, 'dst-dev', 'AgentDev');
  const { serverExecutable, serverCwd } = resolveGamePaths();
  await access(serverExecutable, constants.X_OK).catch(error => { throw new Error(`Cannot execute installed DST server: ${serverExecutable}`, { cause: error }); });
  const token = await stat(join(clusterPath, 'cluster_token.txt')).catch(error => { if (error.code === 'ENOENT') return null; throw error; });
  if (!token?.isFile() || token.size === 0) throw new Error(`A nonempty Klei token is required at ${join(clusterPath, 'cluster_token.txt')}.`);
  const config = await readFile(join(clusterPath, 'cluster.ini'), 'utf8');
  const paired = /^\s*shard_enabled\s*=\s*true\s*$/mi.test(config);
  if (paired && trial) throw new Error('Combat fixtures require single-shard trial storage.');
  if (paired) {
    await ownedDirectories(storageRoot, ['dst-dev', 'AgentDev', 'Caves']);
    for (const file of ['Caves/server.ini', 'Caves/worldgenoverride.lua']) await access(join(clusterPath, file));
  }
  await access(join(clusterPath, 'Master/server.ini'));
  const launch = (shard, port) => {
    const output = createWriteStream(join(clusterPath, shard, 'launcher.log'), { flags: 'a', mode: 0o600 });
    const child = spawn(serverExecutable, ['-persistent_storage_root', storageRoot, '-conf_dir', 'dst-dev', '-cluster', 'AgentDev', '-shard', shard, '-bind_ip', '127.0.0.1', '-port', String(port), '-console', '-monitor_parent_process', String(process.pid)], { cwd: serverCwd, stdio: ['pipe', 'pipe', 'pipe'] });
    return new ServerController({ child, output, storageRoot, clusterPath, trialManifest, lease: paired ? null : lease, shard, port, paired, onLog });
  };
  const master = launch('Master', 10999);
  if (!paired) return master;
  let caves;
  try { caves = launch('Caves', 11000); }
  catch (error) { await master.shutdown(); throw error; }
  return new CaveCluster(master, caves, lease, onLog);
  } catch (error) { await lease.release(); throw error; }
}
