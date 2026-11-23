import { mkdir, readFile, rename, stat, unlink, writeFile } from 'node:fs/promises';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';
import { restoreNavigation, seedLandmarkHints, snapshotNavigation, worldNavigationKey } from './navigation.mjs';

const maxWorlds = 8;
const maxFileBytes = 8 * 1024 * 1024;
const flushDelayMs = 5000;
const validKey = key => typeof key === 'string' && key.length > 0 && key.length <= 512;

// Only witnessed spatial knowledge belongs here. Native targets and live
// command ownership are removed by the navigation snapshot boundary.
export class NavigationStore {
  static async open(path, { onError = error => console.error(error.message) } = {}) {
    let rows = [];
    try {
      const info = await stat(path);
      if (!info.isFile() || info.size > maxFileBytes) throw new Error('Expected a map file smaller than 8 MiB.');
      const value = JSON.parse(await readFile(path, 'utf8'));
      if (!value || !Array.isArray(value.worlds) || value.worlds.length > maxWorlds) throw new Error('Expected at most eight world maps.');
      const keys = new Set();
      rows = value.worlds.map(row => {
        if (!row || !validKey(row.key) || keys.has(row.key)) throw new Error('Invalid or duplicate world-map key.');
        keys.add(row.key);
        return [row.key, restoreNavigation(row.navigation)];
      });
    } catch (error) {
      if (error.code !== 'ENOENT') throw new Error(`Cannot load witnessed map memory at ${path}: ${error.message}`, { cause: error });
    }
    return new NavigationStore(path, rows, onError);
  }

  constructor(path, rows, onError) {
    this.path = path;
    this.worlds = new Map(rows.map(([key, navigation]) => [key, { navigation, encoded: JSON.stringify(navigation) }]));
    this.onError = onError;
    this.pending = Promise.resolve();
    this.timer = null;
    this.dirty = false;
    this.failure = null;
    this.closed = false;
  }

  get(key) {
    if (this.failure) throw this.failure;
    const value = this.worlds.get(key);
    return value ? structuredClone(value.navigation) : undefined;
  }

  // A following observation in the same session dates the selected public
  // landmarks and the surveyed approaches carried with them.
  seedCheckpointLandmarks(key, checkpointClock, mapRow, observationRow, prefabs) {
    const map = mapRow?.value, state = observationRow?.name === 'dst_play_status'
      ? observationRow.value?.state : observationRow?.value;
    const o = state?.observation, world = o?.world;
    const mapAt = Date.parse(mapRow?.at), observedAt = Date.parse(observationRow?.at);
    const memory = this.get(key);
    if (!memory || mapRow?.name !== 'dst_map' || !['dst_play_status','dst_observe'].includes(observationRow?.name)
      || map?.world_key !== key || worldNavigationKey(world) !== key || !map?.session || state?.session !== map.session
      || map.lifecycle !== 'in_game' || state.lifecycle !== 'in_game' || !map.connected || !state.connected
      || !Number.isFinite(mapAt) || !Number.isFinite(observedAt) || observedAt < mapAt || !Array.isArray(map.structures))
      throw new Error('Checkpoint landmarks require a stored world and ordered public map and observation from its same shard and session.');
    const clock = world.day + world.time;
    if (!Number.isSafeInteger(world.day) || world.day < 1 || !Number.isFinite(world.time) || world.time < 0 || world.time >= 1
      || !Number.isFinite(checkpointClock) || clock > checkpointClock || !Number.isFinite(memory.last_day) || checkpointClock > memory.last_day)
      throw new Error('Landmark observation exceeds the verified checkpoint or the restored survivor clock.');
    const { memory: seeded, added } = seedLandmarkHints(memory, map.structures, clock, prefabs, map.nodes, map.station_surveys);
    this.set(key, seeded);
    return added;
  }

  set(key, navigation) {
    if (this.failure) throw this.failure;
    if (this.closed) throw new Error('Witnessed map memory is closed.');
    if (!validKey(key)) throw new Error('A valid world-map key is required.');
    const snapshot = snapshotNavigation(navigation);
    const encoded = JSON.stringify(snapshot);
    if (this.worlds.get(key)?.encoded === encoded) return this;
    this.worlds.delete(key);
    this.worlds.set(key, { navigation: snapshot, encoded });
    while (this.worlds.size > maxWorlds) this.worlds.delete(this.worlds.keys().next().value);
    this.dirty = true;
    if (!this.timer) {
      this.timer = setTimeout(() => {
        this.timer = null;
        void this.flush().catch(error => this.onError(error));
      }, flushDelayMs);
      this.timer.unref();
    }
    return this;
  }

  async flush() {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    if (this.failure) throw this.failure;
    if (!this.dirty) return this.pending;
    const payload = JSON.stringify({ worlds: [...this.worlds].map(([key, value]) => ({ key, navigation: value.navigation })) }) + '\n';
    if (Buffer.byteLength(payload) > maxFileBytes) throw new Error('Witnessed map memory exceeds the 8 MiB file limit.');
    this.dirty = false;
    const temporary = `${this.path}.${randomUUID()}.tmp`;
    const write = this.pending.then(async () => {
      try {
        await mkdir(dirname(this.path), { recursive: true, mode: 0o700 });
        await writeFile(temporary, payload, { flag: 'wx', mode: 0o600 });
        await rename(temporary, this.path);
      } catch (error) {
        try { await unlink(temporary); }
        catch (cleanupError) { if (cleanupError.code !== 'ENOENT') error = new AggregateError([error, cleanupError], 'Map write and temporary-file cleanup failed.'); }
        throw new Error(`Cannot persist witnessed map memory at ${this.path}: ${error.message}`, { cause: error });
      }
    }).catch(error => {
      this.failure = error;
      throw error;
    });
    this.pending = write;
    return write;
  }

  async close() {
    this.closed = true;
    await this.flush();
  }
}
