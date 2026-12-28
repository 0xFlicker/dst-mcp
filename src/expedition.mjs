import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { appendFile } from 'node:fs/promises';
import { join } from 'node:path';

const pick = (obj, keys) => Object.fromEntries(keys.filter(k => obj?.[k] !== undefined).map(k => [k, obj[k]]));

// Use the accepted exchange stream. No extra client scans, server data, names or connection details.
export class Expedition {
  constructor(directory, config, build, now) {
    this.id = config.run_id;
    this.path = join(directory, this.id + '.timeline.jsonl');
    this.started = now;
    this.pending = Promise.resolve();
    this.stats = { samples: 0, discoveries: 0, error: null };
    this.tiles = new Map();
    mkdirSync(directory, { recursive: true });
    if (existsSync(join(directory, this.id + '.jsonl'))) throw Error('Demo already exists. Choose a fresh run ID.');
    writeFileSync(this.path, this.line('start', now, { version: 1, config, build }), { flag: 'wx', mode: 0o600 });
  }

  line(event, now, data) {
    return JSON.stringify({ event, run_id: this.id, recorded_at: new Date(now).toISOString(),
      elapsed_ms: now - this.started, ...data }) + '\n';
  }

  append(event, now, data) {
    if (this.stats.error) return;
    const line = this.line(event, now, data);
    this.pending = this.pending.then(() => appendFile(this.path, line)).catch(error => {
      this.stats.error = error.message;
      console.error('Expedition recording failed:', error.message);
    });
  }

  observe({ session, seq, lifecycle, observation: o }, now) {
    const shard = o.world?.shard;
    const changed = session !== this.session || lifecycle !== this.lifecycle || shard !== this.shard;
    const anchor = { session, seq, lifecycle, shard, ...pick(o.recording, ['frame_seq', 't', 'sim_t']) };
    if (o.recording?.failure) this.stats.client_error = o.recording.failure;
    if (changed) {
      this.append('transition', now, { ...anchor, adapter: o.adapter?.version });
      this.session = session;
      this.lifecycle = lifecycle;
      this.shard = shard;
      this.tiles.clear();
      this.inventory = null;
    }
    if (lifecycle !== 'in_game' && lifecycle !== 'ghost') return;
    if (o.observation_failed) return this.append('observation_failed', now, anchor);
    const inventory = JSON.stringify(o.inventory);
    if (inventory !== this.inventory) {
      this.append('inventory', now, { ...anchor, inventory: o.inventory });
      this.inventory = inventory;
    }
    const discoveries = [];
    for (const tile of Array.isArray(o.map_samples) ? o.map_samples : []) {
      const key = tile.x + ',' + tile.z;
      const value = JSON.stringify(tile);
      if (this.tiles.get(key) === value) continue;
      this.tiles.set(key, value);
      discoveries.push(tile);
    }
    if (discoveries.length) {
      this.append('map', now, { ...anchor, tiles: discoveries });
      this.stats.discoveries += discoveries.length;
    }
    if (!changed && now - this.lastSample < 450) return;
    this.lastSample = now;
    this.stats.samples++;
    this.stats.shard = shard;
    this.stats.day = o.world?.day;
    this.append('sample', now, {
      ...anchor, world: pick(o.world, ['day', 'phase', 'time', 'season', 'full_moon']),
      player: pick(o.player, ['prefab', 'x', 'z', 'skills', 'health', 'hunger', 'sanity', 'moving',
        'working', 'attacking', 'busy', 'in_light', 'movement_prediction']),
      ...pick(o, ['targets', 'mobs', 'structures', 'lights', 'threats', 'terrain', 'fog_frontiers',
        'watched_pois', 'obstacles', 'viewer_camera', 'controller', 'medallion_markers']),
      automation: { command: o.active_command?.verb, combat: o.combat_rl?.active, guardian: o.rl_policy?.active },
    });
  }
}
