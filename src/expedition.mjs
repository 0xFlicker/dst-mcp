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
    this.streams = new Map();
    this.history = [];
    this.stats.gaps = 0;
    this.stats.rollbacks = 0;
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

  // A final forced batch can arrive before its predecessor. Count distinct
  // committed frames and use the last observed sequence for closed sessions.
  stream(session) {
    if (!this.streams.has(session)) this.streams.set(session, {
      seen: new Set(), observed: 0, highest: 0, start: Infinity, end: -Infinity,
    });
    return this.streams.get(session);
  }

  finish(now) {
    this.closed = true;
    this.updateGaps();
    this.append('stop', now, {});
  }

  updateGaps() {
    let gaps = 0;
    for (const [key, stream] of this.streams) {
      const end = !this.closed && key === this.session ? stream.highest : Math.max(stream.highest, stream.observed);
      gaps += end - stream.seen.size;
    }
    this.stats.gaps = gaps;
  }

  committed(session, frames) {
    const stream = this.stream(session);
    for (const { seq, t, control } of frames) {
      if (!Number.isSafeInteger(seq) || seq < 1 || !Number.isFinite(t)) continue;
      if (stream.seen.has(seq)) continue;
      stream.seen.add(seq);
      stream.highest = Math.max(stream.highest, seq);
      stream.start = Math.min(stream.start, t);
      stream.end = Math.max(stream.end, t);
      if (control === 'combat' || control === 'guardian') this.stats.automated_frames = (this.stats.automated_frames ?? 0) + 1;
    }
    if (session === this.session && stream.end > stream.start) {
      this.stats.hz = +((stream.seen.size - 1) / (stream.end - stream.start)).toFixed(1);
    }
    this.updateGaps();
  }

  checkpoint(o, anchor, now) {
    const { day, time } = o.world ?? {};
    const { x, z, health } = o.player ?? {};
    const counts = o.inventory?.counts;
    if (![day, time, x, z, health?.current].every(Number.isFinite) || !counts) return;
    const clock = day + time;
    const items = JSON.stringify(Object.entries(counts).filter(([, n]) => n > 0).sort());
    const prev = this.history.at(-1);
    if (prev && prev.session !== anchor.session && prev.clock > clock + 0.01 && prev.shard === anchor.shard) {
      const match = this.history.findLast(h => h.shard === anchor.shard && h.day === day &&
        h.items === items && h.hp === health.current && Math.hypot(x-h.x, z-h.z) <= 4);
      this.append('possible_rollback', now, { ...anchor, from_day: prev.day, to_day: day,
        matched_elapsed_ms: match?.elapsed, inventory_position_hp_match: Boolean(match) });
      this.stats.rollbacks++;
    }
    this.history.push({ day, clock, session: anchor.session, shard: anchor.shard,
      x, z, hp: health.current, items, elapsed: now - this.started });
  }

  observe({ session, seq, lifecycle, observation: o }, now) {
    const shard = o.world?.shard;
    const changed = session !== this.session || lifecycle !== this.lifecycle || shard !== this.shard;
    const anchor = { session, seq, lifecycle, shard, ...pick(o.recording, ['frame_seq', 't', 'sim_t']) };
    if (o.recording?.run_id === this.id && Number.isSafeInteger(o.recording.frame_seq)) {
      this.stream(session).observed = o.recording.frame_seq;
    }
    if (o.recording?.failure) this.stats.client_error = o.recording.failure;
    if (changed) {
      this.append('transition', now, { ...anchor, adapter: o.adapter?.version });
      this.session = session;
      this.lifecycle = lifecycle;
      this.shard = shard;
      this.updateGaps();
      this.stats.hz = null;
      this.tiles.clear();
      this.inventory = null;
    }
    if (lifecycle !== 'in_game' && lifecycle !== 'ghost') return;
    if (o.observation_failed) return this.append('observation_failed', now, anchor);
    if (o.map_oracle) {
      const selection = JSON.stringify(o.map_oracle);
      if (changed || selection !== this.lastSelection) {
        this.append('oracle', now, { ...anchor, ...o.map_oracle });
        this.lastSelection = selection;
      }
      this.stats.map = o.map_oracle.backend;
    }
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
    this.checkpoint(o, anchor, now);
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
