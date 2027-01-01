import { mkdirSync, writeFileSync, existsSync } from 'node:fs';
import { appendFile, mkdir, readFile, rename, writeFile } from 'node:fs/promises';
import { join } from 'node:path';
import { randomUUID } from 'node:crypto';

const pick = (obj, keys) => Object.fromEntries(keys.filter(k => obj?.[k] !== undefined).map(k => [k, obj[k]]));
const sanitizeRunId = value => {
  const clean = String(value ?? '').replace(/[^A-Za-z0-9._-]/g, '-').slice(0, 80);
  return clean && !clean.startsWith('.') ? clean : `run-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}`;
};
const redactArgs = args => {
  if (!args || typeof args !== 'object') return args;
  const out = { ...args };
  if ('password' in out) out.password = '[redacted]';
  return out;
};

// Size-capped, per-run trace rotator under <bridgeDir>/traces/<run_id>.jsonl
// with an atomic <bridgeDir>/trace.latest.json pointer. Never touches legacy trace.jsonl.
export class TraceRotator {
  constructor({ bridgeDir, runId = null, maxBytes = 256 * 1024 * 1024, clock = Date.now, onError = () => {} }) {
    if (!bridgeDir) throw new Error('TraceRotator requires bridgeDir.');
    this.bridgeDir = bridgeDir;
    this.tracesDir = join(bridgeDir, 'traces');
    this.pointerPath = join(bridgeDir, 'trace.latest.json');
    this.maxBytes = Math.max(1024, maxBytes);
    this.clock = clock;
    this.onError = onError;
    this.pending = Promise.resolve();
    this.failed = false;
    this.part = 1;
    this.bytes = 0;
    this.startedAt = new Date(this.clock()).toISOString();
    this.runId = sanitizeRunId(runId ?? `bridge-${this.startedAt.replace(/[:.]/g, '-').slice(0, 19)}`);
    this.dirReady = false;
    this.pointerWritten = false;
    this.filePath = this._filePath();
  }

  _fileName() {
    return this.part === 1 ? `${this.runId}.jsonl` : `${this.runId}.part${String(this.part).padStart(3, '0')}.jsonl`;
  }

  _filePath() {
    return join(this.tracesDir, this._fileName());
  }

  _pointerPayload() {
    const nowIso = new Date(this.clock()).toISOString();
    return {
      version: 1,
      run_id: this.runId,
      path: this.filePath,
      relative_path: `traces/${this._fileName()}`,
      part: this.part,
      started_at: this.startedAt,
      updated_at: nowIso,
      bytes: this.bytes,
    };
  }

  async _writePointer() {
    const tmp = join(this.bridgeDir, `.trace.latest.${process.pid}.${randomUUID().slice(0, 8)}.tmp`);
    await writeFile(tmp, JSON.stringify(this._pointerPayload(), null, 2) + '\n', { mode: 0o600 });
    await rename(tmp, this.pointerPath);
    this.pointerWritten = true;
  }

  _enqueue(fn) {
    if (this.failed) return this.pending;
    this.pending = this.pending.then(fn).catch(error => {
      if (!this.failed) {
        this.failed = true;
        this.onError(error);
      }
    });
    return this.pending;
  }

  write(entry) {
    if (this.failed) return;
    const at = new Date(this.clock()).toISOString();
    const line = JSON.stringify({ at, ...entry }) + '\n';
    const lineBytes = Buffer.byteLength(line, 'utf8');
    this._enqueue(async () => {
      if (!this.dirReady) {
        await mkdir(this.tracesDir, { recursive: true, mode: 0o700 });
        this.dirReady = true;
      }
      let rotated = !this.pointerWritten;
      if (this.bytes > 0 && this.bytes + lineBytes > this.maxBytes) {
        this.part += 1;
        this.bytes = 0;
        this.startedAt = at;
        this.filePath = this._filePath();
        rotated = true;
      }
      await appendFile(this.filePath, line, { mode: 0o600 });
      this.bytes += lineBytes;
      if (rotated) await this._writePointer();
    });
  }

  rotate(nextRunId) {
    const clean = sanitizeRunId(nextRunId);
    if (clean === this.runId && this.bytes === 0 && this.part === 1) return this.filePath;
    this._enqueue(async () => {
      if (!this.dirReady) {
        await mkdir(this.tracesDir, { recursive: true, mode: 0o700 });
        this.dirReady = true;
      }
      this.runId = clean;
      this.part = 1;
      this.bytes = 0;
      this.startedAt = new Date(this.clock()).toISOString();
      this.filePath = this._filePath();
      await writeFile(this.filePath, '', { flag: 'a', mode: 0o600 });
      await this._writePointer();
    });
    return join(this.tracesDir, `${clean}.jsonl`);
  }

  async flush() {
    this._enqueue(async () => {
      if (!this.dirReady) return;
      await this._writePointer();
    });
    await this.pending;
  }

  async close() {
    await this.flush();
  }
}

export async function resolveLatestTrace(bridgeDir) {
  const pointerPath = join(bridgeDir, 'trace.latest.json');
  try {
    const data = JSON.parse(await readFile(pointerPath, 'utf8'));
    if (typeof data?.path === 'string' && data.path) return data.path;
    if (typeof data?.relative_path === 'string' && data.relative_path) return join(bridgeDir, data.relative_path);
  } catch (error) {
    if (error.code !== 'ENOENT') throw error;
  }
  return join(bridgeDir, 'trace.jsonl');
}

// Structured decision logger writing strictly client-visible state to
// <expeditionsDir>/<run_id>/decisions.jsonl, joining dispatch context with terminal receipts.
export class DecisionLogger {
  constructor({ expeditionsDir = null, clock = Date.now, onError = () => {} } = {}) {
    this.expeditionsDir = expeditionsDir;
    this.clock = clock;
    this.onError = onError;
    this.pending = new Map();
    this.history = [];
    this.writeQueue = Promise.resolve();
    this.seq = 0;
  }

  _pathFor(runId) {
    if (!this.expeditionsDir) return null;
    return join(this.expeditionsDir, sanitizeRunId(runId), 'decisions.jsonl');
  }

  _append(runId, record) {
    this.history.push(record);
    if (this.history.length > 200) this.history.shift();
    const filePath = this._pathFor(runId);
    if (!filePath) return null;
    const dir = join(this.expeditionsDir, sanitizeRunId(runId));
    const line = JSON.stringify(record) + '\n';
    this.writeQueue = this.writeQueue.then(async () => {
      await mkdir(dir, { recursive: true, mode: 0o700 });
      await appendFile(filePath, line, { mode: 0o600 });
    }).catch(error => {
      this.onError(error);
    });
    return filePath;
  }

  logStandalone({ runContext, session, obsSeq, obsSummary, decision }) {
    const now = this.clock();
    const runId = sanitizeRunId(runContext?.run_id);
    const record = {
      version: 1,
      kind: 'standalone',
      decision_id: randomUUID(),
      seq: ++this.seq,
      run_id: runId,
      attempt_id: runContext?.attempt_id ?? 'attempt-1',
      is_restored: Boolean(runContext?.is_restored),
      parent_checkpoint: runContext?.parent_checkpoint ?? null,
      ts_utc: new Date(now).toISOString(),
      session: session ?? null,
      obs_seq: obsSeq ?? null,
      obs_summary: obsSummary ?? null,
      ...(decision.tag ? { tag: decision.tag } : {}),
      goal: decision.goal,
      alternatives: Array.isArray(decision.alternatives) ? decision.alternatives : [],
      chosen: decision.chosen,
      rationale: decision.rationale,
      expected: decision.expected,
      outcome: {
        status: 'logged',
        duration_ms: 0,
        receipt: null,
        interruptions: [],
        control_changes: [],
      },
    };
    const path = this._append(runId, record);
    return { decision_id: record.decision_id, run_id: runId, path, record };
  }

  startInline({ refType, refId, tool, args, runContext, session, obsSeq, obsSummary, decision }) {
    const now = this.clock();
    const key = `${refType}:${refId}`;
    const entry = {
      version: 1,
      kind: 'inline',
      decision_id: randomUUID(),
      seq: ++this.seq,
      ref_type: refType,
      ref_id: String(refId),
      run_id: sanitizeRunId(runContext?.run_id),
      attempt_id: runContext?.attempt_id ?? 'attempt-1',
      is_restored: Boolean(runContext?.is_restored),
      parent_checkpoint: runContext?.parent_checkpoint ?? null,
      dispatched_at: new Date(now).toISOString(),
      dispatched_ms: now,
      session: session ?? null,
      obs_seq: obsSeq ?? null,
      obs_summary: obsSummary ?? null,
      goal: decision.goal,
      alternatives: Array.isArray(decision.alternatives) ? decision.alternatives : [],
      chosen: { tool, args: redactArgs(args) },
      rationale: decision.rationale,
      expected: decision.expected,
      interruptions: [],
      control_changes: [],
    };
    this.pending.set(key, entry);
    return entry.decision_id;
  }

  recordInterruption(event) {
    if (!this.pending.size) return;
    const stamped = { at: new Date(this.clock()).toISOString(), ...event };
    for (const entry of this.pending.values()) {
      if (entry.interruptions.length < 32) entry.interruptions.push(stamped);
    }
  }

  recordControlChange(event) {
    if (!this.pending.size) return;
    const stamped = { at: new Date(this.clock()).toISOString(), ...event };
    for (const entry of this.pending.values()) {
      if (entry.control_changes.length < 32) entry.control_changes.push(stamped);
    }
  }

  completeInline(refType, refId, { status, receipt = null, error = null, obsSeq = null, obsSummary = null } = {}) {
    const key = `${refType}:${refId}`;
    const entry = this.pending.get(key);
    if (!entry) return null;
    this.pending.delete(key);
    const now = this.clock();
    const { dispatched_ms, interruptions, control_changes, ...base } = entry;
    const record = {
      ...base,
      completed_at: new Date(now).toISOString(),
      outcome: {
        status,
        duration_ms: Math.max(0, now - dispatched_ms),
        receipt,
        ...(error ? { error } : {}),
        ...(obsSeq != null ? { obs_seq: obsSeq } : {}),
        ...(obsSummary ? { obs_summary: obsSummary } : {}),
        interruptions,
        control_changes,
      },
    };
    this._append(entry.run_id, record);
    return record;
  }

  flushPending(reason = 'interrupted_shutdown') {
    const completed = [];
    for (const [key, entry] of [...this.pending.entries()]) {
      this.pending.delete(key);
      const now = this.clock();
      const { dispatched_ms, interruptions, control_changes, ...base } = entry;
      const record = {
        ...base,
        completed_at: new Date(now).toISOString(),
        outcome: {
          status: 'interrupted',
          duration_ms: Math.max(0, now - dispatched_ms),
          receipt: null,
          error: reason,
          interruptions,
          control_changes,
        },
      };
      this._append(entry.run_id, record);
      completed.push(record);
    }
    return completed;
  }

  async flush() {
    await this.writeQueue;
  }
}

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
      automation: {
        command: o.active_command?.verb,
        combat: o.combat_rl?.active,
        guardian: o.rl_policy?.active,
        native_rl: o.native_rl?.active,
        native_rl_risk: o.native_rl?.last_rl_policy
          ? {
              p_win: o.native_rl.last_rl_policy.p_win,
              p_death_5s: o.native_rl.last_rl_policy.p_death_5s,
              expected_dmg_5s: o.native_rl.last_rl_policy.expected_dmg_5s,
              specialist: o.native_rl.last_rl_policy.specialist,
            }
          : undefined,
      },
    });
  }
}
