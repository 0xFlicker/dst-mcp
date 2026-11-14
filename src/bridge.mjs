import { randomUUID } from 'node:crypto';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);

export class GameBridge {
  constructor({ clock = Date.now, trace = () => {} } = {}) {
    this.clock = clock;
    this.trace = trace;
    this.session = null;
    this.retired = new Set();
    this.sequence = -1;
    this.lastSeen = 0;
    this.lifecycle = 'disconnected';
    this.observation = {};
    this.actions = new Map();
    this.active = null;
  }

  expire() {
    const job = this.active;
    if (job && this.clock() > job.deadline) {
      this.finish(job, 'failed', undefined, 'Action timed out; observe the game before retrying.');
    }
  }

  snapshot() {
    this.expire();
    const age = this.session ? this.clock() - this.lastSeen : null;
    return {
      connected: age !== null && age < 5000,
      session: this.session,
      age_ms: age,
      lifecycle: this.lifecycle,
      observation: this.observation,
      active_action: this.active?.id ?? null,
    };
  }

  finish(job, status, result, error) {
    job.status = status;
    job.result = result;
    job.error = error;
    job.finished_at = this.clock();
    if (this.active === job) this.active = null;
    this.trace({ event: 'action_result', action: this.publicAction(job) });
  }

  publicAction(job) {
    return {
      id: job.id, verb: job.verb, status: job.status,
      created_at: job.created_at, finished_at: job.finished_at,
      result: job.result, error: job.error,
    };
  }

  action(id) {
    this.expire();
    const job = this.actions.get(id);
    if (!job) throw new Error(`Unknown action: ${id}`);
    return this.publicAction(job);
  }

  command(verb, args) {
    const state = this.snapshot();
    if (!state.connected) throw new Error('DST client bridge is disconnected. Open DST with the local mod enabled.');
    if (verb === 'join' && state.lifecycle !== 'frontend') throw new Error('Join requires the authenticated main menu.');
    if (verb === 'select_character' && state.lifecycle !== 'character_select') throw new Error('Character selection is not open.');
    if (['move_to', 'harvest'].includes(verb) && state.lifecycle !== 'in_game') throw new Error('The player must be alive and in the game.');
    if (this.active && verb !== 'stop') throw new Error(`Action ${this.active.id} is still ${this.active.status}. Wait or stop it first.`);
    if (verb === 'stop' && this.active) this.finish(this.active, 'cancelled', undefined, 'Cancelled by stop request.');
    const job = {
      id: randomUUID(), verb, args, status: 'queued',
      created_at: this.clock(), deadline: this.clock() + 45000,
      session: this.session,
    };
    this.actions.set(job.id, job);
    this.active = job;
    // Keep bounded recent command history, but never evict the active command.
    while (this.actions.size > 200) this.actions.delete(this.actions.keys().next().value);
    this.trace({ event: 'command', id: job.id, verb, args: { ...args, ...(args.password ? { password: '[redacted]' } : {}) } });
    return this.publicAction(job);
  }

  exchange(data) {
    this.expire();
    if (this.retired.has(data.session)) throw new Error('Stale client session');
    if (this.session !== data.session) {
      if (this.session) this.retired.add(this.session);
      const job = this.active;
      if (job && job.verb !== 'join') this.finish(job, 'failed', undefined, 'Game session changed; observe before issuing another action.');
      this.session = data.session;
      this.sequence = -1;
      this.trace({ event: 'session', session: data.session });
    }
    if (data.seq <= this.sequence) return { ack_seq: data.seq, command: null };
    this.sequence = data.seq;
    this.lastSeen = this.clock();
    this.lifecycle = data.lifecycle;
    this.observation = data.observation;
    for (const result of data.results) {
      const job = this.actions.get(result.id);
      if (!job || terminal.has(job.status)) continue;
      if (job.verb === 'join' && result.status === 'succeeded' && result.result?.connection_started) {
        job.status = 'connecting';
      } else {
        this.finish(job, result.status, result.result, result.error);
      }
    }
    if (this.active?.verb === 'join' && this.active.status === 'connecting' && ['character_select', 'in_game'].includes(this.lifecycle)) {
      this.finish(this.active, 'succeeded', { lifecycle: this.lifecycle });
    }
    const job = this.active;
    let command = null;
    if (job && ['queued', 'running'].includes(job.status) && job.session === this.session) {
      job.status = 'running';
      command = { id: job.id, verb: job.verb, args: job.args };
    }
    this.trace({ event: 'observation', session: this.session, seq: data.seq, lifecycle: this.lifecycle, observation: this.observation });
    return { ack_seq: data.seq, command };
  }
}
