import { randomUUID } from 'node:crypto';
import { SurvivalTasks } from './tasks.mjs';
import { PlaySessions } from './play.mjs';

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
    this.pendingStop = null;
    this.tasks = new SurvivalTasks(this);
    this.play = new PlaySessions(this);
  }

  expire() {
    const job = this.active;
    if (job && this.clock() > job.deadline) {
      this.finish(job, 'failed', undefined, 'Action timed out; observe the game before retrying.');
      if (job.verb !== 'join') this.pendingStop = this.session;
    }
    this.tasks.expire();
    this.play.expire();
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
      active_task: this.tasks.active ? this.tasks.public(this.tasks.active) : null,
      active_play: this.play.active ? this.play.public(this.play.active) : null,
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
      result: job.result, error: job.error, args: { ...job.args, ...(job.args?.password ? { password: '[redacted]' } : {}) },
    };
  }

  action(id) {
    this.expire();
    const job = this.actions.get(id);
    if (!job) throw new Error(`Unknown action: ${id}`);
    return this.publicAction(job);
  }

  cancelNative(reason) {
    if (this.active) this.finish(this.active, 'cancelled', undefined, reason);
    this.pendingStop = this.session;
  }

  command(verb, args, { taskId, playId } = {}) {
    const state = this.snapshot();
    if (!state.connected && (verb !== 'stop' || !this.session)) throw new Error('DST client bridge is disconnected. Open DST with the local mod enabled.');
    if (verb === 'join' && state.lifecycle !== 'frontend') throw new Error('Join requires the authenticated main menu.');
    if (verb === 'select_character' && state.lifecycle !== 'character_select') throw new Error('Character selection is not open.');
    if (['move_to', 'harvest', 'work', 'craft', 'equip', 'unequip', 'eat', 'attack', 'toss_torch', 'ignite'].includes(verb) && state.lifecycle !== 'in_game') throw new Error('The player must be alive and in the game.');
    if (this.play.active && verb !== 'stop' && this.play.active.id !== playId
      && !(taskId === this.tasks.active?.id && this.tasks.active?.playId === this.play.active.id)) {
      throw new Error('Automatic play is active. Use dst_stop before taking manual control.');
    }
    if (this.tasks.active && verb !== 'stop' && this.tasks.active.id !== taskId) throw new Error('A survival task is active. Use dst_stop before taking manual control.');
    if (this.pendingStop && verb !== 'stop') throw new Error('Waiting for the game to acknowledge a stop.');
    if (this.active && verb !== 'stop') throw new Error(`Action ${this.active.id} is still ${this.active.status}. Wait or stop it first.`);
    if (verb === 'stop') {
      this.play.cancel();
      this.tasks.cancel();
      this.pendingStop = null;
      if (this.active) this.finish(this.active, 'cancelled', undefined, 'Cancelled by stop request.');
    }
    const job = {
      id: randomUUID(), verb, args, status: 'queued',
      created_at: this.clock(), deadline: this.clock() + (verb === 'attack' ? 95000 : 45000),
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
      this.play.sessionChanged(data.session, data.lifecycle);
      if (this.session) this.retired.add(this.session);
      const job = this.active;
      if (job && job.verb !== 'join') this.finish(job, 'failed', undefined, 'Game session changed; observe before issuing another action.');
      if (this.tasks.active) this.tasks.finish(this.tasks.active, 'failed', 'Game session changed; task cannot resume in another world.');
      this.pendingStop = null;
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
    // A resumed player entity can replicate before the loading UI releases
    // controls. Keep join pending until ordinary gameplay actions are usable.
    const joinReady = this.lifecycle === 'character_select'
      || (this.lifecycle === 'in_game' && !this.observation.observation_failed
        && this.observation.player?.controls_enabled === true);
    if (this.active?.verb === 'join' && this.active.status === 'connecting' && joinReady) {
      this.finish(this.active, 'succeeded', { lifecycle: this.lifecycle });
    }
    if (this.pendingStop === this.session && !this.active) {
      // Cancellation must reach native controls, including after a disconnected
      // client reconnects. A bridge-only terminal result cannot stop walking.
      const stop = { id: randomUUID(), verb: 'stop', args: {}, status: 'queued',
        created_at: this.clock(), deadline: this.clock() + 45000, session: this.session };
      this.pendingStop = null;
      this.actions.set(stop.id, stop);
      this.active = stop;
    }
    try { this.tasks.update(); this.play.update(); }
    catch (error) {
      if (this.tasks.active) this.tasks.finish(this.tasks.active, 'failed', `Survival planner failed: ${error.message}`);
      if (this.play.active) this.play.fail(`Automatic play failed: ${error.message}`, 'planner_error');
      this.cancelNative('Survival planner failed; native stop requested.');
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
