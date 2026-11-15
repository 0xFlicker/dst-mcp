import { randomUUID } from 'node:crypto';
import { createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt } from './survival.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);

// Runs from fresh game exchanges, never from MCP status polling. The game owns
// each small action; this controller owns prerequisites and bounded goal work.
export class SurvivalTasks {
  constructor(bridge) {
    this.bridge = bridge;
    this.jobs = new Map();
    this.active = null;
  }

  public(job) {
    return {
      id: job.id, goal: job.goal, status: job.status, reason: job.reason,
      created_at: job.created_at, finished_at: job.finished_at,
      deadline: job.deadline, steps: job.steps, child_action: job.child,
      plan: job.plan, recent_actions: job.history,
    };
  }

  finish(job, status, reason) {
    job.status = status;
    job.reason = reason;
    job.finished_at = this.bridge.clock();
    if (this.active === job) this.active = null;
    this.bridge.trace({ event: 'task_result', task: this.public(job) });
  }

  start(goal, timeoutSeconds) {
    const state = this.bridge.snapshot();
    if (!state.connected || state.lifecycle !== 'in_game') throw new Error('A survival task requires a connected, living player.');
    if (this.active || this.bridge.active) throw new Error('Another action or task is active. Wait or use dst_stop first.');
    if (state.observation.observation_failed) throw new Error('Game observation failed; repair the mod before starting a task.');
    const job = {
      id: randomUUID(), goal, status: 'running', session: state.session,
      created_at: this.bridge.clock(), deadline: this.bridge.clock() + timeoutSeconds * 1000,
      steps: 0, child: null, history: [], memory: createSurvivalMemory(state.observation, goal),
      lastHealth: state.observation.player?.health?.current,
      reason: 'Waiting for the next fresh game observation.',
    };
    this.jobs.set(job.id, job);
    this.active = job;
    while (this.jobs.size > 50) this.jobs.delete(this.jobs.keys().next().value);
    this.bridge.trace({ event: 'task_started', task: this.public(job) });
    return this.public(job);
  }

  status(id) {
    this.bridge.expire();
    const job = this.jobs.get(id);
    if (!job) throw new Error(`Unknown task: ${id}`);
    return this.public(job);
  }

  cancel(reason = 'Stopped by agent.') {
    if (this.active) this.finish(this.active, 'cancelled', reason);
  }

  expire() {
    const job = this.active;
    if (!job) return;
    const b = this.bridge;
    if (b.clock() > job.deadline || b.clock() - b.lastSeen >= 5000) {
      this.finish(job, 'failed', b.clock() > job.deadline
        ? 'Task reached its time budget; stopped. Observe before continuing.'
        : 'Game telemetry disconnected; task stopped and will not resume automatically.');
      b.cancelNative('Survival task stopped.');
    }
  }

  update() {
    const job = this.active;
    if (!job) return;
    const b = this.bridge;
    if (job.session !== b.session || b.lifecycle !== 'in_game' || b.observation.observation_failed) {
      this.finish(job, 'failed', 'Game session, lifecycle, or observation changed; task stopped.');
      b.cancelNative('Survival task lost its player.');
      return;
    }
    const health = b.observation.player?.health?.current;
    if (Number.isFinite(health) && Number.isFinite(job.lastHealth) && health < job.lastHealth - 9) {
      this.finish(job, 'failed', `Health fell from ${job.lastHealth} to ${health}; take control and inspect the danger before continuing.`);
      b.cancelNative('Unexpected damage interrupted autonomous play.');
      return;
    }
    if (Number.isFinite(health)) job.lastHealth = health;
    const child = job.child && b.actions.get(job.child);
    if (child && !terminal.has(child.status)) {
      if (['harvest', 'work', 'move_to'].includes(child.verb)) {
        const interrupt = survivalInterrupt(b.observation);
        if (interrupt && (interrupt.terminal || !interrupt.kind || interrupt.kind !== job.plan?.safety)) {
          job.reason = interrupt.reason;
          if (interrupt.terminal) this.finish(job, 'failed', interrupt.reason);
          b.cancelNative(interrupt.reason);
        }
      }
      return;
    }
    if (child) {
      // A deliberate safety interruption is not a failed resource/path attempt.
      if (child.status !== 'cancelled') job.memory = recordSurvivalResult(job.memory, child, b.observation);
      job.history.push(b.publicAction(child));
      if (job.history.length > 20) job.history.shift();
      job.child = null;
      job.steps += 1;
    }
    if (b.active || b.pendingStop) return;
    if (job.steps >= 300) {
      this.finish(job, 'failed', 'Task reached 300 actions; inspect progress before continuing.');
      b.cancelNative('Task action budget exhausted.');
      return;
    }
    const plan = planSurvival(b.observation, job.goal, job.memory);
    job.plan = plan;
    job.reason = plan.reason;
    if (plan.status === 'succeeded') this.finish(job, 'succeeded', plan.reason);
    else if (plan.status === 'blocked') this.finish(job, 'failed', plan.reason);
    else if (plan.command) {
      const action = b.command(plan.command.verb, plan.command.args, { taskId: job.id });
      job.child = action.id;
    }
  }
}
