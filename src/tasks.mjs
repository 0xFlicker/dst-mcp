import { randomUUID } from 'node:crypto';
import { createSurvivalMemory, planSurvival, recordSurvivalResult, survivalInterrupt, observedThreatWithin, retreatExits, safeRetreatRoute, isTransientBusyFailure } from './survival.mjs';
import { createNavigation, observeNavigation, forgetNavigationTarget, blockNavigationEdge } from './navigation.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);

// Runs from fresh game exchanges, never from MCP status polling. The game owns
// each small action; this controller owns prerequisites and bounded goal work.
export class SurvivalTasks {
  constructor(bridge) {
    this.bridge = bridge;
    this.jobs = new Map();
    this.active = null;
    this.navigation = createNavigation();
    this.navigationSession = null;
    this.observedAt = null;
  }

  public(job) {
    return {
      id: job.id, goal: job.goal, status: job.status, reason: job.reason,
      created_at: job.created_at, finished_at: job.finished_at,
      deadline: job.deadline, steps: job.steps, child_action: job.child,
      plan: job.plan, recent_actions: job.history,
      emergency_retreat: Boolean(job.emergency_retreat),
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
      created_at: this.bridge.clock(), deadline: timeoutSeconds == null ? null : this.bridge.clock() + timeoutSeconds * 1000,
      steps: 0, child: null, history: [], memory: createSurvivalMemory(state.observation, goal, this.navigation),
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
    if ((job.deadline !== null && b.clock() > job.deadline) || b.clock() - b.lastSeen >= 5000) {
      this.finish(job, 'failed', job.deadline !== null && b.clock() > job.deadline
        ? 'Task reached its time budget; stopped. Observe before continuing.'
        : 'Game telemetry disconnected; task stopped and will not resume automatically.');
      b.cancelNative('Survival task stopped.');
    }
  }

  update() {
    const b = this.bridge;
    if (this.navigationSession !== b.session) {
      this.navigation = createNavigation();
      this.navigationSession = b.session;
    } else if (this.observedAt !== null && b.clock() - this.observedAt >= 5000) {
      this.navigation = { ...this.navigation, last: null };
    }
    this.observedAt = b.clock();
    this.navigation = observeNavigation(this.navigation, b.observation);
    const job = this.active;
    if (!job) return;
    job.memory = { ...job.memory, navigation: this.navigation };
    const returnTarget = job.memory.return_target;
    const returnAnchor = returnTarget && this.navigation.nodes.find(node => node.id === returnTarget.anchor);
    if (returnTarget?.kind === 'frontier' && returnAnchor
      && Math.hypot(b.observation.player?.x - returnAnchor.x, b.observation.player?.z - returnAnchor.z) <= 2) {
      // Arriving at an old lookout is evidence that it was inspected, even if
      // threats still prevent exploring its direction. Do not ping-pong between
      // the same lookouts merely because the ranking changes after each leg.
      job.memory.inspected_frontiers = [...(job.memory.inspected_frontiers ?? []),
        { x: returnTarget.x, z: returnTarget.z }].slice(-64);
      job.memory.return_target = null;
    }
    if (job.session !== b.session || b.lifecycle !== 'in_game' || b.observation.observation_failed) {
      this.finish(job, 'failed', 'Game session, lifecycle, or observation changed; task stopped.');
      b.cancelNative('Survival task lost its player.');
      return;
    }
    const health = b.observation.player?.health?.current;
    const child = job.child && b.actions.get(job.child);
    const suddenDamage = Number.isFinite(health) && Number.isFinite(job.lastHealth) && health < job.lastHealth - 9;
    const nearbyThreat = observedThreatWithin(b.observation, 20);
    const closeThreat = observedThreatWithin(b.observation, 8.001);
    const continuingEscape = (job.goal.type === 'retreat' || job.emergency_retreat)
      && child?.verb === 'move_to' && !terminal.has(child.status)
      && safeRetreatRoute(b.observation, child.args, false, job.plan?.retreat_route);
    // A currently valid short remainder is still an escape even when the new
    // local exploration grid exposes no additional >=5-unit departure.
    const escapeAvailable = health > 0 && nearbyThreat
      && (continuingEscape || retreatExits(b.observation, job.memory).length > 0);
    if (suddenDamage && !escapeAvailable) {
      this.finish(job, 'failed', `Health fell from ${job.lastHealth} to ${health}; take control and inspect the danger before continuing.`);
      b.cancelNative('Unexpected damage interrupted autonomous play.');
      return;
    }
    if (Number.isFinite(health)) job.lastHealth = health;
    if ((closeThreat || suddenDamage) && job.goal.type !== 'retreat' && !job.emergency_retreat) {
      if (!escapeAvailable) {
        this.finish(job, 'failed', 'A close threat has no currently observed clear escape route; take control.');
        b.cancelNative('No observed emergency escape route.');
        return;
      }
      job.emergency_retreat = true;
      job.memory.return_target = null;
      job.reason = suddenDamage ? 'Damage with an observed threat; escape before resuming the task.'
        : 'A threat is close; escape before resuming the task.';
      if (child && !terminal.has(child.status)) {
        b.cancelNative(job.reason);
        return;
      }
    }
    const retreating = job.goal.type === 'retreat' || Boolean(job.emergency_retreat);
    if (child && !terminal.has(child.status)) {
      if (['harvest', 'work', 'move_to', 'attack'].includes(child.verb)) {
        const interrupt = survivalInterrupt(b.observation, { retreat: retreating, recovery: job.goal.type === 'recover',
          ...(retreating && child.verb === 'move_to'
            ? { destination: child.args, retreatRoute: job.plan?.retreat_route } : {}) });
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
      if (child.status === 'failed' && !isTransientBusyFailure(child)) {
        this.navigation = blockNavigationEdge(this.navigation, job.plan?.navigation);
        if (child.args?.target_id) this.navigation = forgetNavigationTarget(this.navigation, child.args.target_id);
        if (job.plan?.scout_den) job.memory.failed_scout_dens =
          [...new Set([...(job.memory.failed_scout_dens ?? []), job.plan.scout_den])].slice(-32);
      }
      job.memory.navigation = this.navigation;
      job.history.push(b.publicAction(child));
      if (job.history.length > 20) job.history.shift();
      job.child = null;
      job.steps += 1;
    }
    if (b.active || b.pendingStop) return;
    let plan = planSurvival(b.observation, job.emergency_retreat ? { type: 'retreat' } : job.goal, job.memory);
    if (job.emergency_retreat && plan.status === 'succeeded') {
      job.emergency_retreat = false;
      plan = planSurvival(b.observation, job.goal, job.memory);
    }
    job.memory.return_target = plan.return_target ?? null;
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
