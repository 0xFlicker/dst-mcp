import { randomUUID } from 'node:crypto';
import { carriedFoodHunger, createSurvivalMemory, planSurvival, resourceNeed } from './survival.mjs';
import { collectionOrders, shoppingCost } from './orders.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const list = value => Array.isArray(value) ? value : [];
const count = (o, prefab) => Number(o.inventory?.counts?.[prefab]) || 0;
const craft = recipe => ({ type: 'craft', recipe, count: 1 });

export const autumnMilestones = [
  { id: 'science_and_backpack', goal: { type: 'science_and_backpack' } },
  { id: 'hammer', goal: craft('hammer') },
  { id: 'shovel', goal: craft('shovel') },
  { id: 'spear', goal: craft('spear') },
  { id: 'alchemy_engine', goal: craft('researchlab2') },
  { id: 'helmet', goal: craft('footballhat') },
  { id: 'pigskin', goal: { type: 'gather', product: 'pigskin', count: 2 } },
  { id: 'big_meat', goal: { type: 'hunt', product: 'meat', count: 2 } },
  { id: 'hambat', goal: craft('hambat') },
  { id: 'gold_pickaxe', goal: craft('goldenpickaxe') },
  { id: 'gold_axe', goal: craft('goldenaxe') },
];

// Ignore unrelated food/animation changes when deciding whether a blocked
// milestone has a new opportunity. A new location or relevant target counts;
// ordinary hunger decay does not.
export function milestoneEvidence(goal, observation) {
  const products = new Set(['torch', 'lantern', 'cutgrass', 'twigs', 'axe', 'pickaxe', 'hammer', 'spear', 'armorwood', 'footballhat']);
  const recipes = observation.recipes ?? {};
  const visited = new Set();
  function addRecipe(name) {
    if (visited.has(name)) return;
    visited.add(name);
    const recipe = recipes[name];
    products.add(recipe?.product ?? name);
    for (const ingredient of list(recipe?.ingredients)) {
      products.add(ingredient.prefab);
      const dependency = Object.keys(recipes).find(key => (recipes[key].product ?? key) === ingredient.prefab);
      if (dependency) addRecipe(dependency);
    }
    if (recipe?.needs_prototyper) {
      addRecipe(Number(recipe.technology?.SCIENCE) >= 2 ? 'researchlab2' : 'researchlab');
    }
  }
  if (goal.type === 'science_and_backpack') { addRecipe('researchlab'); addRecipe('backpack'); }
  else if (goal.recipe) addRecipe(goal.recipe);
  else if (goal.product) products.add(goal.product);
  return JSON.stringify({
    ...(goal.type === 'provision' ? { food: carriedFoodHunger(observation), forage: list(observation.targets)
      .filter(t => (t.approach?.reachable !== false || t.route_landing) && resourceNeed(t.product) === 'food').map(t => t.target_id).sort() } : {}),
    location: [Math.floor((observation.player?.x ?? 0) / 16), Math.floor((observation.player?.z ?? 0) / 16)],
    items: [...products].sort().map(name => [name, count(observation, name)]),
    full: observation.inventory?.full === true,
    recipes: [...visited].sort().map(name => [name, recipes[name]?.can_build, recipes[name]?.known, recipes[name]?.needs_prototyper]),
    stations: list(observation.structures).filter(station => ['researchlab', 'researchlab2'].includes(station.prefab))
      .map(station => [station.target_id, station.approach?.reachable]).sort(),
    targets: list(observation.targets).filter(target => (target.approach?.reachable !== false || target.route_landing)
      && (products.has(target.product) || list(target.products).some(product => products.has(product))))
      .map(target => String(target.target_id)).sort(),
    threats: list(observation.threats).filter(target => target.distance <= 10).map(target => String(target.target_id)).sort(),
  });
}

function milestoneMet(goal, observation, navigation) {
  if (goal.type === 'prepare_cave_entry') return planSurvival(observation, goal).status === 'succeeded';
  if (goal.type === 'explore') return observation.world?.shard === 'surface' && (navigation.surveyed?.length ?? 0) >= goal.regions;
  if (goal.type === 'provision') return carriedFoodHunger(observation) >= goal.hunger;
  const structures = [...list(observation.structures), ...list(navigation.structures)];
  if (goal.type === 'science_and_backpack') return observation.inventory?.equipped?.body?.prefab === 'backpack'
    && (observation.recipes?.researchlab?.buffered || observation.recipes?.researchlab2?.buffered
      || structures.some(structure => structure.prefab === 'researchlab' || structure.prefab === 'researchlab2'));
  if (goal.type === 'gather' || goal.type === 'hunt') return count(observation, goal.product) >= goal.count;
  const recipe = observation.recipes?.[goal.recipe];
  const product = recipe?.product ?? goal.recipe;
  return recipe?.structure ? structures.some(structure => structure.prefab === product) : count(observation, product) >= goal.count;
}

export function shoppingAllowed(plan, observation) {
  if (!plan || plan.emergency_escape || plan.combat_target || plan.preparing_workspace) return false;
  if (['craft', 'precraft'].includes(plan.command?.verb)) return false;
  return !plan.safety || plan.safety === 'food' && plan.command?.verb === 'harvest'
    && observation.player.hunger?.current > 35 && carriedFoodHunger(observation) > 0;
}

export function rankShopping(observation, milestones, memory, waypoint) {
  const p = observation.player;
  if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.z)) return null;
  const helmetPending = !observation.inventory?.counts?.footballhat && milestones.some(m =>
    m.status !== 'succeeded' && (m.goal ?? m).recipe === 'footballhat');
  let best = null;
  for (const [index, milestone] of milestones.entries()) {
    const goal = milestone.goal ?? milestone;
    if (helmetPending && goal.type === 'hunt') continue;
    if (!['gather', 'hunt', 'provision', 'craft'].includes(goal.type) || milestone.status === 'succeeded'
      || milestoneMet(goal, observation, memory.navigation ?? {})) continue;
    const plan = planSurvival(observation, goal, { ...memory, shopping_waypoint: waypoint, pending_gathers: [], pending_crafts: [] });
    const action = plan.command;
    const provisionPickup = goal.type === 'provision' && action?.verb === 'harvest' && plan.safety === 'food'
      && observation.player.hunger?.current > 35;
    if (!action || plan.safety && !provisionPickup || plan.preparing_workspace || plan.emergency_escape) continue;
    const target = list(observation.targets).find(t => String(t.target_id) === action.args.target_id);
    const readyCraft = goal.type === 'craft' && action.verb === 'craft' && action.args.recipe === goal.recipe;
    const readySource = target && (['harvest','work'].includes(action.verb)
      && (goal.type === 'gather' && (target.product === goal.product || list(target.products).includes(goal.product))
        || goal.type === 'provision' && resourceNeed(target.product) === 'food')
      || action.verb === 'attack' && goal.type === 'hunt');
    if (!readyCraft && !readySource) continue;
    const cost = shoppingCost(p, readyCraft ? p : target, waypoint, goal);
    if (cost && (!best || cost.score > best.score)) {
      best = { index, goal, target_id: target?.target_id, ...cost };
    }
  }
  return best;
}

function executableMilestonePlan(plan, observation) {
  if (plan.status === 'succeeded') return true;
  if (!plan.command) return false;
  if (!plan.safety) return true;
  if (plan.safety !== 'light' || !plan.preparing_workspace
    || !list(observation.inventory?.items).some(item => ['torch', 'lantern'].includes(item.prefab) && (item.percent ?? 1) > 0)) return false;
  const { verb, args } = plan.command;
  if (verb === 'move_to') return Math.hypot(args.x - plan.preparing_workspace.x, args.z - plan.preparing_workspace.z) <= 1.5;
  return ['equip', 'drop_light', 'toss_torch', 'ignite'].includes(verb)
    || (verb === 'craft' && ['torch', 'campfire'].includes(args.recipe) && observation.recipes?.[args.recipe]?.can_build === true);
}

function playMemory(job, memory) {
  return {
    autumn_progression: true, ...job.orders,
    pending_gathers: job.milestones.filter(m => m.status !== 'succeeded' && m.goal.type === 'gather').map(m => m.goal),
    pending_crafts: job.milestones.filter(m => m.status !== 'succeeded' && m.goal.type === 'craft').map(m => m.goal),
    mole_bait: memory?.mole_bait, bait_attempt: memory?.bait_attempt, short_hunts: memory?.short_hunts,
    placed_lights: list(memory?.placed_lights),
    dropped_gear: list(memory?.dropped_gear),
    hammer_drops: list(memory?.hammer_drops),
    station_salvage: memory?.station_salvage ?? null,
    parked_backpack: memory?.parked_backpack ?? null,
  };
}

function rememberChild(job, child) {
  job.sharedMemory = playMemory(job, child.memory);
  job.history.push({ id: child.id, goal: child.goal, status: child.status, reason: child.reason,
    failure_kind: child.failure_kind, finished_at: child.finished_at });
  job.history = job.history.slice(-20);
}

// A play session owns startup and a sequence of ordinary survival tasks. It
// reconciles same-session local defense after transport gaps, never after takeover.
export class PlaySessions {
  constructor(bridge) {
    this.bridge = bridge;
    this.jobs = new Map();
    this.active = null;
  }

  public(job) {
    return { id: job.id, ...job.orders, status: job.status, phase: job.phase, reason: job.reason,
      created_at: job.created_at, finished_at: job.finished_at, until_day: job.until_day,
      child_task: job.child, startup_action: job.startupAction, session: job.boundSession,
      shopping_choice: job.shopping_choice ?? null,
      milestones: job.milestones.map(({ id, goal, status, attempts, reason }) => ({ id, goal, status, attempts, reason })),
      recent_tasks: job.history, ready_at: job.readyAt, first_action_at: job.firstActionAt,
      startup_idle_ms: job.firstActionAt != null && job.readyAt != null ? job.firstActionAt - job.readyAt : null,
      outcome: job.outcome };
  }

  start({ host = '127.0.0.1', port = 10999, password, until_day, shopping_list, ...orders } = {}) {
    const b = this.bridge;
    const state = b.snapshot();
    if (!state.connected) throw new Error('Open the authenticated DST client before arming play.');
    if (!['frontend', 'character_select', 'in_game'].includes(state.lifecycle)) throw new Error('Arm play from the authenticated menu, character selection, or a living world.');
    if (b.foreignOwner() || b.localSuspended()) throw new Error('The client still owns an encounter; wait for clearance or use dst_stop.');
    if (b.rlPolicy?.active) throw new Error('RL policy is active. Disarm it or use dst_stop before arming automatic play.');
    if (b.combatMode?.active) throw new Error('Combat RL mode is active. Disarm it or use dst_stop before arming automatic play.');
    if (b.nativeRlMode?.active) throw new Error('Native RL mode is active. Disarm it or use dst_stop before arming automatic play.');
    if (this.active || b.tasks.active || b.active || b.pendingStop) throw new Error('Another play session, task, action, or stop is active. Use dst_stop before taking over.');
    if (state.observation.observation_failed) throw new Error('A valid client observation is required before arming play.');
    b.validateMobTargets(orders.mob_policy);
    const requested = shopping_list?.map((goal, index) => ({ id: `${index + 1}_${goal.recipe ?? goal.product ?? goal.type}`, goal })) ?? autumnMilestones;
    const combatBackend = orders.combat_backend ?? ((b.combatMode?.backend === 'rl' || b.combatMode?.backend === 'lua') ? b.combatMode.backend : 'lua');
    const supplies = {
      ...collectionOrders(requested.some(m => m.goal.recipe === 'researchlab2')
        ? { ...orders, sources: { pighouse: true, ...orders.sources }, standing_orders: { log: 4, ...orders.standing_orders } }
        : orders),
      ...(combatBackend ? { combat_backend: combatBackend } : {}),
    };
    const job = { id: randomUUID(), orders: supplies, status: 'running', phase: 'starting', reason: 'Opening objective armed; waiting for fresh client state.',
      created_at: b.clock(), startupDeadline: b.clock() + 90000, until_day: until_day ?? null,
      host, port, password, originSession: b.session, boundSession: state.lifecycle === 'frontend' ? null : b.session,
      crossedJoin: false, startupAction: null, child: null, maintenance: false, history: [], sharedMemory: null,
      milestones: requested.map(milestone => ({ ...milestone, goal: { ...milestone.goal }, status: 'pending', attempts: 0 })) };
    this.jobs.set(job.id, job);
    this.active = job;
    while (this.jobs.size > 20) this.jobs.delete(this.jobs.keys().next().value);
    b.trace({ event: 'play_started', play: this.public(job) });
    return this.public(job);
  }

  status(id) {
    this.bridge.expire();
    const job = this.jobs.get(id);
    if (!job) throw new Error(`Unknown play session: ${id}`);
    return this.public(job);
  }

  finish(job, status, reason, outcome) {
    job.status = status;
    job.reason = reason;
    job.outcome = outcome;
    job.finished_at = this.bridge.clock();
    if (this.active === job) this.active = null;
    this.bridge.trace({ event: 'play_result', play: this.public(job) });
  }

  cancel(reason = 'Manual takeover; automatic play disarmed.') {
    if (this.active) this.finish(this.active, 'cancelled', reason);
  }

  fail(reason, outcome) {
    const job = this.active;
    if (!job) return;
    this.finish(job, 'failed', reason, outcome);
    if (this.bridge.tasks.active) this.bridge.tasks.finish(this.bridge.tasks.active, 'failed', reason, 'play_stopped');
    this.bridge.cancelNative(reason);
  }

  expire() {
    const job = this.active;
    if (!job) return;
    const b = this.bridge;
    const startup = job.startupAction && b.actions.get(job.startupAction);
    // Native loading stops frontend polling for several seconds. Only our
    // bounded, still-active startup action may bridge that expected gap.
    const loading = job.phase === 'starting' && startup === b.active
      && ['join', 'select_character'].includes(startup?.verb)
      && !terminal.has(startup.status) && b.clock() <= startup.deadline;
    if (job.phase === 'starting' && b.clock() > job.startupDeadline) this.fail('Startup did not reach usable gameplay within 90 seconds.', 'startup_failed');
    else if (b.clock() - b.lastSeen >= 5000 && !loading && !b.detached()) this.fail('Client telemetry lost; play disarmed and will not resume on reconnect.', 'disconnected');
  }

  sessionChanged(nextSession, lifecycle) {
    const job = this.active;
    if (!job) return;
    const join = job.startupAction && this.bridge.actions.get(job.startupAction);
    if (job.phase === 'starting' && !job.crossedJoin && join?.verb === 'join' && join.status === 'connecting'
      && join.session === job.originSession && this.bridge.clock() <= job.startupDeadline
      && ['loading', 'character_select', 'in_game'].includes(lifecycle)) {
      job.crossedJoin = true;
      job.boundSession = nextSession;
      return;
    }
    this.fail('Unexpected client/world session change; play disarmed.', 'session_changed');
  }

  startChild(job, goal, maintenance = false) {
    const child = this.bridge.tasks.start(goal, undefined, { playId: job.id, ...job.orders });
    const internal = this.bridge.tasks.jobs.get(child.id);
    Object.assign(internal.memory, playMemory(job, job.sharedMemory));
    if (job.shopping_choice?.goal === goal) internal.memory.shopping_waypoint = job.shopping_waypoint;
    job.child = child.id;
    job.maintenance = maintenance;
    job.reason = maintenance ? 'Maintain food and light while the next milestone is blocked or complete.'
      : `Working toward ${job.milestones.find(milestone => milestone.status === 'running')?.id}.`;
  }

  update() {
    const b = this.bridge, job = this.active;
    if (!job) return;
    const o = b.observation;
    if (b.lifecycle === 'ghost' || o.player?.health?.current === 0) {
      this.fail('Wilson became a ghost; this trial is recorded and automatic play has ended.', 'ghost');
      return;
    }
    if (o.observation_failed) { this.fail('Client observation failed; play disarmed.', 'observation_failed'); return; }
    if (job.phase === 'playing' && b.lifecycle !== 'in_game') {
      this.fail('Gameplay disconnected or changed lifecycle; play disarmed.', 'disconnected'); return;
    }
    if (b.pendingStop || (b.active && b.active.id !== job.startupAction)) {
      if (job.phase === 'playing' && job.firstActionAt == null && b.active?.verb !== 'stop') job.firstActionAt = b.clock();
      return;
    }
    if (job.phase === 'starting') {
      const startup = job.startupAction && b.actions.get(job.startupAction);
      if (startup && !terminal.has(startup.status)) return;
      if (startup && startup.status !== 'succeeded') { this.fail(`Startup failed: ${startup.error ?? startup.status}`, 'startup_failed'); return; }
      job.startupAction = null;
      if (b.lifecycle === 'frontend' && !job.boundSession && !job.crossedJoin) {
        job.startupAction = b.command('join', { host: job.host, port: job.port, ...(job.password ? { password: job.password } : {}) }, { playId: job.id }).id;
        return;
      }
      if (b.lifecycle === 'character_select') {
        job.boundSession ??= b.session;
        job.startupAction = b.command('select_character', { character: 'wilson' }, { playId: job.id }).id;
        return;
      }
      if (b.lifecycle !== 'in_game' || o.player?.controls_enabled !== true || o.player?.busy) return;
      if (o.player.prefab !== 'wilson') { this.fail('Automatic autumn progression requires the existing survivor to be Wilson.', 'wrong_survivor'); return; }
      job.boundSession ??= b.session;
      job.phase = 'playing';
      job.readyAt = b.clock();
      job.password = undefined;
      if ((job.orders?.combat_backend === 'rl' || job.orders?.combat_backend === 'lua')) {
        if (typeof b.armCombatBackend === 'function') b.armCombatBackend(job.orders.combat_backend, { ambushArmed: true });
        else if (b.combatMode) b.combatMode = { ...b.combatMode, backend: job.orders.combat_backend, ambush_armed: true, hz: job.orders.combat_backend === 'lua' ? 15 : 10 };
      }
    }
    if (o.player?.controls_enabled !== true || o.player?.busy) return;
    const child = job.child && b.tasks.jobs.get(job.child);
    if (child && !terminal.has(child.status) && job.maintenance && child.plan?.status === 'waiting'
      && !b.localSuspended() && !b.foreignOwner()) {
      const milestone = job.milestones.find(value => value.status === 'blocked');
      if (milestone && milestone.evidence !== milestoneEvidence(milestone.goal, o)) {
        const memory = { ...createSurvivalMemory(o, milestone.goal, b.tasks.navigation),
          ...playMemory(job, child.memory), observed_at: b.clock() };
        const plan = planSurvival(o, milestone.goal, memory);
        // A fresh opportunity can resume progression without waiting for dawn.
        // Urgent guards stay in maintenance; ready work may prepare its own
        // stationary light when a healthy carried torch already covers setup.
        if (executableMilestonePlan(plan, o)) {
          b.tasks.finish(child, 'cancelled', `Resume ${milestone.id} after a new observed opportunity.`);
          rememberChild(job, child);
          milestone.status = 'running';
          milestone.attempts += 1;
          this.startChild(job, milestone.goal);
          return;
        }
      }
    }
    if (child && !terminal.has(child.status)) {
      job.reason = child.reason;
      return;
    }
    if (child) {
      rememberChild(job, child);
      const milestone = job.milestones.find(value => value.status === 'running');
      if (child.status === 'succeeded' && milestone && !job.maintenance) {
        const met = milestoneMet(milestone.goal, o, b.tasks.navigation);
        if (!met && !child.memory.shopping_detour) {
          this.fail('A milestone task ended without its observed output; inspect the result.', 'invalid_completion'); return;
        }
        milestone.status = met ? 'succeeded' : 'pending';
        milestone.reason = child.reason;
      } else if (child.status !== 'succeeded') {
        if (child.failure_kind !== 'blocked') { this.fail(`Child task stopped: ${child.reason}`, child.failure_kind ?? 'task_failed'); return; }
        if (milestone && !job.maintenance) {
          milestone.status = 'blocked';
          milestone.reason = child.reason;
          milestone.evidence = milestoneEvidence(milestone.goal, o);
          milestone.retryDay = (o.world?.day ?? 0) + 1;
        } else {
          this.fail(`Survival maintenance cannot proceed: ${child.reason}`, 'maintenance_blocked'); return;
        }
      }
      job.child = null;
      job.maintenance = false;
    }
    const first = job.milestones.find(value => value.status !== 'succeeded');
    const memory = first && { ...createSurvivalMemory(o, first.goal, b.tasks.navigation, job.orders), ...playMemory(job, job.sharedMemory) };
    const baseline = first && planSurvival(o, first.goal, memory);
    const waypoint = baseline?.command?.verb === 'move_to' ? baseline.command.args
      : list(o.targets).find(t => String(t.target_id) === baseline?.command?.args.target_id);
    const ranked = first && shoppingAllowed(baseline, o) && !milestoneMet(first.goal,o,b.tasks.navigation)
      ? rankShopping(o,job.milestones,memory,waypoint) : null;
    job.shopping_choice = ranked ?? null;
    job.shopping_waypoint = waypoint;
    const milestone = ranked ? job.milestones[ranked.index] : first;
    if (!milestone) {
      if (job.until_day != null && o.world?.day >= job.until_day && o.world?.phase === 'day') {
        // Let the survival planner perform dawn stow/placed-light cleanup before
        // terminal completion, even if all crafting goals were already met.
        if (!child || child.goal.type !== 'survive' || child.status !== 'succeeded') {
          this.startChild(job, { type: 'survive', until_day: job.until_day }, true); return;
        }
        this.finish(job, 'succeeded', 'Autumn equipment milestones completed and the requested daylight reached.', 'completed');
        return;
      }
      this.startChild(job, { type: 'survive', until_day: (o.world?.day ?? 0) + 1 }, true);
      return;
    }
    if (milestoneMet(milestone.goal, o, b.tasks.navigation)) {
      milestone.status = 'succeeded';
      milestone.reason = 'Required output is already observed.';
      return;
    }
    if (milestone.status === 'blocked' && o.world?.day < milestone.retryDay
      && milestone.evidence === milestoneEvidence(milestone.goal, o)) {
      this.startChild(job, { type: 'survive', until_day: milestone.retryDay }, true);
      return;
    }
    milestone.status = 'running';
    milestone.attempts += 1;
    this.startChild(job, milestone.goal);
    if (ranked && milestone !== first) b.tasks.active.memory.shopping_detour = true;
  }
}
