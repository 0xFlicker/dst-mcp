import { randomUUID } from 'node:crypto';
import { caveScoutSighting } from './cave-forage.mjs';
import { guardianContact, guardianOnApproach } from './labyrinth.mjs';
import { createSurvivalMemory, planSurvival, recordSurvivalResult, reserveMoleBait, survivalInterrupt, observedThreatWithin, retreatExits, safeRetreatRoute, isRetryableActionFailure, manageableMobs, rlManageableMobs, canRlEngageThreat, avoidedMobs, passageMobs, passesOrdinarySpiders, resourceNeed, isRuinsThreat, isCaveScout, evaluateNativeRiskAdvisor } from './survival.mjs';
import { createNavigation, observeNavigation, forgetNavigationTarget, blockNavigationEdge, worldNavigationKey, snapshotNavigation, restoreNavigation, commitNavigationPlan, recordNavigationResult, isIdleFrog, isSurfaceClockwork } from './navigation.mjs';
import { MapPredictorClient, targetForGoal } from './map-predictor.mjs';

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
    this.navigationKey = null;
    this.observedAt = null;
    this.mapPredictor = new MapPredictorClient({
      luaPredictFn: req => this.bridge.requestMapPredict(req),
      canUseLuaFn: shard => this.bridge.canUseLuaMapPredict(shard),
    });
  }

  public(job) {
    return {
      id: job.id, goal: job.goal, standing_orders: job.memory.standing_orders, sources: job.memory.sources, status: job.status, reason: job.reason,
      created_at: job.created_at, finished_at: job.finished_at,
      deadline: job.deadline, steps: job.steps, child_action: job.child,
      plan: job.plan, recent_actions: job.history,
      mob_policy: job.memory.mob_policy,
      passage: this.active === job ? this.bridge.observation.local_control?.passage : job.finalPassage,
      observation_age_ms: this.bridge.clock() - (job.finalObservation ?? this.bridge.lastSeen),
      emergency_retreat: Boolean(job.emergency_retreat),
      failure_kind: job.failure_kind ?? null,
      ...(job.guardian_sighted ? { guardian_sighted: job.guardian_sighted } : {}),
      ...(job.labyrinth_contact ? { labyrinth_contact: job.labyrinth_contact } : {}),
    };
  }

  finish(job, status, reason, kind) {
    if ((status === 'succeeded' || kind === 'blocked') && !job.playId && job.session === this.bridge.session
      && this.bridge.lifecycle === 'in_game'
      && this.bridge.observation.world?.shard === 'caves') {
      this.bridge.guardOwner = job.id;
      this.bridge.directPolicy = { owner_id: job.id, session: job.session, mob_policy: job.memory.mob_policy };
    }
    job.finalPassage = this.bridge.observation.local_control?.passage;
    job.finalObservation = this.bridge.lastSeen;
    job.status = status;
    job.reason = reason;
    job.finished_at = this.bridge.clock();
    if (status === 'failed') job.failure_kind = kind ?? 'fatal';
    if (this.active === job) this.active = null;
    this.bridge.trace({ event: 'task_result', task: this.public(job) });
  }

  start(goal, timeoutSeconds, { playId, ...orders } = {}) {
    if (this.bridge.play?.active && playId !== this.bridge.play.active.id) {
      throw new Error('An autonomous play session owns delegated tasks; stop it before starting a manual task.');
    }
    const state = this.bridge.snapshot();
    if (!state.connected || state.lifecycle !== 'in_game') throw new Error('A survival task requires a connected, living player.');
    if (this.bridge.foreignOwner() || this.bridge.localSuspended()) throw new Error('The client owns an encounter or paused action; wait for clearance or use dst_stop.');
    if (this.bridge.rlPolicy?.active) throw new Error('RL policy is active. Disarm it or use dst_stop before starting a survival task.');
    if (this.bridge.combatMode?.active && !playId) throw new Error('Combat RL mode is active. Disarm it or use dst_stop before starting a survival task.');
    if (this.bridge.nativeRlMode?.active && !playId) throw new Error('Native RL mode is active. Disarm it or use dst_stop before starting a survival task.');
    if (this.active || this.bridge.active || this.bridge.pendingStop) throw new Error('Another action or task is active. Wait or use dst_stop first.');
    if (state.observation.observation_failed) throw new Error('Game observation failed; repair the mod before starting a task.');
    if (!playId) this.bridge.validateMobTargets(orders.mob_policy);
    const combatBackend = orders.combat_backend ?? this.bridge.combatMode?.backend ?? 'lua';
    const isNativeRl = combatBackend === 'native_lua' || combatBackend === 'native_cuda';
    const isNeural = combatBackend === 'rl' || combatBackend === 'lua';
    const taskOrders = (isNeural || isNativeRl) ? { ...orders, combat_backend: combatBackend } : orders;
    const job = {
      id: randomUUID(), goal, status: 'running', session: state.session, playId,
      created_at: this.bridge.clock(), deadline: timeoutSeconds == null ? null : this.bridge.clock() + timeoutSeconds * 1000,
      steps: 0, child: null, history: [], memory: createSurvivalMemory(state.observation, goal, this.navigation, taskOrders),
      reason: 'Waiting for the next fresh game observation.',
    };
    if (isNeural && typeof this.bridge.armCombatBackend === 'function') {
      this.bridge.armCombatBackend(combatBackend, { ambushArmed: true });
    } else if (isNeural && this.bridge.combatMode) {
      this.bridge.combatMode = { ...this.bridge.combatMode, backend: combatBackend, ambush_armed: true, hz: combatBackend === 'lua' ? 15 : 10 };
    }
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
    if (b.detached()) return;
    if (job.deadline !== null && b.clock() > job.deadline) {
      if (b.localSuspended()) {
        job.reason = 'Task time budget reached; local defense is disengaging before the task ends.';
        b.requestDisengage(job.reason);
        return;
      }
      this.finish(job, 'failed', 'Task reached its time budget; stopped. Observe before continuing.', 'deadline');
      b.cancelNative('Survival task stopped.');
    }

  }

  ingestCombatRlReceipt(receipt) {
    if (!receipt || typeof receipt !== 'object') return;
    const job = this.active;
    if (!job) return;
    const obs = this.bridge.observation ?? {};
    const player = obs.player ?? {};
    if (receipt.displaced_backpack_id && !job.memory.parked_backpack) {
      const bid = String(receipt.displaced_backpack_id);
      const ground = (obs.targets ?? []).find(t => t.prefab === 'backpack' && String(t.target_id) === bid);
      job.memory.parked_backpack = {
        target_id: bid,
        x: ground?.x ?? player.x,
        z: ground?.z ?? player.z,
        has_food: (obs.inventory?.items ?? []).some(item => item.location === 'backpack' && item.can_eat),
      };
    }
    const lights = Array.isArray(job.memory.placed_lights) ? [...job.memory.placed_lights] : [];
    const addLight = entry => {
      if (!entry || entry.target_id == null) return;
      const id = String(entry.target_id);
      const existing = lights.find(item => String(item.target_id) === id);
      if (existing) {
        if (entry.prefab && !existing.prefab) existing.prefab = entry.prefab;
        if (Number.isFinite(entry.x) && Number.isFinite(entry.z)) { existing.x = entry.x; existing.z = entry.z; }
        return;
      }
      lights.push({ target_id: id, ...(entry.prefab ? { prefab: entry.prefab } : {}), x: entry.x ?? player.x, z: entry.z ?? player.z });
    };
    if (Array.isArray(receipt.dropped_light)) {
      for (const light of receipt.dropped_light) addLight(light);
    }
    if (receipt.ground_lantern_id) {
      const gl = (obs.lights ?? []).find(l => String(l.target_id) === String(receipt.ground_lantern_id))
        ?? (obs.targets ?? []).find(t => String(t.target_id) === String(receipt.ground_lantern_id));
      addLight({ target_id: receipt.ground_lantern_id, prefab: 'lantern', x: gl?.x ?? player.x, z: gl?.z ?? player.z });
    }
    for (const tid of receipt.ground_torch_ids ?? []) {
      const gt = (obs.lights ?? []).find(l => String(l.target_id) === String(tid));
      addLight({ target_id: tid, x: gt?.x ?? player.x, z: gt?.z ?? player.z });
    }
    if (lights.length) job.memory.placed_lights = lights.slice(-4);
    if (Array.isArray(receipt.dropped_gear) && receipt.dropped_gear.length) {
      const existing = Array.isArray(job.memory.dropped_gear) ? [...job.memory.dropped_gear] : [];
      for (const gear of receipt.dropped_gear) {
        if (!gear || gear.target_id == null) continue;
        const gid = String(gear.target_id);
        if (gid === String(receipt.displaced_backpack_id)) continue;
        if (!existing.some(e => String(e.target_id) === gid)) {
          existing.push({ target_id: gid, prefab: gear.prefab, x: gear.x ?? player.x, z: gear.z ?? player.z });
        }
      }
      job.memory.dropped_gear = existing.slice(-8);
    }
    if (Array.isArray(receipt.kills_observed) && receipt.kills_observed.length) {
      job.memory.combat_rl_kills = [...(job.memory.combat_rl_kills ?? []), ...receipt.kills_observed].slice(-32);
    }
    if (Array.isArray(receipt.loot_collected) && receipt.loot_collected.length) {
      job.memory.combat_rl_loot = [...(job.memory.combat_rl_loot ?? []), ...receipt.loot_collected].slice(-32);
    }
    if (Array.isArray(receipt.remaining_wanted_loot)) {
      job.memory.remaining_wanted_loot = receipt.remaining_wanted_loot.slice(-16);
    }
    if (Array.isArray(receipt.crafts_performed) && receipt.crafts_performed.length) {
      job.memory.combat_rl_crafts = [...(job.memory.combat_rl_crafts ?? []), ...receipt.crafts_performed].slice(-16);
    }
    this.bridge.trace({ event: 'task_combat_rl_receipt', task_id: job.id, receipt });
  }

  captureObservation() {
    const b = this.bridge;
    const key = worldNavigationKey(b.observation?.world);
    // Frontend/loading packets cannot replace a known world's cached map.
    if (!key && b.lifecycle !== 'in_game') {
      this.navigation = { ...this.navigation, last: null };
      return;
    }
    if (key !== this.navigationKey || this.navigationSession !== b.session) {
      if (this.navigationKey) b.navigationStore.set(this.navigationKey, snapshotNavigation(this.navigation));
      const stored = key && b.navigationStore.get(key);
      this.navigation = stored ? restoreNavigation(stored) : createNavigation();
      this.navigationKey = key;
      this.navigationSession = b.session;
    } else if (this.observedAt !== null && b.clock() - this.observedAt >= 5000) {
      this.navigation = { ...this.navigation, last: null };
    }
    this.observedAt = b.clock();
    this.navigation = observeNavigation(this.navigation, b.observation);
    if (key) {
      b.navigationStore.set(key, snapshotNavigation(this.navigation));
      this.mapPredictor.observe(key, b.observation, this.navigation);
    }

    const job = this.active;
    const observation = b.observation;
    if (!job || job.session !== b.session || b.lifecycle !== 'in_game' || observation.observation_failed) return;
    const body = observation.inventory?.equipped?.body;
    if (body?.prefab === 'backpack' && body.item_id != null) {
      const { x, z } = observation.player ?? {};
      job.wornBackpack = { target_id: String(body.item_id), x, z,
        has_food: observation.inventory.items?.some(item => item.location === 'backpack' && item.can_eat) };
    } else if (body?.prefab === 'armorwood' && observation.local_control?.owner_id === (job.playId ?? job.id)
      && job.wornBackpack && !job.memory.parked_backpack) {
      const pack = job.wornBackpack;
      const ground = observation.targets?.find(target => target.prefab === 'backpack' && String(target.target_id) === pack.target_id);
      job.memory.parked_backpack = { ...pack, x: ground?.x ?? pack.x, z: ground?.z ?? pack.z };
      job.wornBackpack = null;
      job.armorSwapChild = job.child;
    }
  }

  update() {
    const b = this.bridge;
    const job = this.active;
    if (!job) return;
    const shard = b.observation?.world?.shard;
    const poiWatchCustom = typeof b.explicitCustomPoiWatch === 'function' ? b.explicitCustomPoiWatch() : [];
    const predSpec = targetForGoal(shard, job.goal, undefined, poiWatchCustom);
    const visitedBranches = predSpec
      ? [
          ...(this.navigation.searched ?? [])
            .filter(entry => entry && Number.isFinite(entry.x) && Number.isFinite(entry.z)
              && (!entry.need || entry.need === predSpec.need || entry.need === predSpec.target))
            .slice(-96)
            .map(entry => ({ x: entry.x, z: entry.z, visits: entry.visits ?? 1 })),
          ...(job.memory.inspected_frontiers ?? [])
            .filter(entry => entry && Number.isFinite(entry.x) && Number.isFinite(entry.z))
            .slice(-32)
            .map(entry => ({ x: entry.x, z: entry.z, visits: 1, exhausted: true })),
        ]
      : null;
    if (predSpec && this.navigationKey) {
      this.mapPredictor.refreshAsync({
        worldKey: this.navigationKey,
        shard,
        player: b.observation?.player,
        frontiers: this.navigation.frontiers,
        target: predSpec.target,
        visitedBranches,
      });
    }
    const cachedPred = predSpec && this.navigationKey
      ? this.mapPredictor.getCached(this.navigationKey, predSpec.target, {
          player: b.observation?.player,
          frontiers: this.navigation.frontiers,
        })
      : null;
    if (cachedPred || !predSpec || job.mapWaitTarget !== predSpec.target
      || (this.navigationKey && !this.mapPredictor.isInflight(this.navigationKey, predSpec.target))) {
      job.mapWaitStartedAt = null;
      job.mapWaitTarget = null;
    }
    const mapPrediction = cachedPred ? { target: predSpec.target, need: predSpec.need, prediction: cachedPred } : null;
    const poiWatch = typeof b.activePoiWatch === 'function' ? b.activePoiWatch(shard) : [];
    job.memory = { ...job.memory, navigation: this.navigation, observed_at: b.clock(), map_prediction: mapPrediction, poi_watch: poiWatch, poi_watch_custom: poiWatchCustom };
    if (job.session === b.session && b.lifecycle === 'in_game' && !b.observation.observation_failed
      && job.goal.type === 'craft' && Array.isArray(b.observation.recipe_watch) && !b.observation.recipes?.[job.goal.recipe]
      && !b.observation.recipe_watch.includes(job.goal.recipe)) return;
    const bait = job.memory.mole_bait;
    if (bait && Array.isArray(b.observation.targets) && b.observation.targets.length < 100
      && b.observation.player?.in_light && Math.hypot(b.observation.player.x - bait.x, b.observation.player.z - bait.z) <= 6
      && !b.observation.targets.some(target => String(target.target_id) === bait.id)) job.memory.mole_bait = null;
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
      this.finish(job, 'failed', 'Game session, lifecycle, or observation changed; task stopped.',
        b.observation.observation_failed ? 'observation' : b.lifecycle === 'ghost' ? 'death' : 'session');
      b.cancelNative('Survival task lost its player.');
      return;
    }
    const health = b.observation.player?.health?.current;
    const child = job.child && b.actions.get(job.child);
    if (Number.isFinite(health) && health <= 0) {
      this.finish(job, 'failed', 'The survivor died; preserve this outcome for inspection.', 'death');
      b.cancelNative('Survivor death ended the task.');
      return;
    }
    if (job.goal.type === 'labyrinth' && guardianOnApproach(b.observation)) {
      const ag = guardianContact(b.observation);
      job.guardian_sighted = ag;
      if (job.goal.on_guardian === 'handoff' || job.memory.guardian_handoff === true) {
        const reason = 'Living Guardian sighted on the connected approach; ready for paired checkpoint and AG RL handoff.';
        job.plan = { status: 'succeeded', guardian_sighted: ag, handoff_ready: true, reason };
        b.cancelNative(reason);
        this.finish(job, 'succeeded', reason);
        return;
      }
      const reason = 'Living Guardian on the connected approach. Stop for the paired save.';
      b.cancelNative(reason);
      this.finish(job, 'failed', reason, 'blocked');
      return;
    }
    const caveScout = isCaveScout(job.goal) && b.observation.world?.shard === 'caves';
    if (caveScout && child?.verb === 'move_to' && !terminal.has(child.status)) {
      const sighting = caveScoutSighting(b.observation, job.goal);
      if (sighting) {
        job.plan = sighting;
        b.cancelNative(sighting.reason);
        this.finish(job, 'succeeded', sighting.reason);
        return;
      }
    }
    if (b.nativeRlMode?.active && b.observation.native_rl?.active && b.nativeRlMode.task_mode !== 2) {
      const advisor = evaluateNativeRiskAdvisor(b.observation, job.memory);
      if (advisor.evade) {
        const exits = retreatExits(b.observation, job.memory);
        const exitPt = exits[0];
        let waypoint = exitPt && Number.isFinite(exitPt.x) && Number.isFinite(exitPt.z)
          ? [exitPt.x, exitPt.z]
          : null;
        if (!waypoint && Number.isFinite(b.observation.player?.x) && Number.isFinite(b.observation.player?.z)) {
          const nearest = [...(b.observation.threats ?? [])]
            .filter(t => Number.isFinite(t.x) && Number.isFinite(t.z))
            .sort((a, c) => (a.distance ?? 999) - (c.distance ?? 999))[0];
          if (nearest) {
            const dx = b.observation.player.x - nearest.x;
            const dz = b.observation.player.z - nearest.z;
            const len = Math.hypot(dx, dz) || 1;
            waypoint = [b.observation.player.x + (dx / len) * 14, b.observation.player.z + (dz / len) * 14];
          }
        }
        job.reason = advisor.reason;
        job.emergency_retreat = true;
        b.trace({ event: 'native_risk_advisor_evade', task_id: job.id, risk: advisor.risk, strikes: advisor.strikes, waypoint });
        b.setNativeRlMode({
          active: true,
          backend: b.nativeRlMode.backend ?? 'lua',
          specialist: b.nativeRlMode.specialist ?? 'auto',
          task_mode: 'evade_escape',
          waypoint,
          target_ids: [],
          expected_activation_id: b.nativeRlMode.activation_id,
        });
        return;
      }
    }
    const useNativeRl = job.memory.combat_backend === 'native_lua' || job.memory.combat_backend === 'native_cuda';
    const useRl = job.memory.combat_backend === 'rl' || job.memory.combat_backend === 'lua' || useNativeRl;
    const avoidance = { ...b.observation, threats: (b.observation.threats ?? []).filter(threat => !isIdleFrog(threat) && !passageMobs.has(threat.prefab) && !manageableMobs.has(threat.prefab)
      && !(useRl && canRlEngageThreat(b.observation, threat))
      && !(caveScout && isRuinsThreat(threat))
      && !(job.goal.type === 'hunt' && ['tallbird', 'beefalo'].includes(threat.prefab))
      && !(job.plan?.combat_target != null && String(threat.target_id) === String(job.plan.combat_target))) };
    const nearbyThreat = observedThreatWithin(avoidance, 20);
    const closeThreat = observedThreatWithin(avoidance, 8.001);
    const pursuingNearby = (b.observation.threats ?? []).some(threat => threat.targeting_player === true && threat.distance <= 20);
    const pursuingAvoided = (b.observation.threats ?? []).some(threat => threat.targeting_player === true && (
      avoidedMobs.has(threat.prefab)
      || (useRl && isSurfaceClockwork(b.observation, threat))
      || (useRl && job.goal.type !== 'hunt' && !(caveScout && isRuinsThreat(threat))
        && !passageMobs.has(threat.prefab) && !manageableMobs.has(threat.prefab)
        && !canRlEngageThreat(b.observation, threat))
    ));
    const continuingEscape = (job.goal.type === 'retreat' || job.emergency_retreat)
      && child?.verb === 'move_to' && !terminal.has(child.status)
      && safeRetreatRoute(b.observation, child.args, false, job.plan?.retreat_route);
    // A currently valid short remainder is still an escape even when the new
    // local exploration grid exposes no additional >=5-unit departure.
    const escapeAvailable = health > 0 && (nearbyThreat || pursuingAvoided)
      && (continuingEscape || retreatExits(b.observation, job.memory).length > 0);
    if (!b.observation.local_control?.passage && (closeThreat || pursuingAvoided) && job.goal.type !== 'retreat' && !job.emergency_retreat) {
      if (!escapeAvailable) {
        if (caveScout || pursuingNearby) {
          job.plan = { status: 'running', reason: 'Keep native defense active while rechecking the observed escape routes.' };
          if (child && !terminal.has(child.status)) b.cancelNative(job.plan.reason);
          return;
        }
        if (child && !terminal.has(child.status)) b.cancelNative('No observed emergency escape route.');
        this.finish(job, 'failed', 'A dangerous creature has no currently observed clear escape route.', 'blocked');
        return;
      }
      job.emergency_retreat = true;
      if (child?.verb === 'move_to' && job.plan?.command) job.memory.interrupted_walk = { plan: job.plan };
      job.reason = pursuingAvoided ? 'Run away from the pursuing frog or pigguard until clear, then resume the useful objective.'
        : 'A dangerous creature is close; go around it before resuming the task.';
      if (child && !terminal.has(child.status)) {
        b.cancelNative(job.reason);
        return;
      }
    }
    const retreating = job.goal.type === 'retreat' || Boolean(job.emergency_retreat);
    if (!retreating && child?.id === job.armorSwapChild && child?.verb === 'move_to' && !terminal.has(child.status)) {
      job.armorSwapChild = null;
      delete job.memory.interrupted_walk;
      b.cancelNative('Recover the backpack dropped during defense.');
      return;
    }
    if (child && !terminal.has(child.status)) {
      if (['harvest', 'open_tumbleweed', 'work', 'move_to', 'attack'].includes(child.verb) || job.plan?.workspace) {
        const candidates = child.args?.pack_station ? b.observation.structures : b.observation.targets;
        const escaping = retreating || caveScout && job.plan?.safety === 'retreat';
        const nativeRoute = child.verb === 'move_to' && (child.args.native_route || b.observation.native_route_id === child.id);
        const destination = child.verb === 'move_to' ? (nativeRoute ? { ...child.args, native_route: true } : child.args)
          : candidates?.find(target => String(target.target_id) === String(child.args?.target_id));
        const previousPosition = job.walkPosition?.id === child.id ? job.walkPosition : null;
        if (child.verb === 'move_to') job.walkPosition = { id: child.id, x: b.observation.player.x, z: b.observation.player.z };
        const interrupt = survivalInterrupt(b.observation, { caveScout, retreat: escaping, walking: child.verb === 'move_to',
          working: ['harvest', 'work'].includes(child.verb) && !job.plan?.safety && !job.plan?.route_pickup
            && !job.plan?.returning_to_stairs && !child.args.pack_station && !job.memory.station_salvage,
          passSpiders: child.verb === 'move_to' || passesOrdinarySpiders(job.goal, job.memory),
          hunt: job.goal.type === 'hunt', combatTarget: job.plan?.combat_target,
          emergencyEscape: job.plan?.emergency_escape,
          opportunisticLoot: child.verb === 'move_to' && !escaping && !child.args.avoid_webs && !job.memory.station_salvage
            && !job.plan?.returning_to_stairs
            && (!job.plan?.safety || job.plan.safety === 'food')
            && !job.plan?.combat_target && !['recover','forage_near_stairs'].includes(job.goal.type),
          failedTargets: job.memory.failed_targets, orders: job.memory,
          workspace: job.plan?.workspace, navigation: this.navigation,
          destination, previousPosition,
          ...(escaping ? { retreatRoute: job.plan?.retreat_route } : {}) });
        // A long scouting click can cross a nest before the hunt gets
        // another turn. Stop only if the ordinary planner can prepare for
        // this bird now. It must reacquire the target after the stop.
        if (!interrupt && child.verb === 'move_to' && job.goal.type === 'hunt' && !escaping
          && !job.plan?.safety && !job.plan?.combat_target && !job.memory.parked_backpack
          && !pursuingNearby && !b.observation.mobs?.some(m => m.attacking || m.targeting_player)) {
          const birds = b.observation.targets?.filter(t => t.prefab === 'tallbird' && t.attackable
            && !t.dead && t.approach?.reachable && t.distance <= 35);
          if (birds?.length) {
            const ready = planSurvival(b.observation, job.goal, job.memory);
            if (['equip', 'attack'].includes(ready.command?.verb)
              && birds.some(t => String(t.target_id) === ready.combat_target)) {
              job.reason = 'Stop scouting to prepare for the visible tallbird.';
              b.cancelNative(job.reason);
              return;
            }
          }
        }
        if (interrupt && interrupt.kind === 'loot' && interrupt.action !== 'PICKUP' && child.verb === 'move_to') {
          // Only interrupt an active walk for opportunistic plant PICK/work when the planner will
          // immediately harvest/work it rather than re-issuing another move_to (stutter loop).
          // Ground PICKUP drops (gold, pigskin, meat, butterflywings, etc.) always interrupt cleanly.
          const previewMemory = interrupt.pickup
            ? { ...job.memory, interrupted_walk: { plan: { ...job.plan, command: { verb: 'move_to', args: destination } }, pickup: interrupt.pickup } }
            : job.memory;
          const nextPlan = planSurvival(b.observation, job.goal, previewMemory);
          if (!['harvest', 'work'].includes(nextPlan?.command?.verb)) {
            return;
          }
        }
        if (interrupt && (interrupt.terminal || !interrupt.kind || interrupt.kind !== job.plan?.safety
          || interrupt.kind === 'food' && child.verb === 'move_to')) {
          if (interrupt.kind === 'route' && nativeRoute && !escaping) {
            job.memory.failed_moves = [...job.memory.failed_moves, { x: child.args.x, z: child.args.z }].slice(-40);
            if (job.memory.travel && !job.plan?.detour) job.memory.travel.error = interrupt.reason;
          }
          if (interrupt.kind === 'passage' && destination) job.memory.passage_destination = {x: destination.x, z: destination.z};
          if (child.verb === 'move_to' && (interrupt.kind === 'short_hunt' || interrupt.pickup || nativeRoute && (interrupt.heading || interrupt.kind === 'food'))) {
            job.memory.interrupted_walk = { plan: { ...job.plan, command: { verb: 'move_to', args: destination } },
              pickup: interrupt.pickup, heading: interrupt.heading };
            if (interrupt.pickup) job.memory.last_route_pickup = { x: b.observation.player.x, z: b.observation.player.z };
          }
          job.reason = interrupt.reason;
          b.cancelNative(interrupt.reason);
          if (interrupt.terminal) this.finish(job, 'failed', interrupt.reason, health <= 0 ? 'death' : 'blocked');
        }
      }
      return;
    }
    if (child) {
      if (child.verb === 'attack' && job.memory.parked_backpack?.combat_target === String(child.args?.target_id)) {
        delete job.memory.parked_backpack.combat_target;
      }
      if (child.verb === 'move_to' && child.status !== 'cancelled') delete job.memory.last_route_pickup;
      // A deliberate safety interruption is not a failed resource/path attempt.
      if (child.status !== 'cancelled') job.memory = recordSurvivalResult(job.memory,
        { ...child, bait_for:job.plan?.bait_for, opportunistic_hunt: job.plan?.opportunistic_hunt, work_landmark: job.plan?.work_landmark,
          lichen_meal: job.plan?.lichen_meal, butterfly_approach: job.plan?.butterfly_approach }, b.observation);
      if (child.status === 'failed' && child.result?.outcome === 'fault') {
        this.finish(job, 'failed', `Native encounter controller fault: ${child.error ?? 'inspect the client trace'}`, 'fatal');
        b.cancelNative('Native encounter controller fault.');
        return;
      }
      if (child.status === 'failed' && child.verb !== 'attack' && !isRetryableActionFailure(child)) {
        this.navigation = blockNavigationEdge(this.navigation, job.plan?.navigation);
        if (child.args?.target_id) this.navigation = forgetNavigationTarget(this.navigation, child.args.target_id);
        if (job.plan?.scout_den) job.memory.failed_scout_dens =
          [...new Set([...(job.memory.failed_scout_dens ?? []), job.plan.scout_den])].slice(-32);
      }
      if (!isRetryableActionFailure(child)) this.navigation = recordNavigationResult(this.navigation, child, b.observation, job.plan, resourceNeed(child.result?.product));
      if (this.navigationKey) b.navigationStore.set(this.navigationKey, snapshotNavigation(this.navigation));
      job.memory.navigation = this.navigation;
      job.history.push(b.publicAction(child));
      if (job.history.length > 20) job.history.shift();
      job.child = null;
      job.steps += 1;
      if (job.memory.shopping_detour && !isRetryableActionFailure(child) && child.status !== 'cancelled') {
        this.finish(job, 'succeeded', 'Local shopping attempt ended. Recheck inventory and rank the remaining work.');
        return;
      }
    }
    if (b.active || b.pendingStop) return;
    let plan = planSurvival(b.observation, job.emergency_retreat ? { type: 'retreat' } : job.goal, job.memory);
    if (job.emergency_retreat && plan.status === 'succeeded') {
      job.emergency_retreat = false;
      plan = planSurvival(b.observation, job.goal, job.memory);
    }
    // At exploration leg boundaries when local CUDA MapUNet (:8768) is confirmed healthy
    // and a fresh prediction is in-flight for a cold cache, briefly defer unguided movement
    // (capped at 250ms) so planSurvival receives real MapUNet guidance instead of null.
    if (!retreating && !nearbyThreat && !pursuingNearby && predSpec && this.navigationKey
      && !cachedPred && plan?.exploration && !plan.safety && plan.command?.verb === 'move_to'
      && this.mapPredictor.httpHealthy === true
      && this.mapPredictor.isInflight(this.navigationKey, predSpec.target)) {
      if (job.mapWaitStartedAt == null) {
        job.mapWaitStartedAt = b.clock();
        job.mapWaitTarget = predSpec.target;
      }
      if (b.clock() - job.mapWaitStartedAt < 250) {
        job.plan = { status: 'waiting', reason: `Waiting briefly for MapUNet prediction (${predSpec.target}).` };
        job.reason = job.plan.reason;
        return;
      }
    }
    if (plan.guardian_sighted) job.guardian_sighted = plan.guardian_sighted;
    if (plan.labyrinth_contact) job.labyrinth_contact = plan.labyrinth_contact;
    job.memory.work_light_materials_day = plan.work_light_materials_day;
    job.memory.passage_destination = plan.passage_destination;
    if (plan.returning_to_stairs) job.memory.returning_to_stairs = true;
    if (plan.backpack_resolved) job.memory.parked_backpack = null;
    if (plan.dropped_gear_resolved) job.memory.dropped_gear = plan.dropped_gear_remaining ?? [];
    if (plan.station_salvage_outcome) {
      job.memory.station_salvage = null;
      b.trace({ event: 'station_salvage_outcome', task_id: job.id, play_id: job.playId,
        outcome: plan.station_salvage_outcome });
    }
    job.memory.return_target = plan.return_target ?? job.memory.return_target ?? null;
    this.navigation = commitNavigationPlan(this.navigation, plan);
    job.memory.navigation = this.navigation;
    if (plan.station_decision && plan.station_decision.choice !== job.lastStationChoice) {
      job.lastStationChoice = plan.station_decision.choice;
      b.trace({ event: 'station_decision', task_id: job.id, play_id: job.playId,
        goal: job.goal, decision: plan.station_decision, reason: plan.reason });
    }
    job.plan = plan;
    if (plan.reserve_bait) reserveMoleBait(job.memory, plan.reserve_bait);
    if (plan.emergency_escape) job.emergency_retreat = true;
    job.reason = plan.reason;
    if (plan.status === 'blocked' && (pursuingNearby || caveScout && closeThreat)) {
      job.plan = { status: 'running', reason: 'Keep native defense active while rechecking the observed escape routes.' };
      return;
    }
    if (plan.status === 'succeeded') this.finish(job, 'succeeded', plan.reason);
    else if (plan.status === 'blocked') this.finish(job, 'failed', plan.reason, 'blocked');
    else if (useNativeRl && plan.native_rl_mode) {
      b.setNativeRlMode({
        active: true,
        backend: plan.native_rl_mode.backend ?? (job.memory.combat_backend === 'native_lua' ? 'lua' : 'http'),
        specialist: plan.native_rl_mode.specialist ?? 'auto',
        task_mode: plan.native_rl_mode.task_mode ?? 'fight_clear',
        waypoint: plan.native_rl_mode.waypoint ?? null,
        target_ids: plan.native_rl_mode.target_ids ?? [],
      });
    } else if ((job.memory.combat_backend === 'rl' || job.memory.combat_backend === 'lua') && plan.combat_mode && ['clear_hostiles', 'defend_only', 'evade_and_escape'].includes(plan.combat_mode.mode)
      && plan.command?.verb !== 'attack') {
      b.setCombatMode({
        active: true,
        combat_backend: job.memory.combat_backend,
        mode: plan.combat_mode.mode,
        target_ids: plan.combat_mode.target_ids,
        flee_bearing: plan.combat_mode.flee_bearing,
        ...(plan.combat_mode.loot_mode !== undefined ? { loot_mode: plan.combat_mode.loot_mode } : {}),
        ...(plan.combat_mode.want_loot_urgent !== undefined ? { want_loot_urgent: plan.combat_mode.want_loot_urgent } : {}),
        ...(plan.combat_mode.want_loot_optional !== undefined ? { want_loot_optional: plan.combat_mode.want_loot_optional } : {}),
        ...(plan.combat_mode.max_hits_abort !== undefined ? { max_hits_abort: plan.combat_mode.max_hits_abort } : {}),
      });
    } else if (plan.command) {
      const cmdArgs = ((job.memory.combat_backend === 'rl' || job.memory.combat_backend === 'lua') && plan.command.verb === 'attack' && plan.combat_mode)
        ? {
            ...plan.command.args,
            mode: plan.combat_mode.mode,
            ...(Array.isArray(plan.combat_mode.target_ids) ? { target_ids: plan.combat_mode.target_ids } : {}),
            ...(plan.combat_mode.loot_mode !== undefined ? { loot_mode: plan.combat_mode.loot_mode } : {}),
            ...(plan.combat_mode.want_loot_urgent !== undefined ? { want_loot_urgent: plan.combat_mode.want_loot_urgent } : {}),
            ...(plan.combat_mode.want_loot_optional !== undefined ? { want_loot_optional: plan.combat_mode.want_loot_optional } : {}),
            ...(plan.combat_mode.max_hits_abort !== undefined ? { max_hits_abort: plan.combat_mode.max_hits_abort } : {}),
          }
        : plan.command.args;
      const action = b.command(plan.command.verb, cmdArgs, { taskId: job.id });
      const leg = job.memory.interrupted_walk;
      if (leg) {
        const preparing = plan.safety === 'light' || plan.safety === 'stow_light' || (plan.safety === 'food' && action.verb === 'eat');
        if (!plan.resuming_walk && (plan.route_pickup || plan.opportunistic_hunt || plan.safety === 'passage' || preparing)) {
          // The heading and pickup sighting belong only to the first fresh decision after stopping.
          job.memory.interrupted_walk = { plan: leg.plan };
        } else delete job.memory.interrupted_walk;
      }
      if (action.verb === 'move_to' && plan.startle_target) {
        const day = b.observation.world.day;
        const prior = job.memory.startled_gekkos;
        job.memory.startled_gekkos = { day, ids: [...(prior?.day === day ? prior.ids : []), plan.startle_target].slice(-64) };
      }
      if (plan.crafting_trip && (['gather', 'hunt'].includes(job.goal.type)
        || (action.verb === 'craft' && job.goal.recipe === action.args.recipe))) {
        job.memory.crafting_trip = plan.crafting_trip.goals;
      }
      if (plan.park_backpack) job.memory.parked_backpack = plan.park_backpack;
      job.child = action.id;
    }
  }
}
