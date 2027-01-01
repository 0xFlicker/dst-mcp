import { randomUUID } from 'node:crypto';
import { SurvivalTasks } from './tasks.mjs';
import { PlaySessions } from './play.mjs';
import { recordEdgeLanding, observedCaveEndpoint, rememberCaveLink, rememberWormhole, snapshotNavigation, worldNavigationKey } from './navigation.mjs';
import { DEFAULT_POI_WATCH, resolveFindPoiSpec } from './map-predictor.mjs';
import { createInterests, expandRecipeIngredients, resolvePoiPrefabs, summarizeSnapshot } from './summary.mjs';
import { DecisionLogger } from './expedition.mjs';

const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const gameplay = new Set(['move_to', 'follow_cave_edge', 'harvest', 'open_tumbleweed', 'wormhole_travel', 'work', 'craft', 'precraft', 'equip', 'unequip', 'beard_transfer', 'eat', 'attack', 'toss_torch', 'ignite', 'cave_travel', 'drop_light', 'drop_item', 'cook_meatballs', 'cook_meat', 'cook_green_cap', 'cook_blue_cap', 'refuel_lantern', 'feed_beefalo', 'play_pan_flute', 'loot_container']);
const walkingActions = new Set(['move_to', 'harvest', 'work', 'open_tumbleweed', 'wormhole_travel']);
const cavePorts = { surface: 10999, caves: 11000 }; // Owned Master and Caves server templates.
const otherShard = shard => shard === 'surface' ? 'caves' : 'surface';
const matchesShard = (connection, shard) => connection.host === '127.0.0.1' && connection.port === cavePorts[shard];
const bootstrapping = observation => observation.migrating === true || !observation.screen
  || ['ConnectingToGamePopup', 'LoadingScreen'].includes(observation.screen);

export class GameBridge {
  constructor({ clock = Date.now, startExpedition, trace = () => {}, runtimeBuild = null, navigationStore = new Map(), expeditionsDir = null, runContext = null, onTraceRotate = null } = {}) {
    this.clock = clock;
    this.startExpedition = startExpedition;
    this._userTrace = trace;
    this._recentTrace = [];
    this.trace = entry => {
      this._onTrace(entry);
      this._userTrace(entry);
    };
    this.runtimeBuild = runtimeBuild;
    this.navigationStore = navigationStore;
    this.onTraceRotate = typeof onTraceRotate === 'function' ? onTraceRotate : null;
    this.id = randomUUID();
    this.session = null;
    this.joinedEndpoint = null;
    this.retired = new Set();
    this.sequence = -1;
    this.lastSeen = 0;
    this.lifecycle = 'disconnected';
    this.observation = {};
    this.actions = new Map();
    this.recipeQueries = new Map();
    this.mapPredictQueries = new Map();
    this.active = null;
    this.guardOwner = null;
    this.pendingStop = null;
    this.disengage = null;
    this.viewerMapEnabled = true;
    this.viewerCameraEnabled = true;
    this.demoRecord = { active: false, run_id: null, source: 'human', hz: 20 };
    this.rlPolicy = { active: false, backend: 'lua', url: 'http://127.0.0.1:8767/act', hz: 15, session: null, activation_id: null };
    this.combatMode = {
      active: false,
      backend: 'lua',
      ambush_armed: false,
      mode: 'defend_only',
      target_ids: [],
      flee_dx: 0,
      flee_dz: 0,
      has_flee_bearing: false,
      allow_heal: true,
      allow_craft: true,
      allow_panflute: true,
      preserve_backpack: true,
      loot_mode: 'urgent_only',
      want_loot_urgent: ['meat', 'pigskin'],
      want_loot_optional: [],
      max_hits_abort: null,
      timeout_seconds: 180,
      url: 'http://127.0.0.1:8769/act',
      port: 8769,
      hz: 15,
      session: null,
      activation_id: null,
    };
    this.lastCombatRlReceipt = null;
    this.processedCombatRlReceiptSeq = 0;
    this.lastRlPolicyReceipt = null;
    this.processedRlPolicyReceiptSeq = 0;
    this.nativeRlMode = {
      active: false,
      backend: 'http',
      specialist: null,
      url: 'http://127.0.0.1:8771/act',
      port: 8771,
      hz: 10,
      task_mode: 3,
      waypoint: null,
      target_ids: [],
      timeout_seconds: 180,
      session: null,
      activation_id: null,
    };
    this.lastNativeRlReceipt = null;
    this.processedNativeRlReceiptSeq = 0;
    this.poiWatch = { added: new Set(), removed: new Set(), replaced: null };
    this.interests = createInterests();
    this.runContext = {
      run_id: runContext?.run_id ?? `run-${new Date(this.clock()).toISOString().replace(/[:.]/g, '-').slice(0, 19)}`,
      attempt_id: runContext?.attempt_id ?? 'attempt-1',
      is_restored: Boolean(runContext?.is_restored),
      parent_checkpoint: runContext?.parent_checkpoint ?? null,
    };
    this.decisions = new DecisionLogger({
      expeditionsDir,
      clock: this.clock,
      onError: error => console.error(`Decision log write failed: ${error.message}`),
    });
    this._lastAutonomyState = 'idle';
    this.tasks = new SurvivalTasks(this);
    this.play = new PlaySessions(this);
  }

  _onTrace(entry) {
    if (!entry || typeof entry !== 'object') return;
    if (entry.event !== 'observation') {
      const compact = { at: new Date(this.clock()).toISOString(), ...entry };
      this._recentTrace.push(compact);
      if (this._recentTrace.length > 100) this._recentTrace.shift();
    }
    if (!this.decisions) return;
    if (entry.event === 'task_result' && entry.task?.id) {
      this.decisions.completeInline('task', entry.task.id, {
        status: entry.task.status,
        receipt: {
          goal: entry.task.goal,
          steps: entry.task.steps,
          reason: entry.task.reason,
          failure_kind: entry.task.failure_kind ?? null,
        },
        error: entry.task.status !== 'succeeded' ? entry.task.reason : null,
        obsSeq: this.session ? this.sequence : null,
        obsSummary: this.summarySnapshot(),
      });
    } else if (entry.event === 'play_result' && entry.play?.id) {
      this.decisions.completeInline('play', entry.play.id, {
        status: entry.play.status,
        receipt: {
          outcome: entry.play.outcome ?? null,
          phase: entry.play.phase,
          reason: entry.play.reason,
          milestones: entry.play.milestones?.map(({ id, status }) => ({ id, status })),
        },
        error: entry.play.status !== 'succeeded' ? entry.play.reason : null,
        obsSeq: this.session ? this.sequence : null,
        obsSummary: this.summarySnapshot(),
      });
    } else if (entry.event === 'action_result' && entry.action?.id) {
      this.decisions.completeInline('action', entry.action.id, {
        status: entry.action.status,
        receipt: entry.action.result ?? null,
        error: entry.action.error ?? null,
        obsSeq: this.session ? this.sequence : null,
        obsSummary: this.summarySnapshot(),
      });
    } else if (entry.event === 'combat_rl_handoff' && entry.receipt) {
      this.decisions.recordInterruption({
        kind: 'combat_rl_handoff',
        outcome: entry.receipt.outcome ?? null,
        reason: entry.receipt.handoff_reason ?? entry.receipt.end_reason ?? null,
        dmg: entry.receipt.damage_taken ?? null,
      });
    } else if (entry.event === 'rl_policy_handoff' && entry.receipt) {
      this.decisions.recordInterruption({
        kind: 'rl_policy_handoff',
        outcome: entry.receipt.outcome ?? null,
        reason: entry.receipt.reason ?? null,
        overlap: entry.receipt.overlap_prefab ?? null,
      });
      if (entry.receipt.activation_id) {
        const okOutcomes = new Set(['guardian_killed', 'chest_spawned', 'succeeded']);
        const status = okOutcomes.has(entry.receipt.outcome) || okOutcomes.has(entry.receipt.reason)
          ? 'succeeded'
          : (entry.receipt.reason === 'manual_takeover' || entry.receipt.reason === 'stopped' ? 'cancelled' : 'failed');
        this.decisions.completeInline('rl_policy', entry.receipt.activation_id, {
          status,
          receipt: entry.receipt,
          error: status === 'succeeded' ? null : (entry.receipt.reason ?? entry.receipt.outcome ?? null),
          obsSeq: this.session ? this.sequence : null,
          obsSummary: this.summarySnapshot(),
        });
      }
    } else if (entry.event === 'session') {
      this.decisions.recordControlChange({ kind: 'session_changed', session: entry.session });
    }
  }

  recentTrace(limit = 20) {
    const n = Math.max(1, Math.min(100, Math.round(limit)));
    return this._recentTrace.slice(-n);
  }

  currentRunContext() {
    return {
      ...this.runContext,
      run_id: this.demoRecord?.run_id ?? this.runContext.run_id,
    };
  }

  setRunContext(patch = {}) {
    const prevRunId = this.runContext.run_id;
    if (typeof patch.run_id === 'string' && patch.run_id.trim()) {
      this.runContext.run_id = patch.run_id.trim();
    }
    if (typeof patch.attempt_id === 'string' && patch.attempt_id.trim()) {
      this.runContext.attempt_id = patch.attempt_id.trim();
    }
    if (typeof patch.is_restored === 'boolean') {
      this.runContext.is_restored = patch.is_restored;
    }
    if (patch.parent_checkpoint !== undefined) {
      this.runContext.parent_checkpoint = patch.parent_checkpoint;
    }
    if (this.runContext.run_id !== prevRunId) {
      this.onTraceRotate?.(this.runContext.run_id);
    }
    return this.currentRunContext();
  }

  summarySnapshot({ rawLogs = 0 } = {}) {
    return summarizeSnapshot(this, this.snapshot(), { rawLogs });
  }

  logDecision(decision) {
    const out = this.decisions.logStandalone({
      runContext: this.currentRunContext(),
      session: this.session,
      obsSeq: this.session ? this.sequence : null,
      obsSummary: this.summarySnapshot(),
      decision,
    });
    this.trace({
      event: 'decision_logged',
      decision_id: out.decision_id,
      run_id: out.run_id,
      ...(decision.tag ? { tag: decision.tag } : {}),
      goal: decision.goal,
      chosen: decision.chosen,
    });
    return {
      decision_id: out.decision_id,
      run_id: out.run_id,
      ...(out.path ? { path: out.path } : {}),
      logged: true,
    };
  }

  recordInlineDecision({ refType, refId, tool, args, decision }) {
    if (!decision) return null;
    const id = this.decisions.startInline({
      refType,
      refId,
      tool,
      args,
      runContext: this.currentRunContext(),
      session: this.session,
      obsSeq: this.session ? this.sequence : null,
      obsSummary: this.summarySnapshot(),
      decision,
    });
    this.trace({
      event: 'decision_dispatched',
      decision_id: id,
      ref_type: refType,
      ref_id: String(refId),
      tool,
      goal: decision.goal,
    });
    return id;
  }

  updateInterests({ action, items, pois, recipes } = {}) {
    const resolvedAction = action ?? ((items !== undefined || pois !== undefined || recipes !== undefined) ? 'set' : 'get');
    if (!['get', 'set', 'add', 'remove', 'reset'].includes(resolvedAction)) {
      throw new Error(`Unsupported interest action: ${resolvedAction}`);
    }
    const cleanIds = (arr, pattern, label) => {
      if (arr === undefined) return undefined;
      if (!Array.isArray(arr)) throw new Error(`${label} must be an array of strings.`);
      const out = [];
      for (const v of arr) {
        if (typeof v !== 'string' || !pattern.test(v.trim())) {
          throw new Error(`Invalid ${label} entry: ${JSON.stringify(v)}`);
        }
        const norm = v.trim().toLowerCase();
        if (!out.includes(norm)) out.push(norm);
      }
      return out;
    };
    const nextItems = cleanIds(items, /^[a-z0-9_]{1,128}$/i, 'items');
    const nextPois = cleanIds(pois, /^[a-z0-9_\s-]{1,128}$/i, 'pois');
    const nextRecipes = cleanIds(recipes, /^[a-z0-9_-]{1,128}$/i, 'recipes');

    if (resolvedAction !== 'get') {
      const candidate = {
        items: new Set(this.interests.items),
        pois: new Set(this.interests.pois),
        recipes: new Set(this.interests.recipes),
        syncedPois: new Set(this.interests.syncedPois),
      };
      if (resolvedAction === 'reset') {
        candidate.items.clear();
        candidate.pois.clear();
        candidate.recipes.clear();
      } else if (resolvedAction === 'set') {
        if (nextItems !== undefined) candidate.items = new Set(nextItems);
        if (nextPois !== undefined) candidate.pois = new Set(nextPois);
        if (nextRecipes !== undefined) candidate.recipes = new Set(nextRecipes);
      } else if (resolvedAction === 'add') {
        for (const v of nextItems ?? []) candidate.items.add(v);
        for (const v of nextPois ?? []) candidate.pois.add(v);
        for (const v of nextRecipes ?? []) candidate.recipes.add(v);
      } else if (resolvedAction === 'remove') {
        for (const v of nextItems ?? []) candidate.items.delete(v);
        for (const v of nextPois ?? []) candidate.pois.delete(v);
        for (const v of nextRecipes ?? []) candidate.recipes.delete(v);
      }
      candidate.syncedPois = new Set(resolvePoiPrefabs([...candidate.pois], null));
      for (const checkShard of ['surface', 'caves']) {
        const count = this._configuredPoiWatch(checkShard, this.poiWatch, candidate.syncedPois).length;
        if (count > 64) {
          throw new Error(`poi_watch capacity exceeded (${count}/64 on ${checkShard}) after syncing interests.pois; remove entries first.`);
        }
      }
      this.interests = candidate;
      this.trace({
        event: 'interests_updated',
        action: resolvedAction,
        items: [...this.interests.items],
        pois: [...this.interests.pois],
        recipes: [...this.interests.recipes],
      });
    }
    const expandedItems = expandRecipeIngredients([...this.interests.recipes], this.observation?.recipes);
    return {
      action: resolvedAction,
      items: [...this.interests.items],
      pois: [...this.interests.pois],
      recipes: [...this.interests.recipes],
      expanded_items: [...new Set([...this.interests.items, ...expandedItems])],
      synced_poi_watch: [...this.interests.syncedPois],
      active_poi_watch: this.activePoiWatch(),
    };
  }

  ownerId() {
    const releasing = (this.pendingStop && !this.pendingStop.actionId)
      || (this.active?.verb === 'stop' && !this.active.args.action_id);
    if (releasing || this.active?.status === 'traveling') return null;
    return (this.play.active?.phase === 'playing' ? this.play.active.id : null) ?? this.tasks.active?.playId ?? this.tasks.active?.id
      ?? this.active?.owner_id ?? this.guardOwner;
  }

  async readRecipes(filters, watchDependencies = false) {
    const state = this.snapshot();
    const library = filters.catalog === 'mobs' ? 'mob catalog' : 'crafting library';
    if (!state.connected || state.lifecycle !== 'in_game') throw new Error(`The ${library} requires a connected, living survivor.`);
    const id = randomUUID();
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        this.recipeQueries.set(id, { request: { id, ...filters }, watch: watchDependencies && filters.exact, resolve, reject });
        timer = setTimeout(() => reject(new Error(`The native ${library} did not respond in time.`)), 10000);
      });
    } finally {
      clearTimeout(timer);
      this.recipeQueries.delete(id);
    }
  }

  canUseLuaMapPredict(shard) {
    const age = this.session ? this.clock() - this.lastSeen : null;
    const connected = age !== null && age < 5000;
    if (!connected || this.lifecycle !== 'in_game' || this.observation.observation_failed) return false;
    if (!shard || this.observation.world?.shard !== shard) return false;
    const caps = this.observation.adapter?.capabilities;
    if (!Array.isArray(caps) || !caps.includes('map_lua')) return false;
    if (this.observation.map_unet?.error) return false;
    return true;
  }

  async requestMapPredict({ shard, player, frontiers = [], targets, topK = 5, timeoutMs = 30000 } = {}) {
    const state = this.snapshot();
    if (!state.connected || state.lifecycle !== 'in_game' || this.observation.observation_failed) {
      throw new Error('In-client pure-Lua MapUNet requires a connected in-game client.');
    }
    const activeShard = this.observation.world?.shard;
    if (!shard || activeShard !== shard) {
      throw new Error(`In-client pure-Lua MapUNet only runs on the active shard (${activeShard ?? 'unknown'}); use backend="http" for opposite-shard offline queries.`);
    }
    const caps = this.observation.adapter?.capabilities;
    if (!Array.isArray(caps) || !caps.includes('map_lua')) {
      throw new Error(`Installed mod adapter (${this.observation.adapter?.version ?? 'unknown'}) lacks map_lua capability; reinstall the client mod or use backend="http".`);
    }
    const id = randomUUID();
    const request = {
      id,
      shard,
      ...(Number.isFinite(player?.x) && Number.isFinite(player?.z) ? { player: { x: player.x, z: player.z } } : {}),
      frontiers: (Array.isArray(frontiers) ? frontiers : []).slice(0, 512).map(f => ({
        x: f.x,
        z: f.z,
        ...(Number.isFinite(f.heading_x) ? { heading_x: f.heading_x } : {}),
        ...(Number.isFinite(f.heading_z) ? { heading_z: f.heading_z } : {}),
      })),
      ...(Array.isArray(targets) && targets.length ? { targets } : {}),
      top_k: Math.max(1, Math.min(10, Math.round(topK || 5))),
    };
    let timer;
    try {
      return await new Promise((resolve, reject) => {
        this.mapPredictQueries.set(id, { request, resolve, reject });
        timer = setTimeout(() => reject(new Error('In-client pure-Lua MapUNet did not respond in time.')), timeoutMs);
      });
    } finally {
      clearTimeout(timer);
      this.mapPredictQueries.delete(id);
    }
  }

  explicitCustomPoiWatch() {
    return this.poiWatch.replaced ? [...this.poiWatch.replaced] : [...this.poiWatch.added];
  }

  _configuredPoiWatch(shard, state = this.poiWatch, syncedPois = this.interests?.syncedPois) {
    const defaults = shard && Object.hasOwn(DEFAULT_POI_WATCH, shard) ? DEFAULT_POI_WATCH[shard] : [];
    const base = state.replaced ? [...state.replaced] : [...defaults];
    const combined = new Set(base.filter(p => !state.removed.has(p)));
    for (const p of state.added) combined.add(p);
    for (const p of syncedPois ?? []) {
      if (!state.removed.has(p)) combined.add(p);
    }
    return [...combined];
  }

  activePoiWatch(shard = this.observation?.world?.shard) {
    const configured = this._configuredPoiWatch(shard);
    const prioritized = new Set();
    // Prioritize prefabs required by an active find_poi task so they are never evicted by the 64-entry cap
    const activeGoal = this.tasks.active?.goal;
    if (activeGoal?.type === 'find_poi' && typeof activeGoal.target === 'string') {
      const spec = resolveFindPoiSpec(shard, activeGoal.target, configured, this.explicitCustomPoiWatch());
      if (spec?.prefabs) for (const p of spec.prefabs) prioritized.add(p);
    }
    for (const p of configured) prioritized.add(p);
    return [...prioritized].slice(0, 64);
  }

  updatePoiWatch({ mode = 'get', prefabs = [], shard } = {}) {
    const clean = [];
    for (const p of prefabs) {
      if (typeof p !== 'string' || !/^[a-z0-9_]{1,128}$/.test(p)) {
        throw new Error(`Invalid DST prefab ID for poi_watch: ${JSON.stringify(p)}`);
      }
      if (!clean.includes(p)) clean.push(p);
    }
    // Apply mutations to a candidate state first and enforce the 64-entry cap atomically
    const next = {
      added: new Set(this.poiWatch.added),
      removed: new Set(this.poiWatch.removed),
      replaced: this.poiWatch.replaced ? new Set(this.poiWatch.replaced) : null,
    };
    if (mode === 'replace') {
      next.replaced = new Set(clean);
      next.added.clear();
      next.removed.clear();
    } else if (mode === 'add') {
      for (const p of clean) {
        next.removed.delete(p);
        if (next.replaced) next.replaced.add(p);
        else next.added.add(p);
      }
    } else if (mode === 'remove') {
      for (const p of clean) {
        next.added.delete(p);
        if (next.replaced) next.replaced.delete(p);
        else next.removed.add(p);
      }
    } else if (mode === 'reset') {
      next.replaced = null;
      next.added.clear();
      next.removed.clear();
    } else if (mode !== 'get') {
      throw new Error(`Unsupported poi_watch mode: ${mode}`);
    }
    if (mode !== 'get') {
      for (const checkShard of ['surface', 'caves']) {
        const count = this._configuredPoiWatch(checkShard, next).length;
        if (count > 64) {
          throw new Error(`poi_watch capacity exceeded (${count}/64 on ${checkShard}); remove entries or use mode="replace" before adding more.`);
        }
      }
      this.poiWatch = next;
    }
    const chosenShard = shard ?? this.observation?.world?.shard ?? null;
    const activeWatch = this.activePoiWatch(chosenShard);
    return {
      shard: chosenShard,
      defaults: chosenShard && Object.hasOwn(DEFAULT_POI_WATCH, chosenShard)
        ? [...DEFAULT_POI_WATCH[chosenShard]]
        : { surface: [...DEFAULT_POI_WATCH.surface], caves: [...DEFAULT_POI_WATCH.caves] },
      custom_replaced: this.poiWatch.replaced ? [...this.poiWatch.replaced] : null,
      custom_added: [...this.poiWatch.added],
      custom_removed: [...this.poiWatch.removed],
      active_watch: activeWatch,
      observed_poi_watch: Array.isArray(this.observation?.poi_watch) ? this.observation.poi_watch : [],
      adapter_supports_poi_watch: Array.isArray(this.observation?.adapter?.capabilities)
        ? this.observation.adapter.capabilities.includes('poi_watch')
        : null,
    };
  }

  localEncounter() {
    const encounter = this.observation.local_control?.encounter;
    return encounter?.active === true ? encounter : null;
  }

  combatRlEncounter() {
    const rl = this.observation.combat_rl;
    if (!rl) return null;
    if (rl.encounter?.active === true) return rl.encounter;
    return rl.active === true ? rl : null;
  }

  localSuspended() {
    return Boolean(this.localEncounter() || this.combatRlEncounter()
      || this.observation.local_control?.passage?.defense_owns_movement || this.observation.local_control?.paused === true
      || this.lifecycle === 'in_game' && this.observation.screen === 'MapScreen');
  }

  foreignOwner() {
    const local = this.observation.local_control;
    return Boolean(local?.owner_id && (local.orphaned || local.owner_id !== this.ownerId()));
  }

  detached() {
    return this.lifecycle === 'in_game' && this.ownerId() !== null && this.clock() - this.lastSeen >= 5000;
  }

  requestDisengage(reason) {
    const owner = this.ownerId();
    if (owner && !this.disengage) this.disengage = { owner_id: owner, reason };
  }

  validateMobTargets(policy) {
    for (const id of Object.keys(policy?.targets ?? {})) {
      if (this.lifecycle !== 'in_game' || !this.observation.mobs?.some(m => String(m.target_id) === id && !m.dead))
        throw new Error('Target override requires a currently observed living mob in this session.');
    }
  }

  setMobPolicy({ owner_id, expected_session, mob_policy }) {
    const state = this.snapshot();
    const holder = this.play.active?.orders ?? this.tasks.active?.memory;
    if (!owner_id || state.lifecycle !== 'in_game' || !state.connected || this.foreignOwner() || this.detached()
      || this.ownerId() !== owner_id || this.session !== expected_session) throw new Error('Mob policy requires the current native owner and fresh session.');
    this.validateMobTargets(mob_policy);
    if (holder) holder.mob_policy = mob_policy;
    else this.directPolicy = { owner_id, session: expected_session, mob_policy };
    if (this.tasks.active) this.tasks.active.memory.mob_policy = mob_policy;
    return { owner_id, session: this.session, mob_policy };
  }

  control() {
    const owner = this.ownerId();
    const direct = this.directPolicy;
    const policy = this.play.active?.orders?.mob_policy ?? this.tasks.active?.memory.mob_policy
      ?? (direct && direct.owner_id === owner && direct.session === this.session ? direct.mob_policy : undefined);
    return { bridge_id: this.id, owner_id: owner, ...(owner && policy ? { mob_policy: policy } : {}),
      keep_defense: Boolean(this.tasks.active || this.play.active || gameplay.has(this.active?.verb) || this.guardOwner),
      intent: this.disengage?.owner_id === owner && owner ? 'disengage' : owner ? 'run' : 'release' };
  }

  setDemoRecord({ active, run_id, source = 'human', hz = 20, schema }) {
    const cleanHz = Math.min(30, Math.max(5, Math.round(hz)));
    if (schema !== undefined && schema !== 'arena' && schema !== 'combat' && schema !== 'expedition') throw new Error('Invalid demo schema (use arena, combat or expedition).');
    if (active) {
      const resolved = run_id ?? `${source}-${new Date(this.clock()).toISOString().replace(/[:.]/g, '-').slice(0, 19)}`;
      if (!/^[A-Za-z0-9._-]{1,80}$/.test(resolved)) throw new Error('Invalid demo run_id.');
      const config = { active: true, run_id: resolved, source, hz: cleanHz, ...(schema && schema !== 'arena' ? { schema } : {}) };
      if (this.expedition || (schema === 'expedition' && this.demoRecord.active)) {
        throw Error('Stop the current recording first.');
      }
      if (schema === 'expedition') {
        if (!this.startExpedition) throw Error('Expedition storage unavailable.');
        if (source === 'human' && (this.play.active || this.tasks.active || this.active || this.rlPolicy.active
          || this.combatMode.active || this.combatMode.ambush_armed || this.nativeRlMode.active
          || this.observation.combat_rl?.active || this.observation.rl_policy?.active
          || this.observation.combat_rl?.ambush_armed || this.observation.native_rl?.active)) throw Error('Stop automation before recording human play.');
        this.expedition = this.startExpedition(config, this.runtimeBuild, this.clock());
      }
      this.demoRecord = config;
      this.runContext.run_id = resolved;
      this.onTraceRotate?.(resolved);
    } else {
      this.expedition?.finish(this.clock());
      this.expedition = null;
      this.demoRecord = { active: false, run_id: null, source: this.demoRecord.source, hz: cleanHz };
    }
    this.trace({ event: 'demo_record', demo_record: this.demoRecord });
    return { ...this.demoRecord };
  }

  disarmRlPolicy(reason = null) {
    if (!this.rlPolicy.active && this.rlPolicy.session === null && this.rlPolicy.activation_id === null) return;
    const prevActivationId = this.rlPolicy.activation_id;
    this.rlPolicy = {
      active: false,
      backend: this.rlPolicy.backend,
      url: this.rlPolicy.url,
      hz: this.rlPolicy.hz,
      session: null,
      activation_id: null,
    };
    if (prevActivationId) {
      const receipt = this.lastRlPolicyReceipt?.activation_id === prevActivationId ? this.lastRlPolicyReceipt : null;
      const ok = receipt && ['guardian_killed', 'chest_spawned', 'succeeded'].includes(receipt.outcome ?? receipt.reason);
      const cancelled = !ok && ['stop_requested', 'manual_takeover_or_session_mismatch', 'disabled', 'manual_disarm'].includes(reason);
      this.decisions.completeInline('rl_policy', prevActivationId, {
        status: ok ? 'succeeded' : cancelled ? 'cancelled' : 'failed',
        receipt,
        error: ok ? null : (reason ?? 'rl_policy_disarmed'),
        obsSeq: this.session ? this.sequence : null,
        obsSummary: this.summarySnapshot(),
      });
    }
    this.trace({ event: 'rl_policy', rl_policy: this.rlPolicy, ...(reason ? { reason } : {}) });
  }

  setRlPolicy({ active, backend, port = 8767, hz, expected_session, atomic_handoff } = {}) {
    if (active && this.expedition && this.demoRecord.source === 'human') throw Error('Stop the human expedition recording before enabling combat.');
    const resolvedBackend = backend ?? this.rlPolicy.backend ?? 'lua';
    if (!['lua', 'rl'].includes(resolvedBackend)) {
      throw new Error(`Unsupported AG RL policy backend: ${resolvedBackend}; use "lua" (default) or "rl".`);
    }
    const cleanPort = Math.round(port);
    if (!Number.isInteger(cleanPort) || cleanPort < 1024 || cleanPort > 65535) {
      throw new Error('RL policy port must be an integer between 1024 and 65535.');
    }
    const defaultHz = resolvedBackend === 'lua' ? 15 : 10;
    const cleanHz = Math.min(20, Math.max(5, Math.round(hz ?? defaultHz)));
    const url = `http://127.0.0.1:${cleanPort}/act`;
    if (expected_session && expected_session !== this.session) {
      throw new Error(`The client session changed before ${active ? 'arming' : 'disarming'} RL policy.`);
    }
    if (active) {
      const state = this.snapshot();
      if (!state.connected || !this.session || state.lifecycle !== 'in_game'
        || this.observation.observation_failed || this.observation.player?.health?.current === 0) {
        throw new Error('Arming RL policy requires a connected, living in-game session.');
      }
      if (this.observation.player?.movement_prediction === true) {
        throw new Error('Arming RL policy requires Lag Compensation (movement_prediction) OFF.');
      }
      const hadPassiveGuard = Boolean(this.guardOwner);
      const hadIdleAmbush = Boolean(this.combatMode.ambush_armed && !this.combatMode.active);
      if (this.active || this.tasks.active || this.play.active || this.pendingStop
        || this.foreignOwner() || this.localSuspended() || this.combatMode.active) {
        throw new Error('Another action, task, play session, or local defense owns the client; stop or wait for clearance before arming RL policy.');
      }
      const useAtomicHandoff = Boolean(atomic_handoff || hadPassiveGuard || hadIdleAmbush);
      if (hadPassiveGuard) {
        this.guardOwner = null;
        this.directPolicy = null;
      }
      if (hadIdleAmbush) {
        this.combatMode = { ...this.combatMode, ambush_armed: false };
      }
      this.rlPolicy = {
        active: true,
        backend: resolvedBackend,
        url,
        hz: cleanHz,
        session: this.session,
        activation_id: randomUUID(),
        ...(useAtomicHandoff ? { atomic_handoff: true } : {}),
      };
    } else {
      const prevActivationId = this.rlPolicy.activation_id;
      this.rlPolicy = {
        active: false,
        backend: resolvedBackend,
        url,
        hz: cleanHz,
        session: null,
        activation_id: null,
      };
      if (prevActivationId) {
        this.decisions.completeInline('rl_policy', prevActivationId, {
          status: 'cancelled',
          receipt: this.lastRlPolicyReceipt?.activation_id === prevActivationId ? this.lastRlPolicyReceipt : null,
          error: 'manual_disarm',
          obsSeq: this.session ? this.sequence : null,
          obsSummary: this.summarySnapshot(),
        });
      }
    }
    this.trace({ event: 'rl_policy', rl_policy: this.rlPolicy });
    return { ...this.rlPolicy };
  }

  combatModePayload() {
    const activeForSession = this.combatMode.active && this.combatMode.session === this.session;
    return {
      ...this.combatMode,
      active: activeForSession,
      session: activeForSession ? this.combatMode.session : null,
      activation_id: activeForSession ? this.combatMode.activation_id : null,
    };
  }

  disarmCombatMode(reason = null, { clearAmbush = false } = {}) {
    const changed = this.combatMode.active || this.combatMode.session !== null
      || this.combatMode.activation_id !== null || this.combatMode.disarm_activation_id !== null
      || (clearAmbush && this.combatMode.ambush_armed);
    if (!changed) return;
    this.combatMode = {
      ...this.combatMode,
      active: false,
      session: null,
      activation_id: null,
      disarm_activation_id: null,
      ...(clearAmbush ? { ambush_armed: false } : {}),
    };
    this.trace({ event: 'combat_mode', combat_mode: this.combatMode, ...(reason ? { reason } : {}) });
  }

  armCombatBackend(backend, { ambushArmed = true, hz } = {}) {
    if (!['rl', 'lua'].includes(backend)) {
      throw new Error(`Unsupported combat_backend: ${backend} (legacy combat.lua retired in 0.23.0; use "lua" or "rl")`);
    }
    const defaultHz = backend === 'lua' ? 15 : 10;
    const backendChanged = backend !== this.combatMode.backend;
    const cleanHz = Math.min(20, Math.max(5, Math.round(hz ?? (backendChanged ? defaultHz : (this.combatMode.hz ?? defaultHz)))));
    this.combatMode = {
      ...this.combatMode,
      backend,
      ambush_armed: Boolean(ambushArmed),
      hz: cleanHz,
    };
    this.trace({ event: 'combat_mode', combat_mode: this.combatMode });
    return this.combatModePayload();
  }

  setCombatMode({
    active,
    mode,
    target_ids,
    flee_bearing,
    allow_heal,
    allow_craft,
    allow_panflute,
    preserve_backpack,
    loot_mode,
    want_loot_urgent,
    want_loot_optional,
    max_hits_abort,
    timeout_seconds,
    combat_backend,
    ambush_armed,
    port,
    hz,
    expected_session,
    expected_activation_id,
  } = {}) {
    if ((active || ambush_armed) && this.expedition && this.demoRecord.source === 'human') {
      throw Error('Stop the human expedition recording before enabling combat.');
    }
    const cleanPort = Math.round(port ?? this.combatMode.port ?? 8769);
    if (!Number.isInteger(cleanPort) || cleanPort < 1024 || cleanPort > 65535) {
      throw new Error('Combat RL port must be an integer between 1024 and 65535.');
    }
    const url = `http://127.0.0.1:${cleanPort}/act`;
    const isNeural = b => b === 'rl' || b === 'lua';
    const resolvedBackend = combat_backend ?? (isNeural(this.combatMode.backend) ? this.combatMode.backend : 'lua');
    if (!isNeural(resolvedBackend)) {
      throw new Error(`Unsupported combat_backend: ${resolvedBackend} (legacy combat.lua retired in 0.23.0; use "lua" or "rl")`);
    }
    const defaultHz = resolvedBackend === 'lua' ? 15 : 10;
    const backendChanged = resolvedBackend !== this.combatMode.backend;
    const cleanHz = Math.min(20, Math.max(5, Math.round(hz ?? (backendChanged ? defaultHz : (this.combatMode.hz ?? defaultHz)))));
    const resolvedMode = mode ?? this.combatMode.mode ?? 'defend_only';
    if (!['engage_target', 'clear_hostiles', 'defend_only', 'evade_and_escape'].includes(resolvedMode)) {
      throw new Error(`Unsupported combat mode: ${resolvedMode}`);
    }
    const resolvedLootMode = loot_mode ?? this.combatMode.loot_mode ?? 'urgent_only';
    if (!['none', 'urgent_only', 'wanted', 'all_drops'].includes(resolvedLootMode)) {
      throw new Error(`Unsupported loot_mode: ${resolvedLootMode}`);
    }
    const sanitizePrefabs = (list, cap, fallback) => {
      if (list === undefined) return [...fallback];
      if (!Array.isArray(list)) throw new Error('Loot prefab list must be an array of DST prefab names.');
      const out = [];
      for (const item of list) {
        if (typeof item !== 'string' || !/^[a-z0-9_]{1,64}$/.test(item)) {
          throw new Error(`Invalid loot prefab name: ${JSON.stringify(item)}`);
        }
        if (!out.includes(item)) out.push(item);
        if (out.length >= cap) break;
      }
      return out;
    };
    const cleanUrgentLoot = sanitizePrefabs(want_loot_urgent, 16, this.combatMode.want_loot_urgent ?? ['meat', 'pigskin']);
    const cleanOptionalLoot = sanitizePrefabs(want_loot_optional, 32, this.combatMode.want_loot_optional ?? []);
    let resolvedMaxHitsAbort = this.combatMode.max_hits_abort ?? null;
    if (max_hits_abort !== undefined) {
      if (max_hits_abort === null) resolvedMaxHitsAbort = null;
      else if (Number.isInteger(max_hits_abort) && max_hits_abort >= 1 && max_hits_abort <= 100) {
        resolvedMaxHitsAbort = max_hits_abort;
      } else {
        throw new Error('max_hits_abort must be null or an integer between 1 and 100.');
      }
    }
    let flee_dx = 0;
    let flee_dz = 0;
    let has_flee_bearing = false;
    if (typeof flee_bearing === 'number' && Number.isFinite(flee_bearing)) {
      const rad = (flee_bearing * Math.PI) / 180;
      flee_dx = Math.cos(rad);
      flee_dz = Math.sin(rad);
      has_flee_bearing = true;
    } else if (flee_bearing && typeof flee_bearing === 'object'
      && Number.isFinite(flee_bearing.x) && Number.isFinite(flee_bearing.z)) {
      const norm = Math.hypot(flee_bearing.x, flee_bearing.z);
      if (norm > 1e-6) {
        flee_dx = flee_bearing.x / norm;
        flee_dz = flee_bearing.z / norm;
        has_flee_bearing = true;
      }
    }
    const cleanTargets = Array.isArray(target_ids) ? [...new Set(target_ids.map(String))].slice(0, 16) : [];
    if (active) {
      if (!isNeural(resolvedBackend)) {
        throw new Error('Activating dst_combat_mode requires combat_backend="rl" or "lua".');
      }
      const state = this.snapshot();
      if (expected_session && expected_session !== this.session) {
        throw new Error('The client session changed before arming combat_rl.');
      }
      if (!state.connected || !this.session || state.lifecycle !== 'in_game'
        || this.observation.observation_failed || this.observation.player?.health?.current === 0) {
        throw new Error('Arming combat_rl requires a connected, living in-game session.');
      }
      if (this.observation.player?.movement_prediction === true) {
        throw new Error('Arming combat_rl requires Lag Compensation (movement_prediction) OFF.');
      }
      if (this.rlPolicy.active) {
        throw new Error('Specialist AG rl_policy is active; disarm it before arming general combat_rl.');
      }
      if (this.pendingStop || this.foreignOwner() || this.localEncounter()) {
        throw new Error('Another stop or local encounter owns the client; wait for clearance before arming combat_rl.');
      }
      if (resolvedMode === 'engage_target' && cleanTargets.length === 0) {
        throw new Error('engage_target mode requires at least one observed target_id.');
      }
      const hasMinotaur = cleanTargets.some(id =>
        (this.observation.mobs ?? []).some(m => String(m.target_id) === id && m.prefab === 'minotaur'));
      if (hasMinotaur) {
        throw new Error('Ancient Guardian (minotaur) stays on dedicated specialist dst_rl_policy (port 8767), not general combat_rl.');
      }
      this.combatMode = {
        active: true,
        backend: resolvedBackend,
        ambush_armed: ambush_armed ?? true,
        mode: resolvedMode,
        target_ids: resolvedMode === 'clear_hostiles' ? [] : cleanTargets,
        flee_dx,
        flee_dz,
        has_flee_bearing,
        allow_heal: allow_heal ?? this.combatMode.allow_heal ?? true,
        allow_craft: allow_craft ?? this.combatMode.allow_craft ?? true,
        allow_panflute: allow_panflute ?? this.combatMode.allow_panflute ?? true,
        preserve_backpack: preserve_backpack ?? this.combatMode.preserve_backpack ?? true,
        loot_mode: resolvedLootMode,
        want_loot_urgent: cleanUrgentLoot,
        want_loot_optional: cleanOptionalLoot,
        max_hits_abort: resolvedMaxHitsAbort,
        timeout_seconds: timeout_seconds ?? this.combatMode.timeout_seconds ?? 180,
        url,
        port: cleanPort,
        hz: cleanHz,
        session: this.session,
        activation_id: randomUUID(),
        disarm_activation_id: null,
      };
    } else {
      if (expected_session && this.session && expected_session !== this.session) {
        throw new Error('The client session changed before disarming combat_rl.');
      }
      if (expected_activation_id) {
        const bridgeAct = this.combatMode.active ? this.combatMode.activation_id : null;
        const obsAct = this.observation?.combat_rl?.active ? this.observation.combat_rl.activation_id : null;
        if ((bridgeAct && bridgeAct !== expected_activation_id) || (obsAct && obsAct !== expected_activation_id)) {
          throw new Error('A different combat_rl activation owns the client; refusing unscoped disarm.');
        }
      }
      const defaultAmbush = expected_activation_id?.startsWith('ambush:') ? false : this.combatMode.ambush_armed;
      this.combatMode = {
        ...this.combatMode,
        active: false,
        backend: resolvedBackend,
        ambush_armed: isNeural(resolvedBackend) ? (ambush_armed ?? defaultAmbush) : false,
        mode: mode ?? this.combatMode.mode,
        target_ids: target_ids !== undefined ? cleanTargets : [],
        flee_dx: flee_bearing !== undefined ? flee_dx : 0,
        flee_dz: flee_bearing !== undefined ? flee_dz : 0,
        has_flee_bearing: flee_bearing !== undefined ? has_flee_bearing : false,
        allow_heal: allow_heal ?? this.combatMode.allow_heal,
        allow_craft: allow_craft ?? this.combatMode.allow_craft,
        allow_panflute: allow_panflute ?? this.combatMode.allow_panflute,
        preserve_backpack: preserve_backpack ?? this.combatMode.preserve_backpack,
        loot_mode: resolvedLootMode,
        want_loot_urgent: cleanUrgentLoot,
        want_loot_optional: cleanOptionalLoot,
        max_hits_abort: resolvedMaxHitsAbort,
        timeout_seconds: timeout_seconds ?? this.combatMode.timeout_seconds,
        url,
        port: cleanPort,
        hz: cleanHz,
        session: null,
        activation_id: null,
        disarm_activation_id: expected_activation_id ?? null,
      };
    }
    this.trace({ event: 'combat_mode', combat_mode: this.combatMode });
    return this.combatModePayload();
  }

  disarmNativeRlMode(reason = null) {
    if (!this.nativeRlMode.active && this.nativeRlMode.session === null && this.nativeRlMode.activation_id === null) return;
    this.nativeRlMode = {
      ...this.nativeRlMode,
      active: false,
      session: null,
      activation_id: null,
    };
    this.trace({ event: 'native_rl_mode_disarmed', reason, native_rl_mode: this.nativeRlMode });
  }

  nativeRlModePayload() {
    const active = this.nativeRlMode.active && this.nativeRlMode.session === this.session;
    return {
      ...this.nativeRlMode,
      active,
      session: active ? this.nativeRlMode.session : null,
      activation_id: active ? this.nativeRlMode.activation_id : null,
    };
  }

  setNativeRlMode({
    active,
    backend = 'http',
    specialist = 'auto',
    port = 8771,
    url: rawUrl,
    hz = 10,
    task_mode = 3,
    waypoint = null,
    target_ids = [],
    timeout_seconds = 180,
    expected_session,
    expected_activation_id,
  } = {}) {
    const cleanBackend = backend === 'cuda' ? 'http' : backend;
    if (!['lua', 'http'].includes(cleanBackend)) {
      throw new Error('dst_native_rl_mode backend must be "lua", "http", or "cuda".');
    }
    const cleanSpecialist = specialist ?? 'auto';
    if (!['auto', 'overworld', 'caves', 'ag'].includes(cleanSpecialist)) {
      throw new Error('dst_native_rl_mode specialist must be "auto", "overworld", "caves", or "ag".');
    }
    const cleanPort = Math.min(65535, Math.max(1024, Math.round(port)));
    const url = cleanBackend === 'lua' ? null : (rawUrl ?? `http://127.0.0.1:${cleanPort}/act`);
    if (cleanBackend === 'http' && (typeof url !== 'string' || !/^http:\/\/127\.0\.0\.1:\d+\/act$/.test(url))) {
      throw new Error('dst_native_rl_mode requires a loopback URL http://127.0.0.1:<port>/act.');
    }
    const cleanHz = Math.min(20, Math.max(5, Math.round(hz)));
    const modeMap = {
      fight_clear: 0,
      defend_only: 1,
      evade_escape: 2,
      forage_survive: 3,
      target_mobs: 4,
    };
    const cleanMode = typeof task_mode === 'string'
      ? modeMap[task_mode]
      : (Number.isInteger(task_mode) && task_mode >= 0 && task_mode <= 4 ? task_mode : undefined);
    if (cleanMode === undefined) {
      throw new Error('dst_native_rl_mode task_mode must be 0..4 or one of fight_clear, defend_only, evade_escape, forage_survive, target_mobs.');
    }
    let cleanWaypoint = null;
    if (Array.isArray(waypoint) && waypoint.length === 2 && Number.isFinite(waypoint[0]) && Number.isFinite(waypoint[1])) {
      cleanWaypoint = [waypoint[0], waypoint[1]];
    } else if (waypoint && typeof waypoint === 'object' && Number.isFinite(waypoint.x) && Number.isFinite(waypoint.z)) {
      cleanWaypoint = [waypoint.x, waypoint.z];
    } else if (waypoint !== null && waypoint !== undefined) {
      throw new Error('dst_native_rl_mode waypoint must be [x, z], { x, z }, or null.');
    }
    const cleanTargets = Array.isArray(target_ids) ? [...new Set(target_ids.map(String))].slice(0, 16) : [];
    const cleanTimeout = Math.min(600, Math.max(5, Math.round(timeout_seconds)));

    if (active) {
      const state = this.snapshot();
      if (expected_session && expected_session !== this.session) {
        throw new Error('The client session changed before arming native_rl.');
      }
      if (!state.connected || !this.session || state.lifecycle !== 'in_game'
        || this.observation.observation_failed || this.observation.player?.health?.current === 0) {
        throw new Error('Arming native_rl requires a connected, living in-game session.');
      }
      if (this.observation.player?.movement_prediction !== false) {
        throw new Error('Arming native_rl requires confirmed Lag Compensation (movement_prediction === false) OFF.');
      }
      if (this.rlPolicy.active) {
        throw new Error('Specialist AG rl_policy is active; disarm it before arming native_rl.');
      }
      if (this.combatMode.active) {
        throw new Error('General combat_rl is active; disarm it before arming native_rl.');
      }
      if (this.pendingStop || this.foreignOwner() || this.localEncounter()) {
        throw new Error('Another stop or local encounter owns the client; wait for clearance before arming native_rl.');
      }
      // Preserve activation_id when updating live task_mode/waypoint/targets on an already-active session
      // (e.g. Actor-Side Risk Advisor pivoting FightClear -> EvadeEscape without resetting GRU hidden state).
      const liveUpdate = this.nativeRlMode.active
        && this.nativeRlMode.session === this.session
        && this.nativeRlMode.backend === cleanBackend
        && (!expected_activation_id || expected_activation_id === this.nativeRlMode.activation_id);
      this.nativeRlMode = {
        active: true,
        backend: cleanBackend,
        specialist: cleanSpecialist === 'auto' ? null : cleanSpecialist,
        url,
        port: cleanPort,
        hz: cleanHz,
        task_mode: cleanMode,
        waypoint: cleanWaypoint,
        target_ids: cleanTargets,
        timeout_seconds: cleanTimeout,
        session: this.session,
        activation_id: liveUpdate ? this.nativeRlMode.activation_id : randomUUID(),
      };
    } else {
      if (expected_session && this.session && expected_session !== this.session) {
        throw new Error('The client session changed before disarming native_rl.');
      }
      if (expected_activation_id) {
        const bridgeAct = this.nativeRlMode.active ? this.nativeRlMode.activation_id : null;
        const obsAct = this.observation?.native_rl?.active ? this.observation.native_rl.activation_id : null;
        if ((bridgeAct && bridgeAct !== expected_activation_id) || (obsAct && obsAct !== expected_activation_id)) {
          throw new Error('A different native_rl activation owns the client; refusing unscoped disarm.');
        }
      }
      this.nativeRlMode = {
        ...this.nativeRlMode,
        active: false,
        backend: cleanBackend,
        specialist: cleanSpecialist === 'auto' ? null : cleanSpecialist,
        url,
        port: cleanPort,
        hz: cleanHz,
        task_mode: cleanMode,
        waypoint: cleanWaypoint,
        target_ids: cleanTargets,
        timeout_seconds: cleanTimeout,
        session: null,
        activation_id: null,
      };
    }
    this.trace({ event: 'native_rl_mode', native_rl_mode: this.nativeRlMode });
    return this.nativeRlModePayload();
  }

  viewerTravelAllowed() {
    const task = this.tasks.active;
    const plan = task?.plan;
    if (!walkingActions.has(this.active?.verb) || this.lifecycle !== 'in_game'
      || this.pendingStop || this.disengage || this.localSuspended() || this.foreignOwner()) return false;
    if (!task) return true;
    return Boolean(task.child === this.active.id && plan && !task.emergency_retreat
      && !['hunt', 'recover', 'retreat'].includes(task.goal.type)
      && (!plan.safety || plan.safety === 'food') && !plan.detour && !plan.combat_target && !plan.emergency_escape);
  }

  expire() {
    // The crossing deadline is wall time, including native loading screens.
    if (this.active?.verb === 'cave_travel' && this.clock() > this.active.deadline) {
      const job = this.active;
      if (job.session === this.session && this.lifecycle === 'in_game') this.queueStop(job.owner_id);
      this.finish(job, 'failed', undefined, 'Cave travel timed out without a verified arrival.');
    }
    // During a transport gap the client may have entered defense since the last
    // packet. Do not queue a stop based on an obsolete view of that encounter.
    if (this.detached()) return;
    if (this.disengage && !this.localSuspended()) {
      const { owner_id: owner, reason } = this.disengage;
      this.disengage = null;
      if (this.active?.owner_id === owner) this.finish(this.active, 'failed', undefined, reason);
      if ((this.tasks.active?.playId ?? this.tasks.active?.id) === owner) this.tasks.finish(this.tasks.active, 'failed', reason, 'deadline');
      if (this.play.active?.id === owner) this.play.finish(this.play.active, 'failed', reason, 'deadline');
      this.queueStop(owner);
    }
    const job = this.active;
    if (job && this.clock() > job.deadline) {
      if (this.localSuspended() && job.owner_id === this.observation.local_control?.owner_id) {
        this.requestDisengage('Action reached its time budget; finish the encounter by disengaging.');
      } else {
        this.finish(job, 'failed', undefined, 'Action timed out; observe the game before retrying.');
        if (job.verb !== 'join') this.queueStop(job.owner_id);
      }
    }
    this.tasks.expire();
    this.play.expire();
  }

  snapshot() {
    this.expire();
    const age = this.session ? this.clock() - this.lastSeen : null;
    return {
      connected: age !== null && age < 5000,
      runtime_build: this.runtimeBuild,
      session: this.session, observation_seq: this.session ? this.sequence : null, age_ms: age, lifecycle: this.lifecycle,
      observation: this.observation,
      viewer_map_enabled: this.viewerMapEnabled,
      viewer_camera_enabled: this.viewerCameraEnabled,
      demo_record: this.demoRecord,
      rl_policy: this.rlPolicy.active && this.rlPolicy.session === this.session
        ? this.rlPolicy
        : { active: false, backend: this.rlPolicy.backend, url: this.rlPolicy.url, hz: this.rlPolicy.hz, session: null, activation_id: null },
      combat_mode: this.combatModePayload(),
      combat_rl: this.observation.combat_rl ?? null,
      native_rl_mode: this.nativeRlModePayload(),
      native_rl: this.observation.native_rl ?? null,
      map_unet: this.observation.map_unet ?? null,
      last_combat_rl_receipt: this.lastCombatRlReceipt,
      last_rl_policy_receipt: this.lastRlPolicyReceipt,
      last_native_rl_receipt: this.lastNativeRlReceipt,
      local_control: this.observation.local_control ?? null,
      autonomy: { ...this.control(), state: this.foreignOwner() ? 'orphaned' : this.detached() ? 'detached'
        : this.observation.local_control?.paused ? 'paused' : (this.localEncounter() || this.combatRlEncounter()) ? 'defending' : this.ownerId() ? 'active' : 'idle' },
      active_action: this.active?.id ?? null,
      active_task: this.tasks.active ? this.tasks.public(this.tasks.active) : null,
      active_play: this.play.active ? this.play.public(this.play.active) : null,
    };
  }

  finish(job, status, result, error) {
    // Defense can carry Wilson farther before the task planner runs again.
    // Preserve the observed position paired with the intermediate receipt.
    if (job.nextWaypoint && status === 'succeeded' && job.session === this.session
      && this.lifecycle === 'in_game' && !this.observation.observation_failed && this.observation.player) {
      const { x, z } = this.observation.player;
      job.waypointObservation = { x, z };
    }
    if (this.active === job && status === 'succeeded' && job.session === this.session
      && !this.tasks.active && !this.play.active && this.lifecycle === 'in_game'
      && this.observation.world?.shard === 'caves' && !this.observation.observation_failed
      && this.observation.player?.health?.current > 0
      && (job.verb === 'move_to' || job.verb === 'follow_cave_edge')) {
      this.guardOwner = job.owner_id;
    }
    job.status = status;
    job.result = result;
    job.error = error;
    job.finished_at = this.clock();
    if (this.active === job) this.active = null;
    this.trace({ event: 'action_result', action: this.publicAction(job) });
  }

  publicAction(job) {
    return {
      id: job.id, verb: job.verb, status: job.status, owner_id: job.owner_id ?? null,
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

  recentActions(session) {
    return [...this.actions.values()].filter(job => job.session === session)
      .slice(-20).map(job => this.publicAction(job));
  }

  mapCaptureReady() {
    return this.lifecycle === 'in_game' && !this.active && !this.tasks.active && !this.play.active
      && !this.pendingStop && !this.localSuspended() && this.observation.player?.in_light === true
      && !this.observation.player.moving && !this.observation.player.busy
      && !this.observation.threats?.length && !this.observation.local_control?.encounter?.active;
  }

  requestMapCapture() {
    if (!this.mapCaptureReady()) throw new Error('The native map requires a stationary, lit survivor clear of threats and active work.');
    if (this.mapCapture?.expires > this.clock()) throw new Error('A native map capture is already in progress.');
    const id = randomUUID();
    this.mapCapture = { id, session: this.session, expires: this.clock() + 6000 };
    return id;
  }

  releaseMapCapture(id) {
    if (this.mapCapture?.id === id) this.mapCapture = null;
  }

  queueStop(owner = this.ownerId(), actionId) {
    if (!actionId) this.guardOwner = null;
    this.pendingStop = { session: this.session, owner_id: owner ?? this.observation.local_control?.owner_id ?? null, actionId };
  }

  cancelNative(reason) {
    const owner = this.ownerId();
    const actionId = this.active && this.tasks.active?.child === this.active.id ? this.active.id : undefined;
    const defensivelySuspended = actionId && this.observation.local_control?.suspended_command_id === actionId;
    if (this.localEncounter() && this.ownerId() && this.lifecycle === 'in_game'
      && !defensivelySuspended && !this.observation.observation_failed && this.observation.player?.health?.current !== 0) {
      this.requestDisengage(reason);
      return;
    }
    if (this.active) this.finish(this.active, 'cancelled', undefined, reason);
    this.queueStop(owner, actionId);
  }

  command(verb, args, { taskId, playId } = {}) {
    const state = this.snapshot();
    if (verb === 'stop' && args.expected_session && (args.expected_session !== this.session || !state.connected)) {
      throw new Error('The client session changed or disconnected before the stop request.');
    }
    if (!state.connected && (verb !== 'stop' || !this.session)) throw new Error('DST client bridge is disconnected. Open DST with the local mod enabled.');
    if (verb === 'join' && state.lifecycle !== 'frontend') throw new Error('Join requires the authenticated main menu.');
    if (verb === 'select_character' && state.lifecycle !== 'character_select') throw new Error('Character selection is not open.');
    if (gameplay.has(verb) && state.lifecycle !== 'in_game') throw new Error('The player must be alive and in the game.');
    if (verb !== 'stop' && this.foreignOwner()) throw new Error('The client still owns an earlier encounter. Observe its safe completion or use dst_stop; it cannot be adopted.');
    if (verb !== 'stop' && this.localSuspended()) throw new Error('Local defense or a blocking screen owns the client; wait for it to resume.');
    if (this.play.active && verb !== 'stop' && this.play.active.id !== playId
      && !(taskId === this.tasks.active?.id && this.tasks.active?.playId === this.play.active.id)) {
      throw new Error('Automatic play is active. Use dst_stop before taking manual control.');
    }
    if (this.tasks.active && verb !== 'stop' && this.tasks.active.id !== taskId) throw new Error('A survival task is active. Use dst_stop before taking manual control.');
    if (this.rlPolicy.active && verb !== 'stop') throw new Error('RL policy is active. Disarm it or use dst_stop before issuing another command.');
    if (this.combatMode.active && verb !== 'stop' && !taskId && !playId) throw new Error('Combat RL mode is active. Disarm it or use dst_stop before issuing another command.');
    if (this.pendingStop && verb !== 'stop') throw new Error('Waiting for the game to acknowledge a stop.');
    if (this.active && verb !== 'stop') throw new Error(`Action ${this.active.id} is still ${this.active.status}. Wait or stop it first.`);
    let departure, expectedArrival;
    if (verb === 'wormhole_travel') {
      const mouth = this.observation.structures?.find(t => t.prefab === 'wormhole' && t.travel_available && String(t.target_id) === args.target_id);
      if (!mouth || !worldNavigationKey(this.observation.world)) throw new Error('Choose a currently observed, usable wormhole.');
      departure = { x: mouth.x, z: mouth.z, world_key: worldNavigationKey(this.observation.world) };
    }
    if (verb === 'cave_travel') {
      const { world, player } = this.observation;
      departure = observedCaveEndpoint(this.observation, args.target_id);
      if (!args.target_id || !departure || !world.server_name || player.prefab !== 'wilson' || !(player.health?.current > 0)
        || player.controls_enabled !== true || this.observation.observation_failed)
        throw new Error('Cave travel requires a living Wilson, a known server, and a currently observed open sinkhole or staircase on this shard.');
      if ([this.observation.connection, this.joinedEndpoint].some(endpoint => endpoint && !matchesShard(endpoint, world.shard)))
        throw new Error('Cave travel requires the owned local Master and Caves endpoints.');
      const known = this.tasks.navigation.cave_links?.find(link => {
        const e = link[world.shard];
        return e.world_key === departure.world_key && Math.hypot(e.x - departure.x, e.z - departure.z) < 0.5;
      });
      expectedArrival = known?.[otherShard(world.shard)];
    }
    if (verb === 'stop') {
      this.guardOwner = null;
      this.play.cancel();
      this.tasks.cancel();
      this.disarmRlPolicy('stop_requested');
      this.disarmCombatMode('stop_requested', { clearAmbush: true });
      this.disarmNativeRlMode('stop_requested');
      this.pendingStop = null;
      this.disengage = null;
      if (this.active) this.finish(this.active, 'cancelled', undefined, 'Cancelled by stop request.');
    }
    const id = randomUUID();
    const isMinotaurAttack = verb === 'attack'
      && Boolean(this.observation.mobs?.some(m => String(m.target_id) === String(args.target_id) && m.prefab === 'minotaur'));
    let resolvedArgs = args;
    if (verb === 'attack') {
      const isNeural = b => b === 'rl' || b === 'lua';
      const requestedBackend = args.backend ?? 'auto';
      if (isNeural(requestedBackend) && isMinotaurAttack) {
        throw new Error('Ancient Guardian (minotaur) stays on dedicated specialist dst_rl_policy (port 8767), not general combat_rl.');
      }
      const effectiveBackend = !isMinotaurAttack
        ? (isNeural(requestedBackend) ? requestedBackend : (requestedBackend === 'auto' && isNeural(this.combatMode.backend) ? this.combatMode.backend : null))
        : null;
      if (effectiveBackend) {
        if (this.observation.player?.movement_prediction === true) {
          throw new Error('Combat RL attack requires Lag Compensation (movement_prediction) OFF.');
        }
        const defHz = effectiveBackend === 'lua' ? 15 : 10;
        resolvedArgs = {
          ...args,
          backend: effectiveBackend,
          port: args.port ?? this.combatMode.port ?? 8769,
          hz: args.hz ?? (effectiveBackend === this.combatMode.backend ? (this.combatMode.hz ?? defHz) : defHz),
          allow_heal: args.allow_heal ?? this.combatMode.allow_heal ?? true,
          allow_craft: args.allow_craft ?? this.combatMode.allow_craft ?? true,
          allow_panflute: args.allow_panflute ?? this.combatMode.allow_panflute ?? true,
          loot_mode: args.loot_mode ?? this.combatMode.loot_mode ?? 'urgent_only',
          want_loot_urgent: args.want_loot_urgent ?? this.combatMode.want_loot_urgent ?? ['meat', 'pigskin'],
          want_loot_optional: args.want_loot_optional ?? this.combatMode.want_loot_optional ?? [],
          max_hits_abort: args.max_hits_abort !== undefined ? args.max_hits_abort : (this.combatMode.max_hits_abort ?? null),
        };
      }
    }
    const job = {
      id, verb, args: resolvedArgs, status: 'queued', ...(verb === 'follow_cave_edge' ? { world_key: worldNavigationKey(this.observation.world) } : {}),
      owner_id: gameplay.has(verb) ? playId ?? this.tasks.active?.playId ?? taskId ?? id : null,
      created_at: this.clock(), deadline: this.clock() + (verb === 'attack' ? (isMinotaurAttack ? 970000 : 185000) : verb === 'cook_meatballs' ? 150000
        : verb === 'move_to' ? 95000 : (verb === 'join' || verb === 'cave_travel') ? 90000 : 45000),
      session: this.session,
      ...(departure ? { departure, expectedArrival, serverName: this.observation.world.server_name } : {}),
    };
    if (taskId && verb === 'harvest') {
      const target = this.observation.targets?.find(t => t.action === 'PICKUP' && String(t.target_id) === args.target_id);
      const counts = this.observation.inventory?.counts;
      if (target?.product && counts) job.pickup = { x: target.x, z: target.z, product: target.product, before: counts[target.product] ?? 0 };
    }
    if (taskId && verb === 'move_to' && !args.avoid_webs) {
      const route = this.tasks.active?.memory.travel;
      const point = route?.waypoints[route.cursor];
      if (point && point.x === args.x && point.z === args.z) job.nextWaypoint = route.waypoints[route.cursor + 1];
    }
    this.actions.set(job.id, job);
    this.active = job;
    while (this.actions.size > 200) this.actions.delete(this.actions.keys().next().value);
    this.trace({ event: 'command', id: job.id, verb, owner_id: job.owner_id,
      args: { ...args, ...(args.password ? { password: '[redacted]' } : {}) } });
    return this.publicAction(job);
  }

  reconcilePickup(previousSeen) {
    const job = this.active;
    const pickup = job?.pickup;
    if (!pickup) return;
    // Loose food can disappear on approach. Require continuous idle observations
    // near the original spot, with room left in the client's 100-target scan.
    const { player, inventory, targets, active_command, local_control } = this.observation;
    if (active_command?.id !== job.id || local_control?.owner_id !== job.owner_id || local_control.suspended_command_id
      || this.foreignOwner() || this.localSuspended() || this.disengage || this.pendingStop
      || !player?.controls_enabled || !player.in_light || player.busy !== false || player.moving !== false
      || player.working || player.attacking || player.active_item_id || inventory?.active_item
      || !(Math.hypot(player.x - pickup.x, player.z - pickup.z) <= 6)
      || !inventory?.counts || (inventory.counts[pickup.product] ?? 0) !== pickup.before
      || !Array.isArray(targets) || targets.length >= 100 || targets.some(t => String(t.target_id) === job.args.target_id)) {
      pickup.missingSince = null;
      return;
    }
    if (this.lastSeen - previousSeen >= 1000) pickup.missingSince = null;
    pickup.missingSince ??= this.lastSeen;
    if (this.lastSeen - pickup.missingSince < 1500) return;
    this.finish(job, 'failed', undefined, 'Loose pickup disappeared without an inventory gain.');
    this.queueStop(job.owner_id, job.id);
  }

  reconcileLocal(previousSeen, previousControl, results, previousCombatRl = null) {
    const local = this.observation.local_control;
    const combatRl = this.observation.combat_rl;
    const owner = this.ownerId();
    const combatRlRevoked = combatRl?.revoked_activation_id != null
      && (this.combatMode.active && combatRl.revoked_activation_id === this.combatMode.activation_id
        || (this.combatMode.ambush_armed && combatRl.revoked_reason));
    if (combatRlRevoked) {
      const reason = combatRl.revoked_reason ?? 'Manual gameplay input took control from combat_rl.';
      this.disarmCombatMode(reason, { clearAmbush: true });
      if (this.tasks.active && (this.tasks.active.memory?.combat_backend === 'rl' || this.tasks.active.memory?.combat_backend === 'lua')) {
        this.tasks.finish(this.tasks.active, 'cancelled', reason);
      }
      if (this.play.active && (this.play.active.orders?.combat_backend === 'rl' || this.play.active.orders?.combat_backend === 'lua')) {
        this.play.finish(this.play.active, 'cancelled', reason);
      }
    }
    const receipt = combatRl?.last_receipt;
    if (receipt && Number.isInteger(receipt.receipt_seq) && receipt.receipt_seq > this.processedCombatRlReceiptSeq) {
      this.processedCombatRlReceiptSeq = receipt.receipt_seq;
      this.lastCombatRlReceipt = receipt;
      this.trace({ event: 'combat_rl_handoff', receipt });
      if (this.combatMode.active && (!receipt.activation_id || receipt.activation_id === this.combatMode.activation_id)) {
        this.disarmCombatMode(receipt.handoff_reason ?? receipt.outcome ?? 'handoff');
      }
      if (typeof this.tasks.ingestCombatRlReceipt === 'function') {
        this.tasks.ingestCombatRlReceipt(receipt);
      }
    }
    const revoked = local?.revoked_owner_id;
    if (revoked && [owner, this.active?.owner_id, this.pendingStop?.owner_id, this.guardOwner].includes(revoked)) {
      this.guardOwner = null;
      this.disarmCombatMode('owner_revoked', { clearAmbush: true });
      const failed = local.revoked_status === 'failed';
      const status = failed ? 'failed' : 'cancelled';
      const reason = local.revoked_reason ?? 'Native manual takeover revoked automatic control.';
      const death = this.lifecycle === 'ghost' || this.observation.player?.health?.current === 0;
      const kind = death ? 'death' : this.lifecycle !== 'in_game' ? 'session' : 'fatal';
      if (this.active?.owner_id === revoked) {
        const result = results.find(result => result.id === this.active.id);
        this.finish(this.active, status, result?.result, reason);
      }
      if (this.tasks.active) this.tasks.finish(this.tasks.active, status, reason, failed ? kind : undefined);
      if (this.play.active) this.play.finish(this.play.active, status, reason,
        failed ? death ? 'ghost' : this.lifecycle !== 'in_game' ? 'disconnected' : 'native_fault' : undefined);
      this.pendingStop = null;
      this.disengage = null;
      return;
    }
    if (this.guardOwner && owner !== this.guardOwner && local?.owner_id === owner) this.guardOwner = null;
    // Work deadlines measure work time, not time spent in locally owned defense
    // (legacy or combat_rl) or a map screen. Pause across detached gaps too:
    // native defense may have already ended and resumed the work before this
    // returning packet. Native work deadlines still enforce the actual budget.
    const combatRlActive = Boolean(this.combatRlEncounter());
    const prevCombatRlActive = Boolean(previousCombatRl?.active || previousCombatRl?.encounter?.active);
    const job = this.active;
    if (job && job.verb !== 'cave_travel' && job.owner_id
      && ((local?.owner_id === job.owner_id
        && (local.paused || previousControl?.paused
          || job.verb !== 'attack' && (this.localEncounter() || previousControl?.encounter?.active
            || this.clock() - previousSeen >= 5000)))
        || (job.verb !== 'attack' && (combatRlActive || prevCombatRlActive)))) {
      job.deadline += Math.max(0, this.clock() - previousSeen);
    }
    const task = this.tasks.active;
    if (task?.deadline !== null && task?.deadline !== undefined
      && ((task.playId ?? task.id) === local?.owner_id
        && (local.paused || previousControl?.paused
          || task.child && [local.suspended_command_id, previousControl?.suspended_command_id].includes(task.child))
        || combatRlActive || prevCombatRlActive)) {
      task.deadline += Math.max(0, this.clock() - previousSeen);
    }
  }

  verifyCaveArrival() {
    const job = this.active;
    if (job?.status !== 'traveling') return;
    const { player, world, connection } = this.observation;
    if (['ghost', 'character_select', 'disconnected'].includes(this.lifecycle) || this.observation.observation_failed
      || this.lifecycle === 'frontend' && !bootstrapping(this.observation)) {
      this.finish(job, 'failed', undefined, 'Cave travel lost the living survivor before arrival.');
      return;
    }
    if (job.session !== this.session) {
      if (connection) {
        if (!matchesShard(connection, otherShard(job.departure.shard))) {
          this.finish(job, 'failed', undefined, 'Cave travel connected to an unexpected shard endpoint.');
          return;
        }
        job.destinationPeer ??= { host: connection.host, port: connection.port };
        if (!job.runtimeSeen && ['frontend', 'loading'].includes(this.lifecycle)) job.bootstrapSession ??= this.session;
      }
      if (this.lifecycle === 'in_game') job.runtimeSeen = true;
    }
    if (this.lifecycle !== 'in_game' || player?.controls_enabled !== true) return;
    const key = worldNavigationKey(world);
    if (job.session === this.session && key === job.departure.world_key && player.health?.current > 0) return; // departure animation
    if (!key || world.shard === job.departure.shard || world.server_name !== job.serverName
      || connection && !matchesShard(connection, world.shard)
      || job.expectedArrival && job.expectedArrival.world_key !== key
      || player.prefab !== 'wilson' || !(player.health?.current > 0)) {
      this.finish(job, 'failed', undefined, 'Cave travel arrived in an unexpected world, shard, or survivor.');
      return;
    }
    if (!Number.isFinite(player.x) || !Number.isFinite(player.z)) return;
    job.landing ??= { x: player.x, z: player.z };
    const to = observedCaveEndpoint(this.observation);
    if (!to) return; // Nearby entities may replicate after the player. Stay idle until witnessed or timed out.
    if (Math.hypot(job.landing.x - to.x, job.landing.z - to.z) > 12) {
      this.finish(job, 'failed', undefined, 'The observed cave passage is too far from the arrival position.');
      return;
    }
    const from = job.departure;
    if (job.expectedArrival && Math.hypot(to.x - job.expectedArrival.x, to.z - job.expectedArrival.z) > 0.5) {
      this.finish(job, 'failed', undefined, 'Cave travel reached a different passage than the recorded partner.');
      return;
    }
    const link = { [from.shard]: from, [to.shard]: to };
    const origin = this.navigationStore.get(from.world_key);
    if (!origin || this.tasks.navigationKey !== to.world_key)
      throw new Error('Cave arrival requires both witnessed shard maps.');
    this.navigationStore.set(from.world_key, snapshotNavigation(rememberCaveLink(origin, link)));
    this.tasks.navigation = rememberCaveLink(this.tasks.navigation, link);
    this.navigationStore.set(to.world_key, snapshotNavigation(this.tasks.navigation));
    this.finish(job, 'succeeded', { from, to, cave_link: link, ...(job.destinationPeer ? { connection: job.destinationPeer } : {}) });
  }

  exchange(data) {
    // Reject stale sessions/sequences before touching ownership, deadlines or
    // cancellation. Fresh local encounter state must precede expiry decisions.
    if (this.retired.has(data.session)) throw new Error('Stale client session');
    let previousSeen = this.lastSeen, previousControl = this.observation.local_control, previousCombatRl = this.observation.combat_rl;
    if (this.session !== data.session) {
      this.guardOwner = null;
      this.disarmRlPolicy('session_changed');
      this.disarmCombatMode('session_changed', { clearAmbush: true });
      this.disarmNativeRlMode('session_changed');
      this.processedCombatRlReceiptSeq = 0;
      this.processedRlPolicyReceiptSeq = 0;
      this.processedNativeRlReceiptSeq = 0;
      for (const query of this.recipeQueries.values()) query.reject(new Error('The game session changed while reading recipes.'));
      this.recipeQueries.clear();
      for (const query of this.mapPredictQueries.values()) query.reject(new Error('The game session changed during MapUNet inference.'));
      this.mapPredictQueries.clear();
      this.play.sessionChanged(data.session, data.lifecycle);
      if (this.session) this.retired.add(this.session);
      const job = this.active;
      // DST can load the connecting popup and the destination simulation in
      // separate Lua instances. Only the observed, matching peer in the popup
      // may hand off to that runtime. Neither instance receives the old command.
      const crossing = job?.status === 'traveling'
        && (job.session === this.session || job.bootstrapSession === this.session && !job.runtimeSeen)
        && (['loading', 'in_game'].includes(data.lifecycle) || data.lifecycle === 'frontend' && bootstrapping(data.observation));
      if (job && job.verb !== 'join' && !crossing) this.finish(job, 'failed', undefined, 'Game session changed; observe before issuing another action.');
      if (this.tasks.active) this.tasks.finish(this.tasks.active, 'failed', 'Game session changed; task cannot resume in another world.');
      this.pendingStop = null;
      this.disengage = null;
      this.session = data.session;
      this.joinedEndpoint = null;
      this.sequence = -1;
      previousSeen = this.clock();
      previousControl = null;
      previousCombatRl = null;
      this.trace({ event: 'session', session: data.session });
    }
    if (data.seq <= this.sequence) return { ack_seq: data.seq, command: null, control: this.control(),
      viewer_map_enabled: false, viewer_camera_enabled: false };
    this.sequence = data.seq;
    this.lastSeen = this.clock();
    this.lifecycle = data.lifecycle;
    const { recipe_page: page, map_predict_result: mapPredRes, ...observation } = data.observation;
    this.observation = observation;
    const prevRollbacks = this.expedition?.stats?.rollbacks ?? 0;
    this.expedition?.observe(data, this.lastSeen);
    if ((this.expedition?.stats?.rollbacks ?? 0) > prevRollbacks) {
      this.runContext.is_restored = true;
      this.decisions.recordControlChange({ kind: 'possible_rollback', rollbacks: this.expedition.stats.rollbacks });
    }
    const rlReceipt = observation.rl_policy?.last_receipt;
    if (rlReceipt && Number.isInteger(rlReceipt.receipt_seq) && rlReceipt.receipt_seq > this.processedRlPolicyReceiptSeq) {
      this.processedRlPolicyReceiptSeq = rlReceipt.receipt_seq;
      this.lastRlPolicyReceipt = rlReceipt;
      this.trace({ event: 'rl_policy_handoff', receipt: rlReceipt });
      if (this.rlPolicy.active && (!rlReceipt.activation_id || rlReceipt.activation_id === this.rlPolicy.activation_id)) {
        this.disarmRlPolicy(rlReceipt.reason ?? rlReceipt.outcome ?? 'rl_policy_handoff');
      }
    }
    if (this.lifecycle !== 'in_game' || observation.observation_failed || observation.player?.health?.current === 0) {
      this.guardOwner = null;
      this.disarmRlPolicy('lifecycle_or_observation_changed');
      this.disarmCombatMode('lifecycle_or_observation_changed', { clearAmbush: true });
      this.disarmNativeRlMode('lifecycle_or_observation_changed');
      if (this.lifecycle !== 'in_game' || observation.observation_failed) {
        for (const query of this.mapPredictQueries.values()) query.reject(new Error('Client left in-game state during MapUNet inference.'));
        this.mapPredictQueries.clear();
      }
    }
    if (this.rlPolicy.active && (this.rlPolicy.session !== this.session
      || (this.rlPolicy.activation_id && observation.rl_policy?.revoked_activation_id === this.rlPolicy.activation_id))) {
      this.disarmRlPolicy(observation.rl_policy?.revoked_reason ?? 'manual_takeover_or_session_mismatch');
    }
    if (this.combatMode.active && (this.combatMode.session !== this.session
      || (this.combatMode.activation_id && (
        observation.combat_rl?.revoked_activation_id === this.combatMode.activation_id
        || observation.combat_rl?.last_receipt?.activation_id === this.combatMode.activation_id
      )))) {
      this.disarmCombatMode(
        observation.combat_rl?.revoked_reason
          ?? observation.combat_rl?.last_receipt?.handoff_reason
          ?? 'combat_rl_completed_or_revoked',
      );
    }
    const nativeRlReceipt = observation.native_rl?.last_receipt;
    if (nativeRlReceipt && Number(nativeRlReceipt.seq) > this.processedNativeRlReceiptSeq) {
      this.processedNativeRlReceiptSeq = Number(nativeRlReceipt.seq);
      this.lastNativeRlReceipt = nativeRlReceipt;
      this.trace({ event: 'native_rl_handoff', receipt: nativeRlReceipt });
    }
    if (this.nativeRlMode.active && (this.nativeRlMode.session !== this.session
      || observation.player?.movement_prediction !== false
      || (this.nativeRlMode.activation_id && (
        observation.native_rl?.revoked_activation_id === this.nativeRlMode.activation_id
        || observation.native_rl?.last_receipt?.activation_id === this.nativeRlMode.activation_id
      )))) {
      const lagCompReason = observation.player?.movement_prediction !== false
        ? 'lag_compensation_not_confirmed_off'
        : null;
      this.disarmNativeRlMode(
        lagCompReason
          ?? observation.native_rl?.revoked_reason
          ?? observation.native_rl?.last_receipt?.handoff_reason
          ?? 'native_rl_completed_or_revoked',
      );
    }
    if (page && this.recipeQueries.has(page.id)) {
      const query = this.recipeQueries.get(page.id);
      this.recipeQueries.delete(page.id);
      if (page.error) query.reject(new Error(page.error));
      else if (query.request.catalog === 'mobs') query.resolve({ total: page.total, offset: page.offset, next_offset: page.next_offset ?? null, mobs: page.mobs });
      else query.resolve({ connected: true, age_ms: 0, total: page.total, offset: page.offset, next_offset: page.next_offset ?? null,
        recipes: Array.isArray(page.recipes) ? {} : page.recipes });
    }
    if (mapPredRes && this.mapPredictQueries.has(mapPredRes.id)) {
      const query = this.mapPredictQueries.get(mapPredRes.id);
      this.mapPredictQueries.delete(mapPredRes.id);
      if (mapPredRes.error) query.reject(new Error(mapPredRes.error));
      else {
        const { id: _id, ...result } = mapPredRes;
        query.resolve({ backend: 'lua', ...result });
      }
    }
    this.reconcileLocal(previousSeen, previousControl, data.results, previousCombatRl);
    for (const result of data.results) {
      const job = this.actions.get(result.id);
      if (!job || terminal.has(job.status)) continue;
      if (job.verb === 'join' && result.status === 'succeeded' && result.result?.connection_started) {
        job.status = 'connecting';
      } else if (job.verb === 'cave_travel') {
        if (job.session !== data.session) continue;
        if (result.status !== 'succeeded') this.finish(job, result.status, result.result, result.error);
        else if (result.result?.travel_started === true && result.result.target_id === job.args.target_id
          && result.result.from_shard === job.departure.shard && result.result.to_shard === otherShard(job.departure.shard)
          && ['running', 'traveling'].includes(job.status)) job.status = 'traveling';
        else this.finish(job, 'failed', undefined, 'Native client did not confirm starting cave travel.');
      } else if (job.verb === 'wormhole_travel' && result.status === 'succeeded') {
        const { from, to, target_id, arrival_id } = result.result ?? {};
        const view = this.observation;
        const exit = view.structures?.find(t => t.prefab === 'wormhole' && String(t.target_id) === arrival_id);
        const near = (a, b, range) => a && b && Math.hypot(a.x - b.x, a.z - b.z) <= range;
        if (job.session !== this.session || !(view.player?.health?.current > 0) || this.lifecycle !== 'in_game' || view.observation_failed
          || job.departure.world_key !== worldNavigationKey(view.world) || target_id !== job.args.target_id || target_id === arrival_id
          || !near(from, job.departure, 0.5) || !near(to, exit, 0.5) || !near(to, view.player, 6) || near(from, to, 1)) {
          this.finish(job, 'failed', undefined, 'The wormhole exit could not be verified on this shard.');
        } else {
          this.tasks.navigation = rememberWormhole(this.tasks.navigation, from, to);
          this.finish(job, 'succeeded', { from, to });
        }
      } else this.finish(job, result.status, result.result, result.error);
    }
    if (this.active && this.active.status !== 'traveling' && gameplay.has(this.active.verb)
      && (this.lifecycle !== 'in_game' || this.observation.observation_failed || this.observation.player?.health?.current === 0)) {
      this.finish(this.active, 'failed', undefined, 'Player lifecycle or observation changed; native control disarmed.');
    }
    const joinReady = this.lifecycle === 'character_select'
      || (this.lifecycle === 'in_game' && !this.observation.observation_failed
        && this.observation.player?.controls_enabled === true);
    if (this.active?.verb === 'join' && this.active.status === 'connecting' && joinReady) {
      const args = this.active.args;
      this.joinedEndpoint = { host: args.host === 'localhost' ? '127.0.0.1' : args.host, port: args.port };
      this.finish(this.active, 'succeeded', { lifecycle: this.lifecycle });
    }
    this.reconcilePickup(previousSeen);
    this.expire();
    if (this.pendingStop?.session === this.session && !this.active) {
      const { owner_id, actionId } = this.pendingStop;
      const stop = { id: randomUUID(), verb: 'stop', args: actionId ? { action_id: actionId } : {}, status: 'queued', owner_id,
        created_at: this.clock(), deadline: this.clock() + 45000, session: this.session };
      this.pendingStop = null;
      this.actions.set(stop.id, stop);
      this.active = stop;
    }
    this.tasks.captureObservation();
    for (const receipt of data.results) {
      const edge = this.actions.get(receipt.id);
      if (edge?.verb !== 'follow_cave_edge' || edge.edge_recorded || edge.session !== this.session
        || !edge.world_key || edge.world_key !== this.tasks.navigationKey || !receipt.result?.landing || this.lifecycle !== 'in_game') continue;
      edge.edge_recorded = true;
      edge.result = receipt.result;
      this.tasks.navigation = recordEdgeLanding(this.tasks.navigation, edge);
      this.navigationStore.set(edge.world_key,snapshotNavigation(this.tasks.navigation));
    }
    try {
      this.verifyCaveArrival();
      if (!this.foreignOwner() && !this.localSuspended()) { this.tasks.update(); this.play.update(); }
      else if (this.lifecycle !== 'in_game' || this.observation.observation_failed || this.observation.player?.health?.current === 0) {
        this.tasks.update(); this.play.update();
      }
    } catch (error) {
      if (this.tasks.active) this.tasks.finish(this.tasks.active, 'failed', `Survival planner failed: ${error.message}`);
      if (this.play.active) this.play.fail(`Automatic play failed: ${error.message}`, 'planner_error');
      this.cancelNative('Survival planner failed; native stop requested.');
    }
    const job = this.active;
    let command = null;
    if (job && ['queued', 'running'].includes(job.status) && job.session === this.session
      && (job.verb === 'stop' || !this.foreignOwner())) {
      job.status = 'running';
      command = { id: job.id, verb: job.verb, args: job.args, owner_id: job.owner_id };
      if (job.nextWaypoint) command.next_waypoint = job.nextWaypoint;
    }
    const autonomyState = this.foreignOwner() ? 'orphaned' : this.detached() ? 'detached'
      : this.observation.local_control?.paused ? 'paused' : (this.localEncounter() || this.combatRlEncounter()) ? 'defending' : this.ownerId() ? 'active' : 'idle';
    if (autonomyState !== this._lastAutonomyState) {
      this.decisions.recordControlChange({ kind: 'autonomy_state', from: this._lastAutonomyState, to: autonomyState });
      this._lastAutonomyState = autonomyState;
    }
    this.trace({ event: 'observation', session: this.session, seq: data.seq, lifecycle: this.lifecycle, observation: this.observation });
    const tracked = [this.tasks.active?.goal, ...(this.play.active?.milestones ?? []).filter(m => m.status !== 'succeeded').map(m => m.goal)]
      .filter(g => g?.type === 'craft').map(g => g.recipe);
    const query = this.recipeQueries.values().next().value;
    if (query?.watch) tracked.push(query.watch);
    const mapQuery = this.mapPredictQueries.values().next().value;
    const viewerTravel = this.viewerTravelAllowed();
    const mapCapture = this.mapCapture;
    return { ack_seq: data.seq, command, control: this.control(),
      viewer_map_enabled: this.viewerMapEnabled && viewerTravel && job.verb === 'move_to',
      viewer_camera_enabled: this.viewerCameraEnabled && viewerTravel,
      demo_record: this.demoRecord,
      rl_policy: this.rlPolicy.active && this.rlPolicy.session === this.session
        ? this.rlPolicy
        : { active: false, backend: this.rlPolicy.backend, url: this.rlPolicy.url, hz: this.rlPolicy.hz, session: null, activation_id: null },
      combat_mode: this.combatModePayload(),
      native_rl_mode: this.nativeRlModePayload(),
      ...(mapCapture?.session === this.session && mapCapture.expires > this.clock() && this.mapCaptureReady()
        ? { map_capture_id: mapCapture.id } : {}),
      recipe_watch: [...new Set(tracked)], recipe_query: query?.request,
      map_oracle_result: this.oracle?.poll(this),
      ...(mapQuery ? { map_predict_query: mapQuery.request } : {}),
      poi_watch: this.activePoiWatch() };
  }
}
