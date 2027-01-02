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
    this.lastNativeRlDisarm = null;
    this.nativeRlMode = {
      active: false,
      backend: 'lua',
      specialist: null,
      ambush_armed: false,
      auto_disengage_when_clear: false,
      url: 'http://127.0.0.1:8771/act',
      port: 8771,
      hz: 10,
      task_mode: 0,
      waypoint: null,
      target_ids: [],
      timeout_seconds: 180,
      require_idle: false,
      session: null,
      activation_id: null,
    };
    this.lastNativeRlReceipt = null;
    this.processedNativeRlReceiptSeq = 0;
    this.processedNativeRlRevocationId = null;
    this.processedGuardStopSeq = 0;
    this.bridgeStopSeq = 0;
    this.rearmedNativeRlIds = new Set();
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
    } else if (entry.event === 'native_rl_handoff' && entry.receipt) {
      this.decisions.recordInterruption({
        kind: 'native_rl_handoff',
        outcome: entry.receipt.handoff_reason ?? null,
        dmg: entry.receipt.damage_taken ?? null,
        specialist: entry.receipt.specialist ?? null,
      });
      if (entry.receipt.activation_id) {
        const okReasons = new Set(['threats_cleared', 'targets_defeated', 'guardian_killed', 'succeeded']);
        const cancelReasons = new Set(['revoked', 'stopped', 'stopped_by_agent', 'stopped_by_hud', 'disarmed_by_bridge', 'cancelled']);
        const reason = entry.receipt.handoff_reason ?? null;
        const status = okReasons.has(reason) ? 'succeeded' : (cancelReasons.has(reason) ? 'cancelled' : 'failed');
        this.decisions.completeInline('native_rl', entry.receipt.activation_id, {
          status,
          receipt: entry.receipt,
          error: status === 'succeeded' ? null : reason,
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

  nativeRlEncounter() {
    const rl = this.observation.native_rl;
    return rl?.active === true ? rl : null;
  }

  localSuspended() {
    return Boolean(this.localEncounter() || this.nativeRlEncounter()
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

  setDemoRecord({ active, run_id, source = 'human', hz = 20, schema, require_idle = false, expected_run_id }) {
    const cleanHz = Math.min(30, Math.max(5, Math.round(hz)));
    if (schema !== undefined && schema !== 'arena' && schema !== 'combat' && schema !== 'expedition') throw new Error('Invalid demo schema (use arena, combat or expedition).');
    if (active) {
      if (require_idle && (this.demoRecord.active || this.expedition)) {
        throw new Error('Another demo recording is already active; leaving it untouched.');
      }
      const resolved = run_id ?? `${source}-${new Date(this.clock()).toISOString().replace(/[:.]/g, '-').slice(0, 19)}`;
      if (!/^[A-Za-z0-9._-]{1,80}$/.test(resolved)) throw new Error('Invalid demo run_id.');
      const config = { active: true, run_id: resolved, source, hz: cleanHz, ...(schema && schema !== 'arena' ? { schema } : {}) };
      if (this.expedition || (schema === 'expedition' && this.demoRecord.active)) {
        throw Error('Stop the current recording first.');
      }
      if (schema === 'expedition') {
        if (!this.startExpedition) throw Error('Expedition storage unavailable.');
        if (source === 'human' && (this.play.active || this.tasks.active || this.active
          || this.nativeRlMode.active || this.nativeRlMode.ambush_armed
          || this.observation.native_rl?.active || this.observation.native_rl?.ambush_armed)) throw Error('Stop automation before recording human play.');
        this.expedition = this.startExpedition(config, this.runtimeBuild, this.clock());
      }
      this.demoRecord = config;
      this.runContext.run_id = resolved;
      this.onTraceRotate?.(resolved);
    } else {
      if (expected_run_id && (!this.demoRecord.active || this.demoRecord.run_id !== expected_run_id)) {
        throw new Error('A different demo recording owns the recorder; refusing unscoped stop.');
      }
      this.expedition?.finish(this.clock());
      this.expedition = null;
      this.demoRecord = { active: false, run_id: null, source: this.demoRecord.source, hz: cleanHz };
    }
    this.trace({ event: 'demo_record', demo_record: this.demoRecord });
    return { ...this.demoRecord };
  }

  disarmNativeRlMode(reason = null, { clearAmbush = false, receipt: explicitReceipt = null, status: explicitStatus = null } = {}) {
    const changed = this.nativeRlMode.active || this.nativeRlMode.session !== null
      || this.nativeRlMode.activation_id !== null || (clearAmbush && this.nativeRlMode.ambush_armed);
    if (!changed) return;
    const prevActivationId = this.nativeRlMode.activation_id;
    if (prevActivationId) {
      this.lastNativeRlDisarm = {
        activation_id: prevActivationId,
        reason: reason ?? 'native_rl_disarmed',
      };
    }
    this.nativeRlMode = {
      ...this.nativeRlMode,
      active: false,
      require_idle: false,
      session: null,
      activation_id: null,
      ...(clearAmbush ? { ambush_armed: false } : {}),
    };
    this.rearmedNativeRlIds.clear();
    if (prevActivationId) {
      const receipt = (explicitReceipt?.activation_id === prevActivationId ? explicitReceipt : null)
        ?? (this.lastNativeRlReceipt?.activation_id === prevActivationId ? this.lastNativeRlReceipt : null);
      const ok = receipt && ['threats_cleared', 'targets_defeated', 'guardian_killed', 'succeeded'].includes(receipt.handoff_reason);
      const cancelled = !ok && (explicitStatus === 'cancelled'
        || (explicitStatus == null && ['stop_requested', 'manual_takeover_or_session_mismatch', 'disabled', 'manual_disarm', 'revoked', 'stopped_by_hud'].includes(reason)));
      const finalStatus = ok ? 'succeeded' : (explicitStatus === 'failed' ? 'failed' : cancelled ? 'cancelled' : 'failed');
      this.decisions.completeInline('native_rl', prevActivationId, {
        status: finalStatus,
        receipt,
        error: ok ? null : (reason ?? 'native_rl_disarmed'),
        obsSeq: this.session ? this.sequence : null,
        obsSummary: this.summarySnapshot(),
      });
    }
    this.trace({ event: 'native_rl_mode_disarmed', reason, native_rl_mode: this.nativeRlMode });
  }

  armNativeRlBackend(backend, { ambushArmed = true, hz = 10 } = {}) {
    const cleanBackend = backend === 'cuda' ? 'http' : backend;
    if (!['lua', 'http'].includes(cleanBackend)) {
      throw new Error(`Unsupported combat_backend: ${backend}; use "lua", "http", or "cuda".`);
    }
    const cleanHz = Math.min(20, Math.max(5, Math.round(hz ?? 10)));
    this.nativeRlMode = {
      ...this.nativeRlMode,
      backend: cleanBackend,
      ambush_armed: Boolean(ambushArmed),
      hz: cleanHz,
    };
    this.trace({ event: 'native_rl_mode', native_rl_mode: this.nativeRlMode });
    return this.nativeRlModePayload();
  }

  nativeRlModePayload() {
    const active = this.nativeRlMode.active && this.nativeRlMode.session === this.session;
    return {
      ...this.nativeRlMode,
      active,
      session: active ? this.nativeRlMode.session : null,
      activation_id: active ? this.nativeRlMode.activation_id : null,
      ack_guard_stop_seq: this.processedGuardStopSeq,
      bridge_stop_seq: this.bridgeStopSeq,
      last_disarmed_activation_id: this.lastNativeRlDisarm?.activation_id ?? null,
      last_disarmed_reason: this.lastNativeRlDisarm?.reason ?? null,
    };
  }

  setNativeRlMode({
    active,
    backend = 'lua',
    specialist = 'auto',
    port = 8771,
    url: rawUrl,
    hz = 10,
    task_mode = 0,
    waypoint = null,
    target_ids = [],
    ambush_armed,
    auto_disengage_when_clear = false,
    timeout_seconds = 180,
    expected_session,
    expected_activation_id,
    expected_guard_stop_seq,
    expected_bridge_stop_seq,
    require_idle = false,
    _allowActiveTask = false,
  } = {}) {
    if ((active || ambush_armed) && this.expedition && this.demoRecord.source === 'human') {
      throw new Error('Stop the human expedition recording before enabling combat.');
    }
    const cleanBackend = backend === 'cuda' ? 'http' : backend;
    if (!['lua', 'http'].includes(cleanBackend)) {
      throw new Error('dst_native_rl_mode backend must be "lua", "http", or "cuda".');
    }
    const cleanSpecialist = specialist ?? 'auto';
    if (!['auto', 'overworld', 'caves', 'ag'].includes(cleanSpecialist)) {
      throw new Error('dst_native_rl_mode specialist must be "auto", "overworld", "caves", or "ag".');
    }
    if (!Number.isInteger(port) || port < 1024 || port > 65535) {
      throw new Error('dst_native_rl_mode port must be an integer between 1024 and 65535.');
    }
    const cleanPort = port;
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

    if (expected_guard_stop_seq !== undefined) {
      if (!Number.isInteger(expected_guard_stop_seq) || expected_guard_stop_seq < 0) {
        throw new Error('dst_native_rl_mode expected_guard_stop_seq must be a non-negative integer.');
      }
    }
    if (expected_bridge_stop_seq !== undefined) {
      if (!Number.isInteger(expected_bridge_stop_seq) || expected_bridge_stop_seq < 0) {
        throw new Error('dst_native_rl_mode expected_bridge_stop_seq must be a non-negative integer.');
      }
    }
    const armingGuard = ambush_armed === true;
    if (active || armingGuard) {
      if (expected_session && expected_session !== this.session) {
        throw new Error('The client session changed before arming native_rl.');
      }
      if (expected_guard_stop_seq !== undefined) {
        const currentGuardStopSeq = Math.max(
          this.processedGuardStopSeq,
          Number(this.observation?.native_rl?.guard_stop_seq) || 0,
        );
        if (currentGuardStopSeq > expected_guard_stop_seq) {
          throw new Error(
            `Operator stop or manual takeover occurred before arming native_rl (guard_stop_seq=${currentGuardStopSeq}, expected=${expected_guard_stop_seq}).`,
          );
        }
      }
      if (expected_bridge_stop_seq !== undefined && this.bridgeStopSeq > expected_bridge_stop_seq) {
        throw new Error(
          `Operator stop occurred before arming native_rl (bridge_stop_seq=${this.bridgeStopSeq}, expected=${expected_bridge_stop_seq}).`,
        );
      }
    }

    let atomicHandoff = false;
    if (active) {
      const state = this.snapshot();
      if (!state.connected || !this.session || state.lifecycle !== 'in_game'
        || this.observation.observation_failed || this.observation.player?.health?.current === 0) {
        throw new Error('Arming native_rl requires a connected, living in-game session.');
      }
      if (this.observation.player?.movement_prediction !== false) {
        throw new Error('Arming native_rl requires confirmed Lag Compensation (movement_prediction === false) OFF.');
      }
      if (this.pendingStop || this.foreignOwner() || this.localEncounter()) {
        throw new Error('Another stop or local encounter owns the client; wait for clearance before arming native_rl.');
      }
      const obsRl = this.nativeRlEncounter();
      if (require_idle && (this.nativeRlMode.active || obsRl)) {
        throw new Error('Another native_rl encounter owns the client; wait for clearance or use dst_stop before arming native_rl.');
      }
      const supersededBySelfRearm = Boolean(
        this.nativeRlMode.active
        && obsRl?.activation_id
        && this.rearmedNativeRlIds.has(obsRl.activation_id),
      );
      if (
        obsRl
        && (!this.nativeRlMode.active || obsRl.activation_id !== this.nativeRlMode.activation_id)
        && !supersededBySelfRearm
      ) {
        throw new Error('Another native_rl encounter owns the client; wait for clearance or use dst_stop before arming native_rl.');
      }
      if (!_allowActiveTask && (this.active || this.tasks.active || this.play.active)) {
        throw new Error('Another action, task, or play session owns the client; use dst_stop before arming native_rl.');
      }
      if (this.guardOwner) {
        atomicHandoff = true;
        this.guardOwner = null;
        this.directPolicy = null;
      }
      const liveUpdate = this.nativeRlMode.active
        && this.nativeRlMode.session === this.session
        && this.nativeRlMode.backend === cleanBackend
        && this.nativeRlMode.port === cleanPort
        && this.nativeRlMode.url === url
        && this.nativeRlMode.hz === cleanHz
        && this.nativeRlMode.timeout_seconds === cleanTimeout
        && Boolean(this.nativeRlMode.auto_disengage_when_clear) === Boolean(auto_disengage_when_clear)
        && (!expected_activation_id || expected_activation_id === this.nativeRlMode.activation_id);
      const prevActiveId = this.nativeRlMode.active ? this.nativeRlMode.activation_id : null;
      const nextActivationId = liveUpdate ? this.nativeRlMode.activation_id : randomUUID();
      if (prevActiveId && prevActiveId !== nextActivationId) {
        this.rearmedNativeRlIds.add(prevActiveId);
        this.lastNativeRlDisarm = {
          activation_id: prevActiveId,
          reason: 'rearmed',
        };
      }
      this.nativeRlMode = {
        active: true,
        backend: cleanBackend,
        specialist: cleanSpecialist === 'auto' ? null : cleanSpecialist,
        ambush_armed: ambush_armed ?? (atomicHandoff ? false : (this.nativeRlMode.ambush_armed ?? false)),
        auto_disengage_when_clear: Boolean(auto_disengage_when_clear),
        url,
        port: cleanPort,
        hz: cleanHz,
        task_mode: cleanMode,
        waypoint: cleanWaypoint,
        target_ids: cleanTargets,
        timeout_seconds: cleanTimeout,
        require_idle: Boolean(require_idle) && !liveUpdate,
        session: this.session,
        activation_id: nextActivationId,
      };
    } else {
      if (expected_session && this.session && expected_session !== this.session) {
        throw new Error('The client session changed before disarming native_rl.');
      }
      if (expected_activation_id) {
        const bridgeAct = this.nativeRlMode.active ? this.nativeRlMode.activation_id : null;
        const obsAct = this.observation?.native_rl?.active ? this.observation.native_rl.activation_id : null;
        if (bridgeAct && bridgeAct !== expected_activation_id) {
          throw new Error('A different native_rl activation owns the client; refusing unscoped disarm.');
        }
        if (obsAct && obsAct !== expected_activation_id) {
          if (bridgeAct === expected_activation_id) {
            this.disarmNativeRlMode('ownership_changed', { clearAmbush: false, status: 'cancelled' });
          }
          throw new Error('A different native_rl activation owns the client; refusing unscoped disarm.');
        }
      }
      const prevActivationId = this.nativeRlMode.activation_id;
      if (!expected_activation_id && ambush_armed !== true) {
        this.bridgeStopSeq += 1;
      }
      if (prevActivationId) {
        this.lastNativeRlDisarm = {
          activation_id: prevActivationId,
          reason: 'manual_disarm',
        };
      }
      this.nativeRlMode = {
        ...this.nativeRlMode,
        active: false,
        backend: cleanBackend,
        specialist: cleanSpecialist === 'auto' ? null : cleanSpecialist,
        ambush_armed: ambush_armed ?? this.nativeRlMode.ambush_armed ?? false,
        auto_disengage_when_clear: Boolean(auto_disengage_when_clear),
        url,
        port: cleanPort,
        hz: cleanHz,
        task_mode: cleanMode,
        waypoint: cleanWaypoint,
        target_ids: cleanTargets,
        timeout_seconds: cleanTimeout,
        require_idle: false,
        session: null,
        activation_id: null,
      };
      this.rearmedNativeRlIds.clear();
      if (prevActivationId) {
        this.decisions.completeInline('native_rl', prevActivationId, {
          status: 'cancelled',
          receipt: this.lastNativeRlReceipt?.activation_id === prevActivationId ? this.lastNativeRlReceipt : null,
          error: 'manual_disarm',
          obsSeq: this.session ? this.sequence : null,
          obsSummary: this.summarySnapshot(),
        });
      }
    }
    this.trace({ event: 'native_rl_mode', native_rl_mode: this.nativeRlMode });
    return { ...this.nativeRlModePayload(), ...(atomicHandoff ? { atomic_handoff: true } : {}) };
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
      this.disarmNativeRlMode(reason);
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
      native_rl_mode: this.nativeRlModePayload(),
      native_rl: this.observation.native_rl ?? null,
      map_unet: this.observation.map_unet ?? null,
      last_native_rl_receipt: this.lastNativeRlReceipt,
      local_control: this.observation.local_control ?? null,
      autonomy: { ...this.control(), state: this.foreignOwner() ? 'orphaned' : this.detached() ? 'detached'
        : this.observation.local_control?.paused ? 'paused' : (this.localEncounter() || this.nativeRlEncounter()) ? 'defending' : this.ownerId() ? 'active' : 'idle' },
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
    if (this.active === job && status === 'succeeded' && !job.noGuardOnFinish && job.session === this.session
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
    this.disarmNativeRlMode(reason);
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
    if (this.nativeRlMode.active && verb !== 'stop' && !taskId && !playId) throw new Error('Native RL mode is active. Disarm it or use dst_stop before issuing another command.');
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
      this.bridgeStopSeq += 1;
      this.guardOwner = null;
      this.play.cancel();
      this.tasks.cancel();
      this.disarmNativeRlMode('stop_requested', { clearAmbush: true });
      this.pendingStop = null;
      this.disengage = null;
      if (this.active) this.finish(this.active, 'cancelled', undefined, 'Cancelled by stop request.');
    }
    const id = randomUUID();
    const isMinotaurAttack = verb === 'attack'
      && Boolean(this.observation.mobs?.some(m => String(m.target_id) === String(args.target_id) && m.prefab === 'minotaur'));
    const isButterflyAttack = verb === 'attack'
      && Boolean(this.observation.targets?.some(t => String(t.target_id) === String(args.target_id) && t.prefab === 'butterfly'));
    let resolvedArgs = args;
    if (verb === 'attack' && !isButterflyAttack) {
      if (this.observation.player?.movement_prediction === true) {
        throw new Error('Native RL attack requires Lag Compensation (movement_prediction) OFF.');
      }
      const reqBackend = args.backend === 'cuda' ? 'http'
        : (args.backend === 'http' || args.backend === 'lua') ? args.backend
        : (this.nativeRlMode.backend ?? 'lua');
      resolvedArgs = {
        ...args,
        backend: reqBackend,
        specialist: args.specialist ?? (isMinotaurAttack ? 'ag' : 'auto'),
        port: args.port ?? this.nativeRlMode.port ?? 8771,
        hz: args.hz ?? this.nativeRlMode.hz ?? 10,
      };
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

  reconcileLocal(previousSeen, previousControl, results, previousNativeRl = null, activeNativeRlId = null, recoveredRevokedReceipt = null, observedLagCompViolation = false, freshGuardStop = false) {
    const local = this.observation.local_control;
    const nativeRl = this.observation.native_rl;
    const owner = this.ownerId();
    const revokedActId = nativeRl?.revoked_activation_id ?? null;
    const isFreshNativeRevocation = revokedActId != null && revokedActId !== this.processedNativeRlRevocationId;
    if (revokedActId != null) this.processedNativeRlRevocationId = revokedActId;
    const freshOwnedNativeRevocation = isFreshNativeRevocation
      && ((activeNativeRlId != null && revokedActId === activeNativeRlId)
        || (this.nativeRlMode.active && revokedActId === this.nativeRlMode.activation_id)
        || (previousNativeRl?.active && revokedActId === previousNativeRl.activation_id)
        || (this.nativeRlMode.ambush_armed && String(revokedActId).startsWith('nrl-guard-')));
    const nativeRlRevoked = freshOwnedNativeRevocation || Boolean(recoveredRevokedReceipt) || observedLagCompViolation || freshGuardStop;
    if (nativeRlRevoked) {
      const recoveredFailed = recoveredRevokedReceipt?.handoff_reason === 'init_failed'
        || recoveredRevokedReceipt?.handoff_reason === 'lag_compensation_not_confirmed_off';
      const failed = (freshOwnedNativeRevocation && nativeRl.revoked_status === 'failed')
        || recoveredFailed
        || observedLagCompViolation;
      const status = failed ? 'failed' : 'cancelled';
      const freshHudGuardStop = freshGuardStop && nativeRl?.guard_stop_reason !== 'revoked';
      const isHudStop = recoveredRevokedReceipt?.handoff_reason === 'stopped_by_hud' || freshHudGuardStop;
      const reason = (observedLagCompViolation ? 'Lag Compensation (movement_prediction) is not confirmed OFF; native_rl disarmed.' : null)
        ?? (freshOwnedNativeRevocation ? nativeRl.revoked_reason : null)
        ?? (recoveredFailed ? (recoveredRevokedReceipt.last_error ?? 'native_rl initialization failed.') : null)
        ?? (isHudStop ? 'User stopped combat from the HUD.' : null)
        ?? 'Manual gameplay input took control from native_rl.';
      const disarmReason = (!failed && freshGuardStop && !freshOwnedNativeRevocation && !recoveredRevokedReceipt)
        ? (nativeRl?.guard_stop_reason ?? 'stopped_by_hud')
        : reason;
      this.guardOwner = null;
      this.disarmNativeRlMode(disarmReason, { clearAmbush: true, receipt: recoveredRevokedReceipt, status });
      let runningOwner = null;
      const pendingArrival = this.active && (
        (this.active.verb === 'join' && this.active.status === 'connecting')
        || (this.active.verb === 'cave_travel' && this.active.status === 'traveling')
      );
      if (this.active && this.active.verb !== 'stop' && !pendingArrival) {
        const delivered = results.find(r => r.id === this.active.id && terminal.has(r.status));
        if (delivered) {
          this.active.noGuardOnFinish = true;
        } else {
          runningOwner = this.active.status === 'running' ? this.active.owner_id : null;
          this.finish(this.active, status, undefined, reason);
        }
      }
      const stopOwner = (failed || isHudStop)
        ? (runningOwner ?? (local?.armed && (!local.owner_id || local.owner_id === owner) ? (owner ?? local.owner_id) : null))
        : null;
      if (stopOwner) this.queueStop(stopOwner);
      const death = this.lifecycle === 'ghost' || this.observation.player?.health?.current === 0;
      const runStatus = (failed || death) ? 'failed' : status;
      const taskKind = death ? 'death' : (failed ? (this.lifecycle !== 'in_game' ? 'session' : 'fatal') : undefined);
      const playKind = death ? 'ghost' : (failed ? (this.lifecycle !== 'in_game' ? 'disconnected' : 'native_fault') : undefined);
      if (this.tasks.active) this.tasks.finish(this.tasks.active, runStatus, reason, taskKind);
      if (this.play.active) this.play.finish(this.play.active, runStatus, reason, playKind);
      if (!failed && !stopOwner) this.pendingStop = null;
      this.disengage = null;
    }
    const revoked = local?.revoked_owner_id;
    if (revoked && [owner, this.active?.owner_id, this.pendingStop?.owner_id, this.guardOwner].includes(revoked)) {
      this.guardOwner = null;
      const failed = local.revoked_status === 'failed';
      const status = failed ? 'failed' : 'cancelled';
      this.disarmNativeRlMode('owner_revoked', { clearAmbush: true, status });
      const reason = local.revoked_reason ?? 'Native manual takeover revoked automatic control.';
      const death = this.lifecycle === 'ghost' || this.observation.player?.health?.current === 0;
      const kind = death ? 'death' : this.lifecycle !== 'in_game' ? 'session' : 'fatal';
      if (this.active?.owner_id === revoked) {
        const delivered = results.find(r => r.id === this.active.id && terminal.has(r.status));
        if (delivered) {
          this.active.noGuardOnFinish = true;
        } else {
          const result = results.find(r => r.id === this.active.id);
          this.finish(this.active, status, result?.result, reason);
        }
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
    // (local encounter or native_rl) or a map screen. Pause across detached gaps too:
    // native defense may have already ended and resumed the work before this
    // returning packet. Native work deadlines still enforce the actual budget.
    const nativeRlActive = Boolean(this.nativeRlEncounter());
    const prevNativeRlActive = Boolean(previousNativeRl?.active);
    const job = this.active;
    if (job && job.verb !== 'cave_travel' && job.owner_id
      && ((local?.owner_id === job.owner_id
        && (local.paused || previousControl?.paused
          || job.verb !== 'attack' && (this.localEncounter() || previousControl?.encounter?.active
            || this.clock() - previousSeen >= 5000)))
        || (job.verb !== 'attack' && (nativeRlActive || prevNativeRlActive)))) {
      job.deadline += Math.max(0, this.clock() - previousSeen);
    }
    const task = this.tasks.active;
    if (task?.deadline !== null && task?.deadline !== undefined
      && ((task.playId ?? task.id) === local?.owner_id
        && (local.paused || previousControl?.paused
          || task.child && [local.suspended_command_id, previousControl?.suspended_command_id].includes(task.child))
        || task.child && (nativeRlActive || prevNativeRlActive))) {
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
    let previousSeen = this.lastSeen, previousControl = this.observation.local_control, previousNativeRl = this.observation.native_rl;
    if (this.session !== data.session) {
      this.guardOwner = null;
      this.disarmNativeRlMode('session_changed', { clearAmbush: true });
      this.processedNativeRlReceiptSeq = 0;
      this.processedNativeRlRevocationId = null;
      this.processedGuardStopSeq = 0;
      this.bridgeStopSeq = 0;
      this.rearmedNativeRlIds.clear();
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
      previousNativeRl = null;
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
    // Process all unseen receipts (both completed_bridge_receipt and last_receipt) in ascending
    // sequence order BEFORE lifecycle disarm so a completed bridge activation A preserves its
    // real receipt and inline decision outcome even if a subsequent encounter B later kills Wilson.
    const seenReceiptSeqs = new Set();
    const unseenReceipts = [
      observation.native_rl?.completed_bridge_receipt,
      observation.native_rl?.last_receipt,
    ]
      .filter(r => r && Number.isFinite(Number(r.seq)) && Number(r.seq) > this.processedNativeRlReceiptSeq)
      .filter(r => {
        const seq = Number(r.seq);
        if (seenReceiptSeqs.has(seq)) return false;
        seenReceiptSeqs.add(seq);
        return true;
      })
      .sort((a, b) => Number(a.seq) - Number(b.seq));
    for (const nativeRlReceipt of unseenReceipts) {
      this.processedNativeRlReceiptSeq = Number(nativeRlReceipt.seq);
      this.lastNativeRlReceipt = nativeRlReceipt;
      if (Array.isArray(nativeRlReceipt.dropped_lights) && nativeRlReceipt.dropped_lights.length > 0 && this.tasks.active?.memory) {
        const carriedIds = new Set(
          (Array.isArray(observation.inventory?.items) ? observation.inventory.items : [])
            .filter(item => item?.item_id != null)
            .map(item => String(item.item_id)),
        );
        const existing = Array.isArray(this.tasks.active.memory.placed_lights)
          ? this.tasks.active.memory.placed_lights.filter(entry => entry && !carriedIds.has(String(entry.target_id)))
          : [];
        const merged = [...existing];
        for (const drop of nativeRlReceipt.dropped_lights) {
          if (!drop || drop.target_id == null || !Number.isFinite(drop.x) || !Number.isFinite(drop.z)) continue;
          const id = String(drop.target_id);
          if (carriedIds.has(id)) continue;
          const idx = merged.findIndex(entry => String(entry.target_id) === id);
          const rec = { target_id: id, ...(drop.prefab ? { prefab: drop.prefab } : {}), x: drop.x, z: drop.z };
          if (idx >= 0) merged.splice(idx, 1);
          merged.push(rec);
        }
        this.tasks.active.memory.placed_lights = merged.slice(-4);
      }
      this.trace({ event: 'native_rl_handoff', receipt: nativeRlReceipt });
    }
    const lifecycleUnhealthy = this.lifecycle !== 'in_game'
      || observation.observation_failed
      || observation.player?.health?.current === 0;
    const completedBridgeReceipt = observation.native_rl?.completed_bridge_receipt;
    const activeNativeRlId = this.nativeRlMode.active ? this.nativeRlMode.activation_id : null;
    const matchingBridgeReceipt = activeNativeRlId
      ? (completedBridgeReceipt?.activation_id === activeNativeRlId
        ? completedBridgeReceipt
        : (observation.native_rl?.last_receipt?.activation_id === activeNativeRlId
          ? observation.native_rl.last_receipt
          : null))
      : null;
    const isRevocationReceipt = r => r && (
      r.handoff_reason === 'revoked'
      || r.handoff_reason === 'stopped_by_hud'
      || r.handoff_reason === 'init_failed'
      || r.handoff_reason === 'lag_compensation_not_confirmed_off'
    );
    const activeNativeRlRevoked = Boolean(
      activeNativeRlId && (
        observation.native_rl?.revoked_activation_id === activeNativeRlId
        || isRevocationReceipt(matchingBridgeReceipt)
      ),
    );
    const recoveredRevokedReceipt = (isRevocationReceipt(matchingBridgeReceipt) ? matchingBridgeReceipt : null)
      ?? unseenReceipts.find(r =>
        isRevocationReceipt(r)
        && ((activeNativeRlId != null && r.activation_id === activeNativeRlId)
          || (this.nativeRlMode.ambush_armed && String(r.activation_id ?? '').startsWith('nrl-guard-')))
      )
      ?? null;
    const guardStopSeq = Number(observation.native_rl?.guard_stop_seq ?? 0);
    const freshGuardStop = Number.isFinite(guardStopSeq) && guardStopSeq > this.processedGuardStopSeq;
    if (freshGuardStop) this.processedGuardStopSeq = guardStopSeq;
    const lagCompObserved = !lifecycleUnhealthy && (
      (this.nativeRlMode.active && observation.player?.movement_prediction !== false)
      || (this.nativeRlMode.ambush_armed && observation.player?.movement_prediction === true)
    );
    // Separate per-activation receipt attribution from the safety check that stops ongoing
    // automation when Lag Compensation is ON:
    // - If activation A was already revoked (e.g., manual takeover before an unrelated HUD
    //   encounter B hit Lag Comp ON), preserve A's revocation attribution while still clearing
    //   unsafe ambush_armed.
    // - If activation A completed normally (e.g., threats_cleared) or is still active while
    //   movement_prediction is not confirmed OFF, preserve A's receipt if present AND still
    //   fail/stop any ongoing owning task/play session so automation never continues with Lag Comp ON.
    const obsActiveId = observation.native_rl?.active === true ? (observation.native_rl.activation_id ?? null) : null;
    if (!obsActiveId || obsActiveId === activeNativeRlId) {
      this.rearmedNativeRlIds.clear();
    }
    const supersededBySelfRearm = Boolean(
      obsActiveId
      && (this.rearmedNativeRlIds.has(obsActiveId)
        || (this.lastNativeRlDisarm?.activation_id === obsActiveId
          && this.lastNativeRlDisarm?.reason === 'rearmed')),
    );
    const foreignNativeRlActive = Boolean(
      activeNativeRlId
      && obsActiveId
      && obsActiveId !== activeNativeRlId
      && !supersededBySelfRearm,
    );
    const observedLagCompViolation = Boolean(lagCompObserved && !activeNativeRlRevoked);
    if (this.nativeRlMode.active && (this.nativeRlMode.session !== this.session
      || lagCompObserved
      || activeNativeRlRevoked
      || matchingBridgeReceipt != null
      || freshGuardStop
      || foreignNativeRlActive)) {
      const lagCompReason = (observedLagCompViolation && matchingBridgeReceipt == null)
        ? 'lag_compensation_not_confirmed_off'
        : null;
      const activeRevokedCancelled = !lagCompObserved && !lifecycleUnhealthy && (
        (observation.native_rl?.revoked_activation_id === activeNativeRlId && observation.native_rl?.revoked_status === 'cancelled')
        || matchingBridgeReceipt?.handoff_reason === 'revoked'
        || matchingBridgeReceipt?.handoff_reason === 'stopped_by_hud'
        || (freshGuardStop && !activeNativeRlRevoked && matchingBridgeReceipt == null)
        || (foreignNativeRlActive && !activeNativeRlRevoked && matchingBridgeReceipt == null)
      );
      this.disarmNativeRlMode(
        lagCompReason
          ?? (observation.native_rl?.revoked_activation_id === activeNativeRlId
            ? observation.native_rl?.revoked_reason
            : null)
          ?? ((matchingBridgeReceipt?.handoff_reason === 'init_failed'
            || matchingBridgeReceipt?.handoff_reason === 'lag_compensation_not_confirmed_off')
            ? (matchingBridgeReceipt.last_error ?? matchingBridgeReceipt.handoff_reason)
            : matchingBridgeReceipt?.handoff_reason)
          ?? (lifecycleUnhealthy ? 'lifecycle_or_observation_changed'
            : freshGuardStop ? (observation.native_rl?.guard_stop_reason ?? 'stopped_by_hud')
            : foreignNativeRlActive ? 'ownership_changed'
            : 'native_rl_completed_or_revoked'),
        {
          clearAmbush: activeNativeRlRevoked || lifecycleUnhealthy || lagCompObserved || freshGuardStop,
          receipt: matchingBridgeReceipt,
          status: activeRevokedCancelled ? 'cancelled' : null,
        },
      );
    } else if ((lagCompObserved || freshGuardStop) && this.nativeRlMode.ambush_armed) {
      this.disarmNativeRlMode(
        lagCompObserved
          ? 'lag_compensation_not_confirmed_off'
          : (observation.native_rl?.guard_stop_reason ?? 'stopped_by_hud'),
        { clearAmbush: true },
      );
    }
    if (lifecycleUnhealthy) {
      this.guardOwner = null;
      this.disarmNativeRlMode('lifecycle_or_observation_changed', { clearAmbush: true });
      if (this.lifecycle !== 'in_game' || observation.observation_failed) {
        for (const query of this.mapPredictQueries.values()) query.reject(new Error('Client left in-game state during MapUNet inference.'));
        this.mapPredictQueries.clear();
      }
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
    this.reconcileLocal(previousSeen, previousControl, data.results, previousNativeRl, activeNativeRlId, recoveredRevokedReceipt, observedLagCompViolation, freshGuardStop);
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
      } else if (!this.foreignOwner() && this.nativeRlMode?.active && this.nativeRlEncounter()) {
        this.tasks.updateRiskAdvisor();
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
      : this.observation.local_control?.paused ? 'paused' : (this.localEncounter() || this.nativeRlEncounter()) ? 'defending' : this.ownerId() ? 'active' : 'idle';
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
      native_rl_mode: this.nativeRlModePayload(),
      ...(mapCapture?.session === this.session && mapCapture.expires > this.clock() && this.mapCaptureReady()
        ? { map_capture_id: mapCapture.id } : {}),
      recipe_watch: [...new Set(tracked)], recipe_query: query?.request,
      map_oracle_result: this.oracle?.poll(this),
      ...(mapQuery ? { map_predict_query: mapQuery.request } : {}),
      poi_watch: this.activePoiWatch() };
  }
}
