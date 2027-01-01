import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js';
import { withRecorder } from './obs.mjs';
import { captureIncident } from './incident.mjs';
import { latestSnapshot } from './snapshots.mjs';
import { z } from 'zod';
import { planSurvival, createSurvivalMemory } from './survival.mjs';
import { rankShopping, shoppingAllowed } from './play.mjs';
import { defaultSources, defaultStandingOrders, products } from './orders.mjs';

const limit = z.union([z.number().int().nonnegative(), z.literal('unlimited')]);
const mushroom = z.enum(['pick', 'dig', 'off']);
const disposition = z.enum(['hostile', 'ignore', 'safe']);
const mobPolicy = z.strictObject({
  prefabs: z.record(z.string().regex(/^[a-z0-9_]{1,128}$/), disposition).optional(),
  targets: z.record(z.string().regex(/^\d+$/), disposition).optional(),
});
const collection = {
  mob_policy: mobPolicy.optional(),
  combat_backend: z.enum(['lua', 'rl', 'native_lua', 'native_cuda']).optional()
    .describe('Combat backend for survival encounters ("native_lua" runs distilled zero-HTTP dst_native_v1.2 pure-Lua inference; "native_cuda" routes Overworld/Caves/AG to local CUDA serve.py on 127.0.0.1:8771; legacy "lua"/"rl" remain until Phase 5 removal).'),
  standing_orders: z.strictObject(Object.fromEntries(products.map(product => [product, limit.optional()])))
    .describe(`Nearby stock ceilings. Zero disables incidental collection. Unlimited keeps collecting while room permits. Defaults: ${JSON.stringify(defaultStandingOrders)}.`).optional(),
  sources: z.strictObject({ pighead: z.boolean().optional(), pighouse: z.boolean().optional(),
    green_mushroom: mushroom.optional(), blue_mushroom: mushroom.optional() })
    .describe(`Resource permissions. Defaults: ${JSON.stringify(defaultSources)}. Pick requires an open cap; dig requests shovel work even if open.`).optional(),
};
const coordinate = z.number().finite().min(-10000).max(10000);
const entity = z.string().regex(/^\d+$/);
const recipeId = z.string().regex(/^[a-zA-Z0-9_][a-zA-Z0-9_-]{0,127}$/);
const decisionAlternative = z.union([
  z.string().trim().min(1).max(240),
  z.object({
    option: z.string().trim().min(1).max(200),
    why_not: z.string().trim().max(240).optional(),
    est_cost: z.string().trim().max(120).optional(),
    risk: z.string().trim().max(120).optional(),
  }),
]);
const inlineDecision = z.object({
  goal: z.string().trim().min(1).max(300),
  alternatives: z.array(decisionAlternative).max(8).default([]),
  rationale: z.string().trim().min(1).max(500),
  expected: z.string().trim().min(1).max(300),
}).describe('Optional structured decision context logged to .local/expeditions/<run_id>/decisions.jsonl and auto-joined with the terminal outcome receipt.');
const rawFlag = z.boolean().optional().describe('Set true to return the full raw observation/snapshot (~50 KB) instead of the default terse interest-driven summary (~2-4 KB).');
const hpThresholdOpt = z.number().min(1).max(150).optional().describe('Early-wake HP threshold during wait_ms polling (default 50).');
const shoppingGoals = [
  z.object({ type: z.literal('prepare_cave_entry').describe('At an open surface sinkhole, leave the shovel and a packed log suit when wearing a usable football helmet and backpack.') }),
  z.object({ type: z.literal('explore'), regions: z.number().int().min(1).max(250).describe('Total distinct 48-unit regions Wilson must have walked on in this surface world.') }),
  z.object({ type: z.literal('provision'), hunger: z.number().int().min(1).max(1000).describe('Required hunger value in carried, usable food. Wilson’s current hunger does not count.') }),
  z.object({ type: z.literal('gather'), product: z.enum(products), count: z.number().int().min(1).max(80) }),
  z.object({ type: z.literal('craft'), recipe: recipeId, count: z.number().int().min(1).max(10).default(1) }),
  z.object({ type: z.literal('science_and_backpack') }),
  z.object({ type: z.literal('hunt'), product: z.literal('meat'), count: z.number().int().min(1).max(8).default(2) }),
];
const shoppingList = z.array(z.discriminatedUnion('type', shoppingGoals.map(schema => schema.extend({
  x: z.number().positive().max(64).optional().describe('Local opportunity radius in world units, default 8.'),
  z: z.number().positive().finite().optional().describe('Relative shopping priority, default 1.'),
})))).max(40);
const goal = z.discriminatedUnion('type', [...shoppingGoals,
  z.object({ type: z.literal('forage_near_stairs'), product: z.enum(products), count: z.number().int().min(1).max(80),
    radius: z.number().min(12).max(96).default(48) }),
  z.object({ type: z.literal('scout'), prefab: z.enum(['spider', 'cave_entrance', 'lichen', 'monkeybarrel', 'dropperweb'])
    .describe('Cave scouting stops on a presently visible rooted lichen, Splumonkey Pod, or Depth Dweller web. These outings have no stair radius.') }),
  z.object({ type: z.literal('retreat') }),
  z.object({ type: z.literal('recover'), target_health: z.number().int().min(1).max(150).default(100) }),
  z.object({ type: z.literal('survive'), until_day: z.number().int().min(1).max(10000).optional() }),
  z.object({ type: z.literal('travel'), waypoints: z.array(z.object({ x: coordinate, z: coordinate })).min(1).max(16) }),
  z.object({
    type: z.literal('labyrinth'),
    x: coordinate.optional(),
    z: coordinate.optional(),
    on_guardian: z.enum(['stop', 'handoff']).optional()
      .describe('Action on living Guardian sighting: "stop" (default paired-save stop) or "handoff" (finish succeeded with handoff_ready=true for dst_rl_policy).'),
    guardian_handoff: z.boolean().optional()
      .describe('Boolean alias for on_guardian="handoff".'),
  })
    .refine(g => (g.x === undefined) === (g.z === undefined), 'Provide both coordinates or neither.')
    .describe('Scout connected brick branches for the Guardian. Provide x and z together to reach a specific revealed lane or narrow connector instead. Check light and footing on each step.'),
  z.object({ type: z.literal('find_poi'), target: z.string().trim().min(1).max(128)
    .describe('Biome/POI alias (e.g. pig_king, pig_king_biome, glommer, moonbase, oasis, dragonfly, pighouse, gold_rocks, light_bulbs, mud_biome, glowberries, the_ruins, ancient_altar, ancient_guardian) or any prefab added via dst_watch_pois (e.g. chester_eyebone).') }),
]);

function output(value, isError = false) {
  return { content: [{ type: 'text', text: JSON.stringify(value) }], structuredContent: value, ...(isError ? { isError } : {}) };
}

function hasLivingAg(observation) {
  return (Array.isArray(observation?.mobs) && observation.mobs.some(m => m?.prefab === 'minotaur' && m.dead !== true))
    || (Array.isArray(observation?.threats) && observation.threats.some(t => t?.prefab === 'minotaur' && t.dead !== true));
}

function blockedMilestones(value) {
  return new Set((value?.milestones ?? []).filter(m => m.status === 'blocked').map(m => m.id));
}

async function waitForStatus(bridge, read, waitMs, { hpThreshold = 50 } = {}) {
  const deadline = Date.now() + waitMs;
  let value = read();
  if (waitMs <= 0 || ['succeeded', 'failed', 'cancelled'].includes(value.status)) {
    return { value, wakeReason: null };
  }
  const initialSession = bridge.session;
  const initialShard = bridge.observation?.world?.shard ?? null;
  const initialCombatSeq = bridge.lastCombatRlReceipt?.receipt_seq ?? 0;
  const initialRlSeq = bridge.lastRlPolicyReceipt?.receipt_seq ?? bridge.observation?.rl_policy?.last_receipt?.receipt_seq ?? 0;
  const initialAg = hasLivingAg(bridge.observation) || value?.guardian_sighted?.sighted === true;
  const initialHp = bridge.observation?.player?.health?.current;
  const initialBlocked = blockedMilestones(value);
  const initialRevokedOwner = bridge.observation?.local_control?.revoked_owner_id ?? null;
  const initialRevokedCombat = bridge.observation?.combat_rl?.revoked_activation_id ?? null;
  const initialRevokedRl = bridge.observation?.rl_policy?.revoked_activation_id ?? null;

  while (Date.now() < deadline) {
    await new Promise(resolve => setTimeout(resolve, 50));
    value = read();
    if (['succeeded', 'failed', 'cancelled'].includes(value.status)) {
      return { value, wakeReason: null };
    }
    if (value.failure_kind === 'blocked') {
      return { value, wakeReason: 'blocked' };
    }
    if (Array.isArray(value.milestones)) {
      for (const m of value.milestones) {
        if (m.status === 'blocked' && !initialBlocked.has(m.id)) {
          return { value, wakeReason: `milestone_blocked:${m.id}` };
        }
      }
    }
    const obs = bridge.observation;
    if (bridge.lifecycle === 'ghost' || obs?.player?.health?.current === 0) {
      return { value, wakeReason: 'player_died' };
    }
    const curRevokedOwner = obs?.local_control?.revoked_owner_id ?? null;
    const curRevokedCombat = obs?.combat_rl?.revoked_activation_id ?? null;
    const curRevokedRl = obs?.rl_policy?.revoked_activation_id ?? null;
    if ((curRevokedOwner && curRevokedOwner !== initialRevokedOwner)
      || (curRevokedCombat && curRevokedCombat !== initialRevokedCombat)
      || (curRevokedRl && curRevokedRl !== initialRevokedRl)) {
      return { value, wakeReason: 'control_revoked' };
    }
    if ((initialSession && bridge.session !== initialSession)
      || (initialShard && obs?.world?.shard && obs.world.shard !== initialShard)) {
      return { value, wakeReason: 'shard_or_session_changed' };
    }
    if (!initialAg && (hasLivingAg(obs) || value?.guardian_sighted?.sighted === true)) {
      return { value, wakeReason: 'ag_sighted' };
    }
    if ((bridge.lastCombatRlReceipt?.receipt_seq ?? 0) > initialCombatSeq) {
      return { value, wakeReason: 'combat_receipt' };
    }
    const curRlSeq = bridge.lastRlPolicyReceipt?.receipt_seq ?? obs?.rl_policy?.last_receipt?.receipt_seq ?? 0;
    if (curRlSeq > initialRlSeq) {
      return { value, wakeReason: 'rl_policy_receipt' };
    }
    const curHp = obs?.player?.health?.current;
    if (Number.isFinite(curHp) && curHp <= hpThreshold
      && (!Number.isFinite(initialHp) || initialHp > hpThreshold || curHp < initialHp)) {
      return { value, wakeReason: 'low_hp' };
    }
  }
  return { value, wakeReason: null };
}

export function createMcp(bridge) {
  const server = new McpServer({ name: 'dst-mcp', version: '0.3.0' });
  const register = (name, description, inputSchema, handler) => server.registerTool(name, { description, inputSchema }, async args => {
    try {
      const value = await handler(args);
      return output(value, [value.action?.status, value.task?.status, value.play?.status].some(status => ['failed', 'cancelled'].includes(status)));
    } catch (error) { return output({ error: error.message }, true); }
  });
  register('dst_record_start', 'Start a local recording in the isolated DST OBS profile.', {}, () =>
    withRecorder(async call => { await call('StartRecord'); return call('GetRecordStatus'); }));
  register('dst_record_status', 'Read recording state and duration from the isolated DST OBS profile.', {}, () =>
    withRecorder(call => call('GetRecordStatus')));
  register('dst_record_stop', 'Finalize the DST recording and return its video path.', {}, () =>
    withRecorder(call => call('StopRecord')));
  register('dst_snapshot_latest', 'Read the latest local periodic OBS frame and safe native map overlay, with separate recording timestamps. Does not take gameplay control.', {}, () => latestSnapshot());
  register('dst_capture_incident', 'Save a DST OBS frame, its recording offset, a witnessed local map, and recent native action receipts for a handoff. Requires an active recording and a fresh client position. Does not take gameplay control.', {
    note: z.string().trim().min(1).max(1000).describe('What happened and what the operator should review.'),
    native_map: z.boolean().optional().describe('Also capture a native map overlay when stationary, safe and in light. The base incident is kept if the map is interrupted.'),
  }, ({ note, native_map }) => captureIncident(bridge, note, { nativeMap: native_map }));
  register('dst_set_interests', 'Manage the Agent’s interest filter for terse MCP observations: set/add/remove/reset/get wanted items, POIs, and recipes. Syncs POIs into client poi_watch and expands recipes into needed ingredient items via the observed crafting library.', {
    action: z.enum(['get', 'set', 'add', 'remove', 'reset']).optional()
      .describe('Operation on the interest filter. Defaults to "get" when no lists are supplied, or "set" when lists are provided.'),
    items: z.array(z.string().regex(/^[a-z0-9_]{1,128}$/i)).max(64).optional()
      .describe('Wanted item/resource prefabs (e.g. ["goldnugget", "pigskin", "meat", "lightbulb"]).'),
    pois: z.array(z.string().trim().min(1).max(128)).max(64).optional()
      .describe('Wanted POI prefabs or aliases (e.g. ["ancient_altar", "wormhole", "statueglommer"]). Synced into client poi_watch.'),
    recipes: z.array(recipeId).max(32).optional()
      .describe('Target recipe IDs to expand into needed ingredient items (e.g. ["researchlab2", "hambat", "lantern"]).'),
  }, args => bridge.updateInterests(args));
  register('dst_log_decision', 'Record an independent strategic decision (e.g., skipping a resource, backtracking, staying on task) to .local/expeditions/<run_id>/decisions.jsonl using strictly client-visible state.', {
    goal: z.string().trim().min(1).max(300),
    alternatives: z.array(decisionAlternative).max(8).default([]),
    chosen: z.string().trim().min(1).max(300),
    rationale: z.string().trim().min(1).max(500),
    expected: z.string().trim().min(1).max(300),
    tag: z.string().trim().min(1).max(64).optional(),
  }, args => bridge.logDecision(args));
  register('dst_observe', 'Read client-visible game state. Defaults to a terse interest-driven summary (~2-4 KB) with vitals, gear, light, inventory/beard, matching wanted items & harvestable yield sources, threats, POIs, biomes, and map guidance. Pass raw: true for the full ~50 KB raw snapshot, or raw_logs: N for recent trace events.', {
    raw: rawFlag,
    raw_logs: z.number().int().min(1).max(50).optional().describe('Include up to N recent non-observation trace events in the summary.'),
  }, ({ raw, raw_logs } = {}) => (raw ? bridge.snapshot() : bridge.summarySnapshot({ rawLogs: raw_logs ?? 0 })));
  register('dst_mob_catalog', 'Page through installed Scrapbook creatures, giants and witnessed variants. Live entries include current native affordances.', {
    query: z.string().max(128).optional(), offset: z.number().int().nonnegative().default(0), limit: z.number().int().min(1).max(64).default(32),
  }, args => bridge.readRecipes({ ...args, catalog: 'mobs' }));
  register('dst_set_mob_policy', 'Replace the current owner’s mob rules. Use an empty policy to restore defaults.', {
    owner_id: z.string().min(1), expected_session: z.string().min(1), mob_policy: mobPolicy,
  }, args => bridge.setMobPolicy(args));
  register('dst_map', 'Read the current witnessed map, or select a shard reached through a recorded cave crossing. Includes routes, terrain, resources, landmarks, fog frontiers, searches, destinations and paired surface sinkhole/cave stair coordinates. Reacquire live target IDs through dst_observe before acting.', {
    shard: z.enum(['surface', 'caves']).optional(),
    route_detail: z.boolean().optional(),
  }, ({ shard, route_detail }) => {
    const state = bridge.snapshot();
    let world_key = bridge.tasks.navigationKey, navigation = bridge.tasks.navigation;
    if (shard && (!world_key || JSON.parse(world_key)[1] !== shard)) {
      const keys = new Set((navigation.cave_links ?? []).map(link => link[shard].world_key));
      if (keys.size !== 1) throw new Error('No single linked map for this shard has been witnessed from the current world.');
      [world_key] = keys;
      navigation = bridge.navigationStore.get(world_key);
      if (!navigation) throw new Error('The linked shard map is no longer in local memory.');
    }
    const { nodes, edges, resources, structures, station_surveys, frontiers, coverage, searched, destinations, cave_links } = navigation;
    return { connected: state.connected, age_ms: state.age_ms, session: state.session, lifecycle: state.lifecycle,
      ...(route_detail ? { edge_landings: navigation.edge_landings ?? [], stalled_bearings: navigation.stalls ?? [],
        recent_hazards: world_key === bridge.tasks.navigationKey ? navigation.recent_hazards ?? [] : [] } : {}),
      world_key, nodes, edges, resources, structures, frontiers, cave_links: cave_links ?? [], wormholes: navigation.wormholes ?? [],
      surveyed_regions: navigation.surveyed ?? [],
      medallion_markers: state.connected && state.lifecycle === 'in_game' && state.observation?.world?.shard === 'caves'
        && (!shard || shard === 'caves') && Array.isArray(state.observation.medallion_markers) ? state.observation.medallion_markers : [],
      station_surveys: station_surveys ?? [], coverage, searched, destinations };
  });
  register('dst_watch_pois', 'Inspect or dynamically update the client mod poi_watch prefab list (reported in dst_observe under watched_pois, ingested by dst_predict_map as witnessed_pois, and matched by find_poi) without editing or reinstalling the Lua mod. Default shard sets already watch high-signal MapUNet v3 landmarks not covered by static structures/targets — Overworld: statueglommer, moonbase, oasislake, dragonfly_spawner, lava_pond, walrus_camp, beequeenhive, chester_eyebone, terrariumchest, mandrake_planted, junk_pile_big, crabking_spawner, hermithouse*, monkeyqueen, watertree_pillar, pigtorch, beehive, wasphive, mermhouse, houndmound, catcoonden, reeds, sapling_moon, sculpture_*; Caves: tentacle_pillar*, toadstool_cap, archive_*, ruins_statue_*, rabbithouse, spiderhole, slurtlehole, mushtree_moon, reeds. Call with mode="get" (default when prefabs omitted) to inspect current defaults and active watches, or add/remove/replace/reset any DST prefab IDs.', {
    mode: z.enum(['get', 'add', 'remove', 'replace', 'reset']).optional()
      .describe('Operation on the dynamic watch list. Defaults to "get" when prefabs is omitted, or "add" when prefabs is provided.'),
    prefabs: z.array(z.string().regex(/^[a-z0-9_]{1,128}$/)).max(64).optional()
      .describe('DST prefab IDs to add, remove, or replace (e.g. ["statueglommer", "chester_eyebone"]).'),
    shard: z.enum(['surface', 'caves']).optional()
      .describe('Optional shard to inspect defaults for when disconnected or inspecting the opposite shard.'),
  }, ({ mode, prefabs, shard }) => {
    const resolvedMode = mode ?? (prefabs?.length ? 'add' : 'get');
    return bridge.updatePoiWatch({ mode: resolvedMode, prefabs: prefabs ?? [], shard });
  });
  register('dst_predict_map', 'Predict unrevealed biome and POI locations with MapUNet v3 from the client-revealed fog-of-war map (including witnessed structures, targets, and dynamic watched_pois configured via dst_watch_pois). Under backend="auto", prefers healthy local full MapUNet v3 (:8768) with in-client Lua fallback.', {
    targets: z.array(z.string().trim().min(1).max(64)).min(1).max(16).optional()
      .describe('Biome/POI names or aliases (e.g. ["pig king biome", "pig houses", "gold rocks", "livingtree", "mandrake", "junkyard", "terrarium", "moonbase"] on surface or ["light bulbs", "mud biome", "glowberries", "the ruins", "labyrinth gateway", "ancient pseudo science station", "ancient guardian", "toadstool"] in caves). Defaults to headline v3 targets for the shard.'),
    shard: z.enum(['surface', 'caves']).optional(),
    top_k: z.number().int().min(1).max(10).default(5),
    render_png: z.boolean().default(false).describe('Save a diagnostic heatmap PNG to .local/map_model/previews/ (uses HTTP backend on 127.0.0.1:8768).'),
    backend: z.enum(['auto', 'lua', 'http']).default('auto').describe('Inference backend: "auto" lets MapPredictorClient prefer healthy HTTP :8768 with Lua fallback; "lua" forces in-client Lua; "http" forces 127.0.0.1:8768.'),
  }, async ({ targets, shard, top_k, render_png, backend }) => {
    const state = bridge.snapshot();
    let worldKey = bridge.tasks.navigationKey, navigation = bridge.tasks.navigation;
    const activeShard = worldKey ? JSON.parse(worldKey)[1] : state.observation?.world?.shard;
    const chosenShard = shard ?? activeShard;
    if (!chosenShard || !['surface', 'caves'].includes(chosenShard)) {
      throw new Error('No active surface or caves world is observed yet.');
    }
    let player = state.observation?.player;
    if (shard && activeShard !== shard) {
      const links = (navigation.cave_links ?? []).filter(link => link?.[shard]?.world_key);
      const keys = new Set(links.map(link => link[shard].world_key));
      if (keys.size !== 1) throw new Error('No single linked map for this shard has been witnessed from the current world.');
      [worldKey] = keys;
      navigation = bridge.navigationStore.get(worldKey);
      if (!navigation) throw new Error('The linked shard map is no longer in local memory.');
      // Use a witnessed position on the linked shard (never the active shard's player coordinates)
      const linkedOrigin = links[0]?.[shard] ?? navigation.nodes?.at(-1) ?? null;
      player = linkedOrigin && Number.isFinite(linkedOrigin.x) && Number.isFinite(linkedOrigin.z)
        ? { x: linkedOrigin.x, z: linkedOrigin.z }
        : undefined;
    }
    return await bridge.tasks.mapPredictor.predict({
      worldKey,
      shard: chosenShard,
      player,
      frontiers: navigation.frontiers ?? [],
      targets,
      topK: top_k,
      renderPng: render_png,
      backend,
    });
  });
  register('dst_viewer_map', 'Occasional viewer map views start enabled during peaceful, lit travel. Toggle them without interrupting the walk. dst_observe reports the setting and client display state.', {
    enabled: z.boolean(),
  }, ({ enabled }) => {
    bridge.viewerMapEnabled = enabled;
    return { enabled };
  });
  register('dst_viewer_camera', 'Turn automatic Q/E camera rotation on or off during travel. Starts enabled. Follows the direction Wilson is walking and yields to combat, maps and manual camera turns. dst_observe reports the setting, heading and automatic turn count.', {
    enabled: z.boolean(),
  }, ({ enabled }) => {
    bridge.viewerCameraEnabled = enabled;
    return { enabled };
  });
  register('dst_expedition_mark', 'Timestamp a spoken OBS cue in the active expedition timeline.', {
    label: z.string().trim().min(1).max(100),
  }, async ({ label }) => {
    const run = bridge.expedition;
    if (!run) throw Error('No expedition recording active.');
    const now = bridge.clock();
    run.append('marker', now, { label });
    await run.pending;
    if (run.stats.error) throw Error(run.stats.error);
    return { run_id: run.id, label, elapsed_ms: now - run.started };
  });
  register('dst_demo_record', 'Toggle passive high-rate (default 20 Hz) arena, combat_v2 or expedition state and native client RPC recording to .local/human-demos/<run_id>.jsonl without interfering with manual controls. Works during manual human play or automated combat.', {
    active: z.boolean(),
    run_id: z.string().regex(/^[A-Za-z0-9._-]{1,80}$/).optional(),
    source: z.enum(['human', 'bot']).default('human'),
    hz: z.number().int().min(5).max(30).default(20),
    schema: z.enum(['arena', 'combat', 'expedition']).optional().describe('Expedition combines passive arena frames and inputs with a separate world and inventory timeline.'),
  }, args => bridge.setDemoRecord(args));
  register('dst_rl_policy', 'Toggle the live RL arena policy executor in modmain.lua (Ancient Guardian specialist). Defaults to zero-IPC 15 Hz pure-Lua int8 RK inference in-client ("lua"); supports optional loopback Python HTTP override ("rl" on 127.0.0.1:<port>/act, default 10 Hz). Supersedes idle cave guard/ambush atomically with atomic_handoff=true.', {
    active: z.boolean(),
    backend: z.enum(['lua', 'rl']).optional().describe('Execution backend: "lua" (default, zero-IPC 15 Hz pure-Lua int8 RK in-client) or "rl" (HTTP 127.0.0.1:<port>/act).'),
    port: z.number().int().min(1024).max(65535).default(8767),
    hz: z.number().int().min(5).max(20).optional().describe('Policy tick rate (defaults to 15 Hz for "lua", 10 Hz for "rl").'),
    expected_session: z.string().min(1).max(128).optional(),
    atomic_handoff: z.boolean().optional().describe('Explicitly request atomic handoff from idle combat defense on the same Lua tick.'),
    decision: inlineDecision.optional(),
  }, ({ decision, ...args }) => {
    const res = bridge.setRlPolicy(args);
    let decisionId = null;
    if (decision) {
      if (args.active && res.activation_id) {
        decisionId = bridge.recordInlineDecision({ refType: 'rl_policy', refId: res.activation_id, tool: 'dst_rl_policy', args, decision });
      } else {
        decisionId = bridge.logDecision({ ...decision, chosen: `dst_rl_policy(active=${args.active})`, tag: 'rl_policy' }).decision_id;
      }
    }
    return { ...res, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_combat_mode', 'Configure or engage the unified general RL combat module (combat_rl combat_v2: default zero-IPC 15 Hz pure-Lua "lua" or HTTP "rl" on 127.0.0.1:8769, separate from AG specialist dst_rl_policy on 8767). Supports goal-conditioned modes (engage_target, clear_hostiles, defend_only, evade_and_escape), abstract equipment/crafting, in-combat loot pickup policies (loot_mode, want_loot_urgent, want_loot_optional), max_hits_abort, switching combat_backend ("lua" | "rl"), and arming the thin client-side ambush trigger with structured handoff receipts.', {
    active: z.boolean(),
    mode: z.enum(['engage_target', 'clear_hostiles', 'defend_only', 'evade_and_escape']).optional(),
    target_ids: z.array(entity).max(16).optional(),
    flee_bearing: z.union([
      z.number().finite().min(0).max(360),
      z.object({ x: z.number().finite(), z: z.number().finite() }),
    ]).optional(),
    allow_heal: z.boolean().optional(),
    allow_craft: z.boolean().optional(),
    allow_panflute: z.boolean().optional(),
    preserve_backpack: z.boolean().optional(),
    loot_mode: z.enum(['none', 'urgent_only', 'wanted', 'all_drops']).optional(),
    want_loot_urgent: z.array(z.string().regex(/^[a-z0-9_]{1,64}$/)).max(16).optional(),
    want_loot_optional: z.array(z.string().regex(/^[a-z0-9_]{1,64}$/)).max(32).optional(),
    max_hits_abort: z.number().int().min(1).max(100).nullable().optional(),
    timeout_seconds: z.number().int().min(5).max(600).optional(),
    combat_backend: z.enum(['lua', 'rl']).optional(),
    ambush_armed: z.boolean().optional(),
    port: z.number().int().min(1024).max(65535).default(8769),
    hz: z.number().int().min(5).max(20).optional(),
    expected_session: z.string().min(1).max(128).optional(),
    expected_activation_id: z.string().min(1).max(128).optional(),
  }, args => bridge.setCombatMode(args));
  register('dst_native_rl_mode', 'Toggle the zero-cheat DST Native RL v1.2 live client host. Supports both distilled pure-Lua inference (backend="lua", zero HTTP) and local full-size CUDA policy serving (backend="http"|"cuda" on 127.0.0.1:8771/act backed by libdst_rl). Routes Overworld, Caves, and Ancient Guardian specialists on strictly client-visible state with Lag Compensation OFF and reports Risk Advisor telemetry (p_win, p_death_5s, expected_dmg_5s).', {
    active: z.boolean(),
    backend: z.enum(['lua', 'http', 'cuda']).default('http'),
    specialist: z.enum(['auto', 'overworld', 'caves', 'ag']).default('auto'),
    port: z.number().int().min(1024).max(65535).default(8771),
    url: z.string().regex(/^http:\/\/127\.0\.0\.1:\d+\/act$/).optional(),
    hz: z.number().int().min(5).max(20).default(10),
    task_mode: z.union([
      z.number().int().min(0).max(4),
      z.enum(['fight_clear', 'defend_only', 'evade_escape', 'forage_survive', 'target_mobs']),
    ]).default('forage_survive'),
    waypoint: z.union([
      z.tuple([coordinate, coordinate]),
      z.object({ x: coordinate, z: coordinate }),
    ]).nullable().optional(),
    target_ids: z.array(entity).max(16).optional(),
    timeout_seconds: z.number().int().min(5).max(600).default(180),
    expected_session: z.string().min(1).max(128).optional(),
    expected_activation_id: z.string().min(1).max(128).optional(),
  }, args => bridge.setNativeRlMode(args));
  register('dst_join', 'Join the local development game from the authenticated main menu. Completion requires actual character selection or gameplay.', {
    host: z.enum(['127.0.0.1', 'localhost']).default('127.0.0.1'),
    port: z.number().int().min(1).max(65535).default(10999), password: z.string().max(128).optional(),
  }, args => bridge.command('join', args));
  register('dst_select_character', 'Choose Wilson in the native lobby. An existing survivor cannot be replaced.', {
    character: z.literal('wilson').default('wilson'),
  }, args => bridge.command('select_character', args));
  register('dst_move_to', 'Click a revealed land destination within 64 units. DST finds the path around water, cave gaps and obstacles. Success requires observed arrival. Use a travel task for food and light management.', {
    x: coordinate, z: coordinate, avoid_webs: z.literal(true).optional().describe('Require a locally lit, revealed land segment clear of spider webbing. Use short steps along a labyrinth bridge edge.'),
    native_route: z.literal(true).optional().describe('Allow extra time at a standstill on a known detour. A ground click always uses native pathfinding.'),
  }, args => bridge.command('move_to', args));
  register('dst_follow_cave_edge', 'Hold native directional walking against a locally visible cave boundary while moving sideways. Stage within 1.5 units of the edge before starting. Pass a nearby waypoint along the edge and a revealed point in the adjacent void to identify the outward side.', {
    x: coordinate, z: coordinate, void_x: coordinate, void_z: coordinate,
  }, args => bridge.command('follow_cave_edge', args));
  register('dst_harvest', 'Collect one visible natural resource or loose item. Requires an inventory increase; waits are reported by action status.', {
    target_id: entity,
  }, args => bridge.command('harvest', args));
  register('dst_cave_travel', 'Use a currently observed open sinkhole or cave staircase. Native departure begins a transfer. Completion requires living Wilson on the opposite shard beside its visible arrival landmark. The pair is saved on both maps; inspect it with dst_map.', {
    target_id: entity,
    decision: inlineDecision.optional(),
  }, ({ decision, ...args }) => {
    const action = bridge.command('cave_travel', args);
    const decisionId = bridge.recordInlineDecision({ refType: 'action', refId: action.id, tool: 'dst_cave_travel', args, decision });
    return { ...action, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_wormhole_travel', 'Jump into a currently visible wormhole. Verifies arrival beside its partner and records both ends on the witnessed map.', {
    target_id: entity,
  }, args => bridge.command('wormhole_travel', args));
  register('dst_open_tumbleweed', 'Open a currently visible tumbleweed through its native pick action. The receipt verifies the opening. Collect loose items separately through dst_harvest.', {
    target_id: entity,
  }, args => bridge.command('open_tumbleweed', args));
  register('dst_work', 'Sustain native chopping, mining, digging, or hammering on one observed target with the equipped tool. Set pack_station only for a currently observed packable field science machine. Collect its drops separately, starting with each reachable pigskin.', {
    target_id: entity, action: z.enum(['DIG', 'CHOP', 'MINE', 'HAMMER']).describe('Explicit DIG required for uprooting a mushroom.').optional(), pack_station: z.literal(true).optional(),
  }, args => bridge.command('work', args));
  register('dst_precraft', 'Buffer a native placeable recipe for later placement. Completes when the paid build replicates.', {
    recipe: recipeId,
  }, args => bridge.command('precraft', args));
  register('dst_craft', 'Craft by native recipe ID or place a buffered structure. Optional x,z select the placement. Set temporary only for a field science machine. Requires observed output.', {
    recipe: recipeId, x: coordinate.optional(), z: coordinate.optional(), temporary: z.literal(true).optional(),
  }, args => {
    if ((args.x === undefined) !== (args.z === undefined)) throw new Error('Structure placement needs both x and z, or neither.');
    if (args.temporary && args.recipe !== 'researchlab') throw new Error('Only a field science machine can be marked temporary.');
    return bridge.command('craft', args);
  });
  register('dst_equip', 'Equip one observed inventory item through its native equipment action. Completes only when the equipment replica changes.', {
    item_id: entity,
  }, args => bridge.command('equip', args));
  register('dst_beard_transfer', 'Store an observed inventory or backpack stack in Wilson’s open beard storage, or withdraw a stack from inventory.beard.items. Both storage counts must confirm the move.', {
    item_id: entity, direction: z.enum(['store', 'withdraw']),
  }, args => bridge.command('beard_transfer', args));
  register('dst_drop_light', 'Set down one observed torch or lantern at Wilson’s feet. A torch is left stowed at base. A fueled lantern supplies stationary light for work or combat. Read the ground target ID and recover it with dst_harvest.', {
    item_id: entity,
  }, args => bridge.command('drop_light', args));
  register('dst_drop_item', 'Set down the selected carried item or stack. A flint or rock stack releases exactly one piece. Verify the ground pickup and matching inventory decrease.', {
    item_id: entity,
  }, args => bridge.command('drop_item', args));
  register('dst_loot_container', 'Open an observed container (such as a Large Ornate Chest) via native RUMMAGE and move items into inventory, honoring an optional priority prefab list when inventory space is tight. Returns the looted items and any remaining items if inventory is full.', {
    target_id: entity,
    priority: z.array(z.string().regex(/^[a-z0-9_]{1,64}$/)).max(32).optional()
      .describe('Optional ordered list of preferred item prefabs to loot first (e.g. ["yellowstaff","ruinshat","armorruins","yellowamulet","minotaurhorn"]).'),
    decision: inlineDecision.optional(),
  }, ({ decision, target_id, priority }) => {
    const cmdArgs = { target_id, ...(priority?.length ? { priority } : {}) };
    const action = bridge.command('loot_container', cmdArgs);
    const decisionId = bridge.recordInlineDecision({ refType: 'action', refId: action.id, tool: 'dst_loot_container', args: cmdArgs, decision });
    return { ...action, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_cook_meatballs', 'Cook one raw monster meat and three suitable fillers in an observed crock pot. The native action loads individual ingredients, starts cooking and confirms harvested meatballs in inventory. Use dst_eat to eat the meal.', {
    target_id: entity,
  }, args => bridge.command('cook_meatballs', args));
  register('dst_cook_meat', 'Cook one carried regular raw meat at a nearby lit fire and verify the cooked meat in inventory.', {
    item_id: entity, target_id: entity,
  }, args => bridge.command('cook_meat', args));
  register('dst_cook_green_cap', 'Cook one carried raw green cap at a nearby lit fire. Verify the cooked cap in inventory before eating it with dst_eat.', {
    item_id: entity, target_id: entity,
  }, args => bridge.command('cook_green_cap', args));
  register('dst_cook_blue_cap', 'Cook one carried raw blue cap at a nearby lit fire. Verify the cooked cap in inventory before eating it with dst_eat.', {
    item_id: entity, target_id: entity,
  }, args => bridge.command('cook_blue_cap', args));
  register('dst_unequip', 'Return an equipped item to inventory through its native action. An attached Slurper or biting bat is released and verified nearby.', {
    item_id: entity,
  }, args => bridge.command('unequip', args));
  register('dst_refuel_lantern', 'Use one carried light bulb on a carried lantern. Confirms the bulb was consumed and the same lantern gained fuel.', {
    item_id: entity, fuel_id: entity,
  }, args => bridge.command('refuel_lantern', args));
  register('dst_eat', 'Eat one observed edible inventory item through its native action. The local survival planner chooses safe foods; manual calls select the item explicitly.', {
    item_id: entity,
  }, args => bridge.command('eat', args));
  register('dst_play_pan_flute', 'Play a carried Pan Flute when an awake bishop, bishop_nightmare, ordinary Splumonkey, monkey_nightmare, rook_nightmare, or knight_nightmare is visible within range. Verify the charge spent and read the newly sleeping target IDs before relying on the opening.', {
    item_id: entity, use_last_charge: z.literal(true).optional(),
  }, args => bridge.command('play_pan_flute', args));
  register('dst_feed_beefalo', 'Offer one carried cut grass to a nearby observed Beefalo through the native action. Requires the grass count to fall by one. Check the animal’s movement separately before attempting to separate it from the herd.', {
    target_id: entity, item_id: entity,
  }, args => bridge.command('feed_beefalo', args));
  register('dst_attack', 'Engage an observed attackable target, including sanity shadows and clockworks. A surfaced mole accepts an empty-hand or lantern strike. Uses the default 15 Hz zero-IPC in-client int8 RK runtime ("lua") or HTTP combat_rl ("rl" on 127.0.0.1:8769); Ancient Guardian stays on specialist port 8767. Explicit stop and manual input revoke control. A kill needs an observed death.', {
    target_id: entity,
    backend: z.enum(['auto', 'lua', 'rl']).optional().describe('Combat backend override. Default "auto" uses active dst_combat_mode backend ("lua" by default).'),
    port: z.number().int().min(1024).max(65535).optional().describe('Optional loopback RL combat server port (default 8769).'),
    hz: z.number().int().min(5).max(20).optional().describe('Optional policy tick rate override (default 15 for lua, 10 for rl).'),
    allow_heal: z.boolean().optional(),
    allow_craft: z.boolean().optional(),
    allow_panflute: z.boolean().optional(),
    loot_mode: z.enum(['none', 'urgent_only', 'wanted', 'all_drops']).optional(),
    want_loot_urgent: z.array(z.string().regex(/^[a-z0-9_]{1,64}$/)).max(16).optional(),
    want_loot_optional: z.array(z.string().regex(/^[a-z0-9_]{1,64}$/)).max(32).optional(),
    max_hits_abort: z.number().int().min(1).max(100).nullable().optional(),
  }, args => bridge.command('attack', args));
  register('dst_toss_torch', 'Toss the equipped torch onto nearby revealed ground through Wilson\'s native skill. Requires the active Torch Toss skill and observed stationary light for success. Use dst_harvest to recover the landed torch.', {
    x: coordinate, z: coordinate,
  }, args => bridge.command('toss_torch', args));
  register('dst_ignite', 'Light one currently observed isolated tree using an equipped torch. Refuses nearby flammables, structures, creatures, and unsafe approaches. Completion requires an observed burning tree.', {
    target_id: entity,
  }, args => bridge.command('ignite', args));
  register('dst_recipes', 'Read the current survivor’s native crafting library during play. Search by recipe ID or product, or look up an exact recipe. Follow next_offset for more recipes. Availability comes from the live builder.', {
    query: z.string().max(100).optional(), exact: recipeId.optional(), offset: z.number().int().min(0).default(0),
    limit: z.number().int().min(1).max(64).default(32),
  }, args => bridge.readRecipes(args));
  register('dst_plan', 'Preview the local survival planner without playing. Reports the next action, missing ingredients, or a blocker using current client-visible state.', { goal, shopping_list: shoppingList.optional(), ...collection }, async ({ goal, shopping_list, ...orders }) => {
    const state = bridge.snapshot();
    if (!state.connected || state.lifecycle !== 'in_game') throw new Error('Planning requires a connected, living player.');
    let view = state.observation;
    if (goal.type === 'craft' && !view.recipes?.[goal.recipe]) {
      const page = await bridge.readRecipes({ exact: goal.recipe }, true);
      const fresh = bridge.snapshot().observation;
      view = { ...fresh, recipes: { ...page.recipes, ...fresh.recipes } };
    }
    const memory = {
      ...createSurvivalMemory(view, goal, bridge.tasks.navigation, {
        ...orders,
        combat_backend: orders.combat_backend ?? bridge.combatMode.backend,
      }),
      poi_watch: bridge.activePoiWatch(view.world?.shard),
      poi_watch_custom: bridge.explicitCustomPoiWatch(),
    };
    const plan = planSurvival(view, goal, memory);
    const destination = plan.command?.verb === 'move_to' ? plan.command.args
      : view.targets?.find(t => String(t.target_id) === plan.command?.args.target_id);
    return { plan, ...(shopping_list ? { shopping_choice: shoppingAllowed(plan, view) ? rankShopping(view,shopping_list,memory,destination) : null }
      : bridge.play.active ? { shopping_choice: bridge.play.active.shopping_choice ?? null } : {}) };
  });
  register('dst_task_start', 'Delegate a survival objective. Gather inventory totals, craft with prerequisites, hunt big meat, scout, recover health, retreat, or travel observed waypoints. Forage_near_stairs starts beside the marked cave stairs, gathers a requested pickup within a bounded radius, and returns to the same stairs. The deadline is optional. Native defense suspends and resumes useful work. Use dst_play_start for continuous milestone progression and management between tasks.', {
    goal, ...collection, timeout_seconds: z.number().int().min(30).optional(), decision: inlineDecision.optional(),
  }, ({ goal, timeout_seconds, decision, ...orders }) => {
    const task = bridge.tasks.start(goal, timeout_seconds, orders);
    const decisionId = bridge.recordInlineDecision({ refType: 'task', refId: task.id, tool: 'dst_task_start', args: { goal, timeout_seconds, ...orders }, decision });
    return { ...task, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_task_status', 'Read progress and recent verified actions for a delegated task; optionally wait up to 30 seconds with early-wake triggers (AG sighted, combat/rl_policy receipt, low HP, shard/session change, blocked/failed). State defaults to terse summary; pass raw: true for full snapshot.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0), raw: rawFlag, hp_threshold: hpThresholdOpt,
  }, async ({ id, wait_ms, raw, hp_threshold }) => {
    const { value: task, wakeReason } = await waitForStatus(bridge, () => bridge.tasks.status(id), wait_ms, { hpThreshold: hp_threshold });
    return { task, state: raw ? bridge.snapshot() : bridge.summarySnapshot(), ...(wakeReason ? { wake_reason: wakeReason } : {}) };
  });
  register('dst_play_start', 'Arm continuous Wilson autumn progression before joining or in a living game. Joins the ready local server, selects Wilson only in a fresh lobby, then completes the shopping list while managing food and light. Default milestones cover a combined science and alchemy stop, tools, spear, helmet, pigskin, big meat, hambat, gold tools and three living logs. Lists with researchlab2 default to pighouse salvage and four nearby logs. Explicit collection options take priority. Ordinary mobs prompt detours or purposeful combat. Death records a failed trial; stop disarms all automatic play. Without until_day, survival continues after milestones; with it, completes only after all milestones and that daylight. Start the local server and authenticated client first.', {
    host: z.enum(['127.0.0.1', 'localhost']).default('127.0.0.1'),
    port: z.number().int().min(1).max(65535).default(10999), password: z.string().max(128).optional(),
    shopping_list: shoppingList
      .describe('Ordered goals replacing the default cave preparation list. Wilson can gather materials for several prototypes and make them on the same station visit. Empty means survival only.').optional(),
    ...collection,
    until_day: z.number().int().min(1).max(10000).optional(),
    decision: inlineDecision.optional(),
  }, ({ decision, ...args }) => {
    const play = bridge.play.start(args);
    const decisionId = bridge.recordInlineDecision({ refType: 'play', refId: play.id, tool: 'dst_play_start', args, decision });
    return { ...play, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_play_status', 'Read startup timing, current child task, milestone outcomes and recent task failures for an automatic play session. Optionally wait up to 30 seconds with early-wake triggers. State defaults to terse summary; pass raw: true for full snapshot.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0), raw: rawFlag, hp_threshold: hpThresholdOpt,
  }, async ({ id, wait_ms, raw, hp_threshold }) => {
    const { value: play, wakeReason } = await waitForStatus(bridge, () => bridge.play.status(id), wait_ms, { hpThreshold: hp_threshold });
    return { play, state: raw ? bridge.snapshot() : bridge.summarySnapshot(), ...(wakeReason ? { wake_reason: wakeReason } : {}) };
  });
  register('dst_stop', 'Disarm automatic play, cancel its task/action, and release native player controls. Optionally require the observed client session to still be current.', {
    expected_session: z.string().min(1).max(128).optional(),
    decision: inlineDecision.optional(),
  }, ({ decision, ...args }) => {
    const action = bridge.command('stop', args);
    const decisionId = bridge.recordInlineDecision({ refType: 'action', refId: action.id, tool: 'dst_stop', args, decision });
    return { ...action, ...(decisionId ? { decision_id: decisionId } : {}) };
  });
  register('dst_action_status', 'Read a native action result; optionally wait up to 30 seconds with early-wake triggers. State defaults to terse summary; pass raw: true for full snapshot.', {
    id: z.string().min(1), wait_ms: z.number().int().min(0).max(30000).default(0), raw: rawFlag, hp_threshold: hpThresholdOpt,
  }, async ({ id, wait_ms, raw, hp_threshold }) => {
    const { value: action, wakeReason } = await waitForStatus(bridge, () => bridge.action(id), wait_ms, { hpThreshold: hp_threshold });
    return { action, state: raw ? bridge.snapshot() : bridge.summarySnapshot(), ...(wakeReason ? { wake_reason: wakeReason } : {}) };
  });
  return server;
}
