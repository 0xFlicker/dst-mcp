#!/usr/bin/env node
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { appendFile, chmod, copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { parseArgs } from 'node:util';
import { localRoot, projectRoot, resolveGamePaths } from './paths.mjs';
import { setupServer } from './server-setup.mjs';
import { captureTrialBaseline, startGameServer, verifyTrialManifest } from './server-controller.mjs';
import { isClockwork, isEvadeScenario, isSanityShadow, passageScenarios, scenarios, trialArmors, trialWeapons } from './server-operations.mjs';
import { provisionScenarios } from './provision-fixtures.mjs';
import { isBeefaloPair, ObservedBeefaloPair, scoreHerdSplit } from './beefalo-pair.mjs';
import { computeRuntimeBuild, runtimeFiles } from '../src/runtime-build.mjs';
import { workspaceLit } from '../src/survival.mjs';

const sleep = ms => new Promise(resolveSleep => setTimeout(resolveSleep, ms));
const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const isFrankenPig = target => target?.prefab === 'pigman' && target.frankenpig === true;
const nativeControlBusy = new Set([
  'The client still owns an earlier encounter. Observe its safe completion or use dst_stop; it cannot be adopted.',
  'Local defense or a blocking screen owns the client; wait for it to resume.',
]);
const variants = [{ distance: 12, bearing: 0 }, { distance: 16, bearing: 90 }, { distance: 20, bearing: 180 }, { distance: 14, bearing: 270 }, { distance: 18, bearing: 45 }];
function installedLuaWeightsPath() {
  try {
    return join(resolveGamePaths().modsDir, 'dst_mcp', 'scripts', 'dst_mcp', 'combat_lua_weights.lua');
  } catch {
    return null;
  }
}

export async function buildIdentity({ combatLuaPath = join(projectRoot, 'mod/scripts/dst_mcp/combat.lua') } = {}) {
  const files = ['mod/modinfo.lua', 'mod/modmain.lua', 'mod/scripts/dst_mcp/control.lua', 'mod/scripts/dst_mcp/combat_lua_runtime.lua', 'mod/scripts/dst_mcp/cooking.lua', ...runtimeFiles,
    'scripts/combat-trial.mjs', 'scripts/beefalo-pair.mjs', 'scripts/provision-fixtures.mjs', 'scripts/provision-trials.mjs', 'scripts/server-controller.mjs', 'scripts/server-operations.mjs'];
  const entries = files.map(file => [file, join(projectRoot, file)]);
  let hasLegacyCombat = false;
  if (combatLuaPath) {
    try {
      const info = await stat(combatLuaPath);
      if (info.isFile()) {
        entries.push(['mod/scripts/dst_mcp/combat.lua', combatLuaPath]);
        hasLegacyCombat = true;
      }
    } catch {}
  }
  const optionalWeights = 'mod/scripts/dst_mcp/combat_lua_weights.lua';
  let addedWeights = false;
  try {
    const info = await stat(join(projectRoot, optionalWeights));
    if (info.isFile()) {
      entries.push([optionalWeights, join(projectRoot, optionalWeights)]);
      addedWeights = true;
    }
  } catch {}
  if (!addedWeights) {
    const instPath = installedLuaWeightsPath();
    if (instPath) {
      try {
        const info = await stat(instPath);
        if (info.isFile()) entries.push(['installed:dst_mcp/scripts/dst_mcp/combat_lua_weights.lua', instPath]);
      } catch {}
    }
  }
  const hashes = Object.fromEntries(await Promise.all(entries.map(async ([label, absPath]) => [label, createHash('sha256').update(await readFile(absPath)).digest('hex')])));
  if (!hasLegacyCombat) hashes['mod/scripts/dst_mcp/combat.lua'] = null;
  return { sha256: createHash('sha256').update(JSON.stringify(hashes)).digest('hex'), files: hashes };
}

export async function verifyRuntimeBuild(state) {
  const expectedBridge = await computeRuntimeBuild();
  if (state.runtime_build?.sha256 !== expectedBridge.sha256 || JSON.stringify(state.runtime_build.files) !== JSON.stringify(expectedBridge.files)) throw new Error('Running MCP bridge differs from the current source build; restart it before scoring trials.');
  const source = await readFile(join(projectRoot, 'mod', 'modmain.lua'), 'utf8');
  const expected = source.match(/local adapter_version = "([^"]+)"/)?.[1];
  if (!expected || state.observation.adapter?.version !== expected) throw new Error('Running native adapter revision differs from current source; restart the client before scoring trials.');
}

const hex64Pattern = /^0x[0-9a-f]{16}$/i;
const sha256Pattern = /^[0-9a-f]{64}$/i;

export async function readExpectedCombatHashes() {
  const initSource = await readFile(join(projectRoot, 'sim', 'combat_train', '__init__.py'), 'utf8');
  const obsMatch = initSource.match(/EXPECTED_OBS_SCHEMA_HASH\s*=\s*0x([0-9a-fA-F_]+)/);
  const engMatch = initSource.match(/EXPECTED_ENGINE_FINGERPRINT\s*=\s*0x([0-9a-fA-F_]+)/);
  if (!obsMatch || !engMatch) throw new Error('Could not read EXPECTED_OBS_SCHEMA_HASH / EXPECTED_ENGINE_FINGERPRINT from sim/combat_train/__init__.py.');
  return {
    obs_schema_hash: `0x${obsMatch[1].replace(/_/g, '').toLowerCase().padStart(16, '0')}`,
    engine_fingerprint: `0x${engMatch[1].replace(/_/g, '').toLowerCase().padStart(16, '0')}`,
  };
}

export async function verifyPolicyHealth(policyPort, { fetchFn = fetch, expectedHashes } = {}) {
  const url = `http://127.0.0.1:${policyPort}/health`;
  let response;
  try {
    response = await fetchFn(url, { signal: AbortSignal.timeout(5_000) });
  } catch (error) {
    throw new Error(`Combat RL policy server health check failed at ${url}: ${error.message}`, { cause: error });
  }
  if (!response?.ok) throw new Error(`Combat RL policy server returned HTTP ${response?.status ?? 'unknown'} at ${url}.`);
  const health = await response.json();
  if (health?.ok !== true) throw new Error('Combat RL policy server reported unhealthy status.');
  if (health.deterministic !== true) throw new Error('Combat RL policy server must run in deterministic mode for scored trials.');
  if (typeof health.ckpt_sha256 !== 'string' || !sha256Pattern.test(health.ckpt_sha256)) {
    throw new Error('Combat RL policy server must serve a SHA-256 verified checkpoint (not random-init) for scored trials.');
  }
  if (typeof health.obs_schema_hash !== 'string' || !hex64Pattern.test(health.obs_schema_hash)) {
    throw new Error('Combat RL policy server health response is missing a valid obs_schema_hash.');
  }
  if (typeof health.engine_fingerprint !== 'string' || !hex64Pattern.test(health.engine_fingerprint)) {
    throw new Error('Combat RL policy server health response is missing a valid engine_fingerprint.');
  }
  const expected = expectedHashes ?? await readExpectedCombatHashes();
  if (expected?.obs_schema_hash && health.obs_schema_hash.toLowerCase() !== expected.obs_schema_hash.toLowerCase()) {
    throw new Error(`Combat RL policy server obs_schema_hash (${health.obs_schema_hash}) differs from workspace (${expected.obs_schema_hash}); restart combat:serve.`);
  }
  if (expected?.engine_fingerprint && health.engine_fingerprint.toLowerCase() !== expected.engine_fingerprint.toLowerCase()) {
    throw new Error(`Combat RL policy server engine_fingerprint (${health.engine_fingerprint}) differs from workspace (${expected.engine_fingerprint}); restart combat:serve.`);
  }
  return {
    port: policyPort,
    obs_schema_version: health.obs_schema_version ?? null,
    obs_schema_hash: health.obs_schema_hash.toLowerCase(),
    engine_fingerprint: health.engine_fingerprint.toLowerCase(),
    ckpt_sha256: health.ckpt_sha256.toLowerCase(),
    arch: health.arch ?? null,
    hidden_dim: health.hidden_dim ?? null,
    device: health.device ?? null,
    deterministic: true,
  };
}

export async function readExpectedLuaWeightsSha256({ workspacePath = join(projectRoot, 'mod', 'scripts', 'dst_mcp', 'combat_lua_weights.lua'), installedPath = installedLuaWeightsPath() } = {}) {
  const extract = async p => {
    if (!p) return null;
    try {
      const src = await readFile(p, 'utf8');
      const m = src.match(/weights_sha256\s*=\s*"([0-9a-fA-F]{64})"/);
      return m ? m[1].toLowerCase() : null;
    } catch {
      return null;
    }
  };
  const wsSha = await extract(workspacePath);
  const instSha = await extract(installedPath);
  if (wsSha && instSha && wsSha !== instSha) {
    throw new Error(`Workspace combat_lua_weights.lua (${wsSha}) differs from installed Steam mod (${instSha}); run npm run install:mod and restart DST.`);
  }
  return wsSha ?? instSha ?? null;
}

export async function verifyLuaPolicy(luaInfo, { expectedHashes, expectedWeightsSha256, requirePinnedWeights = false } = {}) {
  if (!luaInfo || luaInfo.ready !== true) {
    throw new Error(`In-client pure-Lua combat policy is not ready: ${luaInfo?.error ?? 'combat_lua_weights.lua missing'}`);
  }
  if (typeof luaInfo.weights_sha256 !== 'string' || !sha256Pattern.test(luaInfo.weights_sha256)) {
    throw new Error('In-client pure-Lua combat policy is missing a valid weights_sha256.');
  }
  if (typeof luaInfo.obs_schema_hash !== 'string' || !hex64Pattern.test(luaInfo.obs_schema_hash)) {
    throw new Error('In-client pure-Lua combat policy is missing a valid obs_schema_hash.');
  }
  if (typeof luaInfo.engine_fingerprint !== 'string' || !hex64Pattern.test(luaInfo.engine_fingerprint)) {
    throw new Error('In-client pure-Lua combat policy is missing a valid engine_fingerprint.');
  }
  const expected = expectedHashes ?? await readExpectedCombatHashes();
  if (expected?.obs_schema_hash && luaInfo.obs_schema_hash.toLowerCase() !== expected.obs_schema_hash.toLowerCase()) {
    throw new Error(`In-client Lua policy obs_schema_hash (${luaInfo.obs_schema_hash}) differs from workspace (${expected.obs_schema_hash}); re-export combat_lua_weights.lua.`);
  }
  if (expected?.engine_fingerprint && luaInfo.engine_fingerprint.toLowerCase() !== expected.engine_fingerprint.toLowerCase()) {
    throw new Error(`In-client Lua policy engine_fingerprint (${luaInfo.engine_fingerprint}) differs from workspace (${expected.engine_fingerprint}); re-export combat_lua_weights.lua.`);
  }
  const pinnedWeightsSha = expectedWeightsSha256 !== undefined ? expectedWeightsSha256 : await readExpectedLuaWeightsSha256();
  if (requirePinnedWeights && !pinnedWeightsSha) {
    throw new Error('Could not pin combat_lua_weights.lua on disk (neither workspace nor installed Steam mod contains it); export and install weights before scored Lua trials.');
  }
  if (pinnedWeightsSha && luaInfo.weights_sha256.toLowerCase() !== pinnedWeightsSha.toLowerCase()) {
    throw new Error(`In-client Lua policy weights_sha256 (${luaInfo.weights_sha256}) differs from combat_lua_weights.lua on disk (${pinnedWeightsSha}); reinstall mod and restart DST.`);
  }
  return {
    backend: 'lua',
    obs_schema_version: luaInfo.obs_schema_version ?? null,
    obs_schema_hash: luaInfo.obs_schema_hash.toLowerCase(),
    engine_fingerprint: luaInfo.engine_fingerprint.toLowerCase(),
    weights_sha256: luaInfo.weights_sha256.toLowerCase(),
    arch_variant: luaInfo.arch_variant ?? null,
    actor_params: luaInfo.actor_params ?? null,
    policy_hz: luaInfo.policy_hz ?? 15,
    load_ms: luaInfo.load_ms ?? null,
    deterministic: true,
  };
}

export function hasExpectedSpeciesMultiset(observedTargets, expectedPrefabs) {
  const needed = new Map();
  for (const prefab of expectedPrefabs) needed.set(prefab, (needed.get(prefab) ?? 0) + 1);
  const seen = new Map();
  for (const target of observedTargets) seen.set(target.prefab, (seen.get(target.prefab) ?? 0) + 1);
  for (const [prefab, count] of needed.entries()) {
    if ((seen.get(prefab) ?? 0) < count) return false;
  }
  return true;
}

export function rlScenarioTimeoutSeconds(scenario) {
  if (isEvadeScenario(scenario)) return 45;
  if (scenario === 'beefalo_pair_dusk') return 260;
  if (scenario === 'beefalo_pair' || scenario === 'worm_wave' || scenario === 'clockwork_trio' || scenario === 'long_wave_gauntlet') return 240;
  if (scenario === 'hound_wave' || scenario === 'cave_spiders' || scenario === 'monkey_pack') return 200;
  return 180;
}

export async function createTrial({ runId = randomUUID(), tokenFrom }) {
  if (!/^[A-Za-z0-9_-]{1,100}$/.test(runId)) throw new Error('Use an identifier for run-id, not a path.');
  if (!tokenFrom) throw new Error('Choose an existing local storage root with --token-from; credentials are never accepted inline.');
  const sourceToken = join(resolve(tokenFrom), 'dst-dev/AgentDev/cluster_token.txt');
  const tokenInfo = await stat(sourceToken);
  if (!tokenInfo.isFile() || !tokenInfo.size) throw new Error('The selected local source has no nonempty server token.');
  const storageRoot = join(localRoot, 'combat-trials', runId);
  await mkdir(join(localRoot, 'combat-trials'), { recursive: true, mode: 0o700 });
  await mkdir(storageRoot, { mode: 0o700 }); // EEXIST deliberately refuses an existing run.
  const manifest = { kind: 'dst-combat-trial', version: 1, run_id: runId, storage_root: storageRoot,
    created_at: new Date().toISOString(), loadout: ['axe', 'armorwood'], baseline: null };
  await writeFile(join(storageRoot, 'trial-manifest.json'), JSON.stringify(manifest, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
  const { tokenPath } = await setupServer({ storageRoot });
  // setupServer creates an empty token placeholder only in this newly-created root.
  await copyFile(sourceToken, tokenPath); await chmod(tokenPath, 0o600);
  return manifest;
}

export function selectObservedTarget(observation, scenario) {
  const wanted = scenarios[scenario];
  if (!wanted) throw new Error('Unknown combat scenario.');
  const candidates = [...(observation.mobs ?? []), ...(observation.targets ?? []), ...(observation.threats ?? [])]
    .filter(target => wanted.includes(target.prefab) && target.attackable === true && target.dead !== true
      && (scenario !== 'frankenpig_house' || isFrankenPig(target))
      && (scenario !== 'werepig' || target.werepig === true)
      && target.target_id != null && Number.isFinite(target.distance) && target.distance <= 35);
  const bishopFirst = (wanted.includes('bishop') || wanted.includes('bishop_nightmare'))
    && wanted.some(prefab => prefab !== 'bishop' && prefab !== 'bishop_nightmare');
  candidates.sort((a, b) => (bishopFirst ? Number(b.prefab === 'bishop' || b.prefab === 'bishop_nightmare') - Number(a.prefab === 'bishop' || a.prefab === 'bishop_nightmare') : 0)
    || a.distance - b.distance);
  return candidates[0] ?? null;
}

export function verifyLoadout(observation, baseline, { weapon = 'axe', armor = 'armorwood' } = {}) {
  const player = observation.player;
  if (observation.lifecycle !== 'in_game' || player?.prefab !== 'wilson' || !Number.isFinite(player?.health?.current) || !(player?.health?.current > 0)) throw new Error('Trial requires the same living Wilson, not a new lobby or ghost.');
  if (player.movement_prediction !== false) throw new Error('Lag Compensation must be OFF for this trial.');
  if (!player.controls_enabled) throw new Error('Close blocking menus before the trial.');
  const equipped = observation.inventory?.equipped;
  const armorSlot = armor === 'footballhat' ? equipped?.head : equipped?.body;
  if (equipped?.hands?.prefab !== weapon || armorSlot?.prefab !== armor) {
    throw new Error(weapon === 'axe' && armor === 'armorwood'
      ? 'Observed axe and log suit must be equipped.'
      : `Observed ${weapon} and ${armor} must be equipped.`);
  }
  const weaponPct = equipped.hands.perish_percent ?? equipped.hands.percent;
  const armorPct = armorSlot.percent;
  if (![weaponPct, armorPct].every(value => Number.isFinite(value) && value > 0 && value <= 1)) throw new Error('Trial equipment durability must be observed and nonzero.');
  const expectedWeaponPct = baseline?.weapon_pct ?? baseline?.axe;
  if (baseline && (player.health.current !== baseline.health
    || Math.abs(weaponPct - expectedWeaponPct) > 0.01 || Math.abs(armorPct - baseline.armor) > 0.01)) {
    throw new Error('Restored health/equipment differs from the prepared baseline.');
  }
  if (Number.isFinite(baseline?.day) && (observation.world?.day !== baseline.day || observation.world?.phase !== baseline.phase)) throw new Error('Restored world clock differs from the prepared baseline.');
  if (Number.isFinite(baseline?.x) && Number.isFinite(baseline?.z) && Math.hypot(player.x - baseline.x, player.z - baseline.z) > 1) throw new Error('Restored survivor position differs from the prepared baseline.');
  return { health: player.health.current, axe: weaponPct, weapon, weapon_pct: weaponPct, armor: armorPct, armor_prefab: armor,
    hunger: player.hunger?.current, sanity: player.sanity?.current, day: observation.world?.day,
    phase: observation.world?.phase, x: player.x, z: player.z };
}

function combatTrace(observation) {
  const control = observation?.local_control;
  return control?.encounter?.trace ?? control?.trace ?? [];
}

export function houseTrialCommand(observation, demolished) {
  if (!demolished) {
    if (observation.inventory?.equipped?.hands?.prefab !== 'hammer') return null;
    const house = (observation.targets ?? []).find(t => t.prefab === 'pighouse' && t.action === 'HAMMER'
      && t.approach?.reachable === true && t.target_id != null);
    return house ? { name: 'dst_work', args: { target_id: String(house.target_id) } } : null;
  }
  const target = selectObservedTarget(observation, 'frankenpig_house');
  if (!target) return null;
  if (observation.inventory?.equipped?.hands?.prefab !== 'spear') {
    const spear = (observation.inventory?.items ?? []).find(item => item.prefab === 'spear' && item.item_id != null);
    return spear ? { name: 'dst_equip', args: { item_id: String(spear.item_id) } } : null;
  }
  return { name: 'dst_attack', args: { target_id: String(target.target_id) } };
}

export function scoreAttempt({ scenario, server, final, actionResults, timedOut, observedDeaths = [], pair, armor = 'armorwood', rlReceipt = null, backend = rlReceipt ? 'rl' : 'legacy' }) {
  const wanted = scenarios[scenario].length, maxHits = scenario === 'long_wave_gauntlet' ? 3 : wanted > 1 ? 2 : 1;
  const health = final?.player?.health?.current ?? null;
  const armorSlot = armor === 'footballhat' ? final?.inventory?.equipped?.head : final?.inventory?.equipped?.body;
  const craftArmorScenarios = new Set(['low_armor_craft', 'long_wave_gauntlet']);
  const anyCraftArmor = [final?.inventory?.equipped?.head, final?.inventory?.equipped?.body]
    .find(slot => slot && ['footballhat', 'armorwood', 'armorgrass', 'armormarble', 'armorruins', 'ruinshat'].includes(slot.prefab) && (slot.percent ?? 0) > 0);
  const armorIntact = craftArmorScenarios.has(scenario)
    ? Boolean((armorSlot?.prefab === armor && (armorSlot?.percent ?? 1) > 0) || anyCraftArmor)
    : Boolean(armorSlot?.prefab === armor && (armorSlot?.percent ?? 1) > 0);
  const nativeCleared = !final?.local_control?.encounter?.active && !final?.combat_rl?.active;
  if (isEvadeScenario(scenario)) {
    const evade = server?.evade;
    // P0-C: Require strictly measured pursuing_within_22 === 0 and nearest_awake >= 14u (displacement is supplementary evidence only).
    const serverEscaped = Boolean(evade && !evade.electrocuted_or_frozen
      && evade.pursuing_within_22 === 0
      && (evade.nearest_awake == null || evade.nearest_awake >= 14));
    const escaped = Boolean(server && !timedOut && !server.player_dead && health > 0 && nativeCleared && serverEscaped
      && (rlReceipt?.outcome === 'escaped'
        || rlReceipt?.handoff_reason === 'pursuit_dropped'
        || rlReceipt?.handoff_reason === 'escaped_pursuit'));
    const lowDamage = escaped && armorSlot?.prefab === armor && Number.isFinite(server.hits) && server.hits <= maxHits && server.healing === 0;
    return {
      outcome: lowDamage ? 'low_damage_win' : timedOut ? 'timeout'
        : server?.player_dead || health === 0 ? 'death' : escaped ? 'win' : server ? 'failed' : 'unscored',
      victory: escaped, hits: server?.hits ?? null, damage: server?.damage ?? null, healing: server?.healing ?? null,
      hit_budget: maxHits, server_kills: server?.kills ?? null, server_player_kills: server?.player_kills ?? null,
      client_confirmed_kills: 0, axe_offense: server?.axe_offense ?? null, ...(evade && { evade }),
      required_kills: 0, health, armor: armorSlot?.percent ?? null,
      axe: final?.inventory?.equipped?.hands?.percent ?? null, elapsed: server?.elapsed ?? null,
    };
  }
  const killed = actionResults.filter(action => action.status === 'succeeded' && action.result?.killed === true);
  // Client and server GUIDs belong to different namespaces. Independently
  // require the right client-observed species and Wilson's fixture kills.
  const rlKills = rlReceipt?.confirmed_kills ?? rlReceipt?.kills_observed ?? [];
  const receipts = [...killed.flatMap(action => action.result.confirmed_kills ?? []), ...rlKills, ...observedDeaths];
  const confirmed = new Map(receipts.filter(target => target.target_id != null && (scenario !== 'frankenpig_house' || isFrankenPig(target)))
    .map(target => [String(target.target_id), target.prefab]));
  const needed = scenarios[scenario].reduce((counts, prefab) => ({ ...counts, [prefab]: (counts[prefab] ?? 0) + 1 }), {});
  const clientKills = Object.entries(needed).reduce((count, [prefab, amount]) => count + Math.min(amount, [...confirmed.values()].filter(value => value === prefab).length), 0);
  const house = server?.house;
  const houseComplete = scenario !== 'frankenpig_house' || (house?.form === 'frankenpig' && house.released === true
    && house.hammer_hits > 0 && house.house_loot?.pigskin >= 2 && house.resident_loot?.pigskin >= 1
    && house.resident_loot?.monstermeat >= 2 && actionResults.some(a => a.status === 'succeeded' && a.result?.action === 'HAMMER' && a.result.depleted));
  const herd = isBeefaloPair(scenario) ? scoreHerdSplit(scenario, pair, server, { backend }) : null;
  const shadowRound = isSanityShadow(scenarios[scenario][0]);
  const shadow = server?.shadow;
  const clean = !shadowRound || (shadow?.initial_sanity === 0 && shadow.extra_shadows === 0);
  const regainedSanity = shadowRound && clean && shadow.insane === false && shadow.pursuing === 0
    && !server.player_dead && health > 0 && nativeCleared && server.kills < wanted;
  const clockworkRound = isClockwork(scenarios[scenario][0]);
  const clockwork = clockworkRound ? server?.clockwork : null;
  const rookKills = clockwork?.rook_kills ?? 0;
  const lootHunt = scenario === 'beefalo_meat_hunt' ? server?.loot_hunt : null;
  const requiredMeat = Math.max(1, lootHunt?.dropped?.meat ?? 4);
  const lootHuntComplete = scenario !== 'beefalo_meat_hunt'
    || ((lootHunt?.collected?.meat ?? 0) >= requiredMeat && (final?.inventory?.counts == null || (final.inventory.counts.meat ?? 0) >= requiredMeat));
  const nonLightSwap = (server?.weapon_swaps ?? []).some(s => s?.prefab && s.prefab !== 'torch' && s.prefab !== 'lantern');
  const lowDurWeaponComplete = scenario !== 'low_dur_weapon'
    || (server?.crafts == null && server?.weapon_swaps == null)
    || Object.keys(server?.crafts ?? {}).some(r => ['hambat', 'spear', 'axe', 'pickaxe'].includes(r))
    || nonLightSwap;
  const victory = Boolean(server && !timedOut && !server.player_dead && health > 0 && server.kills === wanted
    && server.player_kills + rookKills === wanted);
  const confirmedWin = victory && clean && (!herd || herd.complete) && houseComplete && lootHuntComplete && lowDurWeaponComplete && clientKills >= wanted && nativeCleared;
  const lowDamage = confirmedWin && armorIntact
    && Number.isFinite(server.hits) && server.hits <= maxHits && server.healing === 0;
  const armoredTank = confirmedWin && scenarios[scenario].includes('rook') && clockwork?.hits_on_wilson?.rook > 0
    && server.hits > maxHits && server.healing === 0;
  return { outcome: lowDamage ? 'low_damage_win' : armoredTank ? 'armored_tank_win' : timedOut ? 'timeout'
    : server?.player_dead || health === 0 ? 'death' : regainedSanity ? 'sanity_recovered'
    : (shadowRound && confirmedWin) || (clockworkRound && victory) ? 'win' : server ? 'failed' : 'unscored',
    victory, hits: server?.hits ?? null, damage: server?.damage ?? null, healing: server?.healing ?? null,
    hit_budget: maxHits, server_kills: server?.kills ?? null, server_player_kills: server?.player_kills ?? null,
    client_confirmed_kills: clientKills, axe_offense: server?.axe_offense ?? null,
    ...(herd && { herd }), ...(shadow && { shadow }), ...(clockwork && { clockwork }),
    ...(server?.crafts && { crafts: server.crafts }), ...(server?.weapon_swaps && { weapon_swaps: server.weapon_swaps }),
    ...(lootHunt && { loot_hunt: lootHunt }), required_kills: wanted, health, armor: (armorSlot ?? anyCraftArmor)?.percent ?? null,
    axe: final?.inventory?.equipped?.hands?.percent ?? null, elapsed: server?.elapsed ?? null };
}

export const passedTrial = outcome => outcome === 'low_damage_win' || outcome === 'armored_tank_win';

export function detectTrialInterruption({ state, expectedSession, action, ownerIds = [], expectedDisarmedIds = [] }) {
  const local = state?.observation?.local_control;
  if (action?.status === 'cancelled' || action?.result?.outcome === 'cancelled') return {
    kind: 'control_cancelled', source: 'action_status', action_id: action.id,
    reason: action.error ?? local?.revoked_reason ?? 'Combat action was cancelled.' };
  if (local?.revoked_status === 'cancelled' && ownerIds.includes(local.revoked_owner_id)) return {
    kind: 'control_cancelled', source: 'native_revocation', owner_id: local.revoked_owner_id,
    reason: local.revoked_reason ?? 'Native control ownership was revoked.' };
  const combatRl = state?.observation?.combat_rl;
  if (combatRl?.revoked_activation_id && ownerIds.includes(combatRl.revoked_activation_id)) return {
    kind: 'control_cancelled', source: 'combat_rl_revocation', owner_id: combatRl.revoked_activation_id,
    reason: combatRl.revoked_reason ?? 'Manual input revoked combat_rl ownership.' };
  const expectedCleanupDisarm = combatRl?.last_receipt?.outcome === 'cancelled'
    && expectedDisarmedIds.includes(combatRl.last_receipt.activation_id)
    && (combatRl.last_receipt.handoff_reason === 'disabled' || combatRl.last_receipt.handoff_reason === 'backend_legacy');
  if (combatRl?.last_receipt?.outcome === 'cancelled' && ownerIds.includes(combatRl.last_receipt.activation_id) && !expectedCleanupDisarm) return {
    kind: 'control_cancelled', source: 'combat_rl_receipt', owner_id: combatRl.last_receipt.activation_id,
    reason: combatRl.last_receipt.handoff_reason ?? 'Combat RL encounter was cancelled.' };
  if (combatRl?.active && combatRl.activation_id && !ownerIds.includes(combatRl.activation_id)) return {
    kind: 'control_replaced', source: 'combat_rl_ownership', owner_id: combatRl.activation_id,
    reason: 'Gameplay is owned by a combat_rl activation outside this trial round.' };
  const owner = local?.owner_id ?? state?.autonomy?.owner_id;
  const otherOwner = owner && !ownerIds.includes(owner);
  const otherAction = state?.active_action && !ownerIds.includes(state.active_action) && !(owner && ownerIds.includes(owner));
  const otherObjective = [state?.active_task?.id, state?.active_play?.id].find(id => id && !ownerIds.includes(id));
  if (otherOwner || otherAction || otherObjective) return { kind: 'control_replaced', source: 'client_ownership',
    reason: 'Gameplay is owned by an action or objective outside this trial round.', owner_id: owner ?? otherObjective ?? state.active_action };
  if (state?.connected === false) return { kind: 'client_disconnected', source: 'client_observation', reason: 'Client telemetry disconnected during the trial.' };
  if (expectedSession && state?.session && state.session !== expectedSession) return { kind: 'world_changed', source: 'client_observation', reason: 'Client world session changed during the trial.' };
  if (state?.lifecycle && !['in_game', 'ghost'].includes(state.lifecycle)) return {
    kind: 'unexpected_lifecycle', source: 'client_observation', reason: `Client left gameplay during the trial: ${state.lifecycle}.` };
  return null;
}

export async function runTrialSeries(trial, { scenario, attempts, continueAfterFailure = false, recovery, weapon, armor = 'armorwood', backend = 'legacy', policyPort = 8769, recording, variantIndex = 0 }) {
  if (recovery && backend !== 'legacy') throw new Error('Trial recovery modes are only supported with --backend legacy.');
  let consecutive = 0, seriesBuild = null, lastResult = null;
  for (let i = 0; i < attempts; i += 1) {
    const result = await trial.attempt(scenario, i + variantIndex, { recovery, weapon, armor, backend, policyPort, recording }); lastResult = result;
    if (seriesBuild !== result.build.sha256) { consecutive = 0; seriesBuild = result.build.sha256; }
    consecutive = result.outcome === 'low_damage_win' ? consecutive + 1 : 0;
    // A takeover/disconnect ends this authorization. Shutdown may preserve the
    // owned baseline on disk, but no live rollback or next engagement follows.
    if (result.interruption) break;
    try { await trial.restore(); }
    catch (error) { if (!trial.interruption) throw error; break; }
    if (!passedTrial(result.outcome) && !continueAfterFailure) break;
  }
  return { consecutive_low_damage_wins: consecutive, interruption: trial.interruption ?? lastResult?.interruption ?? null,
    failed: Boolean(trial.interruption) || !passedTrial(lastResult?.outcome) };
}

async function runRecoveryComparison(trial, options) {
  const modes = ['natural', 'step', 'swap'];
  const results = [];
  for (let index = 0; index < options.attempts; index++) {
    for (let offset = 0; offset < modes.length; offset++) {
      const recovery = modes[(index + offset) % modes.length];
      const variantIndex = (options.variantIndex + index) % variants.length;
      const result = await runTrialSeries(trial, { ...options, attempts: 1, recovery, variantIndex });
      results.push({ index, recovery, ...result });
      if (result.interruption) return results;
    }
  }
  return results;
}

export class CombatTrial {
  constructor({ manifest, server, client, onProgress = value => console.log(JSON.stringify(value)), checkPolicyHealth = verifyPolicyHealth }) {
    Object.assign(this, { manifest, server, client, onProgress, checkPolicyHealth }); this.callSequence = 0; this.interruption = null;
    this.tracePath = join(manifest.storage_root, 'client.jsonl');
    this.evaluatorWrites = Promise.resolve();
    server.on('trial', event => {
      this.evaluatorWrites = this.evaluatorWrites.then(() => appendFile(join(manifest.storage_root, 'evaluator.jsonl'), JSON.stringify({ at: new Date().toISOString(), event }) + '\n', { mode: 0o600 }));
    });
  }
  async recordCall(name, args, value, isError) {
    const state = name === 'dst_observe' ? value : value?.state;
    let recorded = value;
    if (state?.observation) {
      const { observation, local_control, age_ms, ...envelope } = state;
      // local_control is the bridge's second view of observation.local_control.
      const ref = state.session && Number.isSafeInteger(state.observation_seq) && state.observation_seq >= 0
        ? { session: state.session, seq: state.observation_seq }
        : { sha256: createHash('sha256').update(JSON.stringify(observation)).digest('hex') };
      const key = JSON.stringify(ref);
      envelope.observation_ref = ref;
      recorded = state === value ? envelope : { ...value, state: envelope };
      const isPoll = name === 'dst_observe' || name === 'dst_action_status';
      const poll = isPoll && !isError ? JSON.stringify([name, args, recorded]) : null;
      if (poll !== null && poll === this.lastRecordedPoll && key === this.lastObservationKey) return;
      this.lastRecordedPoll = poll;
      if (key !== this.lastObservationKey) {
        envelope.observation = observation;
        this.lastObservationKey = key;
      }
      envelope.age_ms = age_ms;
    } else {
      this.lastRecordedPoll = null;
    }
    await appendFile(this.tracePath, JSON.stringify({ at: new Date().toISOString(), seq: ++this.callSequence,
      name, args, value: recorded, isError }) + '\n', { mode: 0o600 });
  }
  async call(name, args = {}) {
    let response;
    try { response = await this.client.callTool({ name, arguments: args }, undefined, { timeout: 45_000 }); }
    catch (error) { const failure = new Error(`${name} transport failed: ${error.message}`, { cause: error }); failure.code = 'mcp_transport_error'; throw failure; }
    const value = response.structuredContent;
    await this.recordCall(name, args, value, response.isError);
    const status = name === 'dst_action_status' ? value?.action?.status : name === 'dst_task_status' ? value?.task?.status : null;
    if (value?.error || response.isError && !terminal.has(status)) {
      const error = new Error(`${name}: ${value?.error ?? JSON.stringify(value)}`);
      if (nativeControlBusy.has(value?.error)) error.code = 'native_control_busy';
      throw error;
    }
    if (!value) throw new Error(`${name} returned no structured content.`);
    return value;
  }
  async observe() { return this.call('dst_observe'); }
  interrupt(value) {
    if (value && !this.interruption) this.interruption = { ...value, stop_batch: true, restore_allowed: false };
    return this.interruption;
  }
  requireUninterrupted() {
    if (this.interruption) throw new Error(`Trial was interrupted (${this.interruption.kind}); a new explicit run is required.`);
    if (this.server.stopping || this.server.exited) throw new Error('Owned trial server is stopping or stopped.');
  }
  async action(name, args, timeoutMs = 60_000) {
    this.requireUninterrupted();
    const started = await this.call(name, args), id = started.id;
    if (!id) throw new Error(`${name} did not return an action identity.`);
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      this.requireUninterrupted();
      const result = await this.call('dst_action_status', { id, wait_ms: 1000 });
      if (terminal.has(result.action?.status)) {
        if (result.action.status !== 'succeeded') throw new Error(`${name}: ${result.action.error ?? result.action.status}`);
        return result;
      }
    }
    throw new Error(`${name} did not complete within its trial preparation budget.`);
  }
  async ensureJoined({ fresh = false, previousSession } = {}) {
    const deadline = Date.now() + 120_000;
    let announced = '';
    while (Date.now() < deadline) {
      this.requireUninterrupted();
      const state = await this.observe();
      if (!state.connected) { await sleep(500); continue; }
      if (state.lifecycle === 'frontend') {
        await this.action('dst_join', { host: '127.0.0.1', port: 10999 }, 90_000); continue;
      }
      if (state.lifecycle === 'character_select') {
        if (!fresh) throw new Error('Checkpoint restoration reached character selection; refusing to replace the saved survivor.');
        await this.action('dst_select_character', { character: 'wilson' }); fresh = false; continue;
      }
      if (state.lifecycle === 'in_game' && state.observation.player?.controls_enabled && (!previousSession || state.session !== previousSession)) {
        if (!state.observation.player.spawn_protected) return state;
        await sleep(250);
        continue;
      }
      if (state.lifecycle === 'ghost' && !previousSession) throw new Error('Existing trial survivor is a ghost; explicit baseline restoration is required.');
      if (announced !== state.lifecycle) {
        announced = state.lifecycle; this.onProgress({ stage: 'waiting_for_client', lifecycle: announced, message: 'Keep the authenticated client available; dismiss a disconnect dialog through the normal UI if needed.' });
      }
      await sleep(500);
    }
    throw new Error('Client did not reach restored living gameplay within 120 seconds.');
  }
  async prepare({ arena = false } = {}) {
    this.requireUninterrupted();
    let state = await this.ensureJoined({ fresh: !this.manifest.baseline });
    if (state.observation?.combat_rl?.active || state.observation?.combat_rl?.ambush_armed) {
      await this.call('dst_combat_mode', { active: false, combat_backend: 'legacy', ambush_armed: false });
    }
    if (state.active_action || state.active_task || state.active_play || state.observation?.combat_rl?.active) await this.action('dst_stop', {});
    if (!this.manifest.baseline) {
      if (arena) {
        const placement = await this.server.request({ op: 'trial_place_arena', run_id: this.manifest.run_id });
        const atPlacement = player => Math.hypot(player.x - placement.x, player.z - placement.z) <= 0.5;
        const deadline = Date.now() + 5000;
        do {
          state = await this.observe();
          if (atPlacement(state.observation?.player ?? {})) break;
          await sleep(150);
        } while (Date.now() < deadline);
        if (!atPlacement(state.observation?.player ?? {})) throw new Error('Staged arena position was not observed in the Steam client.');
        this.onProgress({ stage: 'arena_ready', world_id: placement.world_id, x: placement.x, z: placement.z });
      }
      await this.server.request({ op: 'trial_prepare', run_id: this.manifest.run_id });
      await sleep(700); state = await this.observe();
      const player = verifyLoadout(state.observation);
      const saved = await this.server.request({ op: 'checkpoint' });
      const current = saved.snapshots.find(snapshot => snapshot.is_current);
      if (!current) throw new Error('Native save completed without a current snapshot.');
      this.manifest.baseline = { world_id: saved.world_id, snapshot_id: current.snapshot_id, player };
      this.manifest.baseline.saved_state = await captureTrialBaseline(this.manifest);
      await writeFile(join(this.manifest.storage_root, 'trial-manifest.json'), JSON.stringify(this.manifest, null, 2) + '\n', { mode: 0o600 });
    } else {
      if (arena) throw new Error('Arena placement requires a newly manifested trial without a prepared checkpoint.');
      verifyLoadout(state.observation, this.manifest.baseline.player);
      await this.server.request({ op: 'trial_resume', run_id: this.manifest.run_id });
      const available = await this.server.request({ op: 'snapshots' });
      const current = available.snapshots.find(snapshot => snapshot.is_current);
      if (available.world_id !== this.manifest.baseline.world_id || !current) throw new Error('Prepared native world identity changed.');
      // Startup verified the complete on-disk baseline before launching. Native
      // loading may assign a new current ID; bind that ID only after restore proof.
      this.manifest.baseline.snapshot_id = current.snapshot_id;
      await writeFile(join(this.manifest.storage_root, 'trial-manifest.json'), JSON.stringify(this.manifest, null, 2) + '\n', { mode: 0o600 });
    }
    this.onProgress({ stage: 'baseline_ready', run_id: this.manifest.run_id, snapshot_id: this.manifest.baseline.snapshot_id });
  }
  async restore() {
    this.requireUninterrupted();
    let state;
    try { state = await this.observe(); }
    catch (error) {
      if (error.code === 'mcp_transport_error') this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
      throw error;
    }
    this.interrupt(detectTrialInterruption({ state, expectedSession: this.roundSession, ownerIds: this.roundOwnerIds ?? [], expectedDisarmedIds: this.roundDisarmedRlIds ?? [] }));
    this.requireUninterrupted();
    const isNeuralRound = this.roundBackend === 'rl' || this.roundBackend === 'lua';
    // P0-D: Fail closed if RL telemetry is missing before rollback.
    if (isNeuralRound && state.observation?.combat_rl == null) {
      throw new Error('Combat RL telemetry is missing before restore; refusing live rollback.');
    }
    const hadCombatRl = Boolean(state.observation.combat_rl?.active || state.observation.combat_rl?.ambush_armed || state.observation.combat_rl?.backend === 'rl' || state.observation.combat_rl?.backend === 'lua');
    if (hadCombatRl) {
      const ownedActId = state.observation.combat_rl?.activation_id;
      const scopedActId = ownedActId && (this.roundOwnerIds ?? []).includes(ownedActId)
        ? ownedActId : this.roundRlActivationId ?? undefined;
      if (scopedActId) {
        this.roundDisarmedRlIds ??= [];
        if (!this.roundDisarmedRlIds.includes(scopedActId)) this.roundDisarmedRlIds.push(scopedActId);
      }
      await this.call('dst_combat_mode', {
        active: false, combat_backend: 'legacy', ambush_armed: false,
        ...(scopedActId ? { expected_activation_id: scopedActId } : {}),
        ...(this.roundSession ? { expected_session: this.roundSession } : {}),
      });
    }
    if (state.active_action || state.active_task || state.active_play || state.observation.local_control?.encounter?.active) {
      await this.action('dst_stop', {});
    }
    if (hadCombatRl || state.observation.local_control?.encounter?.active) {
      const clearDeadline = Date.now() + 5_000;
      do {
        state = await this.observe();
        this.interrupt(detectTrialInterruption({ state, expectedSession: this.roundSession, ownerIds: this.roundOwnerIds ?? [], expectedDisarmedIds: this.roundDisarmedRlIds ?? [] }));
        this.requireUninterrupted();
        if (isNeuralRound && state.observation?.combat_rl == null) {
          throw new Error('Combat RL telemetry disappeared during restore disarm; refusing live rollback.');
        }
        const rlClear = isNeuralRound
          ? state.observation?.combat_rl?.active === false
          : state.observation?.combat_rl?.active !== true;
        if (state.connected && rlClear && !state.observation.local_control?.encounter?.active) break;
        await sleep(100);
      } while (Date.now() < clearDeadline);
      const rlStillActiveOrMissing = isNeuralRound
        ? state.observation?.combat_rl?.active !== false
        : state.observation?.combat_rl?.active === true;
      if (!state.connected || rlStillActiveOrMissing || state.observation.local_control?.encounter?.active) {
        throw new Error('Combat controller remained active after disarm; refusing live rollback.');
      }
    }
    if (isNeuralRound && state.observation?.combat_rl?.active !== false) {
      throw new Error('Combat RL active state was not confirmed false before restore; refusing live rollback.');
    }
    const available = await this.server.request({ op: 'snapshots' });
    const current = available.snapshots.find(snapshot => snapshot.is_current);
    const baseline = this.manifest.baseline;
    if (available.world_id !== baseline.world_id || current?.snapshot_id !== baseline.snapshot_id) throw new Error('Trial checkpoint drifted; refusing an implicit rollback to a different save.');
    await this.server.request({ op: 'rollback', world_id: baseline.world_id, snapshot_id: baseline.snapshot_id });
    const restored = await this.ensureJoined({ previousSession: state.session });
    verifyLoadout(restored.observation, baseline.player);
    await this.server.request({ op: 'trial_resume', run_id: this.manifest.run_id });
    const reloaded = await this.server.request({ op: 'snapshots' });
    const latest = reloaded.snapshots.find(snapshot => snapshot.is_current);
    if (reloaded.world_id !== baseline.world_id || !latest) throw new Error('Restored native world identity changed.');
    this.manifest.baseline.snapshot_id = latest.snapshot_id;
    await writeFile(join(this.manifest.storage_root, 'trial-manifest.json'), JSON.stringify(this.manifest, null, 2) + '\n', { mode: 0o600 });
    this.onProgress({ stage: 'baseline_restored', snapshot_id: latest.snapshot_id });
  }
  async passage(scenario, { distance, bearing }) {
    this.requireUninterrupted();
    const before = await this.observe();
    const { x, z, health } = verifyLoadout(before.observation, this.manifest.baseline.player);
    await verifyRuntimeBuild(before);
    const radians = bearing * Math.PI / 180;
    const waypoint = { x: x + distance * Math.cos(radians), z: z + distance * Math.sin(radians) };
    const roundId = randomUUID(), build = await buildIdentity();
    const roundDir = join(this.manifest.storage_root, 'attempts', roundId);
    await mkdir(roundDir, { recursive: true, mode: 0o700 });
    const status = async () => this.call('dst_record_status').catch(error => ({ error: error.message }));
    const start = { round_id: roundId, scenario, waypoint, origin: { x, z }, bearing, distance, build,
      adapter: before.observation.adapter.version, lag_compensation_off: true, snapshot_id: this.manifest.baseline.snapshot_id,
      recording_start: await status(), started_at: new Date().toISOString() };
    await writeFile(join(roundDir, 'started.json'), JSON.stringify(start, null, 2) + '\n', { flag: 'wx' });
    this.onProgress({ stage: 'round_start', round_id: roundId, scenario, waypoint });
    const evaluate = op => this.server.request({ op, run_id: this.manifest.run_id, round_id: roundId });
    const ownerIds = [];
    this.roundSession = before.session;
    this.roundOwnerIds = ownerIds;
    let state = before, task, dispatched, elapsed, evaluator, failure, fixtureReady = false;
    try {
      if (!start.recording_start.outputActive || start.recording_start.outputPaused) throw new Error('Start an active DST OBS recording before the passage trial.');
      await this.server.request({ op: 'trial_passage_kit', run_id: this.manifest.run_id, scenario });
      const nightmare = scenario.startsWith('nightmare_');
      const matchesKit = ({ world, inventory }) => {
        const counts = inventory?.counts, hand = inventory?.equipped?.hands;
        return counts?.torch === 1 && counts.twigs === 2 && counts.cutgrass === 2 && counts.carrot === 7
          && (!nightmare || world?.phase === 'night' && hand?.prefab === 'lantern' && hand.percent > 0 && !counts.axe);
      };
      const readyDeadline = Date.now() + 5000;
      do {
        state = await this.observe();
        this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds }));
        this.requireUninterrupted();
        if (matchesKit(state.observation)) break;
        await sleep(100);
      } while (Date.now() < readyDeadline);
      if (!matchesKit(state.observation)) throw new Error('Passage supplies and hand slot did not replicate before spawning.');
      // Fixture receipts are solely for evaluation. Wilson receives a travel goal
      // derived from his visible starting position and the requested heading.
      await this.server.request({ op: 'trial_spawn', run_id: this.manifest.run_id, round_id: roundId, scenario, distance, bearing });
      fixtureReady = true;
      const stance = { nightmare_safe: 'safe', nightmare_ignore: 'ignore' }[scenario];
      const mobPolicy = stance ? { mob_policy: { prefabs: { terrorbeak: stance } } } : {};
      dispatched = Date.now();
      task = await this.call('dst_task_start', { goal: { type: 'travel', waypoints: [waypoint] }, timeout_seconds: 30, ...mobPolicy });
      ownerIds.push(task.id);
      while (Date.now() - dispatched < 35_000) {
        const response = await this.call('dst_task_status', { id: task.id, wait_ms: 100 });
        state = response.state;
        task = response.task;
        const child = typeof task.child_action === 'string' ? task.child_action : task.child_action?.id;
        if (child && !ownerIds.includes(child)) ownerIds.push(child);
        this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds,
          action: task.status === 'cancelled' ? { ...task, error: task.reason } : null }));
        if (this.interruption || terminal.has(task.status) || state.lifecycle === 'ghost') break;
        await sleep(100);
      }
      elapsed = Date.now() - dispatched;
      failure = this.interruption?.reason ?? (task.status !== 'succeeded' ? task.reason ?? 'Waypoint deadline reached.' : null);
    } catch (error) {
      failure = error.message;
      if (error.code === 'mcp_transport_error') this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: failure });
    }
    if (fixtureReady && !this.server.stopping && !this.server.exited) {
      try { evaluator = await evaluate('trial_score'); }
      catch (error) { failure = [failure, error.message].filter(Boolean).join(' '); }
    }
    const player = state.observation?.player;
    const landing = player && { x: player.x, z: player.z };
    const remaining = landing && Math.hypot(landing.x - waypoint.x, landing.z - waypoint.z);
    const arrived = task?.status === 'succeeded' && remaining <= 1.1 && state.lifecycle === 'in_game';
    const result = { ...start, finished_at: new Date().toISOString(), recording_end: await status(),
      outcome: this.interruption ? 'interrupted' : (arrived && evaluator && !failure) ? 'arrived' : 'failed', failure,
      task, landing, remaining, time_to_waypoint_ms: arrived ? elapsed : null, fixture_ready: fixtureReady,
      health_before: health, health_after: player?.health?.current, evaluator, interrupted: this.interruption };
    await this.evaluatorWrites;
    await writeFile(join(roundDir, 'result.json'), JSON.stringify(result, null, 2) + '\n', { flag: 'wx' });
    await appendFile(join(this.manifest.storage_root, 'results.jsonl'), JSON.stringify(result) + '\n');
    this.onProgress({ stage: 'round_result', round_id: roundId, scenario, outcome: result.outcome, remaining, failure });
    if (fixtureReady && !this.server.stopping && !this.server.exited) {
      await evaluate('trial_end');
      if (!this.interruption) {
        const latest = await this.observe();
        this.interrupt(detectTrialInterruption({ state: latest, expectedSession: before.session, ownerIds }));
        if (!this.interruption) {
          const saved = await this.server.request({ op: 'checkpoint' });
          await writeFile(join(roundDir, 'terminal-checkpoint.json'), JSON.stringify(saved, null, 2) + '\n', { flag: 'wx' });
        }
      }
    }
    return result;
  }
  async attempt(scenario, index, { timeoutMs = isBeefaloPair(scenario) ? 300_000 : isEvadeScenario(scenario) ? 60_000 : Math.max(180_000, rlScenarioTimeoutSeconds(scenario) * 1000), recovery, weapon = 'axe', armor = 'armorwood', backend = 'legacy', policyPort = 8769, recording } = {}) {
    this.requireUninterrupted();
    if (!Object.hasOwn(scenarios, scenario)) throw new Error('Unknown combat scenario.');
    if (!['legacy', 'rl', 'lua'].includes(backend)) throw new Error('Combat backend must be legacy, rl, or lua.');
    const isNeural = backend === 'rl' || backend === 'lua';
    if (recovery && isNeural) throw new Error('Trial recovery modes are only supported with --backend legacy.');
    if (!trialWeapons.includes(weapon)) throw new Error('Trial weapon must be axe, spear, or hambat.');
    if (!trialArmors.includes(armor)) throw new Error('Trial armor must be armorwood or footballhat.');
    const initial = await this.observe();
    const initialSession = initial.session;
    verifyLoadout(initial.observation, this.manifest.baseline.player);
    await verifyRuntimeBuild(initial);
    // P0-D: Pre-spawn ownership check so an existing foreign action/controller never races a trial spawn.
    this.interrupt(detectTrialInterruption({ state: initial, expectedSession: initialSession, ownerIds: [] }));
    this.requireUninterrupted();
    if (initial.observation?.combat_rl?.active || initial.observation?.local_control?.encounter?.active) {
      throw new Error('Another combat controller is already active before spawning the trial fixture.');
    }
    let before = initial;
    let policyHealth = null;
    let neuralHz = 10;
    if (backend === 'rl') {
      policyHealth = await this.checkPolicyHealth(policyPort);
    } else if (backend === 'lua') {
      if (before.observation?.combat_rl?.lua?.ready !== true) {
        await this.call('dst_combat_mode', {
          active: false, combat_backend: 'lua', ambush_armed: false, expected_session: initialSession,
        });
        const warmDeadline = Date.now() + 5_000;
        do {
          before = await this.observe();
          this.interrupt(detectTrialInterruption({ state: before, expectedSession: initialSession, ownerIds: [] }));
          this.requireUninterrupted();
          if (before.observation?.combat_rl?.lua?.ready === true || before.observation?.combat_rl?.lua?.error) break;
          await sleep(100);
        } while (Date.now() < warmDeadline);
      }
      // P1-5 (#289): Re-verify immutable initial session, ownership, loadout, and absence of foreign controller right before trial_spawn.
      this.interrupt(detectTrialInterruption({ state: before, expectedSession: initialSession, ownerIds: [] }));
      this.requireUninterrupted();
      verifyLoadout(before.observation, this.manifest.baseline.player);
      if (before.observation?.combat_rl?.active || before.observation?.local_control?.encounter?.active) {
        throw new Error('Another combat controller became active before spawning the trial fixture.');
      }
      policyHealth = await verifyLuaPolicy(before.observation?.combat_rl?.lua, { requirePinnedWeights: true });
      neuralHz = policyHealth.policy_hz ?? 15;
    }
    const rlTimeoutSeconds = rlScenarioTimeoutSeconds(scenario);
    const variant = variants[index % variants.length], roundId = randomUUID();
    const roundDir = join(this.manifest.storage_root, 'attempts', roundId);
    await mkdir(roundDir, { recursive: true, mode: 0o700 });
    const build = await buildIdentity();
    const recordingStatus = () => recording ? this.call('dst_record_status').catch(error => ({ error: error.message })) : null;
    const recordingStart = await recordingStatus();
    const started = Date.now(), actions = [], ownerIds = []; let state = before, action = null, timedOut = false, failure = null, fixtureReady = false, rlReceipt = null, rlActivationId = null, rlBackendPrepared = false;
    const originalSeq = Math.max(0, ...combatTrace(before.observation).map(row => row.seq));
    const pair = isBeefaloPair(scenario) ? new ObservedBeefaloPair(originalSeq) : null;
    const visibleDeaths = new Map();
    const prefabs = scenarios[scenario];
    const shadowOrClockwork = isSanityShadow(prefabs[0]) || isClockwork(prefabs[0]);
    const priorCorpses = new Set((before.observation.mobs ?? []).filter(m => m.dead).map(m => String(m.target_id)));
    let houseFinishedAt, missingSince;
    const disarmedRlIds = [];
    this.roundSession = initialSession; this.roundOwnerIds = ownerIds; this.roundBackend = backend; this.roundRlActivationId = null; this.roundDisarmedRlIds = disarmedRlIds;
    this.onProgress({ stage: 'round_start', round_id: roundId, scenario, variant, backend, weapon, armor });
    await writeFile(join(roundDir, 'started.json'), JSON.stringify({ round_id: roundId, scenario, variant, recovery, weapon, armor, backend, policy_port: backend === 'rl' ? policyPort : null, policy_health: policyHealth, recording_start: recordingStart, started_at: new Date(started).toISOString(), build, adapter: before.observation.adapter?.version, baseline: this.manifest.baseline }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    // Returned fixture identities and evaluator state never choose the actor's target.
    try {
      if (recording && (!recordingStart.outputActive || recordingStart.outputPaused)) throw new Error('Start an active DST OBS recording before the combat trial.');
      if (backend === 'lua') {
        // #295 P1 #3: Perform one fresh observe() right before trial_spawn after async policy/build/recording prep.
        const preSpawn = await this.observe();
        this.interrupt(detectTrialInterruption({ state: preSpawn, expectedSession: initialSession, ownerIds: [] }));
        this.requireUninterrupted();
        verifyLoadout(preSpawn.observation, this.manifest.baseline.player);
        if (preSpawn.observation?.combat_rl?.active || preSpawn.observation?.local_control?.encounter?.active) {
          throw new Error('Another combat controller became active right before spawning the trial fixture.');
        }
        state = preSpawn;
      }
      await this.server.request({ op: 'trial_spawn', run_id: this.manifest.run_id, round_id: roundId, scenario, ...variant,
        ...(recovery ? { comparison_weapon: weapon } : weapon !== 'axe' ? { weapon } : {}),
        ...(armor !== 'armorwood' ? { armor } : {}) });
      fixtureReady = true;
      let lastPhase = '';
      while (Date.now() - started < timeoutMs) {
        if (this.server.stopping || this.server.exited) this.interrupt({ kind: 'server_shutdown', source: 'server_lifecycle', reason: 'Owned trial server is stopping or stopped.' });
        if (this.interruption) break;
        const result = action ? await this.call('dst_action_status', { id: action.id }) : null;
        state = result?.state ?? await this.observe();
        this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds }));
        if (this.interruption || state.lifecycle === 'ghost' || state.observation.player?.health?.current <= 0) {
          if (terminal.has(result?.action?.status)) { actions.push(result.action); action = null; }
          break;
        }
        if (!state.connected || state.lifecycle !== 'in_game') throw new Error('Usable client telemetry was lost during the scored trial.');
        if (state.observation.player?.movement_prediction !== false) throw Error('Lag Compensation changed during the trial.');
        if (isNeural) {
          if (pair) pair.observe(state.observation, combatTrace(state.observation));
          const crl = state.observation.combat_rl;
          for (const mob of state.observation.mobs ?? []) {
            if (mob.dead && mob.target_id != null && prefabs.includes(mob.prefab) && !priorCorpses.has(String(mob.target_id))
              && (scenario !== 'frankenpig_house' || isFrankenPig(mob))) {
              visibleDeaths.set(String(mob.target_id), { target_id: mob.target_id, prefab: mob.prefab, ...(mob.frankenpig ? { frankenpig: true } : {}) });
            }
          }
          if (action) {
            if (terminal.has(result?.action?.status)) {
              actions.push(result.action);
              action = null;
              if (result.action.result?.action === 'HAMMER' && result.action.result.depleted) houseFinishedAt = Date.now();
              this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds, action: result.action }));
              if (this.interruption) break;
              if (result.action.status !== 'succeeded') {
                failure = result.action.error ?? result.action.status;
                break;
              }
            }
            await sleep(100);
            continue;
          }
          if (rlActivationId) {
            const receipt = crl?.last_receipt;
            if (receipt && receipt.activation_id === rlActivationId) {
              rlReceipt = receipt;
              if (receipt.outcome === 'cancelled') {
                this.interrupt({
                  kind: 'control_cancelled',
                  source: 'combat_rl_receipt',
                  owner_id: rlActivationId,
                  reason: receipt.handoff_reason ?? 'Combat RL encounter was cancelled.',
                });
                break;
              }
              const rlKills = receipt.confirmed_kills ?? receipt.kills_observed ?? [];
              for (const k of rlKills) {
                if (k?.target_id != null) visibleDeaths.set(String(k.target_id), k);
              }
              if (pair && rlKills.length) pair.receive({ result: { confirmed_kills: rlKills } });
              if (pair && pair.ids.length === 2 && (receipt.outcome === 'cleared' || receipt.outcome === 'targets_lost')) {
                if (pair.dead.size === 1) {
                  // First beefalo killed after herd split (>30u from partner): reacquire the second beefalo along Wilson's trail and re-arm combat_rl!
                  rlActivationId = null;
                  await sleep(100);
                  continue;
                }
                if (pair.dead.size === 0) {
                  failure = 'Combat RL cleared before any beefalo kill was confirmed.';
                  break;
                }
              }
              break;
            }
            const phase = crl?.active ? `combat_rl:${crl.mode ?? 'active'}` : 'combat_rl:pending';
            if (phase !== lastPhase) { this.onProgress({ stage: 'combat', round_id: roundId, phase, health: state.observation.player.health.current }); lastPhase = phase; }
          } else if (scenario === 'frankenpig_house') {
            if (!rlBackendPrepared) {
              this.requireUninterrupted();
              await this.call('dst_combat_mode', {
                active: false, combat_backend: backend, ambush_armed: false,
                ...(backend === 'rl' ? { port: policyPort } : {}), hz: neuralHz, expected_session: before.session,
              });
              rlBackendPrepared = true;
              await sleep(100);
              continue;
            }
            if (state.observation.combat_rl?.backend !== backend) {
              if (Date.now() - started > 5_000) throw new Error(`Combat RL backend did not switch to ${backend} before hammering frankenpig_house.`);
              await sleep(100);
              continue;
            }
            const control = state.observation.local_control;
            if (state.active_action || state.autonomy?.owner_id || control?.owner_id || control?.paused
              || (houseFinishedAt && Date.now() - houseFinishedAt < 500)) { await sleep(100); continue; }
            const next = houseTrialCommand(state.observation, Boolean(houseFinishedAt));
            if (next?.name === 'dst_attack') {
              this.requireUninterrupted();
              const armed = await this.call('dst_combat_mode', {
                active: true, mode: 'engage_target', target_ids: [String(next.args.target_id)],
                allow_heal: false, allow_craft: true, allow_panflute: true, preserve_backpack: false, ambush_armed: false,
                timeout_seconds: rlTimeoutSeconds, combat_backend: backend,
                ...(backend === 'rl' ? { port: policyPort } : {}), hz: neuralHz, expected_session: before.session,
              });
              rlActivationId = armed.activation_id;
              this.roundRlActivationId = rlActivationId;
              if (rlActivationId) ownerIds.push(rlActivationId);
            } else if (next) {
              this.requireUninterrupted();
              try {
                action = await this.call(next.name, next.args);
                ownerIds.push(action.owner_id ?? action.id);
              } catch (error) {
                if (!houseFinishedAt || error.code !== 'native_control_busy') throw error;
              }
            } else if (Date.now() - (houseFinishedAt ?? started) > 10_000) {
              throw new Error(houseFinishedAt ? 'Released event resident was not available to the client.' : 'No reachable house and equipped hammer became visible.');
            }
          } else {
            const firstEngagement = !rlReceipt;
            if (firstEngagement) {
              const eqHands = state.observation.inventory?.equipped?.hands;
              const eqBody = state.observation.inventory?.equipped?.body;
              const eqHead = state.observation.inventory?.equipped?.head;
              const eqArmor = armor === 'footballhat' ? eqHead : eqBody;
              const expectedWeapon = scenario === 'low_dur_weapon' ? 'pickaxe' : weapon;
              const weaponOk = eqHands?.prefab === expectedWeapon
                && (scenario !== 'low_dur_weapon' || (eqHands?.percent ?? 1) <= 0.20);
              const armorOk = eqArmor?.prefab === armor
                && (scenario !== 'low_armor_craft' || (eqArmor?.percent ?? 1) <= 0.16)
                && (scenario !== 'long_wave_gauntlet' || (eqArmor?.percent ?? 1) <= 0.45);
              if (!weaponOk || !armorOk) {
                if (Date.now() - started > 5000) throw new Error(`Requested trial loadout (${expectedWeapon}/${armor}) did not replicate.`);
                await sleep(100); continue;
              }
            }
            const seenTargetMap = new Map();
            for (const t of [...(state.observation.mobs ?? []), ...(state.observation.targets ?? [])]) {
              if (!prefabs.includes(t.prefab) || t.dead === true || t.target_id == null) continue;
              const tid = String(t.target_id);
              if (priorCorpses.has(tid) || pair?.dead.has(tid)) continue;
              if (pair && pair.ids.length === 2 && !pair.ids.includes(tid)) continue;
              if (scenario === 'werepig' && t.werepig !== true) continue;
              if (!Number.isFinite(t.distance) || t.distance > 32) continue;
              if (!seenTargetMap.has(tid)) seenTargetMap.set(tid, t);
            }
            const observedTargets = [...seenTargetMap.values()].sort((a, b) => a.distance - b.distance);
            if (pair && !firstEngagement) {
              if (pair.dead.size === 2) break;
              if (pair.dead.size !== 1) {
                failure = 'Beefalo pair reacquisition requires exactly one confirmed kill.';
                break;
              }
              if (state.active_action || state.autonomy?.owner_id || state.observation.local_control?.owner_id) {
                await sleep(100); continue;
              }
              const remainingTarget = observedTargets[0] ?? null;
              const night = state.observation.world?.phase === 'night';
              const handsPrefab = state.observation.inventory?.equipped?.hands?.prefab;
              const litReady = Boolean(remainingTarget && (!night || workspaceLit(state.observation, remainingTarget)));
              if (!litReady || handsPrefab !== weapon) {
                if (litReady && handsPrefab !== weapon && weapon !== 'axe') {
                  const carryWeapon = (state.observation.inventory?.items ?? []).find(i => i.prefab === weapon && i.item_id != null);
                  if (!carryWeapon) throw new Error(`No usable ${weapon} remains for the next beefalo.`);
                  this.requireUninterrupted();
                  action = await this.call('dst_equip', { item_id: String(carryWeapon.item_id) });
                  ownerIds.push(action.owner_id ?? action.id);
                } else {
                  const next = pair.next(state.observation, { maxDistance: 32 });
                  if (next && next.name !== 'dst_attack') {
                    this.requireUninterrupted();
                    action = await this.call(next.name, next.args);
                    ownerIds.push(action.owner_id ?? action.id);
                  } else if (!next && !remainingTarget) {
                    throw new Error('The remaining beefalo could not be reacquired within 32u.');
                  }
                }
                await sleep(100); continue;
              }
            } else if (firstEngagement) {
              // P1-5: Require the FULL expected species multiset (never arm on partial spawns after a short fallback!).
              const waitLimitMs = pair ? 10_000 : 8_000;
              if (!hasExpectedSpeciesMultiset(observedTargets, prefabs) || (pair && pair.ids.length < 2)) {
                if (Date.now() - started > waitLimitMs) {
                  throw new Error(pair
                    ? 'Both initial beefalo must become visible to Wilson.'
                    : `Spawned fixture species multiset did not fully replicate for combat_rl (${observedTargets.map(t => t.prefab).join(',') || 'none'}).`);
                }
                await sleep(100); continue;
              }
            }
            const targetIds = observedTargets.map(t => String(t.target_id)).slice(0, 16);
            // Fixed-spawn non-wave multi-target fixtures and neutral/daytime-deaggro species arm engage_target with
            // explicit target_ids so kiting a pair/trio out past scan range never hands off early as hostiles_cleared.
            const explicitTargetScenarios = new Set([
              'spiders', 'spider_warrior', 'cave_spiders', 'bunnyman_pair', 'bee_group',
              'clockwork_pair', 'clockwork_trio', 'knight_pair', 'knight_trio',
              'bishop_pair', 'bishop_trio', 'rook_pair', 'rook_trio',
              'shadow_pair', 'shadow_trio', 'crawlinghorror_pair', 'crawlinghorror_trio',
              'terrorbeak_pair', 'terrorbeak_trio', 'monkey_pack', 'long_wave_gauntlet',
            ]);
            const needsExplicitTargets = targetIds.length === 1
              || isBeefaloPair(scenario)
              || explicitTargetScenarios.has(scenario)
              || observedTargets.some(t => t.hostile !== true);
            const rlMode = needsExplicitTargets ? 'engage_target' : 'clear_hostiles';
            const rlGoalBase = {
              allow_heal: false, allow_craft: true, allow_panflute: true, preserve_backpack: false, ambush_armed: false,
              loot_mode: scenario === 'beefalo_meat_hunt' ? 'urgent_only' : 'none',
              ...(scenario === 'beefalo_meat_hunt' ? { want_loot_urgent: ['meat', 'pigskin'] } : {}),
              timeout_seconds: rlTimeoutSeconds, combat_backend: backend,
              ...(backend === 'rl' ? { port: policyPort } : {}), hz: neuralHz, expected_session: before.session,
            };
            const modeArgs = isEvadeScenario(scenario)
              ? { active: true, mode: 'evade_and_escape', flee_bearing: (variant.bearing + 180) % 360, ...rlGoalBase }
              : rlMode === 'clear_hostiles'
                ? { active: true, mode: 'clear_hostiles', ...rlGoalBase }
                : { active: true, mode: 'engage_target', target_ids: targetIds, ...rlGoalBase };
            const armed = await this.call('dst_combat_mode', modeArgs);
            rlActivationId = armed.activation_id;
            this.roundRlActivationId = rlActivationId;
            if (rlActivationId) ownerIds.push(rlActivationId);
          }
          await sleep(100);
          continue;
        }
        if (pair) pair.observe(state.observation, combatTrace(state.observation));
        if (scenario === 'frankenpig_house' || shadowOrClockwork) {
          for (const row of combatTrace(state.observation)) {
            if (row.seq > originalSeq && row.event === 'death_observed' && row.target_id != null
              && (scenario === 'frankenpig_house' ? isFrankenPig(row) : prefabs.includes(row.prefab)))
              visibleDeaths.set(String(row.target_id), row);
          }
          if (isClockwork(prefabs[0])) {
            for (const mob of state.observation.mobs ?? []) {
              if (mob.dead && mob.target_id != null && prefabs.includes(mob.prefab) && !priorCorpses.has(String(mob.target_id)))
                visibleDeaths.set(String(mob.target_id), { target_id: mob.target_id, prefab: mob.prefab });
            }
          }
        }
        if (action) {
          if (terminal.has(result.action?.status)) {
            actions.push(result.action); action = null;
            if (result.action.result?.action === 'HAMMER' && result.action.result.depleted) houseFinishedAt = Date.now();
            this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds, action: result.action }));
            const pairKill = pair?.receive(result.action);
            if (pair && result.action.result?.outcome === 'disengaged' && !pairKill) {
              failure = 'Native encounter disengaged without a confirmed beefalo kill.';
              break;
            }
            // The lone pursuer can be the second animal. Killing it legitimately
            // ends the first ATTACK as disengaged from its still-living recipient.
            if (result.action.status !== 'succeeded' && !(pairKill && result.action.result?.outcome === 'disengaged' && result.action.status === 'failed')) {
              failure = result.action.error ?? result.action.status; break;
            }
            // The native owner can outlive the action receipt. Observe its
            // release before dispatching the next group or house action.
            if (pair || scenario === 'frankenpig_house' || shadowOrClockwork) { await sleep(100); continue; }
          }
        }
        const encounter = state.observation.local_control?.encounter;
        const phase = encounter?.phase ?? state.observation.active_command?.combat?.phase ?? 'idle';
        if (phase !== lastPhase) { this.onProgress({ stage: 'combat', round_id: roundId, phase, health: state.observation.player.health.current }); lastPhase = phase; }
        if (!action && !encounter?.active) {
          if (pair) {
            if (pair.dead.size === 2) break;
            if (state.active_action || state.autonomy?.owner_id || state.observation.local_control?.owner_id) {
              await sleep(100); continue;
            }
            const next = pair.next(state.observation);
            if (next) {
              this.requireUninterrupted();
              try {
                action = await this.call(next.name, recovery && next.name === 'dst_attack' ? { ...next.args, trial_recovery: recovery } : next.args);
                ownerIds.push(action.owner_id ?? action.id);
              } catch (error) {
                if (error.code !== 'native_control_busy') throw error;
              }
            } else if (!pair.ids.length && Date.now() - started > 10_000) throw Error('Both initial beefalo must become visible to Wilson.');
          } else if (scenario === 'frankenpig_house') {
            if (houseFinishedAt && (visibleDeaths.size || actions.some(a => a.result?.killed && a.result.confirmed_kills?.some(isFrankenPig)))) break;
            const control = state.observation.local_control;
            if (state.active_action || state.autonomy?.owner_id || control?.owner_id || control?.paused
              || (houseFinishedAt && Date.now() - houseFinishedAt < 500)) { await sleep(100); continue; }
            const next = houseTrialCommand(state.observation, Boolean(houseFinishedAt));
            if (next) {
              this.requireUninterrupted();
              try {
                action = await this.call(next.name, next.args);
                ownerIds.push(action.owner_id ?? action.id);
              } catch (error) {
                // The bridge can receive a newer defense observation between
                // observe and dispatch. It rejected the command before queuing.
                // Poll ownership again; a new controller still interrupts.
                if (!houseFinishedAt || error.code !== 'native_control_busy') throw error;
              }
            } else if (Date.now() - (houseFinishedAt ?? started) > 10_000) {
              throw new Error(houseFinishedAt ? 'Released event resident was not available to the client.' : 'No reachable house and equipped hammer became visible.');
            }
          } else {
            const target = selectObservedTarget(state.observation, scenario);
            if (target) {
              missingSince = undefined;
              this.requireUninterrupted();
              if (recovery && state.observation.inventory?.equipped?.hands?.prefab !== weapon) {
                if (Date.now() - started > 5000) throw new Error('Comparison weapon did not replicate in Wilson’s hand.');
                await sleep(100); continue;
              }
              action = await this.call('dst_attack', { target_id: String(target.target_id), ...(recovery ? { trial_recovery: recovery } : {}) });
              ownerIds.push(action.owner_id ?? action.id);
            } else if (actions.length) {
              // Shadows can briefly disappear while teleporting between attacks.
              missingSince ??= Date.now();
              if (!isSanityShadow(prefabs[0]) || visibleDeaths.size >= prefabs.length || Date.now() - missingSince >= 3500) break;
            }
            else if (Date.now() - started > 5000) throw new Error('Spawned fixture did not become a visible attackable client target.');
          }
        }
        await sleep(100);
      }
      timedOut = Date.now() - started >= timeoutMs;
    } catch (error) {
      failure = error.message;
      if (error.code === 'mcp_transport_error') this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
    }
    if ((rlActivationId || rlBackendPrepared) && !this.interruption && !this.server.stopping && !this.server.exited) {
      try {
        // P0-D: Recheck live ownership before cleanup disarm when combat_rl did not already report an inactive handoff,
        // and always scope disarm to our activation_id + session so a replacement activation can never be cancelled.
        if (!rlReceipt || state.observation?.combat_rl?.active || !rlActivationId) {
          state = await this.observe();
          this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds }));
        }
        if (!this.interruption) {
          if (rlActivationId && !disarmedRlIds.includes(rlActivationId)) disarmedRlIds.push(rlActivationId);
          await this.call('dst_combat_mode', {
            active: false, combat_backend: 'legacy', ambush_armed: false,
            ...(rlActivationId ? { expected_activation_id: rlActivationId } : {}),
            expected_session: before.session,
          });
        }
      } catch (error) {
        failure = failure ? `${failure}; Combat RL disarm failed: ${error.message}` : `Combat RL disarm failed: ${error.message}`;
        if (error.code === 'mcp_transport_error') {
          this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
        }
      }
    }
    if (action) {
      try {
        const last = await this.call('dst_action_status', { id: action.id });
        if (last.action) { actions.push(last.action); this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds, action: last.action })); }
      } catch (error) {
        failure = `${failure ?? 'Final action unavailable'}; ${error.message}`;
        if (error.code === 'mcp_transport_error') this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
      }
    }
    const finalBuild = await buildIdentity();
    if (finalBuild.sha256 !== build.sha256) failure = 'Controller source changed during this attempt; it cannot count toward acceptance.';
    let evaluated = null, evaluationError = null;
    if (this.server.stopping || this.server.exited) {
      this.interrupt({ kind: 'server_shutdown', source: 'server_lifecycle', reason: 'Owned trial server is stopping or stopped.' });
      evaluationError = 'Owned trial server stopped before evaluation was available.';
    } else if (fixtureReady) {
      try { evaluated = await this.server.request({ op: 'trial_score', run_id: this.manifest.run_id, round_id: roundId }); }
      catch (error) {
        evaluationError = error.message; failure = `${failure ?? 'Evaluation failed'}; ${error.message}`;
        if (this.server.stopping || this.server.exited) this.interrupt({ kind: 'server_shutdown', source: 'server_lifecycle', reason: 'Owned trial server stopped during evaluation.' });
      }
    } else evaluationError = 'Fixture did not spawn.';
    // Scoring and file I/O can outlast a control handoff. Recheck ownership
    // before the residual-encounter cleanup, and record a handoff before writing
    // the immutable result. The later restore performs its own fresh check.
    if (fixtureReady && !this.interruption && !this.server.stopping && !this.server.exited
      && (state.active_action || state.observation.local_control?.encounter?.active || state.observation.combat_rl?.active)) {
      try {
        state = await this.observe();
        this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds, expectedDisarmedIds: disarmedRlIds }));
      } catch (error) {
        failure = `${failure ?? 'Cleanup observation unavailable'}; ${error.message}`;
        this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
      }
    }
    failure ??= this.interruption?.reason ?? null;
    const pairEvidence = pair?.evidence();
    const observedDeaths = pair ? pairEvidence.client_deaths.map(target_id => ({ target_id, prefab: 'beefalo' })) : [...visibleDeaths.values()];
    const score = scoreAttempt({ scenario, server: evaluated, final: state.observation, actionResults: actions, timedOut, observedDeaths, pair: pairEvidence, armor, rlReceipt, backend });
    if (failure && passedTrial(score.outcome)) score.outcome = 'failed';
    const result = { round_id: roundId, scenario, variant, recovery, weapon, armor, backend, policy_port: backend === 'rl' ? policyPort : null, policy_health: policyHealth, combat_rl_receipt: rlReceipt, recording_start: recordingStart,
      recording_end: await recordingStatus(), started_at: new Date(started).toISOString(), finished_at: new Date().toISOString(),
      ...score, outcome: this.interruption ? 'interrupted' : score.outcome, interruption: this.interruption,
      failure, fixture_ready: fixtureReady, build, adapter: before.observation.adapter?.version, lag_compensation_off: before.observation.player.movement_prediction === false, actions, observed_deaths: observedDeaths, evaluator: evaluated,
      evaluation_available: evaluated !== null, evaluation_error: evaluationError,
      final: { lifecycle: state.lifecycle, world: state.observation.world, health: state.observation.player?.health?.current,
        counts: state.observation.inventory?.counts, equipped: state.observation.inventory?.equipped, local_control: state.observation.local_control, combat_rl: state.observation.combat_rl } };
    await this.evaluatorWrites;
    await writeFile(join(roundDir, 'result.json'), JSON.stringify(result, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    await appendFile(join(this.manifest.storage_root, 'results.jsonl'), JSON.stringify(result) + '\n', { mode: 0o600 });
    this.onProgress({ stage: 'round_result', round_id: roundId, scenario, ...score, outcome: result.outcome, interruption: this.interruption, failure });
    if (fixtureReady && !this.server.stopping && !this.server.exited) {
      try { await this.server.request({ op: 'trial_end', run_id: this.manifest.run_id, round_id: roundId }); }
      catch (error) { if (!this.server.stopping && !this.server.exited) throw error; this.onProgress({ stage: 'cleanup_skipped', reason: 'Owned server stopped during trial cleanup.' }); }
    }
    // Live cleanup belongs to restore(), immediately after its fresh ownership
    // check. Never send an unscoped stop from the stale scored observation.
    return result;
  }
}

async function main() {
  const { values, positionals } = parseArgs({ allowPositionals: true, options: {
    'run-id': { type: 'string' }, 'token-from': { type: 'string' }, storage: { type: 'string' },
    scenario: { type: 'string', default: 'spider' }, attempts: { type: 'string', default: '5' },
    bearing: { type: 'string', default: '0' }, distance: { type: 'string', default: '18' },
    recovery: { type: 'string' }, weapon: { type: 'string', default: 'axe' }, armor: { type: 'string', default: 'armorwood' },
    backend: { type: 'string', default: 'legacy' }, 'policy-port': { type: 'string', default: '8769' },
    'variant-index': { type: 'string', default: '0' },
    recording: { type: 'boolean', default: false },
    arena: { type: 'boolean', default: false },
    'continue-after-failure': { type: 'boolean', default: false },
  } });
  const operation = positionals[0];
  if (operation === 'create') { console.log(JSON.stringify(await createTrial({ runId: values['run-id'], tokenFrom: values['token-from'] }))); return; }
  if (!values.storage) throw new Error('Supply --storage with the manifested trial directory.');
  const manifest = await verifyTrialManifest(values.storage);
  if (operation === 'status') {
    const rows = await readFile(join(manifest.storage_root, 'results.jsonl'), 'utf8').catch(error => { if (error.code === 'ENOENT') return ''; throw error; });
    console.log(JSON.stringify({ manifest, results: rows.trim() ? rows.trim().split('\n').map(row => { const r = JSON.parse(row); return { round_id: r.round_id, scenario: r.scenario, outcome: r.outcome, hits: r.hits, health: r.health, adapter: r.adapter }; }) : [] }, null, 2)); return;
  }
  if (!['prepare', 'run', 'passage', 'provision'].includes(operation)) throw new Error('Use create, prepare, run, passage, provision or status.');
  const attempts = Number(values.attempts);
  const variantIndex = Number(values['variant-index']);
  if (!Number.isInteger(variantIndex) || variantIndex < 0 || variantIndex >= variants.length) throw new Error('Choose a variant index from 0 through 4.');
  if (values.recovery && (operation !== 'run' || !['natural', 'step', 'swap', 'matched'].includes(values.recovery))) throw new Error('Choose natural, step, swap or matched recovery for a combat run.');
  if (!trialWeapons.includes(values.weapon)) throw new Error('Choose axe, spear or hambat for --weapon.');
  if (!trialArmors.includes(values.armor)) throw new Error('Choose armorwood or footballhat for --armor.');
  if (!['legacy', 'rl', 'lua'].includes(values.backend)) throw new Error('Choose legacy, rl, or lua for --backend.');
  if (values.recovery && values.backend !== 'legacy') throw new Error('--recovery modes are only supported with --backend legacy.');
  const policyPort = Number(values['policy-port']);
  if (!Number.isInteger(policyPort) || policyPort < 1024 || policyPort > 65535) throw new Error('Choose a valid loopback port (1024–65535) for --policy-port.');
  const distance = Number(values.distance), bearing = Number(values.bearing);
  if (operation === 'passage') {
    if (!Object.hasOwn(passageScenarios, values.scenario)) throw new Error('Choose a supported passage scenario.');
    if (!(distance >= 10 && distance <= 24 && bearing >= 0 && bearing < 360)) throw new Error('Choose a 10–24 unit distance and bearing from 0 through 359 degrees.');
  } else if (operation === 'provision') {
    if (!Object.hasOwn(provisionScenarios, values.scenario)) throw new Error('Choose a supported provision scenario.');
    if (!(bearing >= 0 && bearing < 360)) throw new Error('Choose a bearing from 0 through 359 degrees.');
  } else if (!Number.isInteger(attempts) || attempts < 1 || attempts > 50 || !Object.hasOwn(scenarios, values.scenario)) {
    throw new Error('Choose a supported combat scenario and 1–50 attempts.');
  }
  const server = await startGameServer({ storageRoot: manifest.storage_root, trial: true });
  const client = new Client({ name: 'dst-combat-trials', version: '1.0.0' });
  let trial;
  const stop = () => {
    trial?.interrupt({ kind: 'operator_stop', source: 'process_signal', reason: 'Trial process received a shutdown signal.' });
    server.shutdown().catch(error => { console.error(error.message); process.exitCode = 1; });
  };
  process.on('SIGINT', stop); process.on('SIGTERM', stop);
  try {
    await server.ready;
    await client.connect(new StreamableHTTPClientTransport(new URL('http://127.0.0.1:8766/mcp')));
    trial = new CombatTrial({ manifest, server, client });
    await trial.prepare({ arena: values.arena });
    if (operation === 'run') {
      const options = { scenario: values.scenario, attempts, continueAfterFailure: values['continue-after-failure'],
        recovery: values.recovery, weapon: values.weapon, armor: values.armor, backend: values.backend, policyPort, recording: values.recording, variantIndex };
      if (values.recovery === 'matched') {
        const comparisons = await runRecoveryComparison(trial, options);
        if (comparisons.some(result => result.failed || result.interruption)) process.exitCode = 2;
        console.log(JSON.stringify({ stage: 'comparison_end', scenario: values.scenario, comparisons }));
      } else {
        const result = await runTrialSeries(trial, options);
        if (result.failed || result.interruption) process.exitCode = 2;
        console.log(JSON.stringify({ stage: 'series_end', scenario: values.scenario, ...result }));
      }
    }
    if (operation === 'passage') {
      const result = await trial.passage(values.scenario, { distance, bearing });
      if (result.outcome !== 'arrived') process.exitCode = 2;
    }
    if (operation === 'provision') {
      const { runProvisionTrial } = await import('./provision-trials.mjs');
      const result = await runProvisionTrial(trial, values.scenario, { bearing });
      if (result.outcome !== 'passed') process.exitCode = 2;
    }
  } finally {
    try { await client.close(); }
    finally {
      const exit = await server.shutdown();
      if (exit.code !== 0 || exit.error) { process.exitCode = 1; if (exit.error) console.error(exit.error); }
      process.removeListener('SIGINT', stop); process.removeListener('SIGTERM', stop);
    }
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  main().catch(error => { console.error(error.stack ?? error.message); process.exitCode = 1; });
}
