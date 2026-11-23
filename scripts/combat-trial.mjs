#!/usr/bin/env node
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { StreamableHTTPClientTransport } from '@modelcontextprotocol/sdk/client/streamableHttp.js';
import { appendFile, chmod, copyFile, mkdir, readFile, stat, writeFile } from 'node:fs/promises';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { createHash, randomUUID } from 'node:crypto';
import { parseArgs } from 'node:util';
import { localRoot, projectRoot } from './paths.mjs';
import { setupServer } from './server-setup.mjs';
import { captureTrialBaseline, startGameServer, verifyTrialManifest } from './server-controller.mjs';
import { isClockwork, isSanityShadow, scenarios } from './server-operations.mjs';
import { isBeefaloPair, ObservedBeefaloPair, scoreHerdSplit } from './beefalo-pair.mjs';
import { computeRuntimeBuild, runtimeFiles } from '../src/runtime-build.mjs';

const sleep = ms => new Promise(resolveSleep => setTimeout(resolveSleep, ms));
const terminal = new Set(['succeeded', 'failed', 'cancelled']);
const isFrankenPig = target => target?.prefab === 'pigman' && target.frankenpig === true;
const nativeControlBusy = new Set([
  'The client still owns an earlier encounter. Observe its safe completion or use dst_stop; it cannot be adopted.',
  'Local defense or a blocking screen owns the client; wait for it to resume.',
]);
const variants = [{ distance: 12, bearing: 0 }, { distance: 16, bearing: 90 }, { distance: 20, bearing: 180 }, { distance: 14, bearing: 270 }, { distance: 18, bearing: 45 }];
export async function buildIdentity() {
  const files = ['mod/modmain.lua', 'mod/scripts/dst_mcp/combat.lua', ...runtimeFiles, 'scripts/combat-trial.mjs', 'scripts/beefalo-pair.mjs', 'scripts/server-controller.mjs', 'scripts/server-operations.mjs'];
  const hashes = Object.fromEntries(await Promise.all(files.map(async file => [file, createHash('sha256').update(await readFile(join(projectRoot, file))).digest('hex')])));
  return { sha256: createHash('sha256').update(JSON.stringify(hashes)).digest('hex'), files: hashes };
}

export async function verifyRuntimeBuild(state) {
  const expectedBridge = await computeRuntimeBuild();
  if (state.runtime_build?.sha256 !== expectedBridge.sha256 || JSON.stringify(state.runtime_build.files) !== JSON.stringify(expectedBridge.files)) throw new Error('Running MCP bridge differs from the current source build; restart it before scoring trials.');
  const source = await readFile(join(projectRoot, 'mod', 'modmain.lua'), 'utf8');
  const expected = source.match(/local adapter_version = "([^"]+)"/)?.[1];
  if (!expected || state.observation.adapter?.version !== expected) throw new Error('Running native adapter revision differs from current source; restart the client before scoring trials.');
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
      && target.target_id != null && Number.isFinite(target.distance) && target.distance <= 35);
  const bishopFirst = wanted.includes('bishop') && wanted.some(prefab => prefab !== 'bishop');
  candidates.sort((a, b) => (bishopFirst ? Number(b.prefab === 'bishop') - Number(a.prefab === 'bishop') : 0)
    || a.distance - b.distance);
  return candidates[0] ?? null;
}

export function verifyLoadout(observation, baseline) {
  const player = observation.player;
  if (observation.lifecycle !== 'in_game' || player?.prefab !== 'wilson' || !Number.isFinite(player?.health?.current) || !(player?.health?.current > 0)) throw new Error('Trial requires the same living Wilson, not a new lobby or ghost.');
  if (player.movement_prediction !== false) throw new Error('Lag Compensation must be OFF for this trial.');
  if (!player.controls_enabled) throw new Error('Close blocking menus before the trial.');
  const equipped = observation.inventory?.equipped;
  if (equipped?.hands?.prefab !== 'axe' || equipped?.body?.prefab !== 'armorwood') throw new Error('Observed axe and log suit must be equipped.');
  if (![equipped.hands.percent, equipped.body.percent].every(value => Number.isFinite(value) && value > 0 && value <= 1)) throw new Error('Trial equipment durability must be observed and nonzero.');
  if (baseline && (player.health.current !== baseline.health
    || Math.abs(equipped.hands.percent - baseline.axe) > 0.01 || Math.abs(equipped.body.percent - baseline.armor) > 0.01)) {
    throw new Error('Restored health/equipment differs from the prepared baseline.');
  }
  if (Number.isFinite(baseline?.day) && (observation.world?.day !== baseline.day || observation.world?.phase !== baseline.phase)) throw new Error('Restored world clock differs from the prepared baseline.');
  if (Number.isFinite(baseline?.x) && Number.isFinite(baseline?.z) && Math.hypot(player.x - baseline.x, player.z - baseline.z) > 1) throw new Error('Restored survivor position differs from the prepared baseline.');
  return { health: player.health.current, axe: equipped.hands.percent, armor: equipped.body.percent,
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

export function scoreAttempt({ scenario, server, final, actionResults, timedOut, observedDeaths = [], pair }) {
  const wanted = scenarios[scenario].length, maxHits = wanted > 1 ? 2 : 1;
  const health = final?.player?.health?.current ?? null;
  const killed = actionResults.filter(action => action.status === 'succeeded' && action.result?.killed === true);
  // Client and server GUIDs belong to different namespaces. Independently
  // require the right client-observed species and Wilson's fixture kills.
  const receipts = [...killed.flatMap(action => action.result.confirmed_kills ?? []), ...observedDeaths];
  const confirmed = new Map(receipts.filter(target => target.target_id != null && (scenario !== 'frankenpig_house' || isFrankenPig(target)))
    .map(target => [String(target.target_id), target.prefab]));
  const needed = scenarios[scenario].reduce((counts, prefab) => ({ ...counts, [prefab]: (counts[prefab] ?? 0) + 1 }), {});
  const clientKills = Object.entries(needed).reduce((count, [prefab, amount]) => count + Math.min(amount, [...confirmed.values()].filter(value => value === prefab).length), 0);
  const nativeCleared = !final?.local_control?.encounter?.active;
  const house = server?.house;
  const houseComplete = scenario !== 'frankenpig_house' || (house?.form === 'frankenpig' && house.released === true
    && house.hammer_hits > 0 && house.house_loot?.pigskin >= 2 && house.resident_loot?.pigskin >= 1
    && house.resident_loot?.monstermeat >= 2 && actionResults.some(a => a.status === 'succeeded' && a.result?.action === 'HAMMER' && a.result.depleted));
  const herd = isBeefaloPair(scenario) ? scoreHerdSplit(scenario, pair, server) : null;
  const shadowRound = isSanityShadow(scenarios[scenario][0]);
  const shadow = server?.shadow;
  const clean = !shadowRound || (shadow?.initial_sanity === 0 && shadow.extra_shadows === 0);
  const regainedSanity = shadowRound && clean && shadow.insane === false && shadow.pursuing === 0
    && !server.player_dead && health > 0 && nativeCleared && server.kills < wanted;
  const clockworkRound = isClockwork(scenarios[scenario][0]);
  const clockwork = clockworkRound ? server?.clockwork : null;
  const rookKills = clockwork?.rook_kills ?? 0;
  const victory = Boolean(server && !timedOut && !server.player_dead && health > 0 && server.kills === wanted
    && server.player_kills + rookKills === wanted);
  const confirmedWin = victory && clean && (!herd || herd.complete) && houseComplete && clientKills >= wanted && nativeCleared;
  const lowDamage = confirmedWin && final?.inventory?.equipped?.body?.prefab === 'armorwood'
    && Number.isFinite(server.hits) && server.hits <= maxHits && server.healing === 0;
  const armoredTank = confirmedWin && scenarios[scenario].includes('rook') && clockwork?.hits_on_wilson?.rook > 0
    && server.hits > maxHits && server.healing === 0;
  return { outcome: lowDamage ? 'low_damage_win' : armoredTank ? 'armored_tank_win' : timedOut ? 'timeout'
    : server?.player_dead || health === 0 ? 'death' : regainedSanity ? 'sanity_recovered'
    : (shadowRound && confirmedWin) || (clockworkRound && victory) ? 'win' : server ? 'failed' : 'unscored',
    victory, hits: server?.hits ?? null, damage: server?.damage ?? null, healing: server?.healing ?? null,
    hit_budget: maxHits, server_kills: server?.kills ?? null, server_player_kills: server?.player_kills ?? null,
    client_confirmed_kills: clientKills, axe_offense: server?.axe_offense ?? null,
    ...(herd && { herd }), ...(shadow && { shadow }), ...(clockwork && { clockwork }), required_kills: wanted, health, armor: final?.inventory?.equipped?.body?.percent ?? null,
    axe: final?.inventory?.equipped?.hands?.percent ?? null, elapsed: server?.elapsed ?? null };
}

export const passedTrial = outcome => outcome === 'low_damage_win' || outcome === 'armored_tank_win';

export function detectTrialInterruption({ state, expectedSession, action, ownerIds = [] }) {
  const local = state?.observation?.local_control;
  if (action?.status === 'cancelled' || action?.result?.outcome === 'cancelled') return {
    kind: 'control_cancelled', source: 'action_status', action_id: action.id,
    reason: action.error ?? local?.revoked_reason ?? 'Combat action was cancelled.' };
  if (local?.revoked_status === 'cancelled' && ownerIds.includes(local.revoked_owner_id)) return {
    kind: 'control_cancelled', source: 'native_revocation', owner_id: local.revoked_owner_id,
    reason: local.revoked_reason ?? 'Native control ownership was revoked.' };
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

export async function runTrialSeries(trial, { scenario, attempts, continueAfterFailure = false }) {
  let consecutive = 0, seriesBuild = null, lastResult = null;
  for (let i = 0; i < attempts; i += 1) {
    const result = await trial.attempt(scenario, i); lastResult = result;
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

export class CombatTrial {
  constructor({ manifest, server, client, onProgress = value => console.log(JSON.stringify(value)) }) {
    Object.assign(this, { manifest, server, client, onProgress }); this.callSequence = 0; this.interruption = null;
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
    if (value?.error || response.isError && !(name === 'dst_action_status' && terminal.has(value?.action?.status))) {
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
      if (state.lifecycle === 'in_game' && state.observation.player?.controls_enabled && (!previousSession || state.session !== previousSession)) return state;
      if (state.lifecycle === 'ghost' && !previousSession) throw new Error('Existing trial survivor is a ghost; explicit baseline restoration is required.');
      if (announced !== state.lifecycle) {
        announced = state.lifecycle; this.onProgress({ stage: 'waiting_for_client', lifecycle: announced, message: 'Keep the authenticated client available; dismiss a disconnect dialog through the normal UI if needed.' });
      }
      await sleep(500);
    }
    throw new Error('Client did not reach restored living gameplay within 120 seconds.');
  }
  async prepare() {
    this.requireUninterrupted();
    let state = await this.ensureJoined({ fresh: !this.manifest.baseline });
    if (state.active_action || state.active_task || state.active_play) await this.action('dst_stop', {});
    if (!this.manifest.baseline) {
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
    this.interrupt(detectTrialInterruption({ state, expectedSession: this.roundSession, ownerIds: this.roundOwnerIds ?? [] }));
    this.requireUninterrupted();
    if (state.active_action || state.active_task || state.active_play || state.observation.local_control?.encounter?.active) await this.action('dst_stop', {});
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
  async attempt(scenario, index, { timeoutMs = isBeefaloPair(scenario) ? 300_000 : 180_000 } = {}) {
    this.requireUninterrupted();
    if (!Object.hasOwn(scenarios, scenario)) throw new Error('Unknown combat scenario.');
    const before = await this.observe(); verifyLoadout(before.observation, this.manifest.baseline.player);
    await verifyRuntimeBuild(before);
    const variant = variants[index % variants.length], roundId = randomUUID();
    const roundDir = join(this.manifest.storage_root, 'attempts', roundId);
    await mkdir(roundDir, { recursive: true, mode: 0o700 });
    const build = await buildIdentity();
    const started = Date.now(), actions = [], ownerIds = []; let state = before, action = null, timedOut = false, failure = null, fixtureReady = false;
    const originalSeq = Math.max(0, ...combatTrace(before.observation).map(row => row.seq));
    const pair = isBeefaloPair(scenario) ? new ObservedBeefaloPair(originalSeq) : null;
    const visibleDeaths = new Map();
    const prefabs = scenarios[scenario];
    const shadowOrClockwork = isSanityShadow(prefabs[0]) || isClockwork(prefabs[0]);
    const priorCorpses = new Set((before.observation.mobs ?? []).filter(m => m.dead).map(m => String(m.target_id)));
    let houseFinishedAt, missingSince;
    this.roundSession = before.session; this.roundOwnerIds = ownerIds;
    this.onProgress({ stage: 'round_start', round_id: roundId, scenario, variant });
    await writeFile(join(roundDir, 'started.json'), JSON.stringify({ round_id: roundId, scenario, variant, started_at: new Date(started).toISOString(), build, adapter: before.observation.adapter?.version, baseline: this.manifest.baseline }, null, 2) + '\n', { flag: 'wx', mode: 0o600 });
    // Returned fixture identities and evaluator state never choose the actor's target.
    try {
      await this.server.request({ op: 'trial_spawn', run_id: this.manifest.run_id, round_id: roundId, scenario, ...variant });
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
                action = await this.call(next.name, next.args);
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
              this.requireUninterrupted(); action = await this.call('dst_attack', { target_id: String(target.target_id) }); ownerIds.push(action.owner_id ?? action.id);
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
    } else {
      try { evaluated = await this.server.request({ op: 'trial_score', run_id: this.manifest.run_id, round_id: roundId }); }
      catch (error) {
        evaluationError = error.message; failure = `${failure ?? 'Evaluation failed'}; ${error.message}`;
        if (this.server.stopping || this.server.exited) this.interrupt({ kind: 'server_shutdown', source: 'server_lifecycle', reason: 'Owned trial server stopped during evaluation.' });
      }
    }
    // Scoring and file I/O can outlast a control handoff. Recheck ownership
    // before the residual-encounter cleanup, and record a handoff before writing
    // the immutable result. The later restore performs its own fresh check.
    if (fixtureReady && !this.interruption && !this.server.stopping && !this.server.exited
      && (state.active_action || state.observation.local_control?.encounter?.active)) {
      try {
        state = await this.observe();
        this.interrupt(detectTrialInterruption({ state, expectedSession: before.session, ownerIds }));
      } catch (error) {
        failure = `${failure ?? 'Cleanup observation unavailable'}; ${error.message}`;
        this.interrupt({ kind: 'transport_failure', source: 'mcp_transport', reason: error.message });
      }
    }
    failure ??= this.interruption?.reason ?? null;
    const pairEvidence = pair?.evidence();
    const observedDeaths = pair ? pairEvidence.client_deaths.map(target_id => ({ target_id, prefab: 'beefalo' })) : [...visibleDeaths.values()];
    const score = scoreAttempt({ scenario, server: evaluated, final: state.observation, actionResults: actions, timedOut, observedDeaths, pair: pairEvidence });
    if (failure && passedTrial(score.outcome)) score.outcome = 'failed';
    const result = { round_id: roundId, scenario, variant, started_at: new Date(started).toISOString(), finished_at: new Date().toISOString(),
      ...score, outcome: this.interruption ? 'interrupted' : score.outcome, interruption: this.interruption,
      failure, fixture_ready: fixtureReady, build, adapter: before.observation.adapter?.version, lag_compensation_off: before.observation.player.movement_prediction === false, actions, observed_deaths: observedDeaths, evaluator: evaluated,
      evaluation_available: evaluated !== null, evaluation_error: evaluationError,
      final: { lifecycle: state.lifecycle, world: state.observation.world, health: state.observation.player?.health?.current,
        counts: state.observation.inventory?.counts, equipped: state.observation.inventory?.equipped, local_control: state.observation.local_control } };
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
  if (!['prepare', 'run'].includes(operation)) throw new Error('Use create, prepare, run or status.');
  const attempts = Number(values.attempts);
  if (!Number.isInteger(attempts) || attempts < 1 || attempts > 50 || !Object.hasOwn(scenarios, values.scenario)) throw new Error('Choose a supported scenario and 1–50 attempts.');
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
    await trial.prepare();
    if (operation === 'run') {
      const result = await runTrialSeries(trial, { scenario: values.scenario, attempts, continueAfterFailure: values['continue-after-failure'] });
      if (result.failed || result.interruption) process.exitCode = 2;
      console.log(JSON.stringify({ stage: 'series_end', scenario: values.scenario, ...result }));
    }
  } finally {
    await client.close();
    const exit = await server.shutdown();
    if (exit.code !== 0 || exit.error) { process.exitCode = 1; if (exit.error) console.error(exit.error); }
    process.removeListener('SIGINT', stop); process.removeListener('SIGTERM', stop);
  }
}

if (process.argv[1] && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) {
  main().catch(error => { console.error(error.stack ?? error.message); process.exitCode = 1; });
}
