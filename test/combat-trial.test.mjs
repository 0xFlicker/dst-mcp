import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { buildIdentity, CombatTrial, detectTrialInterruption, houseTrialCommand, readExpectedLuaWeightsSha256, runTrialSeries, scoreAttempt, selectObservedTarget, verifyLoadout, verifyRuntimeBuild } from '../scripts/combat-trial.mjs';
import { computeRuntimeBuild } from '../src/runtime-build.mjs';
import { ObservedBeefaloPair } from '../scripts/beefalo-pair.mjs';
import { projectRoot } from '../scripts/paths.mjs';

function observed() {
  return { lifecycle: 'in_game', player: { prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
    inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } } }, local_control: { encounter: { active: false } } };
}

test('trial requires observed ordinary loadout, prediction off and real durability', () => {
  const observation = observed(), baseline = verifyLoadout(observation);
  assert.equal(baseline.health, 150);
  observation.inventory.equipped.body.percent = undefined;
  assert.throws(() => verifyLoadout(observation, baseline), /durability/);
  observation.inventory.equipped.body.percent = 0.7;
  assert.throws(() => verifyLoadout(observation, baseline), /baseline/);
  observation.player.movement_prediction = true;
  assert.throws(() => verifyLoadout(observation), /OFF/);
});

test('trial waits for replicated arrival protection to end before returning control', async () => {
  const playing = { connected: true, lifecycle: 'in_game', session: 'restored', observation: observed() };
  const protectedPlayer = { ...playing.observation.player, spawn_protected: true };
  const snapshots = [{ ...playing, observation: { ...playing.observation, player: protectedPlayer } }, playing];
  const trial = Object.assign(Object.create(CombatTrial.prototype), {
    server: {},
    observe: async () => {
      assert.ok(snapshots.length, 'unexpected poll');
      return snapshots.shift();
    },
  });
  assert.equal(await trial.ensureJoined({ previousSession: 'prior' }), playing);
  assert.equal(snapshots.length, 0);
});

test('nightmare passage waits for the replicated lantern kit before spawning and retains its observed waypoint', async () => {
  const storage = await mkdtemp(join(tmpdir(), 'dst-passage-test-'));
  try {
    const adapter = /local adapter_version = "([^"]+)"/.exec(await readFile(join(projectRoot, 'mod/modmain.lua'), 'utf8'))[1];
    const baseline = observed();
    Object.assign(baseline, { adapter: { version: adapter }, world: { phase: 'day' } });
    Object.assign(baseline.player, { x: 10, z: 20 });
    const kit = { ...baseline, world: { phase: 'night' }, inventory: {
      counts: { lantern: 1, torch: 1, twigs: 2, cutgrass: 2, carrot: 7 },
      equipped: { hands: { prefab: 'lantern', percent: 1 }, body: baseline.inventory.equipped.body },
    } };
    const state = { connected: true, session: 'passage', lifecycle: 'in_game', runtime_build: await computeRuntimeBuild() };
    const snapshots = [baseline, baseline, kit, kit];
    const operations = [];
    const trial = Object.assign(Object.create(CombatTrial.prototype), {
      manifest: { storage_root: storage, run_id: 'owned', baseline: { snapshot_id: 3 } },
      observe: async () => ({ ...state, observation: snapshots.shift() }),
      server: { request: async request => {
        operations.push(request.op);
        if (request.op === 'trial_spawn') assert.deepEqual(snapshots, [kit]);
        return request.op === 'trial_score' ? { damage: 0, x: 900, z: 900 } : {};
      } },
      call: async (name, args) => {
        if (name === 'dst_record_status') return { outputActive: true };
        if (name === 'dst_task_start') {
          assert.deepEqual(args.goal.waypoints, [{ x: 28, z: 20 }]);
          assert.deepEqual(args.mob_policy, { prefabs: { terrorbeak: 'safe' } });
          return { id: 'travel' };
        }
        assert.equal(name, 'dst_task_status');
        return { task: { id: 'travel', status: 'succeeded' }, state: { ...state, observation: {
          ...kit, player: { ...kit.player, x: 28 },
        } } };
      },
      onProgress() {},
    });
    const result = await trial.passage('nightmare_safe', { distance: 18, bearing: 0 });
    assert.equal(result.outcome, 'arrived');
    assert.deepEqual(operations, ['trial_passage_kit', 'trial_spawn', 'trial_score', 'trial_end', 'checkpoint']);
  } finally { await rm(storage, { recursive: true, force: true }); }
});

test('actor selects only visible, attackable scenario targets, never evaluator fixtures', () => {
  assert.equal(selectObservedTarget({ evaluator: { targets: [{ target_id: 'oracle', prefab: 'spider', distance: 1 }] } }, 'spider'), null);
  const targets = [
    { target_id: 'dead', prefab: 'spider', attackable: true, distance: 1, dead: true },
    { target_id: 'far', prefab: 'spider', attackable: true, distance: 40 },
    { target_id: 'seen', prefab: 'spider', attackable: true, distance: 5 },
    { target_id: 'other', prefab: 'beefalo', attackable: true, distance: 2 },
  ];
  assert.equal(selectObservedTarget({ mobs: targets }, 'spider').target_id, 'seen');
});

test('group scoring requires every client-observed kill as well as independent deaths', () => {
  const final = observed();
  const inputs = { scenario: 'spiders', final, timedOut: false, server: { kills: 3, player_kills: 3, hits: 2, healing: 0, player_dead: false },
    actionResults: [{ status: 'succeeded', result: { killed: true, confirmed_kills: ['1', '2', '3'].map(target_id => ({ target_id, prefab: 'spider' })) } }] };
  assert.equal(scoreAttempt(inputs).outcome, 'low_damage_win');
  inputs.actionResults[0].result.confirmed_kills.pop();
  assert.equal(scoreAttempt(inputs).outcome, 'failed');
  inputs.server.player_dead = true;
  assert.equal(scoreAttempt(inputs).outcome, 'death');
});

test('natural sanity recovery and despawns never earn another shadow kill', () => {
  const shadow = { initial_sanity:0, sanity:40, insane:false, pursuing:0, removed_alive:1, extra_shadows:0 };
  const server = { kills:2, player_kills:2, hits:0, healing:0, player_dead:false, shadow };
  const inputs = { scenario:'shadow_trio', server, final:observed(), timedOut:false, actionResults:[],
    observedDeaths:[{prefab:'crawlinghorror',target_id:'1'},{prefab:'terrorbeak',target_id:'2'}] };
  const recovered = scoreAttempt(inputs);
  assert.equal(recovered.outcome,'sanity_recovered');assert.equal(recovered.victory,false);
  assert.equal(recovered.client_confirmed_kills,2);
  server.kills++;server.player_kills++;shadow.removed_alive=0;
  inputs.observedDeaths.push({prefab:'crawlinghorror',target_id:'3'});
  assert.equal(scoreAttempt(inputs).outcome,'low_damage_win');
  server.hits=10;
  const costly=scoreAttempt(inputs);
  assert.equal(costly.outcome,'win');assert.equal(costly.victory,true);
  shadow.extra_shadows=1;
  assert.equal(scoreAttempt(inputs).outcome,'failed');
});

test('clockwork trio initiates on the bishop and distinguishes assisted and armored wins', async () => {
  const mobs = ['rook','bishop','knight'].map((prefab,index)=>({prefab,target_id:String(index+1),distance:index+5,attackable:true}));
  assert.equal(selectObservedTarget({mobs},'clockwork_trio').prefab,'bishop');
  const server = { kills:3, player_kills:2, hits:4, damage:37, healing:0, player_dead:false,
    clockwork:{first_wilson_hit:'bishop', rook_hits:1, rook_kills:1, hits_on_wilson:{rook:3,bishop:1}} };
  const input = { scenario:'clockwork_trio', server, final:observed(), timedOut:false, actionResults:[], observedDeaths:mobs };
  const offense={hits:2,damage:54.4,seconds:4,damage_per_second:13.6,by_target:{}};
  server.axe_offense=offense;
  const win = scoreAttempt(input);
  assert.deepEqual(win.axe_offense,offense);
  assert.equal(win.victory,true);assert.equal(win.outcome,'armored_tank_win');
  assert.equal(win.server_player_kills,2);assert.equal(win.clockwork.rook_kills,1);assert.equal(win.damage,37);
  let resets=0;
  const series=await runTrialSeries({attempt:async()=>({...win,build:{sha256:'stable'}}),restore:async()=>{resets++;}}, {scenario:input.scenario,attempts:2});
  assert.equal(resets,2);assert.equal(series.failed,false);assert.equal(series.consecutive_low_damage_wins,0);
  input.observedDeaths.pop();
  assert.equal(scoreAttempt(input).outcome,'win');
  server.clockwork.rook_kills=0;
  assert.equal(scoreAttempt(input).victory,false);
});

test('house trial hammers the observed house before engaging only the visibly transformed resident', () => {
  const observation = observed();
  const house = { prefab: 'pighouse', action: 'HAMMER', approach: { reachable: true }, target_id: 'house' };
  const normal = { prefab: 'pigman', attackable: true, distance: 1, target_id: 'ordinary' };
  observation.targets = [house];
  observation.mobs = [normal, { ...normal, distance: 3, target_id: 'event', frankenpig: true }];
  observation.inventory.equipped.hands.prefab = 'hammer';
  observation.inventory.items = [{ prefab: 'spear', item_id: 'weapon' }];
  assert.deepEqual(houseTrialCommand(observation, false), { name: 'dst_work', args: { target_id: 'house' } });
  assert.deepEqual(houseTrialCommand(observation, true), { name: 'dst_equip', args: { item_id: 'weapon' } });
  observation.inventory.equipped.hands.prefab = 'spear';
  assert.deepEqual(houseTrialCommand(observation, true), { name: 'dst_attack', args: { target_id: 'event' } });
  observation.mobs.pop();
  assert.equal(houseTrialCommand(observation, true), null);
});

test('house trial scores demolition, release, real loot, client death receipt and independent kill credit', () => {
  const house = { form: 'frankenpig', released: true, hammer_hits: 4, house_loot: {pigskin: 2}, resident_loot: {monstermeat: 2, pigskin: 1} };
  const input = { scenario: 'frankenpig_house', final: observed(), timedOut: false,
    actionResults: [{ status: 'succeeded', result: {action: 'HAMMER', depleted: true} }],
    observedDeaths: [{target_id: 'observed', prefab: 'pigman', frankenpig: true}],
    server: { house, kills: 1, player_kills: 1, hits: 1, healing: 0, player_dead: false } };
  assert.equal(scoreAttempt(input).outcome, 'low_damage_win');
  for (const override of [{released: false}, {hammer_hits: 0}, {resident_loot: {meat: 2, pigskin: 1}}, {house_loot: {pigskin: 0}}])
    assert.equal(scoreAttempt({...input, server: {...input.server, house: {...house, ...override}}}).outcome, 'failed');
  assert.equal(scoreAttempt({...input, observedDeaths: []}).outcome, 'failed');
  assert.equal(scoreAttempt({...input, actionResults: []}).outcome, 'failed');
  const ordinary = {target_id: 'ordinary', prefab: 'pigman'};
  const withAttack = (kill) => ({...input, observedDeaths: [], actionResults: [...input.actionResults,
    {status: 'succeeded', result: {killed: true, confirmed_kills: [kill]}}]});
  assert.equal(scoreAttempt({...input, observedDeaths: [ordinary]}).client_confirmed_kills, 0);
  assert.equal(scoreAttempt(withAttack(ordinary)).outcome, 'failed');
  assert.equal(scoreAttempt(withAttack(input.observedDeaths[0])).outcome, 'low_damage_win');
});

test('solo win rejects excess damage, unresolved encounter, time limit and missing native kill', () => {
  const inputs = { scenario: 'tallbird', final: observed(), timedOut: false, server: { kills: 1, player_kills: 1, hits: 1, healing: 0, player_dead: false }, actionResults: [{ status: 'succeeded', result: { killed: true, confirmed_kills: [{ target_id: 'bird', prefab: 'tallbird' }] } }] };
  assert.equal(scoreAttempt(inputs).outcome, 'low_damage_win');
  for (const [key, value] of [['hits', 2], ['kills', 0], ['healing', 1]]) assert.equal(scoreAttempt({ ...inputs, server: { ...inputs.server, [key]: value } }).outcome, 'failed');
  assert.equal(scoreAttempt({ ...inputs, timedOut: true }).outcome, 'timeout');
  assert.equal(scoreAttempt({ ...inputs, server: { ...inputs.server, player_kills: 0 } }).outcome, 'failed');
  inputs.final.local_control.encounter.active = true;
  assert.equal(scoreAttempt(inputs).outcome, 'failed');
});

test('MCP terminal failures remain inspectable and traceable', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-combat-'));
  try {
    const action = { id: 'failed', status: 'failed', result: { trace: [{ kind: 'death' }] } };
    const trial = new CombatTrial({ manifest: { storage_root: root }, server: new EventEmitter(), client: { callTool: async () => ({ isError: true, structuredContent: { action } }) } });
    assert.deepEqual(await trial.call('dst_action_status', { id: 'failed' }), { action });
    const trace = JSON.parse((await readFile(join(root, 'client.jsonl'), 'utf8')).trim());
    assert.deepEqual(trace.value.action.result.trace, [{ kind: 'death' }]);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('arena recorder keeps native observations and status transitions once, including unsequenced synthetic evidence', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-combat-recording-'));
  try {
    const trial = new CombatTrial({manifest:{storage_root:root},server:new EventEmitter(),client:{}});
    const observation = { player:{health:{current:150}},local_control:{encounter:{phase:'approach'}} };
    const base = {session:'game',observation_seq:4,lifecycle:'in_game',connected:true,age_ms:7,observation,local_control:observation.local_control};
    const status = {id:'axe',status:'delivered'};
    await trial.recordCall('dst_observe',{},base,false);
    await trial.recordCall('dst_observe',{},{...base,age_ms:32},false);
    await trial.recordCall('dst_action_status',{id:'axe'},{action:status,state:base},false);
    await trial.recordCall('dst_action_status',{id:'axe'},{action:status,state:{...base,age_ms:53}},false);
    await trial.recordCall('dst_action_status',{id:'axe'},{action:{...status,status:'succeeded'},state:base},false);
    await trial.recordCall('dst_observe',{},{...base,observation_seq:5},false);
    await trial.recordCall('dst_observe',{},{...base,session:'new',observation_seq:5},false);
    await trial.recordCall('dst_observe',{},{...base,session:'new',observation_seq:5,connected:false},false);
    await trial.recordCall('dst_stop',{},{id:'stop'},false);
    const synthetic={session:null,observation};
    await trial.recordCall('dst_observe',{},synthetic,false);
    await trial.recordCall('dst_observe',{},synthetic,false);
    await trial.recordCall('dst_observe',{},{...synthetic,observation:{...observation,new_sample:true}},false);
    const rows=(await readFile(join(root,'client.jsonl'),'utf8')).trim().split('\n').map(JSON.parse);
    assert.deepEqual(rows.map(x=>x.name),['dst_observe','dst_action_status','dst_action_status','dst_observe','dst_observe','dst_observe','dst_stop','dst_observe','dst_observe']);
    const states=rows.map(x=>x.value.state ?? x.value);
    assert.deepEqual(states[0].observation,observation);
    assert.deepEqual(states[1].observation_ref,{session:'game',seq:4});
    assert.equal(states[1].observation,undefined);
    assert.equal(states[0].local_control,undefined);
    assert.deepEqual(states[3].observation,observation);
    assert.deepEqual(states[4].observation_ref,{session:'new',seq:5});
    assert.equal(states[5].connected,false);assert.equal(states[5].observation,undefined);
    assert.equal(rows[2].value.action.status,'succeeded');
    assert.match(states[7].observation_ref.sha256,/^[a-f0-9]{64}$/);
    assert.ok(states[8].observation.new_sample);
    assert.deepEqual(base.observation,observation);
  } finally { await rm(root,{recursive:true,force:true}); }
});

test('trial evidence fingerprints actual controller and bridge source', async () => {
  const build = await buildIdentity();
  assert.match(build.sha256, /^[a-f0-9]{64}$/);
  assert.match(build.files['mod/scripts/dst_mcp/control.lua'], /^[a-f0-9]{64}$/);
  assert.match(build.files['mod/scripts/dst_mcp/combat_lua_runtime.lua'], /^[a-f0-9]{64}$/);
  assert.match(build.files['mod/scripts/dst_mcp/combat_surface_weights.lua'], /^[a-f0-9]{64}$/);
  assert.match(build.files['mod/scripts/dst_mcp/combat_caves_weights.lua'], /^[a-f0-9]{64}$/);
  assert.equal(Object.hasOwn(build.files, 'mod/scripts/dst_mcp/combat_lua_weights.lua'), false);
  assert.equal(Object.hasOwn(build.files, 'mod/scripts/dst_mcp/combat.lua'), false);
  assert.ok(Object.hasOwn(build.files, 'src/bridge.mjs'));
});

async function readyLuaInfo() {
  const weights_sha256 = (await readExpectedLuaWeightsSha256({ shard: 'surface' })) ?? 'a'.repeat(64);
  return {
    ready: true, shard: 'surface', arch_variant: 'self_attn_gru', actor_params: 271167,
    weights_sha256, policy_hz: 15, load_ms: 480,
    obs_schema_version: 'combat_v2', obs_schema_hash: '0xa80246017155474f',
    engine_fingerprint: '0xefc7d59bdea84cfa',
  };
}

test('fixture preparation failure is retained before any reset', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-combat-failure-'));
  try {
    const server = new EventEmitter();
    server.request = async ({ op }) => { throw new Error(`${op}: fixture rejected`); };
    const observation = observed();
    observation.adapter = { version: (await readFile(join(projectRoot, 'mod/modmain.lua'), 'utf8')).match(/local adapter_version = "([^"]+)"/)[1] };
    observation.combat_rl = { active: false, backend: 'lua', lua: await readyLuaInfo() };
    const manifest = { run_id: 'run', storage_root: root, baseline: { player: verifyLoadout(observation) } };
    const trial = new CombatTrial({ manifest, server, client: {}, onProgress() {} });
    const runtime_build = await computeRuntimeBuild();
    trial.observe = async () => ({ connected: true, lifecycle: 'in_game', runtime_build, observation });
    const result = await trial.attempt('spider', 0);
    assert.equal(result.outcome, 'unscored');
    assert.equal(result.fixture_ready, false);
    assert.equal(result.evaluation_available, false);
    assert.equal(result.evaluator, null);
    assert.equal(result.hits, null);
    assert.match(result.failure, /fixture rejected/);
    assert.equal(JSON.parse(await readFile(join(root, 'attempts', result.round_id, 'result.json'), 'utf8')).round_id, result.round_id);
    assert.equal(JSON.parse((await readFile(join(root, 'results.jsonl'), 'utf8')).trim()).outcome, 'unscored');
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('typed cancellation or matching native revocation interrupts; combat failure and death do not', () => {
  const state = { connected: true, session: 'same', lifecycle: 'in_game', observation: observed() };
  assert.equal(detectTrialInterruption({ state, action: { status: 'cancelled', error: 'Unrecognized localized reason' } }).kind, 'control_cancelled');
  state.observation.local_control = { revoked_status: 'cancelled', revoked_owner_id: 'owner', revoked_reason: 'Custom reason' };
  assert.equal(detectTrialInterruption({ state, ownerIds: ['owner'] }).source, 'native_revocation');
  assert.equal(detectTrialInterruption({ state, ownerIds: ['different'] }), null);
  state.observation.local_control.revoked_status = 'failed';
  assert.equal(detectTrialInterruption({ state, ownerIds: ['owner'], action: { status: 'failed', error: 'Attack failed' } }), null);
  assert.equal(detectTrialInterruption({ state: { ...state, lifecycle: 'ghost' }, expectedSession: 'same' }), null);
  assert.equal(detectTrialInterruption({ state: { ...state, connected: false } }).kind, 'client_disconnected');
  assert.equal(detectTrialInterruption({ state, expectedSession: 'other' }).kind, 'world_changed');
  assert.equal(detectTrialInterruption({ state: { ...state, active_action: 'other-command' }, ownerIds: ['owner'] }).kind, 'control_replaced');
  assert.equal(detectTrialInterruption({ state: { ...state, active_play: { id: 'other-play' } }, ownerIds: ['owner'] }).kind, 'control_replaced');
});

test('continue-after-failure never resets or resumes after takeover, but permits ordinary failed combat', async () => {
  for (const interrupted of [true, false]) {
    let attempts = 0, restores = 0;
    const fake = {
      async attempt() { attempts += 1; return { outcome: attempts === 1 ? interrupted ? 'interrupted' : 'failed' : 'low_damage_win', build: { sha256: 'build' }, interruption: interrupted ? { kind: 'control_cancelled', stop_batch: true } : null }; },
      async restore() { restores += 1; },
    };
    const result = await runTrialSeries(fake, { scenario: 'spider', attempts: 2, continueAfterFailure: true });
    assert.equal(attempts, interrupted ? 1 : 2);
    assert.equal(restores, interrupted ? 0 : 2);
    assert.equal(Boolean(result.interruption), interrupted);
  }
});

test('unavailable evaluator preserves unknown metrics instead of fabricated zeroes', () => {
  const result = scoreAttempt({ scenario: 'spider', server: null, final: observed(), actionResults: [], timedOut: false });
  assert.equal(result.outcome, 'unscored');
  for (const field of ['hits', 'healing', 'server_kills', 'server_player_kills', 'elapsed']) assert.equal(result[field], null, field);
});

async function mockTrial(root, server) {
  const observation = observed();
  observation.adapter = { version: (await readFile(join(projectRoot, 'mod/modmain.lua'), 'utf8')).match(/local adapter_version = "([^"]+)"/)[1] };
  observation.mobs = [{ target_id: '123', prefab: 'spider', attackable: true, distance: 12 }];
  observation.combat_rl = { active: false, backend: 'lua', lua: await readyLuaInfo() };
  const state = { session: 'same', connected: true, lifecycle: 'in_game', runtime_build: await computeRuntimeBuild(), observation };
  const trial = new CombatTrial({ manifest: { run_id: 'run', storage_root: root, baseline: { player: verifyLoadout(observation) } }, server, client: {}, onProgress() {} });
  trial.observe = async () => state;
  return { trial, state };
}

function scoredHerd(phase = 'day') {
  return {kills:2, player_kills:2, hits:1, healing:0, player_dead:false,
    herd:{same_herd:true, both_chased:true, split_seen:true, hits_after_split:8, group_hits:0, group_hits_after_split:0,
      first_both_phase: phase === 'night' ? 'dusk' : phase, first_split_hit_phase:phase,
      first_split_hit_target:'server-id', first_split_hit_partner_distance: 36,
      dusk_seen:phase === 'night', night_seen:phase === 'night'}};
}
const beef = (target_id, distance) => ({target_id, prefab:'beefalo', x:distance, z:0, attackable:true, distance});

test('pair requires safe physical separation and authoritative lone-pursuer damage in the requested phase', () => {
  const pair = {client_ids:['A','B'], client_deaths:['A','B'], events:[]};
  const server = scoredHerd('night');
  const inputs = {scenario:'beefalo_pair_dusk', final:observed(), actionResults:[], timedOut:false, server, pair,
    observedDeaths:pair.client_deaths.map(target_id => ({target_id, prefab:'beefalo'}))};
  assert.equal(scoreAttempt(inputs).outcome, 'low_damage_win');
  assert.equal(scoreAttempt(inputs).herd.first_split_hit_partner_distance, 36);
  for (const herd of [{first_both_phase:'night'}, {night_seen:false}, {first_split_hit_phase:'dusk'}, {same_herd:false},
    {both_chased:false}, {group_hits:1}, {group_hits_after_split:1}, {hits_after_split:0}, {split_seen:false},
    {first_split_hit_partner_distance:30}, {first_split_hit_partner_distance:null}])
    assert.equal(scoreAttempt({...inputs, server:{...server, herd:{...server.herd, ...herd}}}).outcome, 'failed');
  assert.equal(scoreAttempt({...inputs, server:{...server, player_kills:1}}).outcome, 'failed');
  assert.equal(scoreAttempt({...inputs, pair:{...pair, client_deaths:['A','unrelated']}}).outcome, 'failed');
});

test('an observed stationary partner requires an independently damaging lone-target hit beyond the social alert radius', () => {
  const server = scoredHerd();
  const pair = {client_ids:['A','B'], client_deaths:['A','B'], events:[]};
  const input = {scenario:'beefalo_pair', final:observed(), actionResults:[], observedDeaths:pair.client_deaths.map(
    target_id => ({target_id,prefab:'beefalo'})), pair, timedOut:false};
  const score = override => scoreAttempt({...input, server:{...server, herd:{...server.herd, first_split_hit_partner_distance:31, ...override}}}).outcome;
  assert.equal(score({}), 'low_damage_win');
  for (const override of [{first_split_hit_partner_distance:30}, {first_split_hit_partner_distance:null},
    {hits_after_split:0}, {group_hits:1}]) assert.equal(score(override), 'failed');
});

test('second beefalo is reacquired by its client identity along witnessed ground with light for the return', () => {
  const pair = new ObservedBeefaloPair(10);
  const o = observed();
  Object.assign(o.player, {x:0,z:0});
  o.mobs = [beef('A',4)];
  pair.observe(o, []);
  assert.equal(pair.next(o), null);
  o.mobs.push(beef('B',8));
  pair.observe(o, [{seq:9, event:'death_observed', prefab:'beefalo', target_id:'A'}]);
  assert.deepEqual(pair.next(o).args, {target_id:'A'});
  o.mobs = [];
  for (const x of [9,18]) { o.player.x=x; pair.observe(o, []); }
  assert.ok(pair.receive({result:{confirmed_kills:[{target_id:'B',prefab:'beefalo'}]}}));
  o.mobs = [beef('unrelated',1)];
  o.world = {phase:'night'}; o.inventory.items=[{prefab:'torch',item_id:'t',percent:1}];
  assert.deepEqual(pair.next(o), {name:'dst_equip',args:{item_id:'t'}});
  o.inventory.equipped.hands = {prefab:'torch'};
  assert.deepEqual(pair.next(o), {name:'dst_move_to',args:{x:9,z:0}});
  o.mobs.push(beef('A',4)); o.lights=[{x:6,z:0,radius:20}];
  o.inventory.items = [{prefab:'axe',item_id:'axe'}];
  assert.deepEqual(pair.next(o), {name:'dst_equip',args:{item_id:'axe'}});
  o.inventory.equipped.hands = {prefab:'axe'};
  assert.deepEqual(pair.next(o), {name:'dst_attack',args:{target_id:'A'}});
});

test('night return recovers the work torch, crosses the dark gap carrying it, and re-equips the axe under the campfire', () => {
  const pair = new ObservedBeefaloPair(0), o = observed();
  Object.assign(o.player, {x:0,z:0,skills:['wilson_torch_7']}); o.world = {phase:'night'};
  o.mobs = [beef('A',2),beef('B',11)]; pair.observe(o,[]);
  pair.receive({result:{confirmed_kills:[{target_id:'A',prefab:'beefalo'}]}});
  o.lights = [{prefab:'torch',x:1,z:0,radius:3},{prefab:'campfire',x:11,z:0,radius:4}];
  o.targets = [{target_id:'ground',prefab:'torch',action:'PICKUP',x:1,z:0,distance:1,approach:{reachable:true}}];
  o.recipes = {torch:{can_build:true}};
  assert.deepEqual(pair.next(o), {name:'dst_harvest',args:{target_id:'ground'}});
  o.targets = []; o.lights.shift();
  o.inventory.items = [{item_id:'recovered',prefab:'torch',percent:0.45}];
  assert.deepEqual(pair.next(o), {name:'dst_equip',args:{item_id:'recovered'}});
  o.inventory.equipped.hands = {prefab:'torch'}; o.inventory.items = [{item_id:'axe',prefab:'axe'}];
  assert.deepEqual(pair.next(o), {name:'dst_move_to',args:{x:8,z:0}});
  o.player.x=8; o.mobs[1].distance=3;
  assert.deepEqual(pair.next(o), {name:'dst_equip',args:{item_id:'axe'}});
  o.inventory.equipped.hands = {prefab:'axe'};
  assert.deepEqual(pair.next(o), {name:'dst_attack',args:{target_id:'B'}});
  o.lights = []; o.inventory.items = [];
  assert.deepEqual(pair.next(o), {name:'dst_craft',args:{recipe:'torch'}});
  o.inventory.equipped.hands = {prefab:'torch'}; o.recipes.torch.can_build = false;
  assert.throws(() => pair.next(o), /outside usable combat light/);
});

test('a neural combat_rl beefalo pair engagement kills both original beefalo across reacquisition', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-beefalo-pair-'));
  try {
    const server = new EventEmitter();
    server.request = async ({op}) => op === 'trial_score' ? scoredHerd() : {};
    const {trial, state} = await mockTrial(root, server);
    const o = state.observation;
    let phase = 0;
    const armedTargets = [];
    trial.observe = async () => {
      if (phase === 0) { o.mobs = []; }
      else if (phase === 1) { o.mobs = [beef('A',4), beef('B',9)]; }
      else if (phase === 2) {
        o.mobs = [beef('A', 6)];
        o.combat_rl = { ...o.combat_rl, active: false, last_receipt: { activation_id: 'act-1', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [{ target_id: 'B', prefab: 'beefalo' }], damage_taken: 0 } };
      } else {
        o.mobs = [];
        o.combat_rl = { ...o.combat_rl, active: false, last_receipt: { activation_id: 'act-2', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [{ target_id: 'A', prefab: 'beefalo' }], damage_taken: 0 } };
      }
      if (phase === 0) phase = 1;
      return state;
    };
    trial.client.callTool = async ({name, arguments: args}) => {
      if (name === 'dst_combat_mode' && args.active) {
        armedTargets.push(args.target_ids);
        const actId = `act-${armedTargets.length}`;
        phase = armedTargets.length + 1;
        return {structuredContent: { active: true, activation_id: actId }};
      }
      return {structuredContent: { active: false }};
    };
    const result = await trial.attempt('beefalo_pair', 0, {timeoutMs:5000});
    assert.deepEqual(armedTargets, [['A', 'B'], ['A']]);
    assert.equal(result.outcome, 'low_damage_win');
    assert.equal(result.client_confirmed_kills, 2);
  } finally { await rm(root,{recursive:true,force:true}); }
});

test('a default lua backend spider trial arms dst_combat_mode and completes on handoff receipt', async () => {
  const root=await mkdtemp(join(tmpdir(),'dst-combat-poll-'));
  try {
    const server=new EventEmitter();
    server.request=async ({op})=>op==='trial_score'?{hits:0,healing:0,player_kills:1,kills:1,player_dead:false}:{};
    const {trial,state}=await mockTrial(root,server);
    let step = 0;
    trial.observe=async()=>{
      if (step === 0) state.observation.mobs = [];
      else if (step === 1) state.observation.mobs = [{prefab:'spider',target_id:'one',distance:3,attackable:true}];
      else {
        state.observation.mobs = [];
        state.observation.combat_rl = { ...state.observation.combat_rl, active: false, last_receipt: { activation_id: 'act-sp', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [{prefab:'spider',target_id:'one'}], damage_taken: 0 } };
      }
      if (step === 0) step = 1;
      return state;
    };
    const armedCalls = [];
    trial.client.callTool=async ({name, arguments: args})=>{
      if (name==='dst_combat_mode' && args.active) {
        armedCalls.push(args);
        step = 2;
        return {structuredContent:{active:true,activation_id:'act-sp'}};
      }
      return {structuredContent:{active:false}};
    };
    const result=await trial.attempt('spider',0,{timeoutMs:1500});
    assert.equal(armedCalls.length, 1);
    assert.equal(armedCalls[0].combat_backend, 'lua');
    assert.equal(result.outcome,'low_damage_win');
  } finally { await rm(root,{recursive:true,force:true}); }
});

test('a neural beefalo pair handoff with no kill records the real failure immediately', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-pair-disengaged-'));
  try {
    const server = new EventEmitter();
    server.request = async ({op}) => op === 'trial_score' ? {...scoredHerd(),kills:0,player_kills:0} : {};
    const {trial, state} = await mockTrial(root, server);
    let step = 0;
    trial.observe = async () => {
      if (step === 0) state.observation.mobs = [];
      else if (step === 1) state.observation.mobs = [beef('A',4),beef('B',9)];
      else {
        state.observation.mobs = [beef('A',4),beef('B',9)];
        state.observation.combat_rl = { ...state.observation.combat_rl, active: false, last_receipt: { activation_id: 'act-fail', outcome: 'targets_lost', handoff_reason: 'targets_lost', kills_observed: [], damage_taken: 0 } };
      }
      if (step === 0) step = 1;
      return state;
    };
    trial.client.callTool = async ({name, arguments: args}) => {
      if (name === 'dst_combat_mode' && args.active) { step = 2; return {structuredContent:{active:true,activation_id:'act-fail'}}; }
      return {structuredContent:{active:false}};
    };
    const result = await trial.attempt('beefalo_pair', 0, {timeoutMs:2000});
    assert.equal(result.outcome, 'failed');
    assert.equal(result.client_confirmed_kills, 0);
  } finally { await rm(root,{recursive:true,force:true}); }
});

test('frankenpig_house hammers the house, equips spear, and hands off to neural combat_rl', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-house-handoff-'));
  try {
    let phase = 0, equips = 0, armed = 0;
    const server = new EventEmitter();
    server.request = async ({op}) => {
      if (op === 'trial_spawn') { phase = 1; return {}; }
      return op === 'trial_score' ? { house: {form: 'frankenpig', hammer_hits: 4, released: true,
        house_loot: {pigskin: 2}, resident_loot: {monstermeat: 2, pigskin: 1}},
        kills: 1, player_kills: 1, hits: 0, healing: 0, player_dead: false } : {};
    };
    const {trial, state} = await mockTrial(root, server);
    const o = state.observation;
    trial.observe = async () => {
      if (phase === 0) { o.targets = []; o.mobs = []; }
      else if (phase === 1) {
        o.inventory.equipped.hands = { prefab: 'hammer', percent: 1 };
        o.inventory.items = [{prefab: 'spear', item_id: 'weapon', percent: 1}];
        o.targets = [{prefab:'pighouse',action:'HAMMER',approach:{reachable:true},target_id:'house'}];
        o.mobs = [];
      } else if (phase === 2) {
        o.targets = [];
        o.mobs = [{prefab:'pigman',frankenpig:true,attackable:true,distance:2,target_id:'resident'}];
      } else if (phase === 3) {
        o.inventory.equipped.hands = { prefab: 'spear', percent: 1 };
        o.targets = [];
        o.mobs = [{prefab:'pigman',frankenpig:true,attackable:true,distance:2,target_id:'resident'}];
      } else {
        o.targets = [];
        o.mobs = [];
        o.combat_rl = { ...o.combat_rl, active: false, last_receipt: { activation_id: 'act-fp', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [{target_id:'resident',prefab:'pigman',frankenpig:true}], damage_taken: 0 } };
      }
      return state;
    };
    trial.client.callTool = async ({name, arguments: args}) => {
      if (name === 'dst_work') return {structuredContent:{id:'work'}};
      if (name === 'dst_action_status') {
        if (args.id === 'work') { phase = 2; return {structuredContent:{action:{id:'work',status:'succeeded',result:{action:'HAMMER',depleted:true}}}}; }
        phase = 3;
        return {structuredContent:{action:{id:'eq-1',status:'succeeded',result:{equipped:'spear'}}}};
      }
      if (name === 'dst_equip') { equips++; return {structuredContent:{id:'eq-1'}}; }
      if (name === 'dst_combat_mode' && args.active) { armed++; phase = 4; return {structuredContent:{active:true,activation_id:'act-fp'}}; }
      return {structuredContent:{active:false}};
    };
    const result = await trial.attempt('frankenpig_house', 0, {timeoutMs: 5000});
    assert.equal(equips, 1);
    assert.equal(armed, 1);
    assert.equal(result.outcome, 'low_damage_win');
    assert.equal(result.client_confirmed_kills, 1);
  } finally { await rm(root, {recursive:true,force:true}); }
});

test('manual takeover is retained and latched before any live reset or later gameplay command', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-takeover-'));
  try {
    const server = new EventEmitter(), operations = [];
    server.request = async ({ op }) => { operations.push(op); return op === 'trial_score' ? { hits: 0, kills: 0, player_kills: 0, healing: 0, player_dead: false, elapsed: 0.1 } : {}; };
    const { trial, state } = await mockTrial(root, server);
    const calls = [];
    trial.call = async (name, args) => {
      calls.push(name);
      if (name === 'dst_combat_mode' && args?.active) {
        state.observation.combat_rl = { ...state.observation.combat_rl, active: false, revoked_activation_id: 'act-mt', revoked_reason: 'Manual mouse input took control' };
        return { active: true, activation_id: 'act-mt' };
      }
      return { active: false };
    };
    const result = await trial.attempt('spider', 0);
    assert.equal(result.outcome, 'interrupted');
    assert.equal(result.interruption.kind, 'control_cancelled');
    assert.equal(result.interruption.source, 'combat_rl_revocation');
    assert.equal(result.interruption.restore_allowed, false);
    assert.deepEqual(calls, ['dst_combat_mode']);
    await assert.rejects(trial.restore(), /new explicit run/);
    await assert.rejects(trial.attempt('spider', 1), /new explicit run/);
    assert.equal(operations.includes('rollback'), false);
    assert.equal(JSON.parse(await readFile(join(root, 'attempts', result.round_id, 'result.json'), 'utf8')).interruption.kind, 'control_cancelled');
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('server shutdown records an interrupted unknown evaluation and skips trial_end and gameplay stop', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-shutdown-'));
  try {
    const server = new EventEmitter(), operations = [];
    server.request = async ({ op }) => { operations.push(op); assert.equal(op, 'trial_spawn'); server.stopping = true; return {}; };
    const { trial } = await mockTrial(root, server);
    const result = await trial.attempt('spider', 0);
    assert.equal(result.outcome, 'interrupted');
    assert.equal(result.interruption.kind, 'server_shutdown');
    assert.equal(result.evaluation_available, false);
    assert.equal(result.evaluator, null);
    assert.equal(result.hits, null);
    assert.equal(result.server_kills, null);
    assert.deepEqual(operations, ['trial_spawn']);
    await assert.rejects(trial.restore(), /new explicit run/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('a new owner appearing after combat prevents live cleanup and rollback', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-late-owner-'));
  try {
    const server = new EventEmitter();
    server.request = async () => { throw new Error('No server reset is permitted after takeover.'); };
    const { trial, state } = await mockTrial(root, server);
    trial.roundSession = 'same'; trial.roundOwnerIds = ['completed-trial-action'];
    state.active_action = 'new-user-action'; state.observation.local_control = { owner_id: 'new-user-action' };
    trial.action = async () => { throw new Error('No gameplay stop is permitted after takeover.'); };
    await assert.rejects(trial.restore(), /new explicit run/);
    assert.equal(trial.interruption.kind, 'control_replaced');
    assert.equal(trial.interruption.owner_id, 'new-user-action');
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('scoring refuses an old running bridge or native adapter revision', async () => {
  const runtime_build = await computeRuntimeBuild(), version = (await readFile(join(projectRoot, 'mod/modmain.lua'), 'utf8')).match(/local adapter_version = "([^"]+)"/)[1];
  const state = { runtime_build, observation: { adapter: { version } } };
  await verifyRuntimeBuild(state);
  await assert.rejects(verifyRuntimeBuild({ ...state, runtime_build: { ...runtime_build, sha256: 'stale' } }), /restart it/);
  await assert.rejects(verifyRuntimeBuild({ ...state, observation: { adapter: { version: 'old' } } }), /restart the client/);
});

test('Adapter 0.27.0 pins verified r8 (rev 15) dual-shard surface and caves Lua weight SHA-256 locks', async () => {
  assert.equal(
    await readExpectedLuaWeightsSha256({ shard: 'surface' }),
    'f783c7be6b8a688b372df346fccf9e8b3df5ebb14ae6d3fcd976f02eb6c28c77',
  );
  assert.equal(
    await readExpectedLuaWeightsSha256({ shard: 'caves' }),
    '7781c8a59083b8499e4444515e9c76359409e65c4ccd830658acdf9ba18045b0',
  );
});
