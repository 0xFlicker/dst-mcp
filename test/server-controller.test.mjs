import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { PassThrough, Writable } from 'node:stream';
import { mkdtemp, mkdir, readFile, rename, rm, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import fengari from 'fengari';
import { ConsoleMessages, CONTROL_MARKER, TRIAL_MARKER, operationLua, validateOperation, scenarios } from '../scripts/server-operations.mjs';
import { archiveSaveState, captureTrialBaseline, claimServerStorage, restoreTrialBaselineAfterExit, ServerController, verifyTrialManifest } from '../scripts/server-controller.mjs';
import { progressionOperation, verifyProgressionRestoration } from '../scripts/server-progression.mjs';

test('typed console operations reject arbitrary source and unauthorized fixtures', () => {
  assert.throws(() => validateOperation({ id: 'a', op: 'lua', source: 'c_godmode()' }), /Unsupported/);
  assert.throws(() => validateOperation({ id: 'a', op: 'status', source: 'x' }), /Unexpected/);
  assert.throws(() => validateOperation({ id: 'a', op: 'trial_prepare', run_id: 'run' }), /manifest/);
  assert.throws(() => operationLua({ id: 'a', op: 'rollback', world_id: 'world', snapshot_id: 0 }), /positive/);
  assert.throws(() => operationLua({ id: 'a', op: 'trial_spawn', run_id: 'run', round_id: 'round', scenario: 'beefalo_group', distance: 12, bearing: 0 }, { trial: true }), /groups/);
  assert.equal(scenarios.beefalo.length, 1);
  assert.match(operationLua({ id: 'a', op: 'shutdown' }), /c_shutdown\(true\)/);
  assert.match(operationLua({ id: 'a', op: 'shutdown' }, { trial: true }), /c_shutdown\(false\)/);
});

test('console parser preserves split messages and ignores echoed source', () => {
  const control = [], trial = [];
  const parser = new ConsoleMessages(value => control.push(value), value => trial.push(value));
  parser.push(`local print("${CONTROL_MARKER}"..json.encode(x))\n[00:01] ${CONTROL_MARKER}{"id":"a","ok":tr`);
  assert.equal(control.length, 0);
  parser.push(`ue,"result":{"saved":true}}\n${TRIAL_MARKER}{"kind":"mob_death"}\n`);
  assert.deepEqual(control, [{ id: 'a', ok: true, result: { saved: true } }]);
  assert.deepEqual(trial, [{ kind: 'mob_death' }]);
  assert.throws(() => parser.push(`${CONTROL_MARKER}{invalid}\n`), /Malformed/);
});

function fakeController(trial = false) {
  const child = new EventEmitter(), writes = [];
  child.pid = 100; child.stdout = new PassThrough(); child.stderr = new PassThrough();
  child.stdin = new Writable({ write(chunk, _encoding, done) { writes.push(chunk.toString()); done(); } });
  child.kill = () => child.emit('exit', null, 'SIGTERM');
  const server = new ServerController({ child, output: new PassThrough(), storageRoot: '/owned', clusterPath: '/owned/dst-dev/AgentDev', trialManifest: trial ? { run_id: 'run' } : null });
  return { server, child, writes };
}

test('controller serializes operations and protects duplicate and stale acknowledgments', async () => {
  const { server, child, writes } = fakeController();
  try {
    const first = server.request({ op: 'status', id: 'first' });
    assert.equal(server.request({ op: 'status', id: 'first' }), first);
    await assert.rejects(server.request({ op: 'snapshots', id: 'first' }), /reused/);
    const second = server.request({ op: 'status', id: 'second' });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(writes.length, 1);
    child.stdout.write(`${CONTROL_MARKER}{"id":"stale","ok":true}\n`);
    child.stdout.write(`${CONTROL_MARKER}{"id":"first","ok":true,"result":{"day":1}}\n`);
    assert.deepEqual(await first, { day: 1 });
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(writes.length, 2);
    child.stdout.write(`${CONTROL_MARKER}{"id":"first","ok":false,"error":"duplicate"}\n`);
    child.stdout.write(`${CONTROL_MARKER}{"id":"second","ok":true,"result":{"day":2}}\n`);
    assert.deepEqual(await second, { day: 2 });
  } finally { child.emit('exit', 0, null); }
});

test('timed out operation remains deduplicated with unknown outcome', async () => {
  const { server, child, writes } = fakeController();
  try {
    const request = { id: 'timeout', op: 'status' };
    await assert.rejects(server.request(request, { timeoutMs: 5 }), /outcome is unknown/);
    await assert.rejects(server.request(request), /outcome is unknown/);
    assert.equal(writes.length, 1);
  } finally { child.emit('exit', 0, null); }
});

test('shutdown requests native no-save for trials, but reports actual native save behavior', async () => {
  for (const trial of [true, false]) {
    const { server, child, writes } = fakeController(trial);
    const stopped = server.shutdown();
    assert.equal(writes.at(-1), `c_shutdown(${!trial})\n`);
    child.emit('exit', 0, null);
    assert.equal((await stopped).saved, true);
  }
});

test('immutable trial baseline restores only owned saves after archiving terminal state', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-baseline-'));
  try {
    const manifest = { kind: 'dst-combat-trial', version: 1, storage_root: root, run_id: 'run', baseline: { world_id: 'world', snapshot_id: 4 } };
    const manifestPath = join(root, 'trial-manifest.json'), cluster = join(root, 'dst-dev', 'AgentDev');
    const savedFile = join(cluster, 'Master', 'save', 'session', 'world');
    await mkdir(join(cluster, 'Master', 'save', 'session'), { recursive: true });
    await writeFile(savedFile, 'baseline-state');
    await writeFile(join(cluster, 'cluster_token.txt'), 'untouched-private-token');
    await writeFile(manifestPath, JSON.stringify(manifest));
    manifest.baseline.saved_state = await captureTrialBaseline(manifest);
    manifest.baseline.snapshot_id = 7;
    await writeFile(manifestPath, JSON.stringify(manifest));
    await writeFile(savedFile, 'terminal-death-state');
    const result = await restoreTrialBaselineAfterExit(root);
    assert.equal(result.baseline_restored, true);
    assert.equal(await readFile(savedFile, 'utf8'), 'baseline-state');
    assert.equal(await readFile(join(result.terminal_archive, 'save', 'session', 'world'), 'utf8'), 'terminal-death-state');
    assert.equal(await readFile(join(cluster, 'cluster_token.txt'), 'utf8'), 'untouched-private-token');
    assert.equal((await verifyTrialManifest(root)).baseline.snapshot_id, 4);
    await writeFile(join(root, 'prepared-baseline', 'save', 'session', 'world'), 'tampered');
    await writeFile(savedFile, 'later-terminal-state');
    await assert.rejects(restoreTrialBaselineAfterExit(root), /hash mismatch/);
    assert.equal(await readFile(savedFile, 'utf8'), 'later-terminal-state');
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('a failed startup restores the owned baseline after exit without reporting readiness', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-startup-exit-'));
  try {
    const manifest = { kind: 'dst-combat-trial', version: 1, storage_root: root, run_id: 'run', baseline: { world_id: 'world', snapshot_id: 4 } };
    const cluster = join(root, 'dst-dev', 'AgentDev'), master = join(cluster, 'Master'), profile = join(master, 'save', 'profile');
    await mkdir(join(master, 'save', 'session'), { recursive: true });
    await writeFile(profile, 'prepared-profile'); await writeFile(join(master, 'save', 'session', 'world'), 'prepared-world');
    await writeFile(join(root, 'trial-manifest.json'), JSON.stringify(manifest));
    manifest.baseline.saved_state = await captureTrialBaseline(manifest);
    await writeFile(join(root, 'trial-manifest.json'), JSON.stringify(manifest));
    const child = new EventEmitter(); child.pid = 123; child.stdout = new PassThrough(); child.stderr = new PassThrough();
    child.stdin = new PassThrough();
    const controller = new ServerController({ child, output: new PassThrough(), storageRoot: root, clusterPath: cluster, trialManifest: manifest, lease: await claimServerStorage(root) });
    child.emit('spawn'); child.stdout.write('Could not resolve authentication host\n');
    await writeFile(profile, 'failed-startup-profile');
    child.emit('exit', 0, null);
    const result = await controller.exit;
    assert.equal(controller.announced, undefined);
    assert.equal(result.baseline_restored, true);
    assert.equal(result.error, undefined);
    assert.equal(await readFile(profile, 'utf8'), 'prepared-profile');
    assert.equal(await readFile(join(result.terminal_archive, 'save', 'profile'), 'utf8'), 'failed-startup-profile');
    assert.equal(await readFile(join(master, 'save', 'session', 'world'), 'utf8'), 'prepared-world');
    await assert.rejects(readFile(join(root, 'server-owner.json')), /ENOENT/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('a process spawn error releases ownership without touching trial saves', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-spawn-error-'));
  try {
    const marker = join(root, 'save-sentinel'); await writeFile(marker, 'untouched');
    const child = new EventEmitter(); child.stdout = new PassThrough(); child.stderr = new PassThrough(); child.stdin = new PassThrough();
    const controller = new ServerController({ child, output: new PassThrough(), storageRoot: root, clusterPath: join(root, 'cluster'), trialManifest: { run_id: 'run' }, lease: await claimServerStorage(root) });
    child.emit('error', new Error('Executable could not be spawned'));
    const result = await controller.exit;
    assert.match(result.error, /could not be spawned/);
    assert.equal(result.baseline_restored, undefined);
    assert.equal(await readFile(marker, 'utf8'), 'untouched');
    await assert.rejects(readFile(join(root, 'terminal-saves')), /ENOENT/);
    await assert.rejects(readFile(join(root, 'server-owner.json')), /ENOENT/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('exclusive server storage ownership rejects duplicate launch and changed lock', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-owner-'));
  try {
    const lease = await claimServerStorage(root);
    await assert.rejects(claimServerStorage(root), /already has a server owner/);
    await lease.assertOwned(); await lease.release();
    const replacement = await claimServerStorage(root);
    await writeFile(join(root, 'server-owner.json'), JSON.stringify({ id: 'different-owner' }));
    await assert.rejects(replacement.release(), /ownership changed/);
    assert.equal(JSON.parse(await readFile(join(root, 'server-owner.json'), 'utf8')).id, 'different-owner');
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('trial handling refuses linked save ancestors and immutable or terminal archive roots', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-ancestor-')), outside = await mkdtemp(join(tmpdir(), 'dst-outside-'));
  try {
    const manifest = { kind: 'dst-combat-trial', version: 1, storage_root: root, run_id: 'run', baseline: { world_id: 'world', snapshot_id: 4 } };
    const manifestPath = join(root, 'trial-manifest.json'), master = join(root, 'dst-dev', 'AgentDev', 'Master');
    await mkdir(join(master, 'save'), { recursive: true }); await writeFile(join(master, 'save', 'world'), 'baseline');
    await writeFile(manifestPath, JSON.stringify(manifest));
    manifest.baseline.saved_state = await captureTrialBaseline(manifest);
    await writeFile(manifestPath, JSON.stringify(manifest));
    await rename(master, join(outside, 'Master')); await symlink(join(outside, 'Master'), master);
    await assert.rejects(captureTrialBaseline(manifest), /real directories/);
    await assert.rejects(restoreTrialBaselineAfterExit(root), /real directories/);
    assert.equal(await readFile(join(outside, 'Master', 'save', 'world'), 'utf8'), 'baseline');
    await unlink(master); await rename(join(outside, 'Master'), master);
    await rename(join(root, 'prepared-baseline'), join(outside, 'baseline')); await symlink(join(outside, 'baseline'), join(root, 'prepared-baseline'));
    await assert.rejects(restoreTrialBaselineAfterExit(root), /real directories/);
    await unlink(join(root, 'prepared-baseline')); await rename(join(outside, 'baseline'), join(root, 'prepared-baseline'));
    await symlink(outside, join(root, 'terminal-saves'));
    await assert.rejects(restoreTrialBaselineAfterExit(root), /real directories/);
    assert.equal(await readFile(join(master, 'save', 'world'), 'utf8'), 'baseline');
  } finally { await rm(root, { recursive: true, force: true }); await rm(outside, { recursive: true, force: true }); }
});

test('progression rollback archives owned saves without token and refuses links', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-control-'));
  try {
    const cluster = join(root, 'cluster');
    await mkdir(join(cluster, 'Master', 'save', 'session'), { recursive: true });
    await writeFile(join(cluster, 'Master', 'save', 'session', 'world'), 'saved-world');
    await writeFile(join(cluster, 'cluster_token.txt'), 'private-token');
    const archive = join(root, 'archive');
    await archiveSaveState(cluster, archive, { world_id: 'w', snapshot_id: 5 });
    assert.equal(await readFile(join(archive, 'save', 'session', 'world'), 'utf8'), 'saved-world');
    await assert.rejects(readFile(join(archive, 'cluster_token.txt')), /ENOENT/);
    await symlink(join(cluster, 'cluster_token.txt'), join(cluster, 'Master', 'save', 'link'));
    await assert.rejects(archiveSaveState(cluster, join(root, 'unsafe'), {}), /symbolic links/);
    await assert.rejects(archiveSaveState(cluster, join(cluster, 'archive'), {}), /outside/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('trial manifest binds operations to its own real storage directory', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-manifest-'));
  try {
    const manifest = { kind: 'dst-combat-trial', version: 1, storage_root: root, run_id: 'run' };
    await writeFile(join(root, 'trial-manifest.json'), JSON.stringify(manifest));
    assert.deepEqual(await verifyTrialManifest(root), manifest);
    await writeFile(join(root, 'trial-manifest.json'), JSON.stringify({ ...manifest, storage_root: '/other' }));
    await assert.rejects(verifyTrialManifest(root), /does not match/);
  } finally { await rm(root, { recursive: true, force: true }); }
});

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
function runLua(source) {
  const state = lauxlib.luaL_newstate(); lualib.luaL_openlibs(state);
  try {
    const result = lauxlib.luaL_dostring(state, to_luastring(source));
    assert.equal(result, lua.LUA_OK, result === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
  } finally { lua.lua_close(state); }
}

test('native snapshot metadata keeps multiple returns and checkpoint waits for save callback', () => {
  const operation = operationLua({ id: 'save', op: 'checkpoint' });
  runLua(`
    json = {decode=function() return {id="save",op="checkpoint"} end, encode_compliant=function(v) LAST=v; return "{}" end}
    print=function() end
    TheWorld={ismastersim=true}
    TheNet={GetSessionIdentifier=function() return "world" end, IsOnlineMode=function() return true end,
      ListSnapshots=function() return {{snapshot_id=9,world_file="save/world"}} end}
    TheSim={GetPersistentString=function(_,path,cb) assert(path=="save/world.meta"); cb(true,"metadata") end}
    RunInSandbox=function(value) return true,{clock={cycles=3,phase="dusk"},seasons={season="autumn"}} end
    ShardGameIndex={SaveCurrent=function(_,cb) SAVED=cb end}
    ${operation}
    assert(LAST==nil, "checkpoint acknowledged before native completion")
    SAVED()
    assert(LAST.ok and LAST.result.snapshots[1].day==4 and LAST.result.snapshots[1].snapshot_id==9)
  `);
});

test('native operation state works under DST strict undeclared global checks', () => {
  const operation = operationLua({ id: 'prepare', op: 'trial_prepare', run_id: 'run' }, { trial: true });
  runLua(`
    local packet
    json={decode=function() return {id="prepare",op="trial_prepare",run_id="run"} end,encode_compliant=function(value) packet=value; return "{}" end}
    print=function() end
    TheNet={GetSessionIdentifier=function() return "world" end}
    TheWorld={ismastersim=true,state={cycles=0,phase="day",season="autumn"},PushEvent=function() end}
    AllPlayers={{prefab="wilson",HasTag=function() return false end,components={health={IsDead=function() return false end},inventory={GiveItem=function() end,Equip=function() end}}}}
    SpawnPrefab=function(name) return {prefab=name} end
    setmetatable(_G,{__index=function(_,key) error("variable '"..key.."' is not declared") end,__newindex=function(_,key) error("assign to undeclared "..key) end})
    ${operation}
    assert(packet.ok and rawget(_G,"_DST_MCP_TRIAL").run_id=="run")
    ${operation}
    assert(packet.ok, "duplicate command must replay prior result")
    setmetatable(_G,nil)
  `);
});

test('native rollback refuses missing snapshot and selects exact identity before reset', () => {
  const operation = operationLua({ id: 'rollback', op: 'rollback', world_id: 'world', snapshot_id: 8 });
  runLua(`
    json = {decode=function() return {id="rollback",op="rollback",world_id="world",snapshot_id=8} end, encode_compliant=function(v) LAST=v; return "{}" end}
    print=function() end
    TheWorld={PushEvent=function() end, DoTaskInTime=function(_,delay,cb) RESET=cb end}
    TheNet={GetSessionIdentifier=function() return "world" end, IsOnlineMode=function() return true end,
      ListSnapshots=function() return {{snapshot_id=8,world_file="save/world"}} end,
      TruncateSnapshots=function(_,world,id) assert(world=="world" and id==8); TRUNCATED=true end}
    c_reset=function() assert(TRUNCATED); DID_RESET=true end
    ${operation}
    assert(LAST.ok and LAST.result.state=="restarting" and not DID_RESET)
    RESET(); assert(DID_RESET)
    _DST_MCP_OPS=nil; TheNet.ListSnapshots=function() return {} end
    ${operation}
    assert(not LAST.ok and string.find(LAST.error,"no longer exists"))
  `);
});

test('all fixed trial templates compile as Lua', () => {
  for (const op of ['trial_prepare', 'trial_resume', 'trial_spawn', 'trial_score', 'trial_end']) {
    const input = { id: 'compile', op, run_id: 'run' };
    if (['trial_spawn', 'trial_score', 'trial_end'].includes(op)) input.round_id = 'round';
    if (op === 'trial_spawn') Object.assign(input, { scenario: 'tallbird', distance: 12, bearing: 90 });
    const source = operationLua(input, { trial: true });
    runLua(`assert(load([==[${source}]==]))`);
  }
});

test('single beefalo fixture rejects a nearby herd member before spawning', () => {
  const source = operationLua({ id: 'fixture', op: 'trial_spawn', run_id: 'run', round_id: 'round', scenario: 'beefalo', distance: 12, bearing: 0 }, { trial: true });
  runLua(`
    json={decode=function() return {id="fixture",op="trial_spawn",run_id="run",round_id="round",scenario="beefalo",distance=12,bearing=0,prefabs={"beefalo"}} end,
      encode_compliant=function(v) LAST=v; return "{}" end}
    print=function() end
    _DST_MCP_TRIAL={run_id="run"}
    AllPlayers={{prefab="wilson",HasTag=function() return false end,components={health={IsDead=function() return false end}},
      Transform={GetWorldPosition=function() return 0,0,0 end}}}
    TheWorld={ismastersim=true,state={phase="day"}}
    TheSim={FindEntities=function(_,x,y,z,radius) assert(radius==70); return {{prefab="beefalo",HasTag=function() return false end}} end}
    SpawnPrefab=function() SPAWNED=true end
    ${source}
    assert(not LAST.ok and string.find(LAST.error,"contaminate") and not SPAWNED)
  `);
});

test('independent evaluator credits fixture deaths only to the trial survivor', () => {
  const source = operationLua({ id: 'fixture', op: 'trial_spawn', run_id: 'run', round_id: 'round', scenario: 'spiders', distance: 12, bearing: 0 }, { trial: true });
  runLua(`
    json={decode=function() return {id="fixture",op="trial_spawn",run_id="run",round_id="round",scenario="spiders",distance=12,bearing=0,prefabs={"spider","spider","spider"}} end,
      encode_compliant=function(v) LAST=v; return "{}" end}
    print=function() end
    _DST_MCP_TRIAL={run_id="run"}
    local player={prefab="wilson",HasTag=function() return false end,components={health={IsDead=function() return false end}},
      Transform={GetWorldPosition=function() return 0,0,0 end},ListenForEvent=function() end}
    AllPlayers={player}
    TheWorld={ismastersim=true,state={phase="day"},Map={IsPassableAtPoint=function() return true end},Pathfinder={IsClear=function() return true end}}
    TheSim={FindEntities=function() return {} end}
    GetTime=function() return 1 end
    local mobs={}
    SpawnPrefab=function(prefab)
      local mob={prefab=prefab,GUID=#mobs+1,Transform={SetPosition=function() end},ListenForEvent=function(self,event,fn) assert(event=="death"); self.ondeath=fn end}
      mobs[#mobs+1]=mob; return mob
    end
    ${source}
    assert(LAST.ok)
    mobs[1].ondeath(mobs[1],{afflicter={prefab="pigman"}})
    mobs[2].ondeath(mobs[2],{afflicter=player})
    mobs[3].ondeath(mobs[3],{})
    assert(_DST_MCP_TRIAL.round.kills==3 and _DST_MCP_TRIAL.round.player_kills==1)
  `);
});

test('progression verification requires new session, same survivor, selected clock', () => {
  const before = { session: 'old', observation: { player: { prefab: 'wilson' } } };
  const restored = { connected: true, session: 'new', lifecycle: 'in_game', observation: { player: { prefab: 'wilson' }, world: { day: 3, phase: 'day' } } };
  assert.equal(verifyProgressionRestoration(before, restored, { day: 3, phase: 'day' }).session, 'new');
  assert.throws(() => verifyProgressionRestoration(before, { ...restored, session: 'old' }, { day: 3, phase: 'day' }), /new connected/);
  assert.throws(() => verifyProgressionRestoration(before, { ...restored, lifecycle: 'character_select' }, { day: 3, phase: 'day' }), /fresh character/);
  assert.throws(() => verifyProgressionRestoration(before, restored, { day: 2, phase: 'day' }), /clock differs/);
});

test('progression rollback retains before/after evidence and returns only verified restoration', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-rollback-'));
  try {
    const order = [], checkpoint = { snapshot_id: 4, day: 3, phase: 'day' };
    const server = { storageRoot: root, async request(request) {
      order.push(request.op);
      if (request.op === 'snapshots') return { world_id: 'world', snapshots: [checkpoint] };
      if (request.op === 'rollback') { assert.ok(await readFile(join(root, 'rollback-evidence', 'rollback', 'before.json'))); return { state: 'restarting' }; }
      if (request.op === 'status') return { world_id: 'world', day: 3, phase: 'day' };
      throw new Error('Unexpected request');
    } };
    let reads = 0;
    const client = { async callTool({ name }) {
      assert.equal(name, 'dst_observe'); reads += 1;
      return { structuredContent: { connected: true, session: reads === 1 ? 'old' : 'new', lifecycle: 'in_game', observation: { player: { prefab: 'wilson' }, world: { day: reads === 1 ? 8 : 3, phase: 'day' } } } };
    } };
    const request = { id: 'rollback', op: 'rollback', world_id: 'world', snapshot_id: 4 };
    const pending = progressionOperation(server, request, { client });
    assert.equal(progressionOperation(server, request, { client }), pending);
    const value = await pending;
    assert.equal(value.result.state, 'restored');
    assert.deepEqual(order, ['snapshots', 'rollback', 'status']);
    assert.equal(JSON.parse(await readFile(join(root, 'rollback-evidence', 'rollback', 'restored.json'), 'utf8')).verified.session, 'new');
  } finally { await rm(root, { recursive: true, force: true }); }
});
