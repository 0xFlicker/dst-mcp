import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { PassThrough, Writable } from 'node:stream';
import { mkdtemp, mkdir, readFile, rename, rm, symlink, unlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import fengari from 'fengari';
import { ConsoleMessages, CONTROL_MARKER, TRIAL_MARKER, operationConsoleRecords, operationLua, validateOperation, scenarios } from '../scripts/server-operations.mjs';
import { archiveSaveState, captureTrialBaseline, claimServerStorage, restoreTrialBaselineAfterExit, ServerController, verifyTrialManifest } from '../scripts/server-controller.mjs';
import { progressionOperation, verifyProgressionRestoration } from '../scripts/server-progression.mjs';
import { CaveCluster } from '../scripts/server-caves.mjs';

test('typed console operations reject arbitrary source and unauthorized fixtures', () => {
  assert.throws(() => validateOperation({ id: 'a', op: 'lua', source: 'c_godmode()' }), /Unsupported/);
  assert.throws(() => validateOperation({ id: 'a', op: 'status', source: 'x' }), /Unexpected/);
  assert.throws(() => validateOperation({ id: 'a', op: 'trial_prepare', run_id: 'run' }), /manifest/);
  assert.throws(() => operationLua({ id: 'a', op: 'rollback', world_id: 'world', snapshot_id: 0 }), /positive/);
  assert.throws(() => operationLua({ id: 'a', op: 'trial_spawn', run_id: 'run', round_id: 'round', scenario: 'beefalo_group', distance: 12, bearing: 0 }, { trial: true }), /Unknown combat scenario/);
  assert.equal(scenarios.beefalo.length, 1);
  for (const name of ['beefalo_pair', 'beefalo_pair_dusk']) assert.deepEqual(scenarios[name], ['beefalo', 'beefalo']);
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

function fakeController(trial = false, overrides = {}) {
  const child = new EventEmitter(), writes = [];
  child.pid = 100; child.stdout = new PassThrough(); child.stderr = new PassThrough();
  child.stdin = new Writable({ write(chunk, _encoding, done) { writes.push(chunk.toString()); done(); } });
  child.kill = () => child.emit('exit', null, 'SIGTERM');
  const server = new ServerController({ child, output: new PassThrough(), storageRoot: '/owned', clusterPath: '/owned/dst-dev/AgentDev', trialManifest: trial ? { run_id: 'run' } : null, ...overrides });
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

test('cave cluster requires peer connections and both new world snapshots before reporting a clean save', async t => {
  const storageRoot = await mkdtemp(join(tmpdir(), 'dst-shards-root-'));
  t.after(() => rm(storageRoot, { recursive: true, force: true }));
  const clusterPath = join(storageRoot, 'dst-dev', 'AgentDev');
  await mkdir(clusterPath, { recursive: true });
  const master = fakeController(false, { paired: true, storageRoot, clusterPath });
  const caves = fakeController(false, { paired: true, storageRoot, clusterPath, shard: 'Caves', port: 11000 });
  let released = false;
  const cluster = new CaveCluster(master.server, caves.server, { release: async () => { released = true; } }, () => {});
  for (const [shard, port] of [[master, 10999], [caves, 11000]]) {
    shard.child.stdout.write(`Online Server Started on port: ${port}\nTelling Client our new session identifier:\n`);
    assert.equal(shard.server.announced, undefined);
  }
  master.child.stdout.write('World 2(Caves) is now connected\n');
  caves.child.stdout.write('World 1(Master) is now connected\n');
  await cluster.ready;
  await assert.rejects(cluster.request({ op: 'trial_prepare', run_id: 'run' }), /Unsupported paired cave cluster operation/);
  await assert.rejects(progressionOperation(cluster, { op: 'rollback', world_id: 'world', snapshot_id: 1 }), /Paired checkpoint not found/);
  const stop = cluster.request({ op: 'shutdown' });
  for (const shard of [master, caves]) {
    assert.deepEqual(shard.writes, ['c_shutdown(true)\n']);
    const world = join(clusterPath, shard.server.shard, 'save/session/AA11');
    await mkdir(world, { recursive: true });
    await writeFile(join(world, '0000000002'), 'world');
    await writeFile(join(world, '0000000002.meta'), 'metadata');
    shard.child.stdout.write('Serializing world: session/AA11/0000000002\n');
    shard.child.emit('exit', 0, null);
  }
  const result = await stop;
  assert.equal(result.saved, true);
  assert.equal(result.shards.Caves.snapshot, 'session/AA11/0000000002');
  assert.equal(released, true);
});

test('an unexpected shard exit stops the other shard and reports an incomplete save', async () => {
  const master = fakeController(false, { paired: true });
  const caves = fakeController(false, { paired: true, shard: 'Caves', port: 11000 });
  let releases = 0;
  const cluster = new CaveCluster(master.server, caves.server, { release: async () => { ++releases; } }, () => {});
  caves.child.emit('exit', 1, null);
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(master.writes, ['c_shutdown(true)\n']);
  assert.equal(releases, 0);
  master.child.emit('exit', 0, null);
  const result = await cluster.exit;
  assert.equal(result.code, 1);
  assert.equal(result.saved, false);
  assert.match(result.shards.Master.error, /did not serialize/);
  assert.equal(releases, 1);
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
    await rename(master, join(outside, 'Master'));
    await symlink(join(outside, 'Master'), master, 'junction');
    await assert.rejects(captureTrialBaseline(manifest), /real directories/);
    await assert.rejects(restoreTrialBaselineAfterExit(root), /real directories/);
    assert.equal(await readFile(join(outside, 'Master', 'save', 'world'), 'utf8'), 'baseline');
    await unlink(master); await rename(join(outside, 'Master'), master);
    await rename(join(root, 'prepared-baseline'), join(outside, 'baseline'));
    await symlink(join(outside, 'baseline'), join(root, 'prepared-baseline'), 'junction');
    await assert.rejects(restoreTrialBaselineAfterExit(root), /real directories/);
    await unlink(join(root, 'prepared-baseline')); await rename(join(outside, 'baseline'), join(root, 'prepared-baseline'));
    await symlink(outside, join(root, 'terminal-saves'), 'junction');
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
    const link = join(cluster, 'Master', 'save', 'link');
    if (process.platform === 'win32') await symlink(archive, link, 'junction');
    else await symlink(join(cluster, 'cluster_token.txt'), link, 'file');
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

test('native rollback resolves the selected identity to the correct native count and reports the loaded checkpoint', () => {
  const operation = operationLua({ id: 'rollback', op: 'rollback', world_id: 'world', snapshot_id: 8 });
  const status = operationLua({ id: 'inspect', op: 'status' });
  runLua(`
    local request = {id="rollback",op="rollback",world_id="world",snapshot_id=8}
    json = {decode=function() return request end, encode_compliant=function(v) LAST=v; return "{}" end}
    print=function() end
    local recent = true
    GetTime = function() return 100 end
    TheWorld={ismastershard=true,state={cycles=5,phase="day",season="autumn"},PushEvent=function() end,
      net={components={autosaver={GetLastSaveTime=function() return recent and 99 or 70 end}}}}
    local saves = {{snapshot_id=15},{snapshot_id=12},{snapshot_id=8}}
    TheNet={GetSessionIdentifier=function() return "world" end, IsOnlineMode=function() return true end,
      ListSnapshots=function() return saves end}
    local calls = 0
    WorldRollbackFromSim=function(count)
      calls = calls + 1
      local chosen = count == 0 and 1 or (recent and count + 1 or count)
      assert(saves[chosen].snapshot_id == 8)
    end
    ${operation}
    assert(LAST.ok and LAST.result.rollback_count==2 and calls==1)
    _DST_MCP_OPS=nil; recent=false
    ${operation}
    assert(LAST.ok and LAST.result.rollback_count==3 and calls==2)
    _DST_MCP_OPS=nil; saves={{snapshot_id=8}}
    ${operation}
    assert(LAST.ok and LAST.result.rollback_count==0 and calls==3)
    _DST_MCP_OPS=nil; saves={}
    ${operation}
    assert(not LAST.ok and string.find(LAST.error,"no longer exists") and calls==3)
    saves={{snapshot_id=8}}
    EQUIPSLOTS={HANDS="hands"}
    AllPlayers={{prefab="wilson",HasTag=function() return false end,components={health={currenthealth=150},
      inventory={itemslots={[1]={},[4]={}},GetEquippedItem=function(_,slot) assert(slot=="hands"); return {prefab="hammer"} end}}}}
    request={id="inspect",op="status"}
    ${status}
    assert(LAST.ok and LAST.result.current_snapshot_id==8 and LAST.result.health==150 and not LAST.result.ghost)
    assert(LAST.result.hands=="hammer" and LAST.result.main_slots_used==2)
  `);
});

test('all fixed trial templates compile as Lua', () => {
  for (const op of ['trial_prepare', 'trial_resume', 'trial_place_arena', 'trial_passage_kit', 'trial_spawn', 'trial_score', 'trial_end',
    'trial_provision_setup', 'trial_provision_score', 'trial_provision_end']) {
    const input = { id: 'compile', op, run_id: 'run' };
    if (!['trial_prepare', 'trial_resume', 'trial_place_arena', 'trial_passage_kit'].includes(op)) input.round_id = 'round';
    if (op === 'trial_passage_kit') input.scenario = 'nightmare_mixed';
    if (op === 'trial_spawn') Object.assign(input, { scenario: 'tallbird', distance: 12, bearing: 90 });
    if (op === 'trial_provision_setup') Object.assign(input, { scenario: 'mole_loose', bearing: 90 });
    const source = operationLua(input, { trial: true });
    runLua(`assert(load([==[${source}]==]))`);
  }
  const comparison = operationLua({ id: 'compare', op: 'trial_spawn', run_id: 'run', round_id: 'round',
    scenario: 'beefalo', distance: 12, bearing: 0, comparison_weapon: 'axe' }, { trial: true });
  runLua(`assert(load([==[${comparison}]==]))`);
});

test('large native arena commands cross the console in short acknowledged lines and execute once', async () => {
  const q={id:'load',op:'trial_spawn',run_id:'run',round_id:'round',scenario:'clockwork_trio',distance:12,bearing:0};
  const records=operationConsoleRecords(q,{trial:true});
  assert.ok(records.length>2);
  assert.ok(records.every(r=>Buffer.byteLength(r.source)<3800 && !r.source.includes('\n')));
  const {server,child,writes}=fakeController(true);
  try{
    const result=server.request(q);
    for(const [index,record] of records.entries()){
      await new Promise(resolve=>setImmediate(resolve));
      assert.equal(writes.length,index+1);
      assert.equal(writes[index],record.source+'\n');
      child.stdout.write(CONTROL_MARKER+JSON.stringify({id:record.id,ok:true,result:index===records.length-1?{spawned:true}:undefined})+'\n');
    }
    assert.deepEqual(await result,{spawned:true});
    assert.deepEqual(await server.request(q),{spawned:true});
    assert.equal(writes.length,records.length);
  }finally{child.emit('exit',0,null);}

  const chunks=records.slice(0,-1);
  const final=records.at(-1).source;
  // Compile the exact reconstructed program; stop at its missing world with
  // a short parseable negative acknowledgment instead of echoing the source.
  runLua(`
    print=function()end
    json={encode_compliant=function(v)LAST=v;return "{}" end,decode=function()return {id="load",run_id="run"} end}
    local compiled
    loadstring=function(s,n) compiled=s;return load(s,n) end
    ${chunks.slice(0,-1).map(r=>r.source).join('\n')}
    ${final}
    assert(not LAST.ok and LAST.id=="load" and not compiled and LAST.error:find("Incomplete console program"))
    ${chunks.map(r=>r.source).join('\n')}
    ${final}
    assert(compiled==[==[${operationLua(q,{trial:true})}]==])
    assert(LAST.ok==false and LAST.id=="load" and #LAST.error<450 and LAST.error:find("Trial identity"))
  `);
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

for (const scenario of ['shadow_trio', 'clockwork_trio']) {
  test(`scored ${scenario} preserves native behavior and accounts for the cause of each death`, () => {
    const make = op => operationLua({ id: op, op, run_id:'run', round_id:'round',
      ...(op === 'trial_spawn' ? { scenario, distance:12, bearing:0 } : {}) }, { trial:true });
    const prefabs = scenarios[scenario].map(p => JSON.stringify(p)).join(',');
    runLua(`
      local req={id="trial_spawn",op="trial_spawn",run_id="run",round_id="round",scenario="${scenario}",distance=12,bearing=0,prefabs={${prefabs}}}
      json={decode=function() return req end,encode_compliant=function(v) LAST=v;return "{}" end}
      local clock=1; print=function() end; GetTime=function() return clock end
      _DST_MCP_TRIAL={run_id="run"}
      local original={1,2}; TUNING={SANITYMONSTERS_MAXPOP=original}
      local hand={prefab="axe"}
      local inventory={GetEquippedItem=function()return hand end,FindItems=function(_,test)return test(hand) and {hand} or {} end,
        GiveItem=function(s,item) assert(not s.spare);s.spare=item end,GetItemSlot=function(s,item)return s.spare==item and 1 or nil end}
      EQUIPSLOTS={HANDS="hands"}
      local sanity={current=200,sets=0,IsInsanityMode=function() return true end,IsInsane=function(s)return s.current<35 or nil end,
        SetPercent=function(s,v) s.sets=s.sets+1; s.current=v*200 end}
      local p={prefab="wilson",components={inventory=inventory,sanity=sanity,health={IsDead=function() return false end}},
        HasTag=function()return false end, Transform={GetWorldPosition=function()return 0,0,0 end},
        ListenForEvent=function(self,name,fn)self[name]=fn end, RemoveEventCallback=function()end,
        DoPeriodicTask=function(self,_,fn)self.sample=fn;return {Cancel=function()self.cancelled=true end} end}
      AllPlayers={p}
      local nearby={};local mobs={}
      TheSim={FindEntities=function(_,x,y,z,r,must) if must then return nearby else return {} end end}
      TheWorld={ismastersim=true,state={phase="day"},Map={IsPassableAtPoint=function()return true end},Pathfinder={IsClear=function()return true end}}
      SpawnPrefab=function(name)
        if name=="axe" then return {prefab=name,components={finiteuses={GetUses=function()return 100 end}}} end
        local mob={prefab=name,GUID=#mobs+1,components={health={IsDead=function(s)return s.dead==true end},combat={target=p}},
          IsValid=function()return true end,Transform={SetPosition=function(self,x,y,z)self.x=x;self.z=z end},
          ListenForEvent=function(self,name,fn)self[name]=fn end}
        mobs[#mobs+1]=mob; nearby[#nearby+1]=mob;return mob
      end
      ${make('trial_spawn')}
      assert(LAST.ok);local round=_DST_MCP_TRIAL.round
      if req.scenario=="shadow_trio" then
        assert(not inventory.spare and not round.onreserveequip)
        assert(sanity.sets==1 and sanity.current==0 and TUNING.SANITYMONSTERS_MAXPOP[2]==0)
        mobs[1].components.health.dead=true;mobs[1].death(mobs[1],{afflicter=p});mobs[1].onremove(mobs[1])
        mobs[2].onremove(mobs[2]);sanity.current=40
        nearby[#nearby+1]={prefab="terrorbeak"};p.sample();p.sample()
        assert(round.shadow.initial_sanity==0 and round.shadow.sanity==40 and round.shadow.insane==false)
        assert(round.shadow.removed_alive==1 and round.shadow.extra_shadows==1 and round.kills==1 and round.player_kills==1)
      else
        assert(sanity.sets==0 and mobs[3].Transform.x>mobs[2].Transform.x and mobs[3].Transform.z==mobs[2].Transform.z)
        local knight,bishop,rook=mobs[1],mobs[2],mobs[3]
        local reserve=round.clockwork.reserve_axe
        assert(inventory.spare and reserve.starting_uses==100 and reserve.hits==0 and not reserve.equipped_at)
        p.equip(p,{item=hand});assert(not reserve.equipped_at)
        for _,mob in ipairs(mobs) do
          mob.Transform.GetWorldPosition=function(t)return t.x,0,t.z end
          mob.GetPhysicsRadius=function()return 0.5 end
        end
        rook.sg={HasStateTag=function(s,tag)return s.charging and tag=="running_collides" end}
        rook.components.combat.GetHitRange=function()return 2 end
        rook.Transform.GetRotation=function()return 0 end
        rook.GetAngleToPoint=function(_,x,y,z)return x>=rook.Transform.x and 0 or 180 end
        DiffAngle=function(a,b)return math.abs(a-b) end
        bishop.Transform:SetPosition(rook.Transform.x+2,0,rook.Transform.z)
        knight.Transform:SetPosition(rook.Transform.x-1,0,rook.Transform.z)
        local charges=round.clockwork.charges
        p.sample();assert(charges.samples==0 and next(charges.closest_forward)==nil)
        rook.sg.charging=true;p.sample()
        local pass=charges.closest_forward["3:2"]
        assert(charges.samples==1 and pass.in_range and pass.distance==2 and pass.reach==2.5 and pass.angle==0)
        assert(pass.rook_x==rook.Transform.x and pass.target_x==bishop.Transform.x and pass.heading==0)
        assert(not pass.rook_targeting_defender and not pass.defender_targeting_rook and not charges.closest_forward["3:1"])
        bishop.Transform:SetPosition(rook.Transform.x+3,0,rook.Transform.z)
        knight.components.health.dead=true;knight.Transform:SetPosition(rook.Transform.x+1,0,rook.Transform.z)
        p.sample();assert(charges.closest_forward["3:2"]==pass and not charges.closest_forward["3:1"] and round.clockwork.rook_hits==0)
        mobs[2].attacked(mobs[2],{attacker=p,damageresolved=27})
        mobs[1].attacked(mobs[1],{attacker=mobs[3],damageresolved=60})
        mobs[2].attacked(mobs[2],{attacker={prefab="rook"},damageresolved=60})
        mobs[2].attacked(mobs[2],{attacker=mobs[3],damageresolved=0})
        clock=3
        local function strike(mob,weapon,damage,direct,redirected)
          p.onhitother(p,{target=mob,weapon={prefab=weapon},damageresolved=damage,from_doattack=direct,redirected=redirected})
        end
        strike(bishop,"axe",27.2,true);strike(bishop,"axe",0,true);strike(knight,"spear",34,true)
        strike(knight,"axe",27.2,false);strike(knight,"axe",27.2,true,bishop);strike({GUID=99},"axe",27.2,true)
        clock=5
        mobs[1].death(mobs[1],{afflicter=mobs[3]});mobs[2].death(mobs[2],{afflicter={prefab="rook"}});mobs[3].death(mobs[3],{afflicter=p})
        p.equip(p,{item=inventory.spare})
        p.onhitother(p,{target=rook,weapon=inventory.spare,damageresolved=20,from_doattack=true})
        assert(reserve.equipped_at==4 and reserve.hits==1)
        clock=8;strike(rook,"axe",27.2,true)
        p.attacked(p,{attacker=mobs[3],damageresolved=9})
        assert(round.clockwork.first_wilson_hit=="bishop" and round.clockwork.rook_hits==1 and round.clockwork.rook_damage==60)
        assert(round.clockwork.hits_on_wilson.rook==1 and round.clockwork.rook_kills==1 and round.kills==3 and round.player_kills==1)
      end
      req.id="trial_score";req.op="trial_score"; ${make('trial_score')}
      assert(LAST.ok and LAST.result.targets and LAST.result.player_kills==1)
      local axe=LAST.result.axe_offense
      if req.scenario=="clockwork_trio" then
        assert(axe.hits==2 and axe.damage==47.2 and axe.seconds==4 and axe.damage_per_second==11.8)
        assert(axe.by_target["1"].hits==0 and axe.by_target["2"].prefab=="bishop" and axe.by_target["2"].first_hit==2)
        assert(axe.by_target["3"].hits==1 and axe.by_target["3"].last_hit==4)
      else assert(axe.hits==0 and axe.damage_per_second==nil) end
      req.id="trial_end";req.op="trial_end"; ${make('trial_end')}
      assert(LAST.ok and TUNING.SANITYMONSTERS_MAXPOP==original)
      assert(p.cancelled)
      if req.scenario=="shadow_trio" then assert(sanity.sets==1 and sanity.current==40) end
    `);
  });
}

test('dusk herd fixture observes natural shared pursuit, a split before either death, and the phase of a confirmed counter-hit', () => {
  const q = { id:'fixture', op:'trial_spawn', run_id:'run', round_id:'round', scenario:'beefalo_pair_dusk', distance:12, bearing:0 };
  const source = operationLua(q, {trial:true});
  runLua(`
    local req={id="fixture",op="trial_spawn",run_id="run",round_id="round",scenario="beefalo_pair_dusk",distance=12,bearing=0,prefabs={"beefalo","beefalo"}}
    json={decode=function() return req end,encode_compliant=function(v) LAST=v;return "{}" end}
    print=function() end
    _DST_MCP_TRIAL={run_id="run"}
    local t, remaining = 10, 210
    GetTime=function() return t end
    FRAMES=1/30
    local p={prefab="wilson",listeners={},HasTag=function() return false end,components={health={IsDead=function() return false end}},
      ListenForEvent=function(self,name,fn) self.listeners[name]=fn end,Transform={GetWorldPosition=function() return 0,0,0 end}}
    function p:DoPeriodicTask(_,fn) self.poll=fn;return {Cancel=function() end} end
    local supplies={}
    p.components.inventory={GiveItem=function(_,item) supplies[item.prefab]=item.stack or 1 end}
    AllPlayers={p}
    TheWorld={ismastersim=true,state={phase="day"},Map={IsPassableAtPoint=function() return true end},Pathfinder={IsClear=function() return true end}}
    TheWorld.PushEvent=function(self,name,phase) assert(name=="ms_setphase");self.state.phase=phase end
    TheWorld.net={components={clock={GetTimeUntilPhase=function() return remaining end,
      LongUpdate=function(_,dt) remaining=remaining-dt end}}}
    TheSim={FindEntities=function() return {} end}
    local mobs, herd, camp, nextId = {}, {}, nil, 800
    SpawnPrefab=function(prefab)
      nextId=nextId+1
      local o={prefab=prefab,GUID=nextId,components={},listeners={},IsValid=function() return true end}
      o.Transform={SetPosition=function(_,x,_,z) o.x,o.z=x,z end}
      if prefab=="campfire" then
        camp=o
        o.components.fueled={SetPercent=function(_,n) o.fuel=n end}
        o.components.burnable={IsBurning=function() return o.fuel==1 end}
      elseif prefab=="beefalo" then
        mobs[#mobs+1]=o
        o.components.health={IsDead=function() return o.dead end}
        o.components.combat={}
        o.components.herdmember={CreateHerd=function() for _,m in ipairs(mobs) do m.herd=herd end end,
          GetHerd=function() return o.herd end}
        function o:GetDistanceSqToInst(other) return (self.x-other.x)^2+(self.z-other.z)^2 end
        function o:ListenForEvent(name,fn) self.listeners[name]=fn end
      else
        o.components.stackable={SetStackSize=function(_,n) o.stack=n end}
      end
      return o
    end
    ${source}
    assert(LAST.ok and #mobs==2 and remaining==9 and TheWorld.state.phase=="dusk")
    assert(camp.fuel==1 and supplies.torch==1 and supplies.twigs==2 and supplies.cutgrass==2)
    local a,b=mobs[1],mobs[2]
    assert(a.herd==herd and b.herd==herd and a.x==12 and b.x==24 and not a.components.combat.target and not b.components.combat.target)
    local proof=_DST_MCP_TRIAL.round.herd
    p.listeners.onattackother(p,{target=a})
    for _,m in ipairs(mobs) do m.components.combat.target=p; m.listeners.newcombattarget() end
    a.listeners.attacked(a,{attacker=p,damageresolved=27})
    assert(proof.same_herd and proof.both_chased and proof.first_both_phase=="dusk" and proof.group_hits==0)
    p.listeners.onattackother(p,{target=a});a.listeners.attacked(a,{attacker=p,damageresolved=27})
    assert(proof.group_hits==1 and proof.group_hits_after_split==0 and not proof.split_seen)
    t=12; b.components.combat.target=nil;b.listeners.droppedtarget()
    assert(proof.split_seen and proof.first_split_elapsed==2 and not proof.first_split_hit_phase)
    t=13;TheWorld.state.phase="night";p.poll()
    p.listeners.onattackother(p,{target=a});a.listeners.attacked(a,{attacker=p,damageresolved=0})
    assert(proof.hits_after_split==0 and not proof.first_split_hit_phase)
    b.x=49;t=14
    p.listeners.onattackother(p,{target=a});a.listeners.attacked(a,{attacker=p,damageresolved=27})
    assert(proof.first_split_hit_phase=="night" and proof.first_split_hit_target==tostring(a.GUID)
      and proof.first_split_hit_elapsed==4 and proof.first_split_hit_partner_distance==37 and proof.dusk_seen and proof.night_seen)
    a.dead=true;b.components.combat.target=p;b.listeners.newcombattarget()
    p.listeners.onattackother(p,{target=b});b.listeners.attacked(b,{attacker=p,damageresolved=27})
    assert(proof.hits_after_split==1 and proof.group_hits_after_split==0)
  `);
});

test('event fixture arms an occupied house and credits only Wilson hammering and the resident dropping loot', () => {
  const source = operationLua({ id: 'fixture', op: 'trial_spawn', run_id: 'run', round_id: 'round', scenario: 'frankenpig_house', distance: 12, bearing: 0 }, { trial: true });
  runLua(`
    local req={id="fixture",op="trial_spawn",run_id="run",round_id="round",scenario="frankenpig_house",distance=12,bearing=0,prefabs={"pigman"}}
    json={decode=function() return req end,encode_compliant=function(v) LAST=v;return "{}" end}
    print=function() end
    _DST_MCP_TRIAL={run_id="run"}
    TheWorld={ismastersim=true,state={phase="day"},Map={IsPassableAtPoint=function() return true end},Pathfinder={IsClear=function() return true end}}
    TheSim={FindEntities=function() return {} end}
    GetTime=function() return 1 end
    SPECIAL_EVENTS={HALLOWED_NIGHTS="hallowed_nights"}
    IsSpecialEventActive=function(event) return event=="hallowed_nights" end
    local objects={}
    local function make(prefab)
      local obj={prefab=prefab,GUID=prefab,components={},listeners={},Transform={SetPosition=function() end,GetWorldPosition=function() return 0,0,0 end}}
      function obj:HasTag() return false end
      function obj:ListenForEvent(name,fn) self.listeners[name]=fn end
      objects[prefab]=obj
      return obj
    end
    local p=make("wilson")
    p.components.health={IsDead=function() return false end}
    local items={}
    p.components.inventory={GiveItem=function(_,item) items[item.prefab]=item end,Equip=function(_,item) p.hand=item end}
    AllPlayers={p}
    SpawnPrefab=function(prefab)
      local o=make(prefab)
      if prefab=="pighouse" then
        o.components.spawner={TakeOwnership=function(self,mob) self.child=mob;o.franken=mob.franken end,
          GoHome=function(self,mob) assert(self.child==mob);mob.inside=true end,
          IsOccupied=function(self) return self.child.inside end}
      elseif prefab=="pigman" then
        function o:MakeFrankenPig() self.franken=true end
        function o:IsValid() return true end
        function o:IsInLimbo() return self.inside end
      end
      return o
    end
    ${source}
    assert(LAST.ok and p.hand.prefab=="hammer" and items.spear)
    local house,mob=objects.pighouse,objects.pigman
    assert(house.components.spawner.child==mob and house.components.spawner:IsOccupied())
    local round=_DST_MCP_TRIAL.round
    house.listeners.worked(house,{worker={},workleft=0})
    assert(round.house.hammer_hits==0 and not round.house.hammered_occupied)
    for n=3,0,-1 do house.listeners.worked(house,{worker=p,workleft=n}) end
    mob.inside=false
    house.listeners.onremove(house)
    assert(round.house.released and round.house.hammer_hits==4)
    mob.listeners.loot_prefab_spawned(mob,{loot={prefab="monstermeat",components={stackable={StackSize=function() return 2 end}}}})
    house.listeners.loot_prefab_spawned(house,{loot={prefab="pigskin",components={}}})
    assert(round.house.resident_loot.monstermeat==2 and round.house.house_loot.pigskin==1)
  `);
});

const rollbackCheckpoint = { snapshot_id: 4, day: 3, phase: 'day' };
function loadedClient(session = 'new') {
  return { connected: true, session, lifecycle: 'in_game', observation: {
    player: { prefab: 'wilson', controls_enabled: true, health: { current: 150 } },
    world: { id: 'world', day: 3, phase: 'day' },
    inventory: { main_free_slots: 14, items: [{ prefab: 'hammer', location: 'inventory', count: 1 }], equipped: [], counts: { hammer: 1 } },
  } };
}
const nativeSurvivor = { world_id: 'world', current_snapshot_id: 4, day: 3, phase: 'day',
  players: 1, prefab: 'wilson', ghost: false, health: 150, main_slots_used: 1 };

test('progression verification requires a living matching survivor, chosen snapshot and fully loaded inventory', () => {
  const restored = loadedClient();
  const verify = (state = restored, native = nativeSurvivor, checkpoint = rollbackCheckpoint) =>
    verifyProgressionRestoration(loadedClient('old'), state, checkpoint, native);
  assert.equal(verify().inventory.counts.hammer, 1);
  assert.throws(() => verify(loadedClient('old')), /new connected/);
  assert.throws(() => verify({ ...restored, lifecycle: 'character_select' }), /fresh character/);
  assert.throws(() => verify(restored, nativeSurvivor, { ...rollbackCheckpoint, day: 2 }), /clock differs/);
  assert.throws(() => verify(restored, { ...nativeSurvivor, current_snapshot_id: 5 }), /snapshot 5 differs from selected snapshot 4/);
  assert.throws(() => verify(restored, { ...nativeSurvivor, prefab: 'woodie' }), /survivor/);
  assert.throws(() => verify(restored, { ...nativeSurvivor, world_id: 'other' }), /world identities/);
  assert.equal(verify(restored, { ...nativeSurvivor, players: 0 }), null);
  assert.equal(verify(restored, { ...nativeSurvivor, hands: 'axe' }), null);
  assert.equal(verify(restored, { ...nativeSurvivor, main_slots_used: 2 }), null);
  delete restored.observation.inventory.main_free_slots;
  assert.equal(verify(restored), null);
});

test('a joining HP-zero frame followed by a fully observed ghost cannot verify living restoration', () => {
  const restored = loadedClient(), before = loadedClient('old');
  restored.observation.player.health.current = 0;
  restored.observation.player.controls_enabled = false;
  assert.equal(verifyProgressionRestoration(before, restored, rollbackCheckpoint, nativeSurvivor), null);
  restored.observation.player.controls_enabled = true;
  restored.observation.player.health.current = 50;
  restored.lifecycle = 'ghost';
  assert.throws(() => verifyProgressionRestoration(before, restored, rollbackCheckpoint, { ...nativeSurvivor, ghost: true }), /restored a ghost/);
});

test('progression rollback retains before/after evidence and returns only verified restoration', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-rollback-'));
  try {
    const order = [], checkpoint = rollbackCheckpoint;
    const server = { storageRoot: root, async request(request) {
      order.push(request.op);
      if (request.op === 'snapshots') return { world_id: 'world', snapshots: [checkpoint] };
      if (request.op === 'rollback') { assert.ok(await readFile(join(root, 'rollback-evidence', 'rollback', 'before.json'))); return { state: 'restarting' }; }
      if (request.op === 'status') return nativeSurvivor;
      throw new Error('Unexpected request');
    } };
    let reads = 0;
    const client = { async callTool({ name }) {
      assert.equal(name, 'dst_observe'); reads += 1;
      const observed = loadedClient(reads === 1 ? 'old' : 'new');
      if (reads === 1) observed.observation.world.day = 8;
      if (reads === 2) {
        observed.observation.player.health.current = 0;
        observed.observation.player.controls_enabled = false;
      }
      if (reads === 3) observed.observation.inventory.items = [];
      return { structuredContent: observed };
    } };
    const request = { id: 'rollback', op: 'rollback', world_id: 'world', snapshot_id: 4 };
    const pending = progressionOperation(server, request, { client });
    assert.equal(progressionOperation(server, request, { client }), pending);
    const value = await pending;
    assert.equal(value.result.state, 'restored');
    assert.deepEqual(order, ['snapshots', 'rollback', 'status', 'status']);
    assert.equal(reads, 4);
    const verified = JSON.parse(await readFile(join(root, 'rollback-evidence', 'rollback', 'restored.json'), 'utf8')).verified;
    assert.equal(verified.session, 'new');
    assert.equal(verified.native.current_snapshot_id, 4);
    assert.equal(verified.inventory.counts.hammer, 1);
  } finally { await rm(root, { recursive: true, force: true }); }
});

test('progression reconnect records a confirmed ghost even while the join action is pending', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-ghost-rollback-'));
  try {
    const server = { storageRoot: root, async request({ op }) {
      if (op === 'snapshots') return { world_id: 'world', snapshots: [rollbackCheckpoint] };
      if (op === 'rollback') return { state: 'restarting' };
      if (op === 'status') return { ...nativeSurvivor, ghost: true };
      throw new Error(`Unexpected operation ${op}`);
    } };
    const ghost = loadedClient();
    ghost.lifecycle = 'ghost';
    ghost.observation.player.health.current = 50;
    const observations = [loadedClient('old'), { connected: true, lifecycle: 'frontend' }, ghost];
    const client = { async callTool({ name }) {
      if (name === 'dst_join') return { structuredContent: { id: 'join' } };
      assert.equal(name, 'dst_observe');
      return { structuredContent: observations.shift() };
    } };
    const request = { id: 'retry', op: 'rollback', world_id: 'world', snapshot_id: 4 };
    await assert.rejects(progressionOperation(server, request, { client }), /restored a ghost/);
    const archive = join(root, 'rollback-evidence', 'retry');
    const failed = JSON.parse(await readFile(join(archive, 'failure.json'), 'utf8'));
    assert.match(failed.error, /living survivor/);
    await assert.rejects(readFile(join(archive, 'restored.json')), { code: 'ENOENT' });
  } finally { await rm(root, { recursive: true, force: true }); }
});
