import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { GameBridge } from '../src/bridge.mjs';
import { gameContents } from '../scripts/paths.mjs';
import { verifyPolicyHealth, verifyArenaSession, verifyShutdownOutcome, restoreArenaSave, detectGuardianKillOrChest, readExpectedSimLocks, readExpectedAgLuaWeightsSha256, checkInferenceProgress } from '../scripts/run-rl-arena.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

test('GameBridge.setDemoRecord validates run_id, clamps hz, and exposes config in exchange()', () => {
  const bridge = new GameBridge();
  assert.deepEqual(bridge.snapshot().demo_record, { active: false, run_id: null, source: 'human', hz: 20 });

  assert.throws(() => bridge.setDemoRecord({ active: true, run_id: '../escape' }), /run_id/i);
  assert.throws(() => bridge.setDemoRecord({ active: true, run_id: '' }), /run_id/i);

  const started = bridge.setDemoRecord({ active: true, run_id: 'human-ag-01', source: 'human', hz: 60 });
  assert.deepEqual(started, { active: true, run_id: 'human-ag-01', source: 'human', hz: 30 });

  const reply = bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: {}, results: [] });
  assert.deepEqual(reply.demo_record, { active: true, run_id: 'human-ag-01', source: 'human', hz: 30 });

  const stopped = bridge.setDemoRecord({ active: false });
  assert.deepEqual(stopped, { active: false, run_id: null, source: 'human', hz: 20 });
});

test('modmain passive demo recorder captures arena state and human SendRPCToServer inputs without interference', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined, `Missing DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }

  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 10, 100
local tick, demo_task, demo_cancelled = nil, nil, false
local exchange_cb, exchange_body = nil, nil
local demo_batches = {}
local rpc_passthrough_calls = {}
local rpc_reloaded_calls = {}
local postinit = nil
local function noop() end

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "moving" end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 0.75 end},
    Transform = {GetWorldPosition = function() return -12.5, 0, 8.25 end, GetRotation = function() return 90 end},
    AnimState = {
        IsCurrentAnimation = function(_, name) return name == "run_loop" end,
        GetCurrentAnimationFrame = function() return 7 end,
    },
    GetDisplayName = function() return "Wilson" end,
    components = {playercontroller = {
        IsBusy = function() return false end,
        IsEnabled = function() return true end,
        ismastersim = false,
        ClearActionHold = noop,
        RemoteStopAllControls = noop,
    }},
    replica = {
        health = {GetCurrent = function() return 138.5 end, Max = function() return 150 end},
        hunger = {GetCurrent = function() return 110 end, Max = function() return 150 end},
        sanity = {GetCurrent = function() return 14.5 end, Max = function() return 200 end},
        combat = {CanTarget = function(_, ent) return ent.prefab == "terrorbeak" end},
        inventory = {
            GetEquips = function()
                return {
                    hands = {GUID = 201, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 50 end}}}}},
                    head = {GUID = 202, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 65 end}}}}},
                }
            end,
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return {GUID = 201, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 50 end}}}}} end
                if slot == "head" then return {GUID = 202, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 65 end}}}}} end
                return nil
            end,
            GetItems = function() return {} end,
            GetActiveItem = function() return cur_active end,
            IsFull = function() return false end,
        },
    },
}

local ag_ent = {
    GUID = 3001, prefab = "minotaur",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "shadow_aligned" or tag == "attack" end,
    Transform = {GetWorldPosition = function() return -4.0, 0, 8.25 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function(_, name) return name == "atk" end, GetCurrentAnimationFrame = function() return 12 end},
}
local pillar_ent = {
    GUID = 3002, prefab = "pillar_ruins",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "charge_barrier" end,
    Transform = {GetWorldPosition = function() return -8.0, 0, 8.25 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, name) return name == "idle1" end},
}
local beak_ent = {
    GUID = 3003, prefab = "terrorbeak",
    IsValid = function() return true end,
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return -14.0, 0, 10.0 end, GetRotation = function() return 45 end},
    AnimState = {IsCurrentAnimation = function(_, name) return name == "walk_loop" end, GetCurrentAnimationFrame = function() return 3 end},
}
local tentacle_ent = {
    GUID = 3004, prefab = "bigshadowtentacle",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "attack" end,
    Transform = {GetWorldPosition = function() return -10.5, 0, 6.0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, name) return name == "atk_pre" end, GetCurrentAnimationFrame = function() return 5 end},
}
local lantern_ent = {
    GUID = 3005, prefab = "lantern",
    IsValid = function() return true end,
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return -11.0, 0, 9.0 end},
    Light = {GetCalculatedRadius = function() return 5.5 end},
}
local horn_ent = {
    GUID = 3006, prefab = "minotaurhorn",
    IsValid = function() return true end,
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return -5.0, 0, 7.0 end},
}

local G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.05; return real_clock end,
    OnNetworkDisconnect = function(...) return ... end,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
    RPC = {
        DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4,
        AttackButton = 5, MakeRecipeFromMenu = 6, UseItemFromInvTile = 7,
        DropItemFromInvTile = 8, SwapActiveItemWithSlot = 9,
    },
    ACTIONS = {
        WALKTO = {code = 11}, ATTACK = {code = 12}, EAT = {code = 13}, DROP = {code = 14},
    },
    AllRecipes = {
        footballhat = {rpc_id = 42},
    },
    SendRPCToServer = function(code, ...)
        rpc_passthrough_calls[#rpc_passthrough_calls + 1] = {code = code, n = select("#", ...), a1 = (...)}
        return "orig-ok", code
    end,
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "arena-world-1" end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheWorld = {state = {cycles = 8, time = 0.74}, HasTag = function(_, tag) return tag == "cave" end},
    ThePlayer = player_ent,
    Ents = {},
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name)
            self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop}
        end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period == 0.05 then
                demo_task = fn
                demo_cancelled = false
                return {Cancel = function() demo_cancelled = true; demo_task = nil end}
            elseif period == 0.25 then
                tick = fn
            end
            return {Cancel = noop}
        end,
    },
    TheSim = {
        FindEntities = function() return {player_ent, ag_ent, pillar_ent, beak_ent, tentacle_ent, lantern_ent, horn_ent} end,
        QueryServer = function(_, url, cb, method, payload)
            assert(method == "POST")
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb, exchange_body = cb, payload
            elseif url == "http://127.0.0.1:8766/demo" then
                demo_batches[#demo_batches + 1] = payload
                if cb then cb('{"ok":true}', true, 200) end
            else
                error("Unexpected URL: " .. tostring(url))
            end
        end,
    },
}

-- Deliberately omit bare stdlib globals like next() to mirror DST's CreateEnvironment.
local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
    local modules = {["scripts/dst_mcp/recorder.lua"] = RECORDER_SOURCE, ["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE, ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE, ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE, ["scripts/dst_mcp/ag_host.lua"] = DST_AG_HOST_SOURCE, ["scripts/dst_mcp/combat_host.lua"] = DST_COMBAT_HOST_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
    assert(load(assert(modules[path], path), "@mod/"..path, "t", env))()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
postinit()

local function do_exchange(demo_cfg)
    clock = clock + 0.25
    exchange_body = nil
    tick()
    assert(exchange_body, "Expected /exchange POST")
    local req = jsonenv.decode(exchange_body)
    local resp = {
        ack_seq = req.seq,
        control = {bridge_id = "test", intent = "release"},
        demo_record = demo_cfg,
    }
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
end

-- 1. Enable passive 20 Hz recording.
do_exchange({active = true, run_id = "human-unit-1", source = "human", hz = 20})
assert(demo_task ~= nil, "Demo recorder must start 20 Hz task")
assert(#demo_batches == 0)

-- 2. Emit human RPCs and verify passthrough return values are preserved intact.
local r1, r2 = G.SendRPCToServer(G.RPC.DirectWalking, 0.707, -0.707)
assert(r1 == "orig-ok" and r2 == 1, "SendRPCToServer return values must pass through")
G.SendRPCToServer(G.RPC.LeftClick, 11, -10.0, 8.0, nil, false)
G.SendRPCToServer(G.RPC.RightClick, 14, -11.0, 9.0, lantern_ent, 45, false)
G.SendRPCToServer(G.RPC.AttackButton, ag_ent, true, false, false, false)
G.SendRPCToServer(G.RPC.AttackButton, true)
G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, 42, 0)
G.SendRPCToServer(G.RPC.UseItemFromInvTile, 13, {GUID = 505, prefab = "blue_cap"})
G.SendRPCToServer(G.RPC.DropItemFromInvTile, lantern_ent, true)
-- Sparse argument fallback (nil in slot 1, entity in slot 2) must NOT call bare next()!
G.SendRPCToServer(G.RPC.SwapActiveItemWithSlot, nil, lantern_ent)
assert(#rpc_passthrough_calls == 9, "All 9 RPCs must reach original SendRPCToServer")

-- Capture frame 1 (holds the 9 RPCs).
clock = clock + 0.05
demo_task()

-- 3. Simulate DST shard load replacing SendRPCToServer (e.g. after DisableRPCSending).
G.SendRPCToServer = function(code, ...)
    rpc_reloaded_calls[#rpc_reloaded_calls + 1] = code
    return "reloaded-ok"
end
-- Next frame automatically re-attaches the passive hook!
clock = clock + 0.05
demo_task()
assert(G.SendRPCToServer(G.RPC.StopWalking) == "reloaded-ok")
assert(#rpc_reloaded_calls == 1)

-- Capture 8 more frames to trigger automatic 10-frame batch flush.
for i = 1, 8 do
    clock = clock + 0.05
    demo_task()
end
assert(#demo_batches == 1, "10 frames should flush 1 batch, got " .. tostring(#demo_batches))

-- Capture 2 more frames, then stop recording -> must force-flush remaining 2 frames and cancel task.
clock = clock + 0.05
demo_task()
clock = clock + 0.05
demo_task()
do_exchange({active = false, run_id = nil, source = "human", hz = 20})
assert(demo_cancelled == true, "Disabling recorder must cancel periodic task")
assert(#demo_batches == 2, "Stopping recorder must flush remaining frames, got " .. tostring(#demo_batches))

-- Verify RPCs still pass through cleanly after stopping recording.
assert(G.SendRPCToServer(G.RPC.StopWalking) == "reloaded-ok")
assert(#rpc_reloaded_calls == 2)

-- A new expedition starts its own clock and also flushes a partial final batch.
do_exchange({active = true, run_id = "expedition-unit", schema = "expedition", source = "human", hz = 20})
G.SendRPCToServer(G.RPC.SwapActiveItemWithSlot, 4, {GUID = 6789})
local rook = {GUID = 888, prefab = "rook_nightmare", Transform = ag_ent.Transform,
    IsValid = ag_ent.IsValid, HasTag = ag_ent.HasTag, AnimState = ag_ent.AnimState,
    replica = {combat = {GetTarget = function() return player_ent end}}}
G.TheSim.FindEntities = function() return {player_ent, ag_ent, rook} end
clock = clock + 0.05
demo_task()
do_exchange({active = false})
TEST_DEMO_BATCHES = demo_batches
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['RECORDER_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/recorder.lua'), 'utf8')],
      ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }

    const status = lauxlib.luaL_dostring(state, to_luastring(luaHarness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));

    lua.lua_getglobal(state, to_luastring('TEST_DEMO_BATCHES'));
    const batches = [];
    const count = lua.lua_rawlen(state, -1);
    for (let i = 1; i <= count; i++) {
      lua.lua_rawgeti(state, -1, i);
      batches.push(JSON.parse(to_jsstring(lua.lua_tolstring(state, -1))));
      lua.lua_pop(state, 1);
    }

    assert.equal(batches.length, 3);
    assert.equal(batches[2].run_id, 'expedition-unit');
    assert.equal(batches[2].frames[0].schema, 'expedition');
    assert.equal(batches[2].frames[0].seq, 1);
    const recorded = batches[2].frames[0];
    assert.equal(recorded.control, 'human');
    assert.equal(recorded.rpcs[0].slot, 4);
    assert.equal(recorded.rpcs[0].container_id, '6789');
    assert.equal(recorded.actors[0].prefab, 'rook_nightmare');
    assert.equal(recorded.actors[0].targeting_player, true);
    assert.equal(recorded.actors[0].anim, 'atk');
    assert.equal(batches[0].run_id, 'human-unit-1');
    assert.equal(batches[0].source, 'human');
    assert.equal(batches[0].frames.length, 10);
    assert.equal(batches[1].frames.length, 2);

    const f1 = batches[0].frames[0];
    assert.equal(f1.seq, 1);
    assert.equal(f1.day, 9.74);
    assert.equal(f1.p.hp, 138.5);
    assert.equal(f1.p.san, 14.5);
    assert.equal(f1.p.hands, 'hambat');
    assert.equal(f1.p.hands_pct, 0.81);
    assert.equal(f1.p.hambat_pct, 0.81);
    assert.equal(f1.p.head, 'footballhat');
    assert.equal(f1.p.head_pct, 0.65);
    assert.equal(f1.p.anim, 'run_loop');
    assert.equal(f1.ag.id, '3001');
    assert.equal(f1.ag.p2, true);
    assert.equal(f1.ag.anim, 'atk');
    assert.equal(f1.pillars.length, 1);
    assert.equal(f1.pillars[0].barrier, true);
    assert.equal(f1.shadows.length, 1);
    assert.equal(f1.shadows[0].can_hit, true);
    assert.equal(f1.tentacles.length, 1);
    assert.equal(f1.lights.length, 1);
    assert.equal(f1.lights[0].r, 5.5);
    assert.equal(f1.loot.length, 1);
    assert.equal(f1.loot[0].prefab, 'minotaurhorn');

    assert.equal(f1.rpcs.length, 9);
    assert.equal(f1.rpcs[0].rpc, 'DirectWalking');
    assert.equal(f1.rpcs[0].x, 0.71);
    assert.equal(f1.rpcs[0].z, -0.71);
    assert.equal(f1.rpcs[1].rpc, 'LeftClick');
    assert.equal(f1.rpcs[1].action, 'WALKTO');
    assert.equal(f1.rpcs[2].rpc, 'RightClick');
    assert.equal(f1.rpcs[2].rot, 45);
    assert.equal(f1.rpcs[2].target.prefab, 'lantern');
    assert.equal(f1.rpcs[3].rpc, 'AttackButton');
    assert.equal(f1.rpcs[3].target.prefab, 'minotaur');
    assert.equal(f1.rpcs[3].force, true);
    assert.equal(f1.rpcs[4].rpc, 'AttackButton');
    assert.equal(f1.rpcs[4].released, true);
    assert.equal(f1.rpcs[5].rpc, 'MakeRecipeFromMenu');
    assert.equal(f1.rpcs[5].recipe, 'footballhat');
    assert.equal(f1.rpcs[6].rpc, 'UseItemFromInvTile');
    assert.equal(f1.rpcs[6].action, 'EAT');
    assert.equal(f1.rpcs[6].item.prefab, 'blue_cap');
    assert.equal(f1.rpcs[7].rpc, 'DropItemFromInvTile');
    assert.equal(f1.rpcs[7].single, true);
    assert.equal(f1.rpcs[8].rpc, 'SwapActiveItemWithSlot');
    assert.deepEqual(f1.rpcs[8].args, [null, { id: '3005', prefab: 'lantern' }]);

    // Frame 3 captured the StopWalking RPC after simulated shard-load SendRPCToServer replacement.
    const f3 = batches[0].frames[2];
    assert.equal(f3.rpcs.length, 1);
    assert.equal(f3.rpcs[0].rpc, 'StopWalking');
  } finally {
    lua.lua_close(state);
  }
});

test('GameBridge.setRlPolicy validates backend/port/hz, requires connected session, and disarms on stop or session change', () => {
  const bridge = new GameBridge();
  assert.deepEqual(bridge.snapshot().rl_policy, { active: false, backend: 'lua', url: 'http://127.0.0.1:8767/act', hz: 15, session: null, activation_id: null });
  assert.throws(() => bridge.setRlPolicy({ active: true, backend: 'invalid' }), /Unsupported AG RL policy backend/i);
  assert.throws(() => bridge.setRlPolicy({ active: true, port: 80 }), /port/i);
  assert.throws(() => bridge.setRlPolicy({ active: true, backend: 'rl', port: 8768, hz: 12 }), /connected, living in-game session/i);
  bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: { player: { health: { current: 150 } } }, results: [] });
  const luaOn = bridge.setRlPolicy({ active: true });
  assert.equal(luaOn.active, true);
  assert.equal(luaOn.backend, 'lua');
  assert.equal(luaOn.hz, 15);
  // P1-2: stale expected_session on active=false MUST reject without disarming or mutating active session!
  assert.throws(() => bridge.setRlPolicy({ active: false, backend: 'rl', hz: 10, expected_session: 'stale-s0' }), /session changed/i);
  assert.equal(bridge.snapshot().rl_policy.active, true);
  assert.equal(bridge.snapshot().rl_policy.backend, 'lua');
  assert.equal(bridge.snapshot().rl_policy.hz, 15);
  bridge.setRlPolicy({ active: false, expected_session: 's1' });
  const on = bridge.setRlPolicy({ active: true, backend: 'rl', port: 8768, hz: 12 });
  assert.equal(on.active, true);
  assert.equal(on.backend, 'rl');
  assert.equal(on.url, 'http://127.0.0.1:8768/act');
  assert.equal(on.hz, 12);
  assert.equal(on.session, 's1');
  assert.ok(typeof on.activation_id === 'string' && on.activation_id.length > 0);
  const reply = bridge.exchange({ session: 's1', seq: 2, lifecycle: 'in_game', observation: { player: { health: { current: 150 } } }, results: [] });
  assert.deepEqual(reply.rl_policy, on);
  bridge.command('stop', {});
  assert.equal(bridge.snapshot().rl_policy.active, false);
});

test('modmain RL policy executor translates (move_17, verb_18) into native SendRPCToServer calls', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip('Local integration requires installed DST');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 10, 100
local tick, rl_task, rl_cancelled = nil, nil, false
local exchange_cb, exchange_body = nil, nil
local rl_requests = {}
local scripted_responses = {}
local sent_rpcs = {}
local postinit = nil
local function noop() end

local spare_hat = {GUID = 401, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 100 end}, perish = {value = function() return 63 end}}}}}
local spare_hat2 = {GUID = 410, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 100 end}, perish = {value = function() return 63 end}}}}}
local hambat_item = {GUID = 402, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 40 end}}}}}
local torch_item = {GUID = 403, prefab = "torch", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 80 end}}}}}
local grass_item = {GUID = 404, prefab = "cutgrass", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 6 end}}}
local skin_item = {GUID = 405, prefab = "pigskin", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 2 end}}}
local rope_item = {GUID = 406, prefab = "rope", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 1 end}}}
local bulb_count = 7
local bulb_wet = false
local spoiled_count = 0
local blue_count = 3
local bulb_item = {GUID = 407, prefab = "lightbulb", IsValid = function() return bulb_count > 0 end, HasTag = function(_, tag) return tag == "wet" and bulb_wet end, GetIsWet = function() return bulb_wet end, replica = {stackable = {StackSize = function() return bulb_count end}}}
local spoiled_item = {GUID = 409, prefab = "spoiled_food", IsValid = function() return spoiled_count > 0 end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return spoiled_count end}}}
local blue_item = {GUID = 408, prefab = "blue_cap", IsValid = function() return blue_count > 0 end, HasTag = function(_, tag) return tag == "fresh" end, replica = {stackable = {StackSize = function() return blue_count end}}}

local cur_hands = hambat_item
local cur_head = nil
local cur_active = nil
local carry_lantern = false
local carried_lantern_pct = 80
local carried_lantern = {GUID = 114, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return carried_lantern_pct end}}}}}
local has_spare_hat2 = true
local has_rope = false
local is_moving = false
local is_busy = false

local ground_lantern_rad = 3.4
local ag_ent = {GUID = 3001, prefab = "minotaur", IsValid = function() return true end, HasTag = function(_, tag) return tag == "fire" end, Transform = {GetWorldPosition = function() return -630, 0, 544 end, GetRotation = function() return 180 end}}
-- Mirror native DST mininglantern.lua: the ground lantern itself has NO .Light component;
-- its light lives on a child 'lanternlight' entity whose entity:GetParent() == ground_lantern.
local ground_lantern = {GUID = 3005, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, Transform = {GetWorldPosition = function() return -635, 0, 544 end}}
local ground_lantern_light = {
    GUID = 3008, prefab = "lanternlight",
    IsValid = function() return ground_lantern_rad > 0 end,
    HasTag = function(_, tag) return tag == "FX" end,
    entity = {GetParent = function() return ground_lantern end},
    Transform = {GetWorldPosition = function() return -635, 0, 544 end},
    Light = {IsEnabled = function() return ground_lantern_rad > 0 end, GetRadius = function() return ground_lantern_rad end},
}
local far_full_lantern_enabled = false
local far_full_lantern = {GUID = 3009, prefab = "lantern", IsValid = function() return far_full_lantern_enabled end, HasTag = function() return false end, Transform = {GetWorldPosition = function() return -630, 0, 544 end}}
local far_full_lantern_light = {
    GUID = 3010, prefab = "lanternlight",
    IsValid = function() return far_full_lantern_enabled end,
    HasTag = function(_, tag) return tag == "FX" end,
    entity = {GetParent = function() return far_full_lantern end},
    Transform = {GetWorldPosition = function() return -630, 0, 544 end},
    Light = {IsEnabled = function() return far_full_lantern_enabled end, GetRadius = function() return 5.0 end},
}
local ground_torch = {GUID = 3006, prefab = "torch", IsValid = function() return true end, HasTag = function(_, tag) return tag == "fire" end, Transform = {GetWorldPosition = function() return -634.5, 0, 544 end}}
local chest_ent = {GUID = 3007, prefab = "minotaurchest", IsValid = function() return true end, HasTag = function() return false end, Transform = {GetWorldPosition = function() return -635.2, 0, 544 end}}

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "moving" and is_moving end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 0.8 end},
    Transform = {GetWorldPosition = function() return -636, 0, 544 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {playercontroller = {IsBusy = function() return is_busy end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
    replica = {
        health = {GetCurrent = function() return 120 end, Max = function() return 150 end},
        hunger = {GetCurrent = function() return 140 end, Max = function() return 150 end},
        sanity = {GetCurrent = function() return 30 end, Max = function() return 200 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end},
        inventory = {
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return cur_hands end
                if slot == "head" then return cur_head end
                return nil
            end,
            GetEquips = function()
                local eq = {}
                if cur_hands then eq.hands = cur_hands end
                if cur_head then eq.head = cur_head end
                return eq
            end,
            GetItems = function()
                local items = {spare_hat, torch_item, grass_item, skin_item}
                if has_spare_hat2 then items[#items + 1] = spare_hat2 end
                if blue_count > 0 then items[#items + 1] = blue_item end
                if bulb_count > 0 then items[#items + 1] = bulb_item end
                if spoiled_count > 0 then items[#items + 1] = spoiled_item end
                if cur_hands ~= hambat_item then items[#items + 1] = hambat_item end
                if carry_lantern and cur_hands ~= carried_lantern then items[#items + 1] = carried_lantern end
                if has_rope then items[#items + 1] = rope_item end
                return items
            end,
            GetActiveItem = function() return cur_active end,
            IsFull = function() return false end,
        },
    },
}

local G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.1; return real_clock end,
    OnNetworkDisconnect = function(...) return ... end,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
    CONTROL_ATTACK = 31,
    RPC = {
        DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4,
        AttackButton = 5, MakeRecipeFromMenu = 6, UseItemFromInvTile = 7,
        DropItemFromInvTile = 8, ControllerUseItemOnItemFromInvTile = 9,
        ControllerUseItemOnSceneFromInvTile = 10, StopControl = 11,
        ReturnActiveItem = 12, EquipActiveItem = 13,
    },
    ACTIONS = {
        WALKTO = {code = 11}, ATTACK = {code = 12}, EAT = {code = 13}, EQUIP = {code = 14},
        PICKUP = {code = 15}, ADDFUEL = {code = 16}, TOSS = {code = 17}, RUMMAGE = {code = 18},
        ADDWETFUEL = {code = 19},
    },
    AllRecipes = {
        rope = {rpc_id = 41}, footballhat = {rpc_id = 42}, torch = {rpc_id = 43},
    },
    SendRPCToServer = function(code, a1, a2, a3, a4, a5, a6)
        sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = type(a1) == "table" and a1.prefab or a1, a2 = type(a2) == "table" and a2.prefab or a2, a3 = type(a3) == "table" and a3.prefab or a3, a4 = type(a4) == "table" and a4.prefab or a4, a5 = a5}
        return true
    end,
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "arena-rl-1" end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheWorld = {state = {cycles = 8, time = 0.74}, HasTag = function(_, tag) return tag == "cave" end, Map = {IsPassableAtPoint = function() return true end}},
    ThePlayer = player_ent,
    Ents = {},
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period > 0.04 and period < 0.21 and not rl_task and tick then
                rl_task = fn
                rl_cancelled = false
                return {Cancel = function() rl_cancelled = true; rl_task = nil end}
            elseif period == 0.25 then
                tick = fn
            end
            return {Cancel = noop}
        end,
    },
    TheSim = {
        FindEntities = function()
            local list = {player_ent, ag_ent, ground_lantern, ground_torch, chest_ent}
            if ground_lantern_rad > 0 then list[#list + 1] = ground_lantern_light end
            if far_full_lantern_enabled then
                list[#list + 1] = far_full_lantern
                list[#list + 1] = far_full_lantern_light
            end
            return list
        end,
        QueryServer = function(_, url, cb, method, payload)
            assert(method == "POST")
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb, exchange_body = cb, payload
            elseif url == "http://127.0.0.1:8767/act" then
                rl_requests[#rl_requests + 1] = payload
                local next_resp = table.remove(scripted_responses, 1)
                if cb and next_resp then cb(jsonenv.encode_compliant(next_resp), true, 200) end
            else
                error("Unexpected URL: " .. tostring(url))
            end
        end,
    },
}

local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
    local modules = {["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE, ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE, ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE, ["scripts/dst_mcp/ag_host.lua"] = DST_AG_HOST_SOURCE, ["scripts/dst_mcp/combat_host.lua"] = DST_COMBAT_HOST_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
    assert(load(assert(modules[path], path), "@mod/"..path, "t", env))()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
postinit()

local function do_exchange(rl_cfg)
    clock = clock + 0.25
    tick()
    local req = jsonenv.decode(exchange_body)
    exchange_cb(jsonenv.encode_compliant({ack_seq = req.seq, control = {bridge_id = "test", intent = "release"}, rl_policy = rl_cfg}), true, 200)
end

do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10})
assert(rl_task ~= nil, "RL executor must register 10 Hz task")

-- Step 1: Bare head auto-equips spare footballhat + executes DirectWalking(1, 0).
scripted_responses = {
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 0},
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 1},  -- ATTACK_AG
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 11}, -- CRAFT_FOOTBALLHAT (rope first)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 11}, -- CRAFT_FOOTBALLHAT (hat once rope=1)
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 14}, -- TOSS_TORCH step 1 (equip torch)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- TOSS_TORCH step 2 (throws once torch in hands)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 6},  -- Pipelined EQUIP_TORCH while busy -> must preserve restore_hands!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 7},  -- DROP_LANTERN while idle & hambat pending -> drops lantern & DEFERS hambat restore!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- After drop completes -> deferred restore_hands equips hambat!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- Still empty hands after 0.30s -> retries restore_hands until replicated!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- REFUEL_LANTERN (ground lantern)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 17}, -- OPEN_CHEST
    {ok = true, active = true, move = 1, move_dx = 0.0, move_dz = 1.0, verb = 1},  -- Cursor overflow -> ReturnActiveItem + move
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 14}, -- TOSS_TORCH #2 step 1 (equip torch)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- TOSS_TORCH #2 step 2 (throws torch, arms restore_hands)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 6},  -- Explicit EQUIP_TORCH supersedes restore_hands!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Extinguished ground lantern (r=0) -> MUST NOT spend bulbs blindly on the ground!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Nearly-empty ground lantern (r=3.01, <1.5% burn margin) -> MUST NOT risk mid-refuel burnout!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Lit ground lantern wet-bulb refuel (r=3.4) -> dispatches ADDWETFUEL (19)!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 1},  -- Pipelined ATTACK_AG while busy mid-refuel must NOT clobber refuel pursuit!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Queued refuel after rejected busy attack must STILL be deduplicated!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Lit radius rises (3.4 -> 3.8) -> verified completion clears pursuit cleanly!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Consecutive lit ground refuel (dry bulb) dispatches ADDFUEL (16) without 1.0s stall backoff!
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 0},  -- Movement takeover supersedes ground refuel walk
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- New verb=13 before superseded refuel settles must NOT overwrite pending_refuel!
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 14}, -- TOSS_TORCH #3 step 1 (equip torch, prev=hambat)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- TOSS_TORCH #3 step 2 (throws torch, arms restore_hands=hambat)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 4},  -- Explicit EQUIP_HAMBAT while restore_hands=hambat -> sends 1 EQUIP & KEEPS attack gate!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 1},  -- Pipelined ATTACK_AG before hambat replicates -> MUST remain gated (no bare attack)!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Carried lantern refuel #1 (pct0=80)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Bulb spoils while carried pct stays 80 -> MUST stay pending & deduplicated!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Carried pct rises (80 -> 99) -> verified completion!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- After verified carried refuel, next verb=13 at 96% dispatches carried refuel #2!
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- Carried refuel #2 confirms (96 -> 100)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- Full carried lantern (100%) beside a lit ground lantern (r=3.4) falls through to ground refuel!
}

-- Tick 1: bare head -> auto-equip footballhat + DirectWalking(1, 0)
clock = clock + 0.1; rl_task()
cur_head = spare_hat; is_moving = true

-- Tick 2: ATTACK_AG -> StopWalking + AttackButton(minotaur, true, nil, false, true)
clock = clock + 0.1; rl_task()
is_moving = false

-- Tick 3: CRAFT_FOOTBALLHAT with rope=0 -> crafts rope (rpc_id=41)
clock = clock + 0.1; rl_task()
has_rope = true

-- Tick 4 (after 0.60s craft dedupe): CRAFT_FOOTBALLHAT with rope=1 -> crafts footballhat (rpc_id=42)
clock = clock + 0.7; rl_task()

-- Tick 5: TOSS_TORCH while holding hambat -> equips torch & arms pending_toss
clock = clock + 0.1; rl_task()
cur_hands = torch_item

-- Tick 6: hands == torch -> immediately throws torch via RightClick(TOSS) & schedules restore_hands
clock = clock + 0.1; rl_task()
cur_hands = nil; is_busy = true

-- Tick 6a (while busy recovering): pipelined verb=6 cannot execute and must NOT discard restore_hands!
clock = clock + 0.1; rl_task()
is_busy = false

-- Tick 6a2 (idle, verb=7 DROP_LANTERN): drops lantern and DEFERS (does not discard!) pending hambat restore!
carry_lantern = true
local rpcs_before_drop = #sent_rpcs
clock = clock + 0.2; rl_task()
assert(sent_rpcs[#sent_rpcs].code == 8 and sent_rpcs[#sent_rpcs].a1 == "lantern", "DROP_LANTERN must dispatch DropItemFromInvTile")
for i = rpcs_before_drop + 1, #sent_rpcs do
    assert(not (sent_rpcs[i].code == 7 and sent_rpcs[i].a2 == "hambat"), "hambat restore must defer until drop finishes")
end
carry_lantern = false

-- Tick 6b (0.30s after drop, idle): deferred restore_hands now emits EQUIP hambat and stays armed until replicated!
clock = clock + 0.3; rl_task()
assert(sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a1 == 14 and sent_rpcs[#sent_rpcs].a2 == "hambat", "Deferred restore_hands must equip hambat after DROP_LANTERN")

-- Tick 6c (0.30s later, hands still nil): restore_hands retries until replicated slot updates!
local rpcs_before_retry = #sent_rpcs
clock = clock + 0.3; rl_task()
assert(#sent_rpcs > rpcs_before_retry and sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a2 == "hambat", "restore_hands must retry until replicated hand slot confirms")
cur_hands = hambat_item

-- Tick 7: REFUEL_LANTERN on ground lantern -> ControllerUseItemOnSceneFromInvTile(ADDFUEL, lightbulb, lantern)
clock = clock + 0.1; rl_task()
ground_lantern_rad = 4.9

-- Tick 8: OPEN_CHEST -> LeftClick(RUMMAGE, minotaurchest) & ground lantern fuel estimate refreshed to ~0.95!
clock = clock + 0.1; rl_task()

-- Tick 9: Overflow item on mouse cursor (active_item) -> immediately clears via ReturnActiveItem & still moves
cur_active = torch_item
clock = clock + 0.1; rl_task()
cur_active = nil

-- Tick 10-12: Second TOSS_TORCH arms restore_hands (hambat), then explicit verb=6 (EQUIP_TORCH) supersedes it
-- so ZERO competing EQUIP hambat RPC fires on Tick 12!
clock = clock + 0.6; rl_task()
cur_hands = torch_item
clock = clock + 0.1; rl_task()
cur_hands = nil
local rpcs_before_override = #sent_rpcs
clock = clock + 0.3; rl_task()
for i = rpcs_before_override + 1, #sent_rpcs do
    local r = sent_rpcs[i]
    assert(not (r.code == 7 and r.a1 == 14 and r.a2 == "hambat"), "Explicit EQUIP_TORCH must supersede post-toss hambat restore")
end
assert(sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a1 == 14 and sent_rpcs[#sent_rpcs].a2 == "torch", "Explicit EQUIP_TORCH must execute")

-- Tick 13: Extinguished ground lantern (r=0, no child lanternlight):
-- MUST refuse blind ground refuel (must pick up first to inspect replicated fuel), and a farther full
-- lantern must NOT override the nearer unlit lantern's lantern_pct=0 / r=0!
ground_lantern_rad = 0
far_full_lantern_enabled = true
bulb_wet = true
local rpcs_before_unlit = #sent_rpcs
clock = clock + 0.5; rl_task()
assert(#sent_rpcs == rpcs_before_unlit, "Extinguished ground lantern (r=0) must NOT dispatch blind ground refuel RPC")
local req_unlit = jsonenv.decode(rl_requests[#rl_requests])
assert(req_unlit.p.lantern_pct == 0, "Extinguished ground lantern must honestly report lantern_pct=0 (not fabricated fuel or farther lantern 1.0)")
local gl_entry_unlit = nil
for _, l in ipairs(req_unlit.lights or {}) do if l.prefab == "lantern" and l.id == "3005" then gl_entry_unlit = l end end
assert(gl_entry_unlit and gl_entry_unlit.r == 0, "Extinguished ground lantern must report r=0 (unlit)")
far_full_lantern_enabled = false
-- Nearly-empty lit ground lantern (r=3.01, 0.5% < 1.5% burn margin) must also refuse ground refuel!
ground_lantern_rad = 3.01
clock = clock + 0.2; rl_task()
assert(#sent_rpcs == rpcs_before_unlit, "Nearly-empty ground lantern (<1.5% burn margin) must NOT dispatch ground refuel RPC")

-- Tick 14-16: LIT ground lantern (r=3.4) with wet lightbulb dispatches ADDWETFUEL (19), preserves
-- pursuit across busy attack rejections, and confirms immediately when child lanternlight radius rises!
ground_lantern_rad = 3.4
clock = clock + 0.2; rl_task()
assert(sent_rpcs[#sent_rpcs].code == 10 and sent_rpcs[#sent_rpcs].a1 == 19 and sent_rpcs[#sent_rpcs].a3 == "lantern", "Lit ground lantern wet-bulb refuel must dispatch ADDWETFUEL (19)")
bulb_wet = false
local rpcs_after_lit_refuel = #sent_rpcs
-- While busy mid-refuel #2, a pipelined ATTACK_AG must be ignored AND preserve refuel pursuit so a
-- subsequent queued verb=13 cannot overlap a second bulb even after the 0.25s dispatch cooldown!
is_busy = true
clock = clock + 0.30; rl_task()
assert(#sent_rpcs == rpcs_after_lit_refuel, "Pipelined ATTACK_AG while busy mid-refuel must not dispatch or stop")
is_busy = false
clock = clock + 0.10; rl_task()
assert(#sent_rpcs == rpcs_after_lit_refuel, "Preserved refuel pursuit must still block overlapping verb=13 after busy attack rejection")
-- Child lanternlight radius rises (3.4 -> 3.8): verified completion clears pursuit cleanly with NO stall StopWalking!
ground_lantern_rad = 3.8
clock = clock + 0.10; rl_task()
assert(#sent_rpcs == rpcs_after_lit_refuel, "Verified lit ground refuel must clear pursuit cleanly with zero stall StopWalking/WALKTO")
-- Consecutive lit ground refuel dispatches cleanly after 0.20s (past 0.15s anti-dup, well before 1.0s backoff)!
clock = clock + 0.20; rl_task()
assert(#sent_rpcs == rpcs_after_lit_refuel + 1 and sent_rpcs[#sent_rpcs].code == 10 and sent_rpcs[#sent_rpcs].a1 == 16, "Second lit ground refuel must dispatch cleanly after verified completion")
-- Movement takeover arrives BEFORE server radius rises; a new verb=13 before settlement must NOT overwrite pending_refuel!
clock = clock + 0.10; rl_task()
local rpcs_after_move_takeover = #sent_rpcs
clock = clock + 0.10; rl_task()
assert(#sent_rpcs == rpcs_after_move_takeover, "New verb=13 before superseded refuel settles must not overwrite pending_refuel or send duplicate RPC")
ground_lantern_rad = 4.2

-- Tick 17-20: Explicit EQUIP_HAMBAT while post-toss restore_hands=hambat is pending sends ONE equip
-- and KEEPS the attack gate armed until replicated hands confirms hambat!
cur_hands = hambat_item
clock = clock + 0.20; rl_task()
cur_hands = torch_item
clock = clock + 0.10; rl_task()
cur_hands = nil
local rpcs_before_same_equip = #sent_rpcs
clock = clock + 0.30; rl_task()
assert(#sent_rpcs == rpcs_before_same_equip + 1 and sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a1 == 14 and sent_rpcs[#sent_rpcs].a2 == "hambat", "Explicit EQUIP_HAMBAT during hambat restore must send exactly one EQUIP RPC")
-- Next tick: hands is STILL nil (in-flight or rejected during recovery); pipelined ATTACK_AG must stay gated!
local rpcs_before_gated_atk = #sent_rpcs
clock = clock + 0.10; rl_task()
assert(#sent_rpcs == rpcs_before_gated_atk, "Pipelined ATTACK_AG before hambat replicates must stay gated after explicit EQUIP_HAMBAT")

-- Tick 21-24: Carried lantern refuel requires replicated percentused rise (NEVER confirms from spoiled bulb!),
-- and confirms immediately once percentused rises!
cur_hands = hambat_item
carry_lantern = true
carried_lantern_pct = 80
bulb_count = 3
clock = clock + 0.40; rl_task()
local rpcs_after_carried_refuel = #sent_rpcs
assert(sent_rpcs[#sent_rpcs].code == 9 and sent_rpcs[#sent_rpcs].a1 == 16, "Carried lantern refuel must dispatch ControllerUseItemOnItemFromInvTile(ADDFUEL)")
-- A bulb disappears/spoils while carried percentused stays 80 -> MUST remain pending & deduplicated!
bulb_count = bulb_count - 1
spoiled_count = spoiled_count + 1
clock = clock + 0.30; rl_task()
assert(#sent_rpcs == rpcs_after_carried_refuel, "Carried lantern refuel must NOT confirm from spoiled bulb while percentused stays flat")
-- Server replicates percentused 80 -> 96 -> verified completion!
carried_lantern_pct = 96
clock = clock + 0.10; rl_task()
assert(#sent_rpcs == rpcs_after_carried_refuel, "Verified carried refuel clears receipt cleanly")
clock = clock + 0.20; rl_task()
assert(#sent_rpcs == rpcs_after_carried_refuel + 1 and sent_rpcs[#sent_rpcs].code == 9 and sent_rpcs[#sent_rpcs].a1 == 16, "Next carried refuel dispatches cleanly after verified completion")
-- Carried lantern reaches 100% (full) -> confirms carried refuel #2, then next tick beside a lit ground lantern (r=3.4) falls through to ground refuel!
carried_lantern_pct = 100
ground_lantern_rad = 3.4
clock = clock + 0.10; rl_task()
clock = clock + 0.20; rl_task()
assert(sent_rpcs[#sent_rpcs].code == 10 and sent_rpcs[#sent_rpcs].a1 == 16 and sent_rpcs[#sent_rpcs].a3 == "lantern", "Full carried lantern must fall through to refuel nearby lit ground lantern")
carry_lantern = false

-- Disable RL policy -> cancels task cleanly.
do_exchange({active = false, url = "http://127.0.0.1:8767/act", hz = 10})
assert(rl_cancelled == true, "Disabling rl_policy must cancel its periodic task")

TEST_RL_REQUESTS = rl_requests
TEST_RL_RPCS = jsonenv.encode_compliant(sent_rpcs)
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }
    const status = lauxlib.luaL_dostring(state, to_luastring(luaHarness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));

    lua.lua_getglobal(state, to_luastring('TEST_RL_RPCS'));
    const rpcs = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    lua.lua_pop(state, 1);

    // 1. Bare head auto-equip footballhat + DirectWalking(1, 0)
    assert.ok(rpcs.some(r => r.code === 7 && r.a1 === 14 && r.a2 === 'footballhat'), 'must auto-equip spare footballhat');
    assert.ok(rpcs.some(r => r.code === 1 && r.a1 === 1 && r.a2 === 0), 'must emit DirectWalking(1, 0)');
    // 2. ATTACK_AG when not mid-swing emits targeted LeftClick(ATTACK=12, noforce=true) to walk into melee range without hitting walls
    assert.ok(rpcs.some(r => r.code === 3 && r.a1 === 12 && r.a4 === 'minotaur' && r.a5 === true), 'must emit targeted LeftClick(ATTACK, minotaur)');
    assert.ok(rpcs.some(r => r.code === 11 && r.a1 === 31), 'must release CONTROL_ATTACK via StopControl on non-attack transition');
    // 3. CRAFT_FOOTBALLHAT two-step: rope (41) then footballhat (42)
    assert.ok(rpcs.some(r => r.code === 6 && r.a1 === 41), 'must craft rope first when rope_cnt == 0');
    assert.ok(rpcs.some(r => r.code === 6 && r.a1 === 42), 'must craft footballhat when rope_cnt >= 1');
    // 4. TOSS_TORCH two-step: equip torch, RightClick(TOSS=17), then auto-restore hambat once hands clear
    assert.ok(rpcs.some(r => r.code === 7 && r.a1 === 14 && r.a2 === 'torch'), 'must equip torch before tossing');
    assert.ok(rpcs.some(r => r.code === 4 && r.a1 === 17 && r.a2 === -632 && r.a3 === 544), 'must RightClick TOSS 4u along move dir');
    assert.ok(rpcs.some(r => r.code === 7 && r.a1 === 14 && r.a2 === 'hambat'), 'must auto-restore hambat after 2-step TOSS_TORCH');
    // 5. REFUEL_LANTERN ground lantern -> ControllerUseItemOnSceneFromInvTile(ADDFUEL=16, lightbulb, lantern)
    assert.ok(rpcs.some(r => r.code === 10 && r.a1 === 16 && r.a2 === 'lightbulb' && r.a3 === 'lantern'), 'must refuel ground lantern');
    // 6. OPEN_CHEST -> LeftClick(RUMMAGE=18, minotaurchest)
    assert.ok(rpcs.some(r => r.code === 3 && r.a1 === 18 && r.a4 === 'minotaurchest'), 'must open minotaurchest via RUMMAGE');
    // 7. Full-inventory cursor overflow clears via ReturnActiveItem (12) while keeping DirectWalking alive
    assert.ok(rpcs.some(r => r.code === 12), 'must clear active_item overflow via ReturnActiveItem');
    assert.ok(rpcs.some(r => r.code === 1 && r.a1 === 0 && r.a2 === 1), 'must keep DirectWalking active while clearing active_item');

    // Verify frame includes rope_cnt, ag.burning, and burning ground torch with landed=true
    lua.lua_getglobal(state, to_luastring('TEST_RL_REQUESTS'));
    lua.lua_rawgeti(state, -1, 1);
    const req1 = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    lua.lua_pop(state, 1);
    lua.lua_rawgeti(state, -1, 12);
    const req8 = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    assert.equal(req1.p.rope_cnt, 0);
    assert.equal(req1.ag.burning, true);
    assert.ok(req1.p.lantern_pct <= 0.25 && req1.p.lantern_pct >= 0.15, 'initial ground lantern estimate must read child lanternlight r=3.4 (~0.20)');
    assert.ok(req1.lights.some(l => l.prefab === 'lantern' && l.r >= 3.35 && l.r <= 3.45 && l.vis === true), 'recorded ground lantern must expose child lanternlight radius and native vis');
    assert.ok(req8.p.lantern_pct >= 0.9, 'ground lantern fuel estimate must refresh after refueling raises child lanternlight radius');
    assert.ok(req8.lights.some(l => l.prefab === 'lantern' && l.r >= 4.85), 'refueled ground lantern must report updated child lanternlight radius');
    assert.ok(req1.lights.some(l => l.prefab === 'torch' && l.landed === true), 'must report burning ground torch');
  } finally {
    lua.lua_close(state);
  }
});

test('RL executor enforces manual takeover, ignores stale activation replies, and stops moving on inference outage', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip('Local integration requires installed DST');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local noop = function() end
local clock = 100
local tick, rl_task, exchange_cb, exchange_body
local pending_rl_cbs = {}
local sent_rpcs = {}
local is_moving = false
local is_busy = false
local postinit = nil
local hambat_item = {GUID = 4001, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, GetDisplayName = function() return "Ham Bat" end}
local torch_item = {GUID = 4002, prefab = "torch", IsValid = function() return true end, HasTag = function() return false end, GetDisplayName = function() return "Torch" end}
local blue_item = {GUID = 4004, prefab = "blue_cap", IsValid = function() return true end, HasTag = function() return false end, GetDisplayName = function() return "Blue Cap" end}
local bulb_item = {GUID = 4005, prefab = "lightbulb", IsValid = function() return true end, HasTag = function() return false end, GetDisplayName = function() return "Light Bulb" end}
local ground_lantern_limbo = false
local ground_lantern = {
    GUID = 4003, prefab = "lantern",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "INLIMBO" and ground_lantern_limbo end,
    entity = {IsVisible = function() return true end},
    GetDisplayName = function() return "Lantern" end,
    GetPhysicsRadius = function() return 0 end,
    Transform = {GetWorldPosition = function() return -635, 0, 544 end},
}
local ground_lantern_light_r = 3.4
local ground_lantern_light = {
    GUID = 4006, prefab = "lanternlight",
    IsValid = function() return not ground_lantern_limbo and ground_lantern_light_r > 0 end,
    HasTag = function(_, tag) return tag == "FX" end,
    entity = {IsVisible = function() return true end, GetParent = function() return ground_lantern end},
    Transform = {GetWorldPosition = function() return -635, 0, 544 end},
    Light = {IsEnabled = function() return not ground_lantern_limbo and ground_lantern_light_r > 0 end, GetRadius = function() return ground_lantern_light_r end},
}
local equipped_hands = nil
local inv_items = {hambat_item, torch_item, blue_item, bulb_item}

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "moving" and is_moving end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function() return 100 end,
    GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return -636, 0, 544 end, GetRotation = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 0.8 end},
    IsInLight = function() return true end,
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 148 end, Max = function() return 150 end, GetPercent = function() return 0.99 end},
        sanity = {GetCurrent = function() return 36 end, Max = function() return 200 end, GetPercent = function() return 0.18 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end},
        inventory = {
            GetItems = function() return inv_items end,
            GetEquips = function() return equipped_hands and {hands = equipped_hands} or {} end,
            GetEquippedItem = function(_, slot) return slot == "hands" and equipped_hands or nil end,
            GetActiveItem = function() return nil end,
            GetOverflowContainer = function() return nil end,
            IsFull = function() return false end,
            GetNumSlots = function() return 15 end,
        },
    },
    components = {playercontroller = {IsEnabled = function() return true end, IsBusy = function() return is_busy end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
}
local ag_ent = {
    GUID = 3001, prefab = "minotaur",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end},
    Transform = {GetWorldPosition = function() return -626, 0, 544 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
}

local input_obj = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop}
local G = {
    rawget = rawget, pairs = pairs, ipairs = ipairs, tonumber = tonumber, tostring = tostring, type = type,
    next = next, select = select, pcall = pcall, error = error, table = table, string = string, math = math,
    json = jsonenv, print = noop,
    GetTime = function() return clock end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return clock end,
    CanEntitySeeTarget = function() return true end,
    OnNetworkDisconnect = function(...) return ... end,
    require = function(name)
        if name == "json" then return jsonenv end
        if name == "screens/redux/scrapbookdata" then return {} end
        return {}
    end,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
    CONTROL_MOVE_UP = 1, CONTROL_ATTACK = 31, CONTROL_PRIMARY = 29, CONTROL_MAP = 35,
    MOUSEBUTTON_LEFT = 1000, MOUSEBUTTON_RIGHT = 1001, KEY_1 = 49,
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, UseItemFromInvTile = 7, ControllerUseItemOnSceneFromInvTile = 10, StopControl = 11},
    ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}, EQUIP = {code = 13}, PICKUP = {code = 14}, TOSS = {code = 15}, EAT = {code = 16}, ADDFUEL = {code = 17}},
    SendRPCToServer = function(code, a1, a2)
        sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = a1, a2 = a2}
        return true
    end,
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "arena-rl-safety" end},
    TheInput = input_obj,
    TheWorld = {state = {cycles = 8, time = 0.74}, HasTag = function(_, tag) return tag == "cave" end, Map = {IsPassableAtPoint = function() return true end}},
    ThePlayer = player_ent, Ents = {},
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period > 0.04 and period < 0.21 and tick then
                rl_task = fn
                return {Cancel = function() if rl_task == fn then rl_task = nil end end}
            elseif period == 0.25 then
                tick = fn
            end
            return {Cancel = noop}
        end,
    },
    TheSim = {
        FindEntities = function()
            local list = ground_lantern_limbo and {player_ent, ag_ent, ground_lantern} or {player_ent, ag_ent, ground_lantern, ground_lantern_light}
            for _, ex in ipairs(extra_scene_ents or {}) do list[#list + 1] = ex end
            return list
        end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb, exchange_body = cb, payload
            elseif url == "http://127.0.0.1:8767/act" then
                last_rl_payload = payload
                pending_rl_cbs[#pending_rl_cbs + 1] = cb
            end
        end,
    },
}

local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
    local modules = {["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE, ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE, ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE, ["scripts/dst_mcp/ag_host.lua"] = DST_AG_HOST_SOURCE, ["scripts/dst_mcp/combat_host.lua"] = DST_COMBAT_HOST_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
    assert(load(assert(modules[path], path), "@mod/"..path, "t", env))()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
postinit()

local function do_exchange(rl_cfg)
    clock = clock + 0.25
    tick()
    local req = jsonenv.decode(exchange_body)
    exchange_cb(jsonenv.encode_compliant({ack_seq = req.seq, control = {bridge_id = "test", intent = "release"}, rl_policy = rl_cfg}), true, 200)
    return req
end

-- 1. Arm activation A, start moving, and queue a delayed callback from activation A
do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-A"})
clock = clock + 0.1; rl_task()
local cb_a1 = table.remove(pending_rl_cbs, 1)
cb_a1(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}), true, 200)
is_moving = true
clock = clock + 0.1; rl_task()
local stale_cb_a2 = table.remove(pending_rl_cbs, 1)

-- 2. Manual gameplay input (KEY_1 while pursuing AG!) cancels pursuit via StopControl + StopWalking + WALKTO
clock = clock + 0.1; rl_task()
local cb_a_atk = table.remove(pending_rl_cbs, 1)
cb_a_atk(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 1}), true, 200)
local count_before_manual = #sent_rpcs
G.TheInput:OnRawKey(G.KEY_1, true)
assert(rl_task == nil, "Manual input must cancel RL task")
local mt_ctrl, mt_stop, mt_walkto = false, false, false
for i = count_before_manual + 1, #sent_rpcs do
    if sent_rpcs[i].code == 11 then mt_ctrl = true end
    if sent_rpcs[i].code == 2 then mt_stop = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 11 then mt_walkto = true end
end
assert(mt_ctrl and mt_stop and mt_walkto, "Manual takeover during attack pursuit must cancel buffered LeftClick(ATTACK)")

-- 3. Stale heartbeat still carrying act-A MUST NOT re-arm RL; exchange reports revoked_activation_id = act-A
local obs_after_manual = do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-A"})
assert(not obs_after_manual.observation.observation_failed, "observe() failed: " .. tostring(obs_after_manual.observation.last_error))
assert(obs_after_manual.observation.rl_policy.revoked_activation_id == "act-A", "Must report revoked activation_id to bridge")
assert(rl_task == nil, "Stale heartbeat with revoked activation_id must not re-arm RL")

-- 4. Bridge confirms disarm, then operator explicitly arms activation B
do_exchange({active = false, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = nil})
do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-B"})
assert(rl_task ~= nil, "New activation_id act-B must arm RL")

-- 5. Delayed callback from act-A fires AFTER act-B armed: MUST be ignored and not block act-B req #1!
local count_before_stale = #sent_rpcs
stale_cb_a2(jsonenv.encode_compliant({ok = true, active = true, move = 9, move_dx = -1, move_dz = 0, verb = 0}), true, 200)
assert(#sent_rpcs == count_before_stale, "Stale reply from prior activation must emit zero RPCs")

clock = clock + 0.1; rl_task()
local cb_b1 = table.remove(pending_rl_cbs, 1)
cb_b1(jsonenv.encode_compliant({ok = true, active = true, move = 5, move_dx = 0, move_dz = 1, verb = 1}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 3 and sent_rpcs[#sent_rpcs].a1 == 12, "act-B req #1 must not be blocked by act-A stale reply")

-- 6. Inference outage (repeated HTTP 500s) releases pursuit via StopControl + StopWalking + WALKTO!
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)("", false, 500)
clock = clock + 0.1; rl_task()
local count_before_outage = #sent_rpcs
table.remove(pending_rl_cbs, 1)("", false, 500)
local released_stop_ctrl, released_stop_walk, released_walkto = false, false, false
for i = count_before_outage + 1, #sent_rpcs do
    if sent_rpcs[i].code == 11 then released_stop_ctrl = true end
    if sent_rpcs[i].code == 2 then released_stop_walk = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 11 then released_walkto = true end
end
assert(released_stop_ctrl and released_stop_walk and released_walkto, "Inference outage must release RL-owned pursuit and walking")

-- 7. Expired reply arriving >= 1.0s after request MUST NOT start movement or refresh last_ok_at!
clock = clock + 0.1; rl_task()
local expired_cb = table.remove(pending_rl_cbs, 1)
clock = clock + 1.15 -- exceeds 1.0s deadline
local count_before_expired = #sent_rpcs
expired_cb(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}), true, 200)
local moved_on_expired = false
for i = count_before_expired + 1, #sent_rpcs do
    if sent_rpcs[i].code == 1 then moved_on_expired = true end
end
assert(not moved_on_expired, "Expired inference reply (>= 1.0s old) must not restart movement")

-- 8. Superseded HTTP 500 arriving AFTER a newer valid reply MUST NOT cancel fresh movement!
clock = clock + 0.1; rl_task()
local superseded_cb = table.remove(pending_rl_cbs, 1)
clock = clock + 0.1; rl_task()
local fresh_cb = table.remove(pending_rl_cbs, 1)
fresh_cb(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}), true, 200)
local count_before_superseded = #sent_rpcs
superseded_cb("", false, 500)
assert(#sent_rpcs == count_before_superseded, "Superseded failure callback must not touch fresh movement")

-- 9. Post-toss restore_hands clears completed ground pickup and restores hambat BEFORE attacking AG!
equipped_hands = hambat_item
ground_lantern_limbo = false
is_moving = false
is_busy = false
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 14}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a1 == 13 and sent_rpcs[#sent_rpcs].a2 == torch_item, "2-step TOSS_TORCH must equip torch first")
-- Server equips torch -> next tick executes RightClick(TOSS) and arms restore_hands=hambat
equipped_hands = torch_item
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 4 and sent_rpcs[#sent_rpcs].a1 == 15, "2-step TOSS_TORCH must send RightClick(TOSS)")
-- Server empties hands; policy picks up ground lantern (verb=8) right after toss
equipped_hands = nil
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 8}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 3 and sent_rpcs[#sent_rpcs].a1 == 14, "PICKUP_LANTERN must send LeftClick(PICKUP)")
-- While STILL walking to ground lantern (not yet INLIMBO, even past restore_hands.after!),
-- an attack verb gated by restore_hands must NOT send EQUIP (which cancels pickup) OR ATTACK,
-- and must keep pursuit tracked even if the RPC takes >300ms to replicate!
is_moving = false
clock = clock + 0.35; rl_task()
local count_before_gated_walk = #sent_rpcs
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 1}), true, 200)
for i = count_before_gated_walk + 1, #sent_rpcs do
    assert(not (sent_rpcs[i].code == 7 and sent_rpcs[i].a1 == 13), "Gated attack while ground pickup is pending must not send EQUIP and cancel pickup")
    assert(not (sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 12), "Gated attack while ground pickup is pending must not send bare-handed ATTACK")
end
-- Trigger manual takeover right now and verify StopWalking + WALKTO cancels the still-tracked ground walk!
local count_before_mt_pickup = #sent_rpcs
G.TheInput:OnRawKey(G.KEY_1, true)
local mt_pickup_stop, mt_pickup_walkto = false, false
for i = count_before_mt_pickup + 1, #sent_rpcs do
    if sent_rpcs[i].code == 2 then mt_pickup_stop = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 11 then mt_pickup_walkto = true end
end
assert(mt_pickup_stop and mt_pickup_walkto, "Manual takeover after gated attack must still cancel active ground pickup walk")

-- Re-arm activation C and verify completed ground pickup restores hambat BEFORE dispatching ATTACK_AG!
do_exchange({active = false, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = nil})
do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-C"})
equipped_hands = hambat_item
ground_lantern_limbo = false
is_moving = false
is_busy = false
clock = clock + 0.6; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 14}), true, 200)
equipped_hands = torch_item
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
equipped_hands = nil
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 8}), true, 200)
-- Lantern pickup completes (entity enters INLIMBO, player idle); next tick policy requests ATTACK_AG (verb=1)
ground_lantern_limbo = true
is_moving = false
is_busy = false
clock = clock + 0.25; rl_task()
local count_before_restore = #sent_rpcs
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 1}), true, 200)
local restored_hambat, bare_attack = false, false
for i = count_before_restore + 1, #sent_rpcs do
    if sent_rpcs[i].code == 7 and sent_rpcs[i].a1 == 13 and sent_rpcs[i].a2 == hambat_item then restored_hambat = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 12 then bare_attack = true end
end
assert(restored_hambat and not bare_attack, "Completed ground pickup must restore hambat before dispatching ATTACK_AG")
-- Once replicated hands confirms hambat, ATTACK_AG dispatches cleanly!
equipped_hands = hambat_item
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 1}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 3 and sent_rpcs[#sent_rpcs].a1 == 12, "ATTACK_AG must dispatch once hambat is confirmed in HANDS")

-- 10. Item-action hold orders stale vs fresh moves by request ID (even within the SAME static tick!):
-- suppresses a pipelined pre-dispatch move captured at the same clock as dispatch, while allowing a
-- fresh post-dispatch dodge captured immediately after dispatch!
clock = clock + 0.5; rl_task()
local cb_eat_req = table.remove(pending_rl_cbs, 1)
rl_task() -- captured at the EXACT same clock tick before eat dispatches!
local cb_stale_move = table.remove(pending_rl_cbs, 1)
cb_eat_req(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 10}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 7 and sent_rpcs[#sent_rpcs].a1 == 16, "EAT_BLUECAP must dispatch UseItemFromInvTile(EAT)")
local count_after_eat = #sent_rpcs
-- Stale pre-dispatch move (same clock tick, req_id <= move_hold_req_id) must be suppressed!
cb_stale_move(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}), true, 200)
assert(#sent_rpcs == count_after_eat, "Same-tick pre-dispatch movement must not interrupt fresh EAT_BLUECAP")
-- Fresh post-dispatch dodge (captured AFTER dispatch, still within 300ms hold) MUST execute!
rl_task()
local cb_fresh_dodge = table.remove(pending_rl_cbs, 1)
cb_fresh_dodge(jsonenv.encode_compliant({ok = true, active = true, move = 5, move_dx = 0, move_dz = 1, verb = 0}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 1 and sent_rpcs[#sent_rpcs].a1 == 0 and sent_rpcs[#sent_rpcs].a2 == 1, "Fresh post-dispatch dodge must execute immediately during item-action hold")

-- 11. Replacing an active activation (act-C -> act-D without disabling first) during a ground refuel
-- cancels the old refuel walk AND retires pending_refuel so act-D can immediately refuel; also verify
-- that if a ground lantern extinguishes mid-approach (r -> 0), the executor cancels the refuel walk
-- immediately instead of waiting for timeout!
ground_lantern_limbo = false
clock = clock + 0.5; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 13}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 10 and sent_rpcs[#sent_rpcs].a1 == 17, "Ground refuel under act-C must dispatch ControllerUseItemOnSceneFromInvTile(ADDFUEL)")
local count_before_replace = #sent_rpcs
do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-D"})
local rep_stop, rep_walkto = false, false
for i = count_before_replace + 1, #sent_rpcs do
    if sent_rpcs[i].code == 2 then rep_stop = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 11 then rep_walkto = true end
end
assert(rep_stop and rep_walkto, "Replacing an active activation during ground refuel must cancel the old walk")
clock = clock + 0.1; rl_task()
local cb_gl_refuel = table.remove(pending_rl_cbs, 1)
rl_task() -- pipelined pre-dispatch move/equip/attack-fallback captured before ground refuel dispatches!
local cb_gl_stale_equip = table.remove(pending_rl_cbs, 1)
cb_gl_refuel(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 13}), true, 200)
assert(sent_rpcs[#sent_rpcs].code == 10 and sent_rpcs[#sent_rpcs].a1 == 17, "New activation act-D must not be blocked by act-C's retired pending_refuel")
local count_after_gl_refuel = #sent_rpcs
-- Stale pre-dispatch EQUIP_TORCH (verb=6) arriving 450ms later (past 300ms, still within 1s limit)
-- must STILL be rejected by request-ID cutoff and NOT cancel ground refuel pursuit!
clock = clock + 0.45
cb_gl_stale_equip(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 6}), true, 200)
assert(#sent_rpcs == count_after_gl_refuel, "Delayed (>300ms) pre-dispatch EQUIP must not interrupt fresh ground refuel")
-- Also verify a stale pre-dispatch attack with missing target (verb=2) preserves ground refuel pursuit
-- so a subsequent ordinary HOLD (move=0, verb=0) does not cancel the refuel walk!
do_exchange({active = true, backend = "rl", url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-E"})
clock = clock + 0.1; rl_task()
local cb_gl_refuel2 = table.remove(pending_rl_cbs, 1)
rl_task()
local cb_gl_stale_atk_miss = table.remove(pending_rl_cbs, 1)
cb_gl_refuel2(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 13}), true, 200)
local count_after_gl_refuel2 = #sent_rpcs
cb_gl_stale_atk_miss(jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 2}), true, 200)
assert(#sent_rpcs == count_after_gl_refuel2, "Stale pre-dispatch missing-target attack must not cancel fresh ground refuel")
clock = clock + 0.05; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
assert(#sent_rpcs == count_after_gl_refuel2, "Ordinary HOLD after ignored stale attack fallback must preserve ground refuel walk")
-- Now extinguish the ground lantern mid-refuel (r=0): next tick MUST immediately cancel the walk
-- and allow PICKUP_LANTERN without waiting 2.5s!
ground_lantern_light_r = 0
local count_before_ext = #sent_rpcs
clock = clock + 0.1; rl_task()
table.remove(pending_rl_cbs, 1)(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 8}), true, 200)
local ext_stop, ext_walkto, ext_pickup = false, false, false
for i = count_before_ext + 1, #sent_rpcs do
    if sent_rpcs[i].code == 2 then ext_stop = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 11 then ext_walkto = true end
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 14 then ext_pickup = true end
end
assert(ext_stop and ext_walkto and ext_pickup, "Ground lantern extinguishing mid-refuel must immediately cancel refuel walk and allow PICKUP_LANTERN")

-- 12. Live 8-ray ground + solid obstacle clearance (p.clr8, adapter 0.19.67):
-- Reproduces Trial #15's south-cliff geometry (cliff right to the West of Wilson) plus solid
-- pillar_ruins (North), wall_ruins (East), and falling ruins_cavein_obstacle (South, must NOT clip).
local px0, _, pz0 = player_ent.Transform:GetWorldPosition()
G.TheWorld.Map.IsPassableAtPoint = function(_, x, _, z)
    return x >= px0 - 0.1 and z >= pz0 - 14.0
end
extra_scene_ents = {
    {
        GUID = 9001, prefab = "pillar_ruins",
        IsValid = function() return true end,
        HasTag = function(_, t) return t == "charge_barrier" end,
        Transform = {GetWorldPosition = function() return px0, 0, pz0 + 10.0 end},
        AnimState = {IsCurrentAnimation = function(_, a) return a == "idle1" end},
    },
    {
        GUID = 9002, prefab = "wall_ruins",
        IsValid = function() return true end,
        HasTag = function(_, t) return t == "wall" end,
        GetPhysicsRadius = function() return 0.5 end,
        Transform = {GetWorldPosition = function() return px0 + 6.0, 0, pz0 end},
    },
    {
        GUID = 9003, prefab = "ruins_cavein_obstacle",
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetPhysicsRadius = function() return 1.0 end,
        Transform = {GetWorldPosition = function() return px0, 12.0, pz0 - 4.0 end}, -- airborne falling!
        AnimState = {IsCurrentAnimation = function(_, a) return a == "fall2" end},
    },
}
clock = clock + 0.1; rl_task()
local clr_frame = jsonenv.decode(last_rl_payload)
assert(type(clr_frame.p.clr8) == "table" and #clr_frame.p.clr8 == 8, "p.clr8 must emit 8 clearance floats")
-- Ray 1 (+X East): wall_ruins at +6.0 with r=0.5+0.5=1.0 -> hit at 5.0u = 0.25
assert(math.abs(clr_frame.p.clr8[1] - 0.25) < 0.02, "East ray must clip wall_ruins at 5.0u, got " .. tostring(clr_frame.p.clr8[1]))
-- Ray 3 (+Z North): pillar_ruins at +10.0 with r=2.85 -> hit at 7.15u = 0.3575
assert(math.abs(clr_frame.p.clr8[3] - 0.358) < 0.02, "North ray must clip pillar_ruins at 7.15u, got " .. tostring(clr_frame.p.clr8[3]))
-- Ray 5 (-X West): impassable cliff right at px0 - 0.1 -> ~0.0 (NOT hardcoded 0.90!)
assert(clr_frame.p.clr8[5] <= 0.02, "West ray must detect immediate cliff wall, got " .. tostring(clr_frame.p.clr8[5]))
-- Ray 7 (-Z South): falling airborne cave-in at -4.0 ignored -> hits south cliff at 14.0u = 0.70
assert(math.abs(clr_frame.p.clr8[7] - 0.70) < 0.02, "South ray must ignore airborne cave-in and hit cliff at 14.0u, got " .. tostring(clr_frame.p.clr8[7]))
-- Hugging a pillar slightly inside nominal radius (2.73u < 2.85u) must clip rays TOWARD the pillar
-- while keeping rays pointing AWAY from the pillar open (never all-zero [0,0,0,0,0,0,0,0]!).
extra_scene_ents = {
    {
        GUID = 9004, prefab = "pillar_ruins",
        IsValid = function() return true end,
        HasTag = function(_, t) return t == "charge_barrier" end,
        Transform = {GetWorldPosition = function() return px0, 0, pz0 + 2.73 end},
        AnimState = {IsCurrentAnimation = function(_, a) return a == "idle1" end},
    },
}
clock = clock + 0.1; rl_task()
local hug_frame = jsonenv.decode(last_rl_payload)
assert(hug_frame.p.clr8[3] == 0, "Ray pointing straight into hugged pillar (North) must be 0, got " .. tostring(hug_frame.p.clr8[3]))
assert(hug_frame.p.clr8[1] > 0.9, "Perpendicular East ray next to hugged pillar must stay open, got " .. tostring(hug_frame.p.clr8[1]))
assert(math.abs(hug_frame.p.clr8[7] - 0.70) < 0.02, "Escape South ray away from hugged pillar must stay open (0.70), got " .. tostring(hug_frame.p.clr8[7]))
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ]) {
      lua.lua_pushstring(state, to_luastring(source));
      lua.lua_setglobal(state, to_luastring(name));
    }
    const status = lauxlib.luaL_dostring(state, to_luastring(luaHarness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
  } finally {
    lua.lua_close(state);
  }
});

test('run-rl-arena helpers verify policy identity, arena session, shutdown save, and locked save archiving', async () => {
  const locks = readExpectedSimLocks();
  assert.match(locks.expectedObsSchemaHash, /^0x[0-9a-f]{16}$/);
  assert.match(locks.expectedEngineFingerprint, /^0x[0-9a-f]{16}$/);
  const goodHealth = {
    ok: true,
    ckpt: '.local/train/ppo/a/best.pt',
    ckpt_resolved: join(process.cwd(), '.local', 'train', 'ppo', 'a', 'best.pt'),
    ckpt_sha256: 'abc123',
    deterministic: true,
    device: 'cuda:0',
    engine_fingerprint: locks.expectedEngineFingerprint,
    obs_schema_hash: locks.expectedObsSchemaHash,
  };
  const vOpts = {
    ckptPath: '.local/train/ppo/a/best.pt',
    expectedCkptSha256: 'abc123',
    expectedFingerprint: locks.expectedEngineFingerprint,
    expectedObsSchemaHash: locks.expectedObsSchemaHash,
    deterministic: true,
    device: 'cuda',
  };
  assert.ok(verifyPolicyHealth(goodHealth, vOpts));
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, ckptPath: '.local/train/ppo/b/best.pt' }), /different checkpoint/);
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, expectedCkptSha256: 'def456' }), /digest mismatch/);
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, expectedFingerprint: '0x0000000000000001' }), /engine_fingerprint mismatch/);
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, expectedObsSchemaHash: '0x0000000000000002' }), /obs_schema_hash mismatch/);
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, deterministic: false }), /sampling mismatch/);
  assert.throws(() => verifyPolicyHealth(goodHealth, { ...vOpts, device: 'cpu' }), /device mismatch/);

  const goodObs = {
    connected: true,
    lifecycle: 'in_game',
    observation: {
      adapter: { version: '0.19.67', capabilities: ['demo_record', 'rl_policy'] },
      world: { id: 'caves-w7', shard: 'caves' },
      connection: { host: '127.0.0.1', port: 11000 },
      player: { prefab: 'wilson', controls_enabled: true, health: { current: 150 }, movement_prediction: false },
    },
  };
  const nativeOk = { world_id: 'caves-w7', players: 1, prefab: 'wilson' };
  assert.equal(verifyArenaSession(goodObs, { expectedWorldId: 'caves-w7', nativeCavesStatus: nativeOk }).ok, true);
  // Missing connection AND missing native verification must fail (never arm in an unverified world!)
  const noConnObs = { ...goodObs, observation: { ...goodObs.observation, connection: null } };
  assert.equal(verifyArenaSession(noConnObs).ok, false);
  // Missing connection WITH matching owned native world_id + players=1 passes; requireNativeStatus fails closed when null!
  assert.equal(verifyArenaSession(noConnObs, { expectedWorldId: 'caves-w7', nativeCavesStatus: nativeOk, requireNativeStatus: true }).ok, true);
  assert.equal(verifyArenaSession(noConnObs, { expectedWorldId: 'caves-w7', nativeCavesStatus: null, requireNativeStatus: true }).ok, false);
  // Wrong world_id or 0 players on owned Caves server fails!
  assert.equal(verifyArenaSession(noConnObs, { expectedWorldId: 'other-world', nativeCavesStatus: nativeOk }).ok, false);
  assert.equal(verifyArenaSession(noConnObs, { expectedWorldId: 'caves-w7', nativeCavesStatus: { ...nativeOk, players: 0 } }).ok, false);
  assert.equal(verifyArenaSession({ ...goodObs, observation: { ...goodObs.observation, world: { id: 'caves-w7', shard: 'surface' } } }, { expectedWorldId: 'caves-w7', nativeCavesStatus: nativeOk }).ok, false);
  assert.equal(verifyArenaSession({ ...goodObs, observation: { ...goodObs.observation, connection: { host: '192.0.2.1', port: 10999 } } }, { expectedWorldId: 'caves-w7', nativeCavesStatus: nativeOk }).ok, false);
  assert.equal(verifyArenaSession({ ...goodObs, observation: { ...goodObs.observation, player: { ...goodObs.observation.player, movement_prediction: true } } }, { expectedWorldId: 'caves-w7', nativeCavesStatus: nativeOk }).fatal, true);

  // Guardian kill latching works even after corpse erodes and only minotaurchest remains!
  const d1 = detectGuardianKillOrChest({ observation: { mobs: [{ prefab: 'minotaur', dead: false }] } }, false);
  assert.equal(d1.agSeenAlive, true);
  assert.equal(d1.killed, false);
  const d2 = detectGuardianKillOrChest({ observation: { mobs: [], structures: [{ prefab: 'minotaurchest' }] } }, d1.agSeenAlive);
  assert.equal(d2.killed, true);
  assert.equal(d2.hasChest, true);
  assert.equal(d2.chestOpened, false);
  const d3 = detectGuardianKillOrChest({ observation: { mobs: [], structures: [{ prefab: 'minotaurchest', opened: true }] } }, d1.agSeenAlive);
  assert.equal(d3.chestOpened, true);

  // Inference progress watchdog catches process crash and stalled episode_steps!
  assert.equal(checkInferenceProgress({ policyExited: true, health: null, lastSteps: 5, lastProgressMs: 0, nowMs: 1000 }).ok, false);
  const pOk = checkInferenceProgress({ policyExited: false, health: { episode_steps: 10 }, lastSteps: 5, lastProgressMs: 0, nowMs: 3000 });
  assert.equal(pOk.ok, true);
  assert.equal(pOk.lastSteps, 10);
  assert.equal(checkInferenceProgress({ policyExited: false, health: { episode_steps: 10 }, lastSteps: 10, lastProgressMs: 3000, nowMs: 13500 }).ok, false);

  const agWeightsSha = readExpectedAgLuaWeightsSha256();
  assert.match(agWeightsSha, /^[0-9a-f]{64}$/);
  assert.equal(verifyShutdownOutcome({ exitCode: 0, timedOut: false, shutdownResult: { saved: true, shards: { Master: { saved: true }, Caves: { saved: true } } } }).ok, true);
  assert.equal(verifyShutdownOutcome({ exitCode: null, timedOut: true, shutdownResult: null }).ok, false);
  assert.equal(verifyShutdownOutcome({ exitCode: 0, timedOut: false, shutdownResult: { saved: false, shards: { Master: { saved: true }, Caves: { saved: false } } } }).ok, false);

  const tmp = mkdtempSync(join(tmpdir(), 'dst-rl-arena-test-'));
  try {
    const ckptDir = join(tmp, 'ckpt');
    const storage = join(tmp, 'storage');
    const liveSave = join(storage, 'dst-dev');
    mkdirSync(join(ckptDir, 'AgentDev', 'Master'), { recursive: true });
    mkdirSync(join(ckptDir, 'AgentDev', 'Caves'), { recursive: true });
    writeFileSync(join(ckptDir, 'AgentDev', 'Master', 'saveindex'), 'fresh-master');
    writeFileSync(join(ckptDir, 'AgentDev', 'Caves', 'saveindex'), 'fresh-caves');

    mkdirSync(join(liveSave, 'AgentDev', 'Master'), { recursive: true });
    writeFileSync(join(liveSave, 'AgentDev', 'Master', 'saveindex'), 'old-trial');

    writeFileSync(join(storage, 'server-owner.json'), JSON.stringify({ id: 'other' }));
    await assert.rejects(
      restoreArenaSave({ storageRoot: storage, checkpointDir: ckptDir, liveSaveDir: liveSave, runId: 't1', stamp: 's1' }),
      /already has a server owner/,
    );
    assert.equal(readFileSync(join(liveSave, 'AgentDev', 'Master', 'saveindex'), 'utf8'), 'old-trial');
    rmSync(join(storage, 'server-owner.json'));

    const res = await restoreArenaSave({ storageRoot: storage, checkpointDir: ckptDir, liveSaveDir: liveSave, runId: 't1', stamp: 's1' });
    assert.ok(res.archiveDir && existsSync(join(res.archiveDir, 'AgentDev', 'Master', 'saveindex')));
    assert.equal(readFileSync(join(res.archiveDir, 'AgentDev', 'Master', 'saveindex'), 'utf8'), 'old-trial');
    assert.equal(readFileSync(join(liveSave, 'AgentDev', 'Master', 'saveindex'), 'utf8'), 'fresh-master');
    assert.equal(existsSync(join(storage, 'server-owner.json')), false, 'lease must be released after restore');
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test('Adapter 0.24.0: modmain runs pure-Lua 15 Hz AG policy and sliced pure-Lua MobileUNet-64 with zero external HTTP servers', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip('Local integration requires installed DST');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => ['scripts/json.lua', 'scripts/screens/redux/scrapbookdata.lua'].includes(entry.name),
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 10, 100
local tick, frame_tick, rl_task, rl_period = nil, nil, nil, nil
local exchange_cb, exchange_body = nil, nil
local external_http_urls = {}
local sent_rpcs = {}
local postinit = nil
local current_shard_cave = true
local world_id_val = "world-ag-map-0240"
local current_screen_name = "HUD"
local function noop() end

local hambat_item = {GUID = 501, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 55 end}}}}}
local lantern_item = {GUID = 502, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 80 end}}}}}
local hat_item = {GUID = 503, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 90 end}}}}}
local ag_mob = {
    GUID = 601, prefab = "minotaur",
    IsValid = function() return true end,
    HasTag = function(_, tag) return tag == "hostile" or tag == "epic" end,
    entity = {IsVisible = function() return true end},
    Transform = {GetWorldPosition = function() return 6, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == "idle" end, GetCurrentAnimationFrame = function() return 4 end, GetCurrentAnimationLength = function() return 1 end},
    replica = {combat = {GetTarget = function() return G.ThePlayer end}},
    Physics = {GetRadius = function() return 2.2 end},
    GetPhysicsRadius = function() return 2.2 end,
}
local bulb = {
    GUID = 602, prefab = "flower_cave",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end},
    Transform = {GetWorldPosition = function() return 8, 0, 4 end},
    Light = {IsEnabled = function() return true end, GetCalculatedRadius = function() return 4.5 end},
    GetPhysicsRadius = function() return 0.3 end,
}

G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = function() end,
    math = math, table = table, string = string, tostring = tostring, type = type,
    rawget = rawget, rawset = rawset, coroutine = coroutine, collectgarbage = collectgarbage,
    package = {loaded = {}},
    load = load, loadstring = load,
    json = jsonenv,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.0005; return real_clock end,
    OnNetworkDisconnect = function() end,
    TheFrontEnd = {GetActiveScreen = function() return {name = current_screen_name} end, overlayroot = {AddChild = function(_, c) return c end}},
    require = function(path)
        if path == "screens/redux/scrapbookdata" then return assert(load(DST_SCRAPBOOK_SOURCE))() end
        return function() return {SetHAnchor = noop, SetVAnchor = noop, SetScaleMode = noop, SetPosition = noop, SetClickable = noop, SetColour = noop, SetString = noop} end
    end,
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return world_id_val end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, name) self.components[name] = {AddOnUpdate = noop, RemoveOnUpdate = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            if period == 0.25 then tick = fn
            elseif period <= 0.002 then frame_tick = fn
            elseif period < 0.21 and period > 0.04 then rl_task = fn; rl_period = period end
            return {Cancel = function() if rl_task == fn then rl_task = nil end end}
        end,
        DoStaticTaskInTime = function(_, _, fn) fn() end,
    },
    TheSim = {
        FindEntities = function() return {ag_mob, bulb} end,
        QueryServer = function(_, url, cb, _, body)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_body = body; exchange_cb = cb
            else
                external_http_urls[#external_http_urls + 1] = url
            end
        end,
    },
    TheWorld = {
        state = {phase = "night", cycles = 9, time = 0.74, season = "autumn", isfullmoon = false},
        HasTag = function(_, tag) return tag == "cave" and current_shard_cave end,
        Map = {
            IsPassableAtPoint = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
            IsVisualGroundAtPoint = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
            IsOceanAtPoint = function() return false end,
            GetTileAtPoint = function() return current_shard_cave and 17 or 6 end,
            GetTileCenterPoint = function(_, x, _, z) return math.floor(x / 4) * 4 + 2, 0, math.floor(z / 4) * 4 + 2 end,
        },
        GroundCreep = {OnCreep = function() return false end},
        GroundTiles = {},
    },
    RoadManager = {IsOnRoad = function() return false end},
    INVERTED_WORLD_TILES = {[6] = "GRASS", [17] = "MUD"},
    CanPrototypeRecipe = function() return true end,
    CanEntitySeeTarget = function() return true end,
    CanEntitySeePoint = function() return true end,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, UseItemFromInvTile = 7, DropItemFromInvTile = 8, MakeRecipeFromMenu = 9, StopControl = 11},
    CONTROL_ATTACK = 30,
    ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}, EQUIP = {code = 13}, PICKUP = {code = 14}, TOSS = {code = 15}, ADDFUEL = {code = 16}, RUMMAGE = {code = 17}, EAT = {code = 18}},
    AllRecipes = {
        torch = {name = "torch", product = "torch", rpc_id = 101, ingredients = {}, level = {}},
        rope = {name = "rope", product = "rope", rpc_id = 102, ingredients = {}, level = {}},
        footballhat = {name = "footballhat", product = "footballhat", rpc_id = 103, ingredients = {}, level = {}},
    },
    SendRPCToServer = function(code, a1, a2, a3, a4)
        sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = a1, a2 = a2, a3 = a3, a4 = a4}
    end,
    Ents = {[501] = hambat_item, [502] = lantern_item, [503] = hat_item, [601] = ag_mob, [602] = bulb},
}
G.ThePlayer = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    GetDisplayName = function() return "Wilson" end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, e)
        local ex, _, ez = e.Transform:GetWorldPosition()
        return ex * ex + ez * ez
    end,
    CanSeePointOnMiniMap = function(_, x, _, z) return math.abs(x) <= 24 and math.abs(z) <= 24 end,
    player_classified = {},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == "idle_loop" end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {IsInLight = function() return true end, GetLightValue = function() return 0.9 end},
    IsInLight = function() return true end,
    components = {
        playercontroller = {
            IsBusy = function() return false end,
            IsEnabled = function() return true end,
            locomotor = nil,
            IsControlPressed = function() return false end,
            ClearActionHold = noop,
            RemoteStopAllControls = noop,
            RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
        playeractionpicker = {
            GetLeftClickActions = function() return {} end,
            GetRightClickActions = function() return {} end,
            SortActionList = function() return {} end,
            GetInventoryActions = function() return {} end,
            GetEquippedActions = function() return {} end,
            GetSceneActions = function() return {} end,
            GetPointActions = function() return {} end,
        },
        skilltreeupdater = {GetActivatedSkills = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 120 end, Max = function() return 150 end, GetPercent = function() return 0.8 end},
        sanity = {GetCurrent = function() return 150 end, Max = function() return 200 end, GetPercent = function() return 0.75 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, CanBuild = function() return false end, HasIngredients = function() return false end, IsBuildBuffered = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end},
        inventory = {
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return hambat_item end
                if slot == "head" then return hat_item end
                return nil
            end,
            GetEquips = function() return {hands = hambat_item, head = hat_item} end,
            GetItems = function() return {lantern_item} end,
            GetOverflowContainer = function() return nil end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            IsFull = function() return false end,
        },
    },
}

local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
local mod_sources = {
    ["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE,
    ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE,
    ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE,
    ["scripts/dst_mcp/ag_host.lua"] = DST_AG_HOST_SOURCE,
    ["scripts/dst_mcp/combat_host.lua"] = DST_COMBAT_HOST_SOURCE,
    ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE,
    ["scripts/dst_mcp/ag_lua_runtime.lua"] = DST_AG_LUA_SOURCE,
    ["scripts/dst_mcp/ag_lua_weights.lua"] = DST_AG_WEIGHTS_SOURCE,
    ["scripts/dst_mcp/map_unet_client.lua"] = DST_MAP_CLIENT_SOURCE,
    ["scripts/dst_mcp/map_unet_surface.lua"] = DST_MAP_SURFACE_SOURCE,
    ["scripts/dst_mcp/map_unet_caves.lua"] = DST_MAP_CAVES_SOURCE,
}
env.modimport = function(path)
    local src = assert(mod_sources[path], "missing sandbox module: " .. tostring(path))
    local fn = assert(load(src, "@mod/" .. path, "t", env))
    fn()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
postinit()

local function do_exchange(extra)
    clock = clock + 0.25
    tick()
    local req = jsonenv.decode(exchange_body)
    local resp = {ack_seq = req.seq, control = {bridge_id = "test", intent = "release"}}
    for k, v in pairs(extra or {}) do resp[k] = v end
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    return req
end

-- 1. First exchange pre-warms AG pure-Lua engine and exposes ag_lua + map_lua capabilities
do_exchange({rl_policy = {active = false, backend = "lua", hz = 15}})
local ob1 = do_exchange({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-lua-1"}})
assert(not ob1.observation.observation_failed, "observe() failed: " .. tostring(ob1.observation.last_error))
assert(ob1.observation.adapter.version == "0.29.0", "Expected adapter 0.29.0")
assert(ob1.observation.rl_policy.lua.engine_fingerprint == "0xc3d98e4764b013f8", "Expected AG rev 14 fingerprint")
assert(ob1.observation.rl_policy.lua.actor_params == 387939, "Expected Dense HardGRU-256 387939 params")
assert(ob1.observation.rl_policy.lua.weights_sha256 == "825e6be2f665e06b0ff24ef50fa12c2265ff0427cc5735e3915da88132cf646a", "Expected AG rev 14 QAT weights_sha256")
local has_ag_lua, has_map_lua = false, false
for _, c in ipairs(ob1.observation.adapter.capabilities) do
    if c == "ag_lua" then has_ag_lua = true end
    if c == "map_lua" then has_map_lua = true end
end
assert(has_ag_lua and has_map_lua, "Adapter 0.24.0 must advertise ag_lua and map_lua")
assert(ob1.observation.rl_policy.lua.ready == true, "AG pure-Lua engine must pre-warm ready")
assert(ob1.observation.rl_policy.lua.policy_hz == 15, "AG pure-Lua policy_hz must be 15")
assert(rl_task ~= nil and rl_period >= 0.060 and rl_period <= 0.063, "P1-1: AG 15 Hz pure-Lua must use exact 1.85*FRAMES cadence, got " .. tostring(rl_period))

-- 2. Step 5 synchronous AG pure-Lua ticks: ZERO external HTTP calls, step increments, rtt recorded!
for i = 1, 5 do
    clock = clock + (1 / 15)
    rl_task()
end
-- P1-1: UI pause (PauseScreen) pauses rl_tick cleanly without advancing step!
current_screen_name = "PauseScreen"
clock = clock + (1 / 15)
rl_task()
current_screen_name = "HUD"
local ob2 = do_exchange({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-lua-1"}})
assert(#external_http_urls == 0, "AG pure-Lua must make ZERO external HTTP calls")
assert(ob2.observation.rl_policy.step == 5, "AG pure-Lua must record 5 executed steps (paused tick skipped)")
assert(ob2.observation.rl_policy.rtt.samples == 5, "AG pure-Lua must record 5 RTT samples")
assert(#sent_rpcs >= 1, "AG pure-Lua must dispatch native RPCs")

-- #477: Fresh-world (x=+320, z=-210) + Thulecite Ruins-rush kit (ruins_bat, ruinshat, armorruins, dropperwebs)
do
    local ag_mod = assert(load(DST_AG_LUA_SOURCE, "@ag-fresh-world", "t", {GLOBAL = G}))()
    local enc_ag = ag_mod.create_encoder(G)
    -- Step 1 + 2: Phase 2 jump_atk_pre >= 1.0s at fresh-world (+320, -210) must NEVER clamp to World 7 (-632, 562)!
    enc_ag.extract_frame({
        sim_t = 1.0, lc = "in_game",
        p = {x = 320, z = -210, hp = 150, hun = 150, san = 150, hands = "ruins_bat", hands_pct = 0.9, head = "ruinshat", head_pct = 0.8, body = "armorruins", body_pct = 0.9, has_melee = true, melee_pct = 0.9, armor_cnt = 2, lit = true},
        ag = {id = "900", x = 328, z = -210, p2 = true, anim = "jump_atk_pre", can_see = true},
        pillars = {}, shadows = {}, tentacles = {}, lights = {}, loot = {},
        dropperwebs = {{id = "dw1", x = 330, z = -210}},
    })
    local fr_fw = enc_ag.extract_frame({
        sim_t = 2.2, lc = "in_game",
        p = {x = 320, z = -210, hp = 150, hun = 150, san = 150, hands = "ruins_bat", hands_pct = 0.9, head = "ruinshat", head_pct = 0.8, body = "armorruins", body_pct = 0.9, has_melee = true, melee_pct = 0.9, armor_cnt = 2, lit = true},
        ag = {id = "900", x = 328, z = -210, p2 = true, anim = "jump_atk_pre", can_see = true},
        pillars = {}, shadows = {}, tentacles = {}, lights = {}, loot = {},
        dropperwebs = {{id = "dw1", x = 330, z = -210}},
    })
    assert(math.abs(fr_fw.obs[58]) <= 1.0 and math.abs(fr_fw.obs[59]) <= 1.0,
        "#477: Fresh-world leap_tx/tz must stay relative <=1.0, got " .. tostring(fr_fw.obs[58]) .. "," .. tostring(fr_fw.obs[59]))
    assert(fr_fw.obs[12] == 1.0, "#477: Equipped ruins_bat must set melee hands one-hot obs[12]=1.0")
    assert(fr_fw.obs[17] >= 0.89, "#477: Thulecite armor must map max(head,body) armor pct into obs[17]")
    assert(math.abs(fr_fw.obs[196] - 0.4) < 1e-4, "#477: Real dropperweb at 10u must encode obs[196]=0.4, got " .. tostring(fr_fw.obs[196]))
end

-- P1-1: dst_stop cleanly stops active rl_policy; world change also revokes active rl_policy!
do_exchange({command = {id = "stop-ag-1", verb = "stop", args = {}}})
assert(rl_task == nil, "P1-1: dst_stop must stop active rl_policy")
do_exchange({rl_policy = {active = false, backend = "lua", hz = 15}})
do_exchange({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-lua-world"}})
assert(rl_task ~= nil, "Re-arming AG pure-Lua must schedule task")
local saved_world = G.TheWorld
G.TheWorld = {state = saved_world.state, HasTag = saved_world.HasTag, Map = saved_world.Map, GroundCreep = saved_world.GroundCreep, GroundTiles = saved_world.GroundTiles}
rl_task()
assert(rl_task == nil, "P1-1: world instance change must revoke active rl_policy")
local ob_wrev = do_exchange({rl_policy = {active = false, backend = "lua", hz = 15}})
assert(ob_wrev.observation.rl_policy.revoked_reason == "world_or_player_changed", "Expected world_or_player_changed revoke reason")
G.TheWorld = saved_world

-- P1-2: deterministic local error inside rl_execute surfaces and revokes rl_policy (never silently swallowed!)
do_exchange({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-lua-err"}})
assert(rl_task ~= nil, "Re-arming AG pure-Lua before error test must schedule task")
local saved_rpc = G.SendRPCToServer
G.SendRPCToServer = function() error("injected_rpc_fault") end
rl_task()
G.SendRPCToServer = saved_rpc
assert(rl_task == nil, "P1-2: deterministic rl_execute error must revoke active rl_policy")
local ob_erev = do_exchange({rl_policy = {active = false, backend = "lua", hz = 15}})
assert(type(ob_erev.observation.rl_policy.revoked_reason) == "string"
    and ob_erev.observation.rl_policy.revoked_reason:find("ag_lua_execute_failed", 1, true) ~= nil,
    "P1-2: expected ag_lua_execute_failed revoke reason, got " .. tostring(ob_erev.observation.rl_policy.revoked_reason))

-- 3. Pure-Lua MobileUNet-64 sliced query on Caves shard (ZERO HTTP :8768!)
local caves_query = {
    id = "mp-caves-1",
    shard = "caves",
    player = {x = 0, z = 0},
    frontiers = {{x = 16, z = 0, heading_x = 1, heading_z = 0}, {x = -16, z = 0, heading_x = -1, heading_z = 0}},
    targets = {"poi_ancient_guardian", "biome_mud"},
    top_k = 3,
}
do_exchange({map_predict_query = caves_query})
local ticks_run = 0
local map_res = nil
for i = 1, 800 do
    frame_tick()
    ticks_run = i
    if (i % 40) == 0 or i == 800 then
        local obm = do_exchange({map_predict_query = caves_query})
        if obm.observation.map_predict_result ~= nil then
            map_res = obm.observation.map_predict_result
            break
        end
    end
end
assert(map_res ~= nil and map_res.id == "mp-caves-1", "MapUNet sliced query must finish and emit map_predict_result")
assert(map_res.error == nil, "MapUNet caves query errored: " .. tostring(map_res.error))
assert(map_res.shard == "caves" and map_res.backend == "lua", "Expected caves lua MapUNet result")
assert(map_res.predictions and map_res.predictions.poi_ancient_guardian and map_res.predictions.biome_mud, "Expected requested predictions")
assert(#external_http_urls == 0, "Pure-Lua MapUNet must make ZERO HTTP :8768 calls")

-- 4. Next exchange after ack clears map_predict_result; P1-3 abandoned query cancels cleanly!
local ob_after_ack = do_exchange({})
assert(ob_after_ack.observation.map_predict_result == nil, "Acked map_predict_result must not re-send")
assert(ob_after_ack.observation.map_unet.loaded_shard == "caves", "Caves shard should stay loaded while in caves")
do_exchange({map_predict_query = {id = "mp-abandoned", shard = "caves", targets = {"biome_mud"}, top_k = 2}})
frame_tick()
do_exchange({}) -- bridge stops sending map_predict_query after timeout -> client must abandon cleanly!
local ob_aband = do_exchange({})
assert(ob_aband.observation.map_unet.running == false and ob_aband.observation.map_predict_result == nil, "P1-3: omitted map_predict_query must abandon active sliced job cleanly")

-- 5. Switching shard to surface unloads caves shard (including defensive package.loaded clear); P1-3 OnNetworkDisconnect also unloads & clears map_unet!
G.package.loaded["dst_mcp/map_unet_caves"] = true
current_shard_cave = false
world_id_val = "world-surface-0240"
local ob_surf = do_exchange({})
assert(ob_surf.observation.map_unet.loaded_shard == nil, "Switching shard caves -> surface must eagerly unload caves bundle")
assert(G.package.loaded["dst_mcp/map_unet_caves"] == nil, "P2: unload_active_shard must clear package.loaded entry")
-- Reload surface shard via quick query start then trigger OnNetworkDisconnect
do_exchange({map_predict_query = {id = "mp-disc-1", shard = "surface", targets = {"poi_pigking"}, top_k = 2}})
frame_tick()
G.OnNetworkDisconnect("E_CONNECTION_LOST", true, false)
local ob_disc = do_exchange({})
assert(ob_disc.observation.map_unet.loaded_shard == nil and ob_disc.observation.map_unet.running == false and ob_disc.observation.map_unet.revealed_tiles == 0, "P1-3: OnNetworkDisconnect must cancel, unload, and reset map_unet")

TEST_ADAPTER_0240_OK = true
`;
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  for (const [name, value] of [
    ['DST_JSON_SOURCE', jsonSource],
    ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
    ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
    ['DST_CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
    ['DST_CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
    ['DST_RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
    ['DST_AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
    ['DST_COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
    ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ['DST_AG_LUA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_lua_runtime.lua'), 'utf8')],
    ['DST_AG_WEIGHTS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_lua_weights.lua'), 'utf8')],
    ['DST_MAP_CLIENT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_client.lua'), 'utf8')],
    ['DST_MAP_SURFACE_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_surface.lua'), 'utf8')],
    ['DST_MAP_CAVES_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_caves.lua'), 'utf8')],
  ]) {
    lua.lua_pushstring(L, to_luastring(value));
    lua.lua_setglobal(L, to_luastring(name));
  }
  const status = lauxlib.luaL_dostring(L, to_luastring(luaHarness));
  const errMsg = status === 0 ? null : to_jsstring(lua.lua_tostring(L, -1));
  assert.equal(status, 0, `Adapter 0.24.0 Lua sandbox failed: ${errMsg}`);
  lua.lua_getglobal(L, to_luastring('TEST_ADAPTER_0240_OK'));
  assert.equal(lua.lua_toboolean(L, -1), true);
});

test('recorder emits static_world tile patch on start/shard change and enriches client vitals', t => {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined, `Missing DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => entry.name === 'scripts/json.lua',
  });
  const jsonSource = Buffer.from(entries['scripts/json.lua']).toString('utf8');

  const luaHarness = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, demo_task = 10, nil
local batches = {}
local is_cave = false
local fog_reads = 0
local player_ent = {
  GUID = 1001, prefab = "wilson",
  IsValid = function() return true end,
  Transform = {GetWorldPosition = function() return 16, 0, -24 end, GetRotation = function() return 135 end},
  GetTemperature = function() return 28.4 end,
  GetMoisture = function() return 30 end,
  GetMaxMoisture = function() return 100 end,
  components = {playervision = {HasNightVision = function() return true end}},
  player_classified = {
    MapExplorer = {
      -- Only tiles with tile-x >= 0 are explored (wx >= 0); wx < 0 is under fog!
      IsTileSeeable = function(_, tx, ty) return tx >= 0 end,
    },
  },
}
local G = {
  pcall = pcall, pairs = pairs, type = type, tostring = tostring, tonumber = tonumber,
  math = math, table = table, json = jsonenv, APP_VERSION = "768999",
  -- Distant illuminated unexplored cell (wx < -24, dist > 40u from px=16): CanEntitySeePoint returns true,
  -- but range-gating MUST prevent disclosing unexplored tiles beyond 34u!
  CanEntitySeePoint = function(_, wx, _, wz) return wx < -24 end,
  ThePlayer = player_ent,
  TheNet = {GetSessionIdentifier = function() return is_cave and "cave-s1" or "surf-s1" end},
  TheWorld = {
    HasTag = function(_, tag) return tag == "cave" and is_cave end,
    Map = {
      GetTileCoordsAtPoint = function(_, wx, _, wz)
        return math.floor(wx / 4), math.floor(wz / 4)
      end,
      GetTileAtPoint = function(_, wx, _, wz)
        if wx < 0 then fog_reads = fog_reads + 1; return 6 else return 7 end
      end,
    },
  },
  TheGlobalInstance = {
    DoStaticPeriodicTask = function(_, _, fn)
      demo_task = fn
      return {Cancel = function() demo_task = nil end}
    end,
  },
  TheSim = {
    QueryServer = function(_, _, cb, _, payload)
      batches[#batches + 1] = payload
      if cb then cb('{"ok":true}', true, 200) end
    end,
  },
}
local env = {GLOBAL = G}
assert(load(RECORDER_SOURCE, "@mod/scripts/dst_mcp/recorder.lua", "t", env))()
local demo_rec = {active = false, buffer = {}, rpcs = {}, ghost_frames = 0, seq = 0}
local function r2(v) if type(v) ~= "number" then return nil end return math.floor(v * 100 + 0.5) / 100 end
local function build_frame(lc, rpcs, seq)
  return {seq = seq, sim_t = r2(clock), lc = lc, p = {x = 16, z = -24, rot = 135, hp = 140, hun = 130, san = 190, lit = true, hands = "spear", hands_pct = 0.75}, rpcs = rpcs}
end
env.DST_MCP_Recorder(demo_rec, {}, "sess-1", function() return clock end, r2, function() return "in_game" end, function() end, build_frame, function(e) error(e) end, {})
demo_rec.sync({active = true, run_id = "static-world-test", source = "human", hz = 20, schema = "arena"})
demo_task()
clock = clock + 0.05
demo_task()
is_cave = true
clock = clock + 0.05
demo_task()
demo_rec.sync({active = false})
TEST_SW_BATCHES = batches
TEST_FOG_READS = fog_reads
`;
  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    lua.lua_pushstring(state, to_luastring(jsonSource));
    lua.lua_setglobal(state, to_luastring('DST_JSON_SOURCE'));
    lua.lua_pushstring(state, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/recorder.lua'), 'utf8')));
    lua.lua_setglobal(state, to_luastring('RECORDER_SOURCE'));
    const status = lauxlib.luaL_dostring(state, to_luastring(luaHarness));
    assert.equal(status, lua.LUA_OK, status === lua.LUA_OK ? undefined : to_jsstring(lua.lua_tolstring(state, -1)));
    lua.lua_getglobal(state, to_luastring('TEST_FOG_READS'));
    assert.equal(lua.lua_tonumber(state, -1), 0, 'must never call GetTileAtPoint on unexplored tiles under fog');
    lua.lua_pop(state, 1);
    lua.lua_getglobal(state, to_luastring('TEST_SW_BATCHES'));
    lua.lua_rawgeti(state, -1, 1);
    const batch = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    // Expected frames: [static_world(surface), frame1, frame2, static_world(caves), frame3]
    assert.equal(batch.frames.length, 5);
    assert.equal(batch.frames[0].type, 'static_world');
    assert.equal(batch.frames[0].width, 48);
    assert.equal(batch.frames[0].height, 48);
    assert.equal(batch.frames[0].tiles.length, 2304);
    // Patch centered at wx=16 spans [-80, +112]: left columns (wx < 0) are unexplored (0), right columns (wx >= 0) are explored (7).
    const zeros = batch.frames[0].tiles.filter(tid => tid === 0).length;
    const sevens = batch.frames[0].tiles.filter(tid => tid === 7).length;
    assert.equal(zeros, 20 * 48, 'unexplored columns must be masked to 0');
    assert.equal(sevens, 28 * 48, 'explored columns must retain ground tile ID');
    assert.equal(batch.frames[0].shard, 'surface');
    assert.equal(batch.frames[0].dst_build, '768999');
    assert.equal(batch.frames[0].world_id, 'surf-s1');
    assert.equal(batch.frames[1].p.rot_deg, 135);
    assert.equal(batch.frames[1].p.temp, 28.4);
    assert.equal(batch.frames[1].p.moisture, 0.3);
    assert.equal(batch.frames[1].p.in_light, true);
    assert.equal(batch.frames[1].p.vis_radius, 34);
    assert.equal(batch.frames[1].p.equip.hands.prefab, 'spear');
    assert.equal(batch.frames[3].type, 'static_world');
    assert.equal(batch.frames[3].shard, 'caves');
    assert.equal(batch.frames[3].world_id, 'cave-s1');
  } finally {
    lua.lua_close(state);
  }
});
