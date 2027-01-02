import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { GameBridge } from '../src/bridge.mjs';
import { gameContents } from '../scripts/paths.mjs';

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
    math = math, table = table, string = string, tostring = tostring, type = type, json = jsonenv,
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
            if url == "http://127.0.0.1:8771/health" then
                if cb then cb("", false, 0) end
                return
            end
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
    local modules = {
        ["scripts/dst_mcp/recorder.lua"] = RECORDER_SOURCE,
        ["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE,
        ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE,
        ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE,
        ["scripts/dst_mcp/native_rl_host.lua"] = DST_NATIVE_RL_HOST_SOURCE,
        ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE,
    }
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
      ['DST_NATIVE_RL_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8')],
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

test('Adapter 0.30.0: modmain runs pure-Lua 10 Hz native_rl policy and sliced pure-Lua MobileUNet-64 with zero external HTTP servers', t => {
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
local world_id_val = "world-nrl-map-0300"
local current_screen_name = "HUD"
local function noop() end

local hambat_item = {GUID = 501, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 55 end}}}}}
local lantern_item = {GUID = 502, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 80 end}}}}}
local hat_item = {GUID = 503, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 90 end}}}}}
local ag_mob = {
    GUID = 601, prefab = "minotaur",
    Network = {},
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
    Network = {},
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
    Vector3 = function(x, y, z) return {x = x or 0, y = y or 0, z = z or 0} end,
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
        AddComponent = function(self, name) self.components[name] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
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
            elseif url == "http://127.0.0.1:8771/health" then
                if cb then cb("", false, 0) end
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
    Network = {},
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
    ["scripts/dst_mcp/native_rl_host.lua"] = DST_NATIVE_RL_HOST_SOURCE,
    ["scripts/dst_mcp/native_rl_lua_runtime.lua"] = DST_NATIVE_RL_LUA_SOURCE,
    ["scripts/dst_mcp/native_rl_overworld_weights.lua"] = DST_NATIVE_RL_OW_WEIGHTS_SOURCE,
    ["scripts/dst_mcp/native_rl_caves_weights.lua"] = DST_NATIVE_RL_CV_WEIGHTS_SOURCE,
    ["scripts/dst_mcp/native_rl_ag_weights.lua"] = DST_NATIVE_RL_AG_WEIGHTS_SOURCE,
    ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE,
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

-- 1. First exchange arms pure-Lua native_rl and exposes native_rl + native_rl_lua + map_lua capabilities
do_exchange({native_rl_mode = {active = false, backend = "lua", hz = 10}})
local ob1 = do_exchange({native_rl_mode = {active = true, backend = "lua", specialist = "ag", task_mode = 0, hz = 10, activation_id = "nrl-lua-1"}})
assert(not ob1.observation.observation_failed, "observe() failed: " .. tostring(ob1.observation.last_error))
assert(ob1.observation.adapter.version == "0.30.0", "Expected adapter 0.30.0")
local has_nrl, has_nrl_lua, has_map_lua = false, false, false
for _, c in ipairs(ob1.observation.adapter.capabilities) do
    if c == "native_rl" then has_nrl = true end
    if c == "native_rl_lua" then has_nrl_lua = true end
    if c == "map_lua" then has_map_lua = true end
end
assert(has_nrl and has_nrl_lua and has_map_lua, "Adapter 0.30.0 must advertise native_rl, native_rl_lua, and map_lua")
assert(rl_task ~= nil and rl_period >= 0.095 and rl_period <= 0.105, "10 Hz pure-Lua native_rl must schedule 0.1s periodic task")

-- 2. Step 5 synchronous native_rl pure-Lua ticks: ZERO external HTTP calls, step increments, risk outputs present!
for i = 1, 5 do
    clock = clock + 0.1
    rl_task()
end
-- UI pause (PauseScreen) pauses native_rl tick cleanly without advancing step!
current_screen_name = "PauseScreen"
clock = clock + 0.1
rl_task()
current_screen_name = "HUD"
local ob2 = do_exchange({native_rl_mode = {active = true, backend = "lua", specialist = "ag", task_mode = 0, hz = 10, activation_id = "nrl-lua-1"}})
assert(#external_http_urls == 0, "native_rl pure-Lua must make ZERO external HTTP calls")
assert(ob2.observation.native_rl.step == 5, "native_rl pure-Lua must record 5 executed steps (paused tick skipped), got " .. tostring(ob2.observation.native_rl.step) .. " err=" .. tostring(ob2.observation.native_rl.last_error) .. " active=" .. tostring(ob2.observation.native_rl.active))
assert(ob2.observation.native_rl.backend == "lua", "native_rl must report backend=lua")
assert(ob2.observation.native_rl.last_rl_policy and type(ob2.observation.native_rl.last_rl_policy.p_win) == "number", "native_rl must expose Risk Advisor p_win")
assert(#sent_rpcs >= 1, "native_rl pure-Lua must dispatch native RPCs")

-- 3. dst_stop cleanly stops active native_rl; world change revokes active native_rl!
do_exchange({command = {id = "stop-nrl-1", verb = "stop", args = {}}})
assert(rl_task == nil, "dst_stop must stop active native_rl")
do_exchange({native_rl_mode = {active = false, backend = "lua", hz = 10}})
do_exchange({native_rl_mode = {active = true, backend = "lua", specialist = "ag", task_mode = 0, hz = 10, activation_id = "nrl-lua-world"}})
assert(rl_task ~= nil, "Re-arming native_rl pure-Lua must schedule task")
world_id_val = "world-nrl-changed-0300"
clock = clock + 0.1
rl_task()
assert(rl_task == nil, "world change must revoke active native_rl")
local ob_wrev = do_exchange({native_rl_mode = {active = false, backend = "lua", hz = 10}})
assert(type(ob_wrev.observation.native_rl.last_receipt) == "table"
    and ob_wrev.observation.native_rl.last_receipt.handoff_reason == "world_or_shard_changed",
    "Expected world_or_shard_changed handoff reason")
world_id_val = "world-nrl-map-0300"

-- 4. Pure-Lua MobileUNet-64 sliced query on Caves shard (ZERO HTTP :8768!)
local caves_query = {
    id = "mp-caves-1",
    shard = "caves",
    player = {x = 0, z = 0},
    frontiers = {{x = 16, z = 0, heading_x = 1, heading_z = 0}, {x = -16, z = 0, heading_x = -1, heading_z = 0}},
    targets = {"poi_ancient_guardian", "biome_mud"},
    top_k = 3,
}
do_exchange({map_predict_query = caves_query})
local map_res = nil
for i = 1, 800 do
    frame_tick()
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

-- 5. Next exchange after ack clears map_predict_result; abandoned query cancels cleanly!
local ob_after_ack = do_exchange({})
assert(ob_after_ack.observation.map_predict_result == nil, "Acked map_predict_result must not re-send")
assert(ob_after_ack.observation.map_unet.loaded_shard == "caves", "Caves shard should stay loaded while in caves")
do_exchange({map_predict_query = {id = "mp-abandoned", shard = "caves", targets = {"biome_mud"}, top_k = 2}})
frame_tick()
do_exchange({})
local ob_aband = do_exchange({})
assert(ob_aband.observation.map_unet.running == false and ob_aband.observation.map_predict_result == nil, "Omitted map_predict_query must abandon active sliced job cleanly")

-- 6. Switching shard to surface unloads caves shard; OnNetworkDisconnect also unloads & clears map_unet!
G.package.loaded["dst_mcp/map_unet_caves"] = true
current_shard_cave = false
world_id_val = "world-surface-0300"
local ob_surf = do_exchange({})
assert(ob_surf.observation.map_unet.loaded_shard == nil, "Switching shard caves -> surface must eagerly unload caves bundle")
assert(G.package.loaded["dst_mcp/map_unet_caves"] == nil, "unload_active_shard must clear package.loaded entry")
do_exchange({map_predict_query = {id = "mp-disc-1", shard = "surface", targets = {"poi_pigking"}, top_k = 2}})
frame_tick()
G.OnNetworkDisconnect("E_CONNECTION_LOST", true, false)
local ob_disc = do_exchange({})
assert(ob_disc.observation.map_unet.loaded_shard == nil and ob_disc.observation.map_unet.running == false and ob_disc.observation.map_unet.revealed_tiles == 0, "OnNetworkDisconnect must cancel, unload, and reset map_unet")

TEST_ADAPTER_0300_OK = true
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
    ['DST_NATIVE_RL_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_host.lua'), 'utf8')],
    ['DST_NATIVE_RL_LUA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_lua_runtime.lua'), 'utf8')],
    ['DST_NATIVE_RL_OW_WEIGHTS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_overworld_weights.lua'), 'utf8')],
    ['DST_NATIVE_RL_CV_WEIGHTS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_caves_weights.lua'), 'utf8')],
    ['DST_NATIVE_RL_AG_WEIGHTS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/native_rl_ag_weights.lua'), 'utf8')],
    ['DST_COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
    ['DST_MAP_CLIENT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_client.lua'), 'utf8')],
    ['DST_MAP_SURFACE_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_surface.lua'), 'utf8')],
    ['DST_MAP_CAVES_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/map_unet_caves.lua'), 'utf8')],
  ]) {
    lua.lua_pushstring(L, to_luastring(value));
    lua.lua_setglobal(L, to_luastring(name));
  }
  const status = lauxlib.luaL_dostring(L, to_luastring(luaHarness));
  const errMsg = status === 0 ? null : to_jsstring(lua.lua_tostring(L, -1));
  assert.equal(status, 0, `Adapter 0.30.0 Lua sandbox failed: ${errMsg}`);
  lua.lua_getglobal(L, to_luastring('TEST_ADAPTER_0300_OK'));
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
  HasTag = function() return false end,
  Transform = {GetWorldPosition = function() return 16, 0, -24 end, GetRotation = function() return 135 end},
  GetTemperature = function() return 28.4 end,
  GetMoisture = function() return 30 end,
  GetMaxMoisture = function() return 100 end,
  components = {playervision = {HasNightVision = function() return true end}},
  replica = {
    health = {GetCurrent = function() return 140 end, Max = function() return 150 end},
    hunger = {GetCurrent = function() return 130 end, Max = function() return 150 end},
    sanity = {GetCurrent = function() return 190 end, Max = function() return 200 end},
  },
  player_classified = {
    MapExplorer = {
      -- Only tiles with tile-x >= 0 are explored (wx >= 0); wx < 0 is under fog!
      IsTileSeeable = function(_, tx, ty) return tx >= 0 end,
    },
  },
}
local G = {
  pcall = pcall, pairs = pairs, ipairs = ipairs, type = type, tostring = tostring, tonumber = tonumber,
  math = math, table = table, json = jsonenv, APP_VERSION = "768999",
  walltime = function() return clock end,
  EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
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
    FindEntities = function() return {} end,
    QueryServer = function(_, _, cb, _, payload)
      batches[#batches + 1] = payload
      if cb then cb('{"ok":true}', true, 200) end
    end,
  },
}
local env = {GLOBAL = G}
assert(load(RECORDER_SOURCE, "@mod/scripts/dst_mcp/recorder.lua", "t", env))()
local demo_rec = {active = false, buffer = {}, rpcs = {}, ghost_frames = 0, seq = 0}
local function inventory()
  return {
    equipped = {hands = {prefab = "spear", percent = 0.75}},
    items = {},
    counts = {},
  }
end
env.DST_MCP_Recorder(demo_rec, "sess-1", function() return clock end, function() return "in_game" end,
  inventory, function() return nil end, {combat_species = {}}, function(e) error(e) end, nil, {})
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
