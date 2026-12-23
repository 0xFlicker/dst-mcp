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
            GetActiveItem = function() return nil end,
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
    local modules = {["scripts/dst_mcp/combat.lua"] = DST_COMBAT_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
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

TEST_DEMO_BATCHES = demo_batches
`;

  const state = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(state);
  try {
    for (const [name, source] of [
      ['DST_JSON_SOURCE', jsonSource],
      ['DST_SCRAPBOOK_SOURCE', Buffer.from(entries['scripts/screens/redux/scrapbookdata.lua']).toString('utf8')],
      ['DST_MOD_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['DST_COMBAT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat.lua'), 'utf8')],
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

    assert.equal(batches.length, 2);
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
