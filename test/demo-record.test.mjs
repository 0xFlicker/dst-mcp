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
import { verifyPolicyHealth, verifyArenaSession, verifyShutdownOutcome, restoreArenaSave, detectGuardianKillOrChest, readExpectedSimLocks, checkInferenceProgress } from '../scripts/run-rl-arena.mjs';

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

test('GameBridge.setRlPolicy validates port/hz, requires connected session, and disarms on stop or session change', () => {
  const bridge = new GameBridge();
  assert.deepEqual(bridge.snapshot().rl_policy, { active: false, url: 'http://127.0.0.1:8767/act', hz: 10, session: null, activation_id: null });
  assert.throws(() => bridge.setRlPolicy({ active: true, port: 80 }), /port/i);
  assert.throws(() => bridge.setRlPolicy({ active: true, port: 8768, hz: 12 }), /connected, living in-game session/i);
  bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: { player: { health: { current: 150 } } }, results: [] });
  const on = bridge.setRlPolicy({ active: true, port: 8768, hz: 12 });
  assert.equal(on.active, true);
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

local spare_hat = {GUID = 401, prefab = "footballhat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 100 end}}}}}
local hambat_item = {GUID = 402, prefab = "hambat", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {perish = {value = function() return 40 end}}}}}
local torch_item = {GUID = 403, prefab = "torch", IsValid = function() return true end, HasTag = function() return false end, replica = {inventoryitem = {classified = {percentused = {value = function() return 80 end}}}}}
local grass_item = {GUID = 404, prefab = "cutgrass", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 6 end}}}
local skin_item = {GUID = 405, prefab = "pigskin", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 2 end}}}
local rope_item = {GUID = 406, prefab = "rope", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 1 end}}}
local bulb_item = {GUID = 407, prefab = "lightbulb", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 5 end}}}
local blue_item = {GUID = 408, prefab = "blue_cap", IsValid = function() return true end, HasTag = function() return false end, replica = {stackable = {StackSize = function() return 3 end}}}

local cur_hands = hambat_item
local cur_head = nil
local cur_active = nil
local has_rope = false
local is_moving = false

local ground_lantern_rad = 3.4
local ag_ent = {GUID = 3001, prefab = "minotaur", IsValid = function() return true end, HasTag = function(_, tag) return tag == "fire" end, Transform = {GetWorldPosition = function() return -630, 0, 544 end, GetRotation = function() return 180 end}}
local ground_lantern = {GUID = 3005, prefab = "lantern", IsValid = function() return true end, HasTag = function() return false end, Transform = {GetWorldPosition = function() return -635, 0, 544 end}, Light = {GetCalculatedRadius = function() return ground_lantern_rad end}}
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
    components = {playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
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
                local items = {spare_hat, torch_item, grass_item, skin_item, bulb_item, blue_item}
                if cur_hands ~= hambat_item then items[#items + 1] = hambat_item end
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
            if period == 0.1 and not rl_task and tick then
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
        FindEntities = function() return {player_ent, ag_ent, ground_lantern, ground_torch, chest_ent} end,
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
    local modules = {["scripts/dst_mcp/combat.lua"] = DST_COMBAT_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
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

do_exchange({active = true, url = "http://127.0.0.1:8767/act", hz = 10})
assert(rl_task ~= nil, "RL executor must register 10 Hz task")

-- Step 1: Bare head auto-equips spare footballhat + executes DirectWalking(1, 0).
scripted_responses = {
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 0},
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 1},  -- ATTACK_AG
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 11}, -- CRAFT_FOOTBALLHAT (rope first)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 11}, -- CRAFT_FOOTBALLHAT (hat once rope=1)
    {ok = true, active = true, move = 1, move_dx = 1.0, move_dz = 0.0, verb = 14}, -- TOSS_TORCH step 1 (equip torch)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 0},  -- TOSS_TORCH step 2 (throws once torch in hands)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 13}, -- REFUEL_LANTERN (ground lantern)
    {ok = true, active = true, move = 0, move_dx = 0.0, move_dz = 0.0, verb = 17}, -- OPEN_CHEST
    {ok = true, active = true, move = 1, move_dx = 0.0, move_dz = 1.0, verb = 1},  -- Cursor overflow -> ReturnActiveItem + move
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

-- Tick 6: hands == torch -> immediately throws torch via RightClick(TOSS)
clock = clock + 0.1; rl_task()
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
      ['DST_COMBAT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat.lua'), 'utf8')],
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
    // 4. TOSS_TORCH two-step: equip torch then RightClick(TOSS=17)
    assert.ok(rpcs.some(r => r.code === 7 && r.a1 === 14 && r.a2 === 'torch'), 'must equip torch before tossing');
    assert.ok(rpcs.some(r => r.code === 4 && r.a1 === 17 && r.a2 === -632 && r.a3 === 544), 'must RightClick TOSS 4u along move dir');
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
    lua.lua_rawgeti(state, -1, 8);
    const req8 = JSON.parse(to_jsstring(lua.lua_tolstring(state, -1)));
    assert.equal(req1.p.rope_cnt, 0);
    assert.equal(req1.ag.burning, true);
    assert.ok(req1.p.lantern_pct <= 0.25, 'initial ground lantern estimate should reflect r=3.4 (~0.20)');
    assert.ok(req8.p.lantern_pct >= 0.9, 'ground lantern fuel estimate must refresh after refueling raises visible radius');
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
local postinit = nil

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
            GetItems = function() return {} end,
            GetEquips = function() return {} end,
            GetEquippedItem = function() return nil end,
            GetActiveItem = function() return nil end,
            GetOverflowContainer = function() return nil end,
            IsFull = function() return false end,
            GetNumSlots = function() return 15 end,
        },
    },
    components = {playercontroller = {IsEnabled = function() return true end, IsBusy = function() return false end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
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
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, AttackButton = 5, StopControl = 11},
    ACTIONS = {WALKTO = {code = 11}, ATTACK = {code = 12}},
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
            if period == 0.1 and tick then
                rl_task = fn
                return {Cancel = function() if rl_task == fn then rl_task = nil end end}
            elseif period == 0.25 then
                tick = fn
            end
            return {Cancel = noop}
        end,
    },
    TheSim = {
        FindEntities = function() return {player_ent, ag_ent} end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb, exchange_body = cb, payload
            elseif url == "http://127.0.0.1:8767/act" then
                pending_rl_cbs[#pending_rl_cbs + 1] = cb
            end
        end,
    },
}

local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
    local modules = {["scripts/dst_mcp/combat.lua"] = DST_COMBAT_SOURCE, ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE}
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
do_exchange({active = true, url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-A"})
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
local obs_after_manual = do_exchange({active = true, url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-A"})
assert(not obs_after_manual.observation.observation_failed, "observe() failed: " .. tostring(obs_after_manual.observation.last_error))
assert(obs_after_manual.observation.rl_policy.revoked_activation_id == "act-A", "Must report revoked activation_id to bridge")
assert(rl_task == nil, "Stale heartbeat with revoked activation_id must not re-arm RL")

-- 4. Bridge confirms disarm, then operator explicitly arms activation B
do_exchange({active = false, url = "http://127.0.0.1:8767/act", hz = 10, activation_id = nil})
do_exchange({active = true, url = "http://127.0.0.1:8767/act", hz = 10, activation_id = "act-B"})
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
      adapter: { version: '0.19.65', capabilities: ['demo_record', 'rl_policy'] },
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
