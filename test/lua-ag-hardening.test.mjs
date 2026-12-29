import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

function loadInstalledJson(t) {
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? (process.env.DST_GAME_DIR || (process.platform === 'win32'
      ? 'C:/Program Files (x86)/Steam/steamapps/common/Don\'t Starve Together'
      : '/Users/Shared/Steam/steamapps/common/Don\'t Starve Together/dontstarve_steam.app/Contents'))
    : process.env.DST_GAME_DIR;
  if (!contents) {
    t.skip('Installed DST required for Lua sandbox test');
    return null;
  }
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    t.skip(`Installed DST scripts.zip not found at ${archive}`);
    return null;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => entry.name === 'scripts/json.lua',
  });
  return Buffer.from(entries['scripts/json.lua']).toString('utf8');
}

function runLuaTest(jsonSource, luaScript) {
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  try {
    const files = [
      ['DST_JSON_SOURCE', jsonSource],
      ['MODMAIN_SOURCE', readFileSync(join(project, 'mod/modmain.lua'), 'utf8')],
      ['CONTROL_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')],
      ['CATALOG_DATA_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')],
      ['RUINS_ACTIONS_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')],
      ['AG_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')],
      ['COMBAT_HOST_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')],
      ['RECORDER_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/recorder.lua'), 'utf8')],
      ['COOKING_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')],
      ['COMBAT_LUA_RT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8')],
      ['COMBAT_SURF_WT_SOURCE', readFileSync(join(project, 'mod/scripts/dst_mcp/combat_surface_weights.lua'), 'utf8')],
    ];
    for (const [k, v] of files) {
      lua.lua_pushstring(L, to_luastring(v));
      lua.lua_setglobal(L, to_luastring(k));
    }
    const status = lauxlib.luaL_dostring(L, to_luastring(luaScript));
    const err = status === 0 ? '' : to_jsstring(lua.lua_tostring(L, -1));
    assert.equal(status, 0, err);
    lua.lua_getglobal(L, to_luastring('TEST_RESULT'));
    const raw = lua.lua_isstring(L, -1) ? to_jsstring(lua.lua_tostring(L, -1)) : '{}';
    return JSON.parse(raw);
  } finally {
    lua.lua_close(L);
  }
}

test('Workstream 3 modularization: modmain.lua locals < 110, lines < 6000, and zero HTTP in new modules', () => {
  const modmain = readFileSync(join(project, 'mod/modmain.lua'), 'utf8');
  const lines = modmain.split(/\r?\n/);
  let localStmts = 0;
  let localVars = 0;
  for (const l of lines) {
    const m = l.match(/^local\s+(function\s+)?([A-Za-z_][A-Za-z0-9_,\s]*)/);
    if (m) {
      localStmts += 1;
      localVars += m[1] ? 1 : m[2].split(',').map(s => s.trim()).filter(Boolean).length;
    }
  }
  assert.ok(lines.length < 6000, `Expected modmain.lua < 6000 lines, got ${lines.length}`);
  assert.ok(localStmts < 105, `Expected < 105 top-level local statements, got ${localStmts}`);
  assert.ok(localVars < 110, `Expected < 110 top-level local variables, got ${localVars}`);

  for (const modFile of ['catalog_data.lua', 'ruins_actions.lua', 'ag_host.lua', 'combat_host.lua']) {
    const src = readFileSync(join(project, 'mod/scripts/dst_mcp', modFile), 'utf8');
    assert.equal(/QueryServer|127\.0\.0\.1|localhost|http:\/\/|8766|8767|8768|8769/i.test(src), false,
      `${modFile} must contain zero HTTP/port/QueryServer references`);
  }
});

test('AG RL hardening: atomic_handoff, in_guardian watchdog fix, auto-stop receipts, and overlap guard', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaTest(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 100.0, 100.0
local postinit, exchange_tick, watchdog_tick, ag_task, crl_task = nil, nil, nil, nil, nil
local exchange_cb, last_obs = nil, nil
local rpcs = {}
local player_hp = 150
local player_x, player_z = 0, 0
local in_light = false
local nearby_ents = {}
local ents_by_guid = {}
local equips = {}
local inv_items = {}
local function noop() end

local function make_item(guid, prefab, pct, stack)
    local it = {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        replica = {
            inventoryitem = {classified = {
                percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end},
                perish = {value = function() return 63 end},
            }},
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 20 end} or nil,
        },
    }
    ents_by_guid[guid] = it
    return it
end

local function make_ent(guid, prefab, x, z, opts)
    opts = opts or {}
    local tags = {}
    for k, v in pairs(opts.tags or {}) do tags[k] = v end
    local cur_anim = opts.anim
    local tgt = opts.target
    local e
    e = {
        GUID = guid, prefab = prefab, _tags = tags, _x = x or 0, _z = z or 0,
        IsValid = function(self) return self._valid ~= false end,
        HasTag = function(self, tag) return self._tags[tag] == true end,
        entity = {IsVisible = function() return true end, GetParent = function() return nil end},
        Transform = {
            GetWorldPosition = function() return e._x, 0, e._z end,
            GetRotation = function() return 0 end,
        },
        AnimState = {
            IsCurrentAnimation = function(_, name) return cur_anim == name end,
            GetCurrentAnimationFrame = function() return 1 end,
        },
        GetPhysicsRadius = function() return 1.0 end,
        replica = {
            combat = opts.has_combat ~= false and {
                GetTarget = function() return tgt end,
                CanTarget = function() return true end,
            } or nil,
        },
        set_anim = function(a) cur_anim = a end,
        set_target = function(p) tgt = p end,
    }
    ents_by_guid[guid] = e
    return e
end

local spare_hat = make_item(5001, "footballhat", 0.90)
inv_items[1] = spare_hat

local player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    GetDisplayName = function() return "Wilson" end,
    IsInLight = function() return in_light end,
    GetDistanceSqToInst = function(_, e)
        local ex, _, ez = e.Transform:GetWorldPosition()
        return (ex - player_x)^2 + (ez - player_z)^2
    end,
    Transform = {GetWorldPosition = function() return player_x, 0, player_z end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return in_light and 0.8 or 0.0 end, IsInLight = function() return in_light end},
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop,
            RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
            DoAction = noop, OnLeftUp = noop,
        },
        playeractionpicker = {
            GetInventoryActions = function(_, it) return {{action = {id = "EQUIP", code = 1}}} end,
            GetSceneActions = function() return {} end,
            GetEquippedItemActions = function() return {} end,
            SortActionList = function() return {} end,
        },
        skilltreeupdater = {GetActivatedSkills = function() return {} end, IsActivated = function() return false end},
    },
    replica = {
        health = {GetCurrent = function() return player_hp end, Max = function() return 150 end, GetPercent = function() return player_hp / 150 end},
        hunger = {GetCurrent = function() return 120 end, Max = function() return 150 end, GetPercent = function() return 0.8 end},
        sanity = {GetCurrent = function() return 160 end, Max = function() return 200 end, GetPercent = function() return 0.8 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, HasIngredients = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBuildBuffered = function() return false end},
        inventory = {
            GetItems = function() return inv_items end,
            GetEquips = function() return equips end,
            GetEquippedItem = function(_, slot) return equips[slot] end,
            GetOverflowContainer = function() return nil end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            IsFull = function() return false end,
            UseItemFromInvTile = function(_, it) rpcs[#rpcs + 1] = {rpc = "InvEquip", prefab = it.prefab} end,
        },
    },
}

local G
G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, string = string, tostring = tostring, type = type, json = jsonenv,
    rawget = rawget, rawset = rawset, load = load, loadstring = load,
    bit = {band = function(a, b) return a & b end},
    COLLISION = {CHARACTERS = 1},
    FRAMES = 1 / 30,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body", BEARD = "beard"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, StopControl = 6, UseItemFromInvTile = 7, DropItemFromInvTile = 8, MakeRecipeFromMenu = 9},
    ACTIONS = {WALKTO = {code = 10}, ATTACK = {code = 11}, PICKUP = {code = 12}, EQUIP = {code = 13}, UNEQUIP = {code = 14}, RUMMAGE = {code = 15}, PLAY = {code = 16}},
    AllRecipes = {},
    Ents = ents_by_guid,
    TUNING = {},
    ThePlayer = player,
    TheWorld = {
        HasTag = function(_, tag) return tag == "cave" end,
        state = {cycles = 4, phase = "night", season = "autumn", time = 0.5, cavephase = "night", nightmarephase = "wild"},
        Map = {IsPassableAtPoint = function() return true, false end},
    },
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "ruins-test" end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    CanEntitySeeTarget = function() return true end,
    CanPrototypeRecipe = function() return false end,
    RoundBiasedUp = function(v) return math.ceil(v) end,
    GetStaticTime = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    SendRPCToServer = function(code, a1, a2) rpcs[#rpcs + 1] = {code = code, a1 = a1, a2 = a2} end,
    TheSim = {
        FindEntities = function() return nearby_ents end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb = cb
                last_obs = jsonenv.decode(payload)
            end
        end,
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, n) self.components[n] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            local handle = {Cancel = function(self) self.cancelled = true end}
            if period == 0.001 then
                -- frame probe
            elseif period == 0.1 then watchdog_tick = fn
            elseif period == 0.25 then exchange_tick = fn
            else
                -- Identify AG vs combat_rl task via active flags after registration
                if not ag_task or ag_task.cancelled then ag_task = handle; ag_task.fn = fn
                else crl_task = handle; crl_task.fn = fn end
            end
            return handle
        end,
    },
}

local ag_steps, crl_steps = 0, 0
local modenv
modenv = setmetatable({
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        if path:find("ag_lua_runtime") then
            modenv.DST_MCP_AgLua = {
                create_engine = function()
                    return {
                        reset = noop,
                        step_frame = function() ag_steps = ag_steps + 1; return {ok = true, active = true, move = 0, verb = 0, latency_ms = 0.5} end,
                        info = {obs_schema_version = "ag_v1", policy_hz = 15},
                    }
                end,
            }
            return nil
        elseif path:find("ag_lua_weights") then
            modenv.DST_MCP_AgLuaWeights = {obs_schema_version = "ag_v1"}
            return nil
        elseif path:find("combat_lua_runtime") then
            modenv.DST_MCP_CombatLua = {
                create_engine = function()
                    return {
                        reset = noop,
                        step_frame = function() crl_steps = crl_steps + 1; return {ok = true, active = true, move = 0, verb = 0, latency_ms = 0.5} end,
                        info = {obs_schema_version = "combat_v2", policy_hz = 15},
                    }
                end,
            }
            return nil
        elseif path:find("combat_caves_weights") or path:find("combat_surface_weights") then
            modenv.DST_MCP_CombatLuaWeights = {obs_schema_version = "combat_v2", policy_hz = 15}
            return nil
        end
        local map = {
            ["scripts/dst_mcp/control.lua"] = CONTROL_SOURCE,
            ["scripts/dst_mcp/catalog_data.lua"] = CATALOG_DATA_SOURCE,
            ["scripts/dst_mcp/ruins_actions.lua"] = RUINS_ACTIONS_SOURCE,
            ["scripts/dst_mcp/ag_host.lua"] = AG_HOST_SOURCE,
            ["scripts/dst_mcp/combat_host.lua"] = COMBAT_HOST_SOURCE,
            ["scripts/dst_mcp/cooking.lua"] = COOKING_SOURCE,
        }
        assert(load(assert(map[path], "missing: " .. path), "@mod/" .. path, "t", modenv))()
        return nil -- Build 768999 nil-return modimport parity!
    end,
}, {
    __index = function(_, k)
        if k == "rawget" or k == "getfenv" or k == "_G" then
            error("strict.lua violation: undeclared global '" .. tostring(k) .. "'")
        end
        return nil
    end,
})

assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    clock = clock + 0.25
    exchange_tick()
    local req = last_obs
    resp = resp or {}
    resp.ack_seq = req.seq
    assert(not req.observation.observation_failed, "observe failed: " .. tostring(req.observation.last_error))
    if resp.control == nil then resp.control = {bridge_id = "b1", owner_id = "o1", intent = "run"} end
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    return req.observation
end

-- 1. Arm general combat_rl + ambush_armed, then perform atomic_handoff to AG RL!
local ob0 = ex({combat_mode = {active = true, backend = "lua", mode = "defend_only", ambush_armed = true, activation_id = "crl-1"}})
local ob1 = ex({
    rl_policy = {active = true, backend = "lua", hz = 15, atomic_handoff = true, activation_id = "ag-kill-1"},
    combat_mode = {active = false, backend = "lua", ambush_armed = true},
})
local ob2 = ex({
    combat_mode = {active = false, backend = "lua", ambush_armed = true},
})
assert(ob2.rl_policy.active == true, "AG RL must be active after atomic_handoff")
assert(ob2.combat_rl.active == false and ob2.combat_rl.ambush_armed == false,
    "atomic_handoff must disarm combat_rl & ambush_armed on same tick and prevent combat_rl.sync re-arming")

-- 2. Watchdog bug fix: while rl_policy.active, armor.watchdog must NOT equip spare footballhat!
local rpcs_before_wd = #rpcs
watchdog_tick()
assert(#rpcs == rpcs_before_wd, "in_guardian must include rl_policy.active so armor.watchdog does not equip helmet")

-- 3. Auto-stop on minotaur death with damage/hit receipt + non-re-arming!
local ag = make_ent(7001, "minotaur", 6, 0, {})
nearby_ents = {ag}
clock = clock + 0.067
ag_task.fn()
player_hp = 130 -- took 1 hit of 20 dmg
clock = clock + 0.067
ag_task.fn()
ag._tags.isdead = true
clock = clock + 0.067
ag_task.fn()
local ob_killed = ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-kill-1"}})
local rec_kill = ob_killed.rl_policy.last_receipt
assert(ob_killed.rl_policy.active == false, "AG RL must auto-stop on minotaur death")
assert(rec_kill and rec_kill.outcome == "guardian_killed" and rec_kill.reason == "guardian_killed")
assert(rec_kill.guardian_id == "7001" and rec_kill.hits_taken == 1 and rec_kill.damage_taken == 20)
-- Verify same activation_id does NOT re-arm!
local ob_rearm = ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-kill-1"}})
assert(ob_rearm.rl_policy.active == false, "Completed activation_id must not re-arm")

-- 4. Auto-stop on minotaurchest spawn!
local ag2 = make_ent(7002, "minotaur", 5, 0, {})
nearby_ents = {ag2}
ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-chest-2"}})
ag_task.fn()
local chest = make_ent(7099, "minotaurchest", 5, 0, {has_combat = false})
nearby_ents = {chest}
clock = clock + 0.067
ag_task.fn()
local ob_chest = ex({})
local rec_chest = ob_chest.rl_policy.last_receipt
assert(ob_chest.rl_policy.active == false, "AG RL must auto-stop on minotaurchest spawn")
assert(rec_chest and rec_chest.outcome == "chest_spawned" and rec_chest.reason == "chest_spawned" and rec_chest.chest_id == "7099")

-- 5. Overlap guard: dormant Rook at 10u & targeting Rook at 16u stay in AG; targeting Rook at 12u hands off to combat_rl evade_and_escape!
local ag3 = make_ent(7003, "minotaur", 8, 0, {})
local rook = make_ent(7101, "rook_nightmare", 10, 0, {target = nil})
nearby_ents = {ag3, rook}
ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-overlap-3"}})
ag_task.fn()
assert(ex({}).rl_policy.active == true, "Non-targeting Rook must not trigger overlap guard")
rook._x = 16
rook.set_target(player)
ag_task.fn()
assert(ex({}).rl_policy.active == true, "Targeting Rook beyond 14u must not trigger overlap guard")
rook._x = 12
ag_task.fn()
local ob_ov = ex({})
local rec_ov = ob_ov.rl_policy.last_receipt
assert(ob_ov.rl_policy.active == false, "Targeting Rook within 14u must disarm AG RL")
assert(rec_ov and rec_ov.outcome == "overlap_handoff" and rec_ov.reason == "overlap_threat")
assert(rec_ov.overlap_prefab == "rook_nightmare" and rec_ov.overlap_target_id == "7101" and rec_ov.handoff_mode == "evade_and_escape")
assert(ob_ov.combat_rl.active == true and ob_ov.combat_rl.mode == "evade_and_escape" and ob_ov.combat_rl.local_handoff == true,
    "Overlap guard must hand off directly to combat_rl evade_and_escape on the same tick with local_handoff=true")
local ov_act_id = ob_ov.combat_rl.activation_id
assert(type(ov_act_id) == "string" and #ov_act_id > 0, "Overlap handoff must carry an activation_id")

-- Passive bridge polls ({ combat_mode: { active: false, backend: "lua" } }) MUST NOT kill local_handoff escape!
ex({combat_mode = {active = false, backend = "lua"}})
local ob_ov_persist = ex({combat_mode = {active = false, backend = "lua", disarm_activation_id = "other-id"}})
assert(ob_ov_persist.combat_rl.active == true and ob_ov_persist.combat_rl.mode == "evade_and_escape" and ob_ov_persist.combat_rl.local_handoff == true,
    "Passive combat_mode={active=false} exchange polls and mismatched disarm_activation_id must NOT kill AG overlap escape")

-- Scoped disarm_activation_id matching the overlap activation_id MUST disarm it cleanly!
ex({combat_mode = {active = false, backend = "lua", disarm_activation_id = ov_act_id}})
local ob_ov_disarmed = ex({})
assert(ob_ov_disarmed.combat_rl.active == false and ob_ov_disarmed.combat_rl.local_handoff == false,
    "Matching disarm_activation_id must cleanly stop local_handoff overlap escape")

-- 6. Bishop (17u <= 18u) and nightmare-tagged monkey (12u <= 14u) also trigger overlap guard!
local bishop = make_ent(7102, "bishop_nightmare", 17, 0, {target = player})
nearby_ents = {ag3, bishop}
ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-overlap-bishop"}})
ag_task.fn()
local ob_b = ex({})
assert(ob_b.rl_policy.active == false and ob_b.rl_policy.last_receipt.overlap_prefab == "bishop_nightmare")
assert(ob_b.combat_rl.active == true and ob_b.combat_rl.local_handoff == true)

-- Explicit dst_stop command must also cleanly disarm local_handoff escape!
ex({command = {id = "stop-ov-b", verb = "stop", args = {}}})
local ob_b_stopped = ex({})
assert(ob_b_stopped.combat_rl.active == false and ob_b_stopped.combat_rl.local_handoff == false,
    "Explicit stop command must cleanly disarm local_handoff overlap escape")

local monkey = make_ent(7103, "monkey", 12, 0, {tags = {nightmare = true}, target = player})
nearby_ents = {ag3, monkey}
ex({rl_policy = {active = true, backend = "lua", hz = 15, activation_id = "ag-overlap-monkey"}})
ag_task.fn()
local ob_m = ex({})
assert(ob_m.rl_policy.active == false and ob_m.rl_policy.last_receipt.overlap_prefab == "monkey_nightmare")
assert(ob_m.combat_rl.active == true and ob_m.combat_rl.local_handoff == true)

TEST_RESULT = jsonenv.encode_compliant({
    ok = true,
    receipt_seq = ob_m.rl_policy.receipt_seq,
    kill_hits = rec_kill.hits_taken,
    chest_id = rec_chest.chest_id,
    rook_handoff = rec_ov.handoff_mode,
})
`);
  assert.equal(out.ok, true);
  assert.equal(out.kill_hits, 1);
  assert.equal(out.chest_id, '7099');
  assert.equal(out.rook_handoff, 'evade_and_escape');
  assert.ok(out.receipt_seq >= 5);
});

test('Fresh weapon floor fix + Pan Flute 15 Hz cast-lock, hitstun unlock, and last-charge reserve', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaTest(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 200.0, 200.0
local postinit, exchange_tick, watchdog_tick, crl_task = nil, nil, nil, nil
local exchange_cb, last_obs = nil, nil
local rpcs = {}
local player_busy, player_anim = false, "idle_loop"
local flute_pct = 0.80
local hambat_pct = 0.40
local equips, inv_items, ents_by_guid = {}, {}, {}
local mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
local function noop() end

local function make_item(guid, prefab, opts)
    opts = opts or {}
    local it = {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        replica = {
            inventoryitem = {classified = {
                percentused = {value = function()
                    if opts.get_pct then return math.floor(opts.get_pct() * 100 + 0.5) end
                    return 255
                end},
                perish = {value = function()
                    if opts.get_perish then return math.floor(opts.get_perish() * 62 + 0.5) end
                    return 63
                end},
            }},
            stackable = opts.stack and {StackSize = function() return opts.stack end, MaxSize = function() return 40 end} or nil,
        },
    }
    ents_by_guid[guid] = it
    return it
end

local hambat = make_item(6001, "hambat", {get_perish = function() return hambat_pct end})
local flute = make_item(6002, "panflute", {get_pct = function() return flute_pct end})
equips.hands = hambat
inv_items[1] = flute
inv_items[2] = make_item(6003, "pigskin", {stack = 2})
inv_items[3] = make_item(6004, "twigs", {stack = 4})
inv_items[4] = make_item(6005, "meat", {stack = 2})

local mob = {
    GUID = 6100, prefab = "bishop_nightmare",
    IsValid = function() return true end,
    HasTag = function(_, t) return t == "hostile" end,
    entity = {IsVisible = function() return true end, GetParent = function() return nil end},
    Transform = {GetWorldPosition = function() return 6, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetPhysicsRadius = function() return 0.75 end,
    replica = {combat = {GetTarget = function() return nil end, CanTarget = function() return true end}},
}
ents_by_guid[6100] = mob

local player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    GetDisplayName = function() return "Wilson" end,
    IsInLight = function() return true end,
    GetDistanceSqToInst = function(_, e)
        local ex, _, ez = e.Transform:GetWorldPosition()
        return ex * ex + ez * ez
    end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == player_anim end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 1.0 end, IsInLight = function() return true end},
    components = {
        playercontroller = {IsBusy = function() return player_busy end, IsEnabled = function() return true end, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop},
        playeractionpicker = {GetInventoryActions = function() return {} end, GetSceneActions = function() return {} end, SortActionList = function() return {} end},
        skilltreeupdater = {GetActivatedSkills = function() return {} end, IsActivated = function() return false end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, HasIngredients = function() return true end, CanLearn = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBuildBuffered = function() return false end},
        inventory = {
            GetItems = function() return inv_items end,
            GetEquips = function() return equips end,
            GetEquippedItem = function(_, s) return equips[s] end,
            GetOverflowContainer = function() return nil end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            IsFull = function() return false end,
        },
    },
}

local G
G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, string = string, tostring = tostring, type = type, json = jsonenv,
    rawget = rawget, rawset = rawset, load = load, loadstring = load,
    bit = {band = function(a, b) return a & b end},
    COLLISION = {CHARACTERS = 1},
    FRAMES = 1 / 30,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body", BEARD = "beard"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, StopControl = 6, UseItemFromInvTile = 7, DropItemFromInvTile = 8, MakeRecipeFromMenu = 9},
    ACTIONS = {WALKTO = {code = 10}, ATTACK = {code = 11}, PICKUP = {code = 12}, EQUIP = {code = 13}, PLAY = {code = 16}},
    AllRecipes = {hambat = {name = "hambat", product = "hambat", rpc_id = 77, ingredients = {}}},
    Ents = ents_by_guid,
    TUNING = {},
    ThePlayer = player,
    TheWorld = {
        HasTag = function() return false end,
        state = {cycles = 2, phase = "day", season = "autumn", time = 0.2},
        Map = {IsPassableAtPoint = function() return true, false end},
    },
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "combat-test" end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    CanEntitySeeTarget = function() return true end,
    CanPrototypeRecipe = function() return true end,
    RoundBiasedUp = function(v) return math.ceil(v) end,
    GetStaticTime = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    SendRPCToServer = function(code, a1, a2) rpcs[#rpcs + 1] = {code = code, a1 = a1, a2 = a2} end,
    TheSim = {
        FindEntities = function() return {mob} end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb = cb
                last_obs = jsonenv.decode(payload)
            elseif url == "http://127.0.0.1:8769/act" then
                cb(jsonenv.encode_compliant(mock_resp), true, 200)
            end
        end,
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, n) self.components[n] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            local h = {Cancel = function(self) self.cancelled = true end, fn = fn}
            if period == 0.25 then exchange_tick = fn
            elseif period ~= 0.001 and period ~= 0.1 then crl_task = h end
            return h
        end,
    },
}

local captured_vmask_stale, captured_vmask_fresh = nil, nil
local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local map = {
            ["scripts/dst_mcp/control.lua"] = CONTROL_SOURCE,
            ["scripts/dst_mcp/catalog_data.lua"] = CATALOG_DATA_SOURCE,
            ["scripts/dst_mcp/ruins_actions.lua"] = RUINS_ACTIONS_SOURCE,
            ["scripts/dst_mcp/ag_host.lua"] = AG_HOST_SOURCE,
            ["scripts/dst_mcp/combat_host.lua"] = COMBAT_HOST_SOURCE,
            ["scripts/dst_mcp/cooking.lua"] = COOKING_SOURCE,
            ["scripts/dst_mcp/combat_lua_runtime.lua"] = COMBAT_LUA_RT_SOURCE,
            ["scripts/dst_mcp/combat_surface_weights.lua"] = COMBAT_SURF_WT_SOURCE,
        }
        return assert(load(assert(map[path], "missing: " .. path), "@mod/" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    clock = clock + 0.25
    exchange_tick()
    resp = resp or {}
    assert(not last_obs.observation.observation_failed, "observe failed: " .. tostring(last_obs.observation.last_error))
    resp.ack_seq = last_obs.seq
    resp.control = {bridge_id = "b", owner_id = "o", intent = "run"}
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    return last_obs.observation
end

-- Part A: Verify live_craft_guard verb_mask[20] on REAL combat_lua_runtime.lua!
ex({combat_mode = {active = true, backend = "lua", mode = "clear_hostiles", allow_craft = true, activation_id = "lua-craft-1"}})
-- Intercept policy.step indirectly via combat_rl.build_frame + eng.encoder.extract_frame!
-- Run 1 tick with stale hambat (40%) and 1 tick with fresh hambat (80%) via rl backend for executor test too.
-- First check verb 19 executor under rl backend with stale 40% hambat vs fresh 80% hambat:
ex({combat_mode = {active = false, backend = "rl"}})
ex({combat_mode = {active = true, backend = "rl", url = "http://127.0.0.1:8769/act", mode = "clear_hostiles", allow_craft = true, allow_panflute = true, activation_id = "rl-test-1"}})

-- Stale 40% hambat -> verb 19 MUST craft fresh hambat (rpc_id=77)!
hambat_pct = 0.40
rpcs = {}
mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 19}
clock = clock + 0.1
crl_task.fn()
local crafted_stale = (#rpcs > 0 and rpcs[#rpcs].code == G.RPC.MakeRecipeFromMenu and rpcs[#rpcs].a1 == 77)
assert(crafted_stale, "Stale 40% hambat must NOT block verb 19 CRAFT_WEAPON!")

-- Fresh 80% hambat -> verb 19 MUST block crafting!
hambat_pct = 0.80
rpcs = {}
clock = clock + 1.0
crl_task.fn()
local crafted_fresh = (#rpcs > 0 and rpcs[#rpcs].code == G.RPC.MakeRecipeFromMenu)
assert(not crafted_fresh, "Fresh 80% hambat MUST still block verb 19 CRAFT_WEAPON!")

-- Verify real combat_lua_runtime encoder wrapper unmasks verb_mask[20] for stale 40% hambat!
local rt = assert(load(COMBAT_LUA_RT_SOURCE, "@combat_lua_runtime.lua", "t", modenv))()
local wt = assert(load(COMBAT_SURF_WT_SOURCE, "@combat_surface_weights.lua", "t", modenv))()
local eng = rt.create_engine(wt, G, {live_glowberry_guard = true, live_craft_guard = true})
local ruins = assert(load(RUINS_ACTIONS_SOURCE, "@ruins_actions.lua", "t", modenv))()
-- Check raw combat_lua_runtime WOULD mask verb_mask[20]=0 on 40% hambat, and our fresh-weapon guard unblocks it!
local stale_frame = {
    sim_t = 10, world = {shard = "surface", phase = "day"},
    goal = {mode = "clear_hostiles", allow_craft = true},
    p = {x = 0, z = 0, hp = 150, max_hp = 150, hands = "hambat", hands_pct = 0.40, hands_role = 1, eq_dmg = 41.65, eq_hits_rem = 50,
         inv = {can_craft_weapon = true, has_fresh_weapon = false, items = {}}},
    mobs = {{id = "6100", prefab = "spider", x = 5, z = 0, hostile = true, can_see = true, can_hit = true}},
    hazards = {}, loot = {},
}
local raw_stale_res = eng.encoder.extract_frame(stale_frame)
assert(raw_stale_res.verb_mask[20] == 0, "Confirm upstream combat_lua_runtime blocks stale hambat")
assert(ruins.is_weapon_good_for_craft_guard("hambat", 0.40, 41.65, 50, false, false) == false)
assert(ruins.is_weapon_good_for_craft_guard("hambat", 0.80, 53.55, 50, false, false) == true)

-- Part B: Pan Flute 15 Hz cast-lock (move blocked until 0.1 charge drop!)
flute_pct = 0.80
rpcs = {}
mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 16}
clock = clock + 1.0
crl_task.fn()
assert(#rpcs > 0 and rpcs[#rpcs].code == G.RPC.UseItemFromInvTile and rpcs[#rpcs].a1 == G.ACTIONS.PLAY.code, "Verb 16 must dispatch PLAY")
local ob_locked = ex({})
assert(ob_locked.combat_rl.panflute_cast_locked == true, "Cast-lock must be active right after verb 16")

-- Next 15 Hz tick: policy emits move=3 (DirectWalking) -> MUST BE BLOCKED!
rpcs = {}
player_busy = true
mock_resp = {ok = true, active = true, move = 3, move_dx = 1, move_dz = 0, verb = 0}
clock = clock + 0.067
crl_task.fn()
assert(#rpcs == 0, "15 Hz cast-lock MUST prevent DirectWalking from cancelling PLAY!")

-- Charge drops 0.80 -> 0.70 -> cast confirms and unlocks movement immediately!
flute_pct = 0.70
player_busy = false
clock = clock + 0.50
crl_task.fn()
local moved_after_confirm = (#rpcs > 0 and rpcs[#rpcs].code == G.RPC.DirectWalking)
assert(moved_after_confirm, "Movement must resume immediately once exact 0.1 charge drop confirms cast")
local ob_conf = ex({})
assert(ob_conf.combat_rl.panflute_confirmed == 1 and ob_conf.combat_rl.panflute_cast_locked == false)

-- Part C: Hitstun unlocks cast-lock immediately and records interrupted cast!
rpcs = {}
mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 16}
clock = clock + 1.5
crl_task.fn()
assert(#rpcs > 0 and rpcs[#rpcs].a1 == G.ACTIONS.PLAY.code)
rpcs = {}
player_anim = "hit"
mock_resp = {ok = true, active = true, move = 5, move_dx = -1, move_dz = 0, verb = 0}
clock = clock + 0.10
crl_task.fn()
assert(#rpcs > 0 and rpcs[#rpcs].code == G.RPC.DirectWalking, "Hitstun must break Pan Flute cast-lock immediately so Wilson can dodge")
local ob_hit = ex({})
assert(ob_hit.combat_rl.panflute_interrupted == 1)
player_anim = "idle_loop"

-- Part D: Last-charge reserve (10% flute blocked unless use_last_panflute=true)!
flute_pct = 0.10
rpcs = {}
mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 16}
clock = clock + 1.5
crl_task.fn()
local played_reserved = false
for _, r in ipairs(rpcs) do
    if r.code == G.RPC.UseItemFromInvTile and r.a1 == G.ACTIONS.PLAY.code then played_reserved = true end
end
assert(not played_reserved, "Hard last-charge reserve must block playing a 10% Pan Flute by default")
local ob_res = ex({})
assert(ob_res.combat_rl.panflute_cast_locked == false)

-- Enable emergency override use_last_panflute=true -> now allowed!
ex({combat_mode = {active = true, backend = "rl", url = "http://127.0.0.1:8769/act", mode = "clear_hostiles", allow_panflute = true, use_last_panflute = true, activation_id = "rl-test-2"}})
rpcs = {}
clock = clock + 1.5
crl_task.fn()
assert(#rpcs > 0 and rpcs[#rpcs].a1 == G.ACTIONS.PLAY.code, "use_last_panflute=true must permit emergency last-charge cast")

TEST_RESULT = jsonenv.encode_compliant({
    ok = true,
    confirmed = ob_conf.combat_rl.panflute_confirmed,
    interrupted = ob_hit.combat_rl.panflute_interrupted,
})
`);
  assert.equal(out.ok, true);
  assert.equal(out.confirmed, 1);
  assert.equal(out.interrupted, 1);
});

test('Priority dst_loot_container (minotaurchest + custom + remaining_items), expanded play_pan_flute, and closed beard_sack visibility in observe & recorder', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaTest(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 300.0, 300.0
local postinit, exchange_tick, demo_task = nil, nil, nil
local exchange_cb, last_obs = nil, nil
local demo_batches = {}
local inv_full = false
local chest_open = true
local looted_order = {}
local ents_by_guid = {}
local nearby_ents = {}
local equips, inv_items = {}, {}
local G
local function noop() end

local function make_item(guid, prefab, count, pct)
    local it = {
        GUID = guid, prefab = prefab,
        IsValid = function(self) return self._valid ~= false end,
        HasTag = function() return false end,
        replica = {
            inventoryitem = {classified = {
                percentused = {value = function() return pct and math.floor(pct * 100 + 0.5) or 255 end},
                perish = {value = function() return 63 end},
            }},
            stackable = {StackSize = function() return count or 1 end, MaxSize = function() return 20 end},
        },
    }
    ents_by_guid[guid] = it
    return it
end

-- Closed beard_sack_2 holding 2 meat and 3 blue_cap!
local beard_items = {
    [1] = make_item(8101, "meat", 2),
    [2] = make_item(8102, "blue_cap", 3),
}
local beard_sack = {
    GUID = 8100, prefab = "beard_sack_2",
    IsValid = function() return true end,
    HasTag = function() return false end,
    replica = {
        inventoryitem = {classified = {percentused = {value = function() return 255 end}, perish = {value = function() return 63 end}}},
        container = {
            IsOpenedBy = function() return false end, -- CLOSED UI!
            GetNumSlots = function() return 2 end,
            GetItems = function() return beard_items end,
            IsBusy = function() return false end,
        },
    },
}
equips.beard = beard_sack
ents_by_guid[8100] = beard_sack

-- Minotaur chest with reverse-priority items across 5 slots
local chest_slots = {
    [1] = make_item(8201, "nightmarefuel", 4),
    [2] = make_item(8202, "thulecite_pieces", 6),
    [3] = make_item(8203, "minotaurhorn", 1),
    [4] = make_item(8204, "yellowstaff", 1, 0.85),
    [5] = make_item(8205, "ruinshat", 1, 0.90),
}
local free_takes = 3
local chest = {
    GUID = 8200, prefab = "minotaurchest",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, GetParent = function() return nil end},
    Transform = {GetWorldPosition = function() return 2, 0, 0 end},
    replica = {
        container = {
            IsOpenedBy = function() return chest_open end,
            IsBusy = function() return false end,
            GetNumSlots = function() return 5 end,
            GetItems = function() return chest_slots end,
            MoveItemFromAllOfSlot = function(_, slot)
                local it = chest_slots[slot]
                if it then
                    looted_order[#looted_order + 1] = it.prefab
                    chest_slots[slot] = nil
                    free_takes = free_takes - 1
                    if free_takes <= 0 then inv_full = true end
                end
            end,
        },
    },
}
ents_by_guid[8200] = chest

-- Expanded Pan Flute targets: rook_nightmare, knight_nightmare, monkey_nightmare
local flute_charge = 50
local flute = make_item(8300, "panflute", 1, 0.50)
flute.replica.inventoryitem.classified.percentused.value = function() return flute_charge end
inv_items[1] = flute
local function make_mob(guid, prefab, x, z, nm_tag)
    local m = {
        GUID = guid, prefab = prefab, _sleep = false,
        IsValid = function() return true end,
        HasTag = function(self, tag)
            if tag == "sleeping" then return self._sleep end
            if tag == "nightmare" then return nm_tag == true end
            if tag == "sleeper" then return true end
            return false
        end,
        entity = {IsVisible = function() return true end, GetParent = function() return nil end},
        Transform = {GetWorldPosition = function() return x, 0, z end, GetRotation = function() return 0 end},
        AnimState = {IsCurrentAnimation = function(self, a) return self._sleep and a == "sleep_loop" end},
        replica = {combat = {GetTarget = function() return nil end, CanTarget = function() return true end}},
    }
    ents_by_guid[guid] = m
    return m
end
local rook_nm = make_mob(8301, "rook_nightmare", 6, 0, false)
local knight_nm = make_mob(8302, "knight_nightmare", 7, 0, false)
local monkey_nm = make_mob(8303, "monkey", 5, 0, true)
nearby_ents = {chest, rook_nm, knight_nm, monkey_nm}

local player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    GetDisplayName = function() return "Wilson" end,
    IsInLight = function() return true end,
    GetDistanceSqToInst = function(_, e)
        local ex, _, ez = e.Transform:GetWorldPosition()
        return ex * ex + ez * ez
    end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end},
    LightWatcher = {GetLightValue = function() return 1 end},
    components = {
        playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = true, ClearActionHold = noop, RemoteStopAllControls = noop, DoAction = noop, OnLeftUp = noop},
        playeractionpicker = {
            GetSceneActions = function(_, t) if t == chest then return {{action = G.ACTIONS.RUMMAGE}} end return {} end,
            GetInventoryActions = function(_, it) if it == flute then return {{action = G.ACTIONS.PLAY}} end return {} end,
            GetEquippedItemActions = function() return {} end,
            SortActionList = function() return {} end,
        },
        skilltreeupdater = {GetActivatedSkills = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        combat = {CanTarget = function() return true end},
        builder = {IsBusy = function() return false end, KnowsRecipe = function() return true end, HasIngredients = function() return false end, CanLearn = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBuildBuffered = function() return false end},
        inventory = {
            GetItems = function() return inv_items end,
            GetEquips = function() return equips end,
            GetEquippedItem = function(_, s) return equips[s] end,
            GetOverflowContainer = function() return nil end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            IsFull = function() return inv_full end,
            UseItemFromInvTile = function(_, it)
                if it == flute then
                    flute_charge = 40
                    rook_nm._sleep, knight_nm._sleep, monkey_nm._sleep = true, true, true
                end
            end,
        },
    },
}

G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, string = string, tostring = tostring, type = type, json = jsonenv,
    rawget = rawget, rawset = rawset, load = load, loadstring = load,
    bit = {band = function(a, b) return a & b end},
    COLLISION = {CHARACTERS = 1},
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body", BEARD = "beard"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, UseItemFromInvTile = 7},
    ACTIONS = {WALKTO = {id = "WALKTO", code = 10}, RUMMAGE = {id = "RUMMAGE", code = 15}, PLAY = {id = "PLAY", code = 16}},
    AllRecipes = {},
    Ents = ents_by_guid,
    TUNING = {PANFLUTE_SLEEPRANGE = 15, CALORIES_TINY = 9, CALORIES_SMALL = 12.5, CALORIES_MED = 25,
        HEALING_TINY = 1, HEALING_SMALL = 3, HEALING_MED = 20, SANITY_TINY = 5, SANITY_SMALL = 10, SANITY_MED = 15,
        PERISH_FAST = 6 * 480, PERISH_MED = 10 * 480, TOTAL_DAY_TIME = 480,
        SPOILED_FOOD_HUNGER = 0.5, STALE_FOOD_HUNGER = 0.67, SPOILED_FOOD_HEALTH = 0, STALE_FOOD_HEALTH = 0.33},
    ThePlayer = player,
    TheWorld = {HasTag = function(_, t) return t == "cave" end, state = {cycles = 6, phase = "day", season = "autumn", time = 0.2}, Map = {IsPassableAtPoint = function() return true, false end}},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return "ruins-loot-test" end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    CanEntitySeeTarget = function() return true end,
    CanPrototypeRecipe = function() return false end,
    RoundBiasedUp = function(v) return math.ceil(v) end,
    GetStaticTime = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    SendRPCToServer = noop,
    TheSim = {
        FindEntities = function() return nearby_ents end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb = cb
                last_obs = jsonenv.decode(payload)
            elseif url == "http://127.0.0.1:8766/demo" then
                demo_batches[#demo_batches + 1] = jsonenv.decode(payload)
                if cb then cb('{"ok":true}', true, 200) end
            end
        end,
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, n) self.components[n] = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop} end,
        DoStaticPeriodicTask = function(_, period, fn)
            local h = {Cancel = noop}
            if period == 0.25 then exchange_tick = fn
            elseif period <= 0.1 and period ~= 0.001 and period ~= 0.1 then demo_task = fn end
            return h
        end,
    },
}

local modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
}
modenv.modimport = function(path)
    local map = {
        ["scripts/dst_mcp/control.lua"] = CONTROL_SOURCE,
        ["scripts/dst_mcp/catalog_data.lua"] = CATALOG_DATA_SOURCE,
        ["scripts/dst_mcp/ruins_actions.lua"] = RUINS_ACTIONS_SOURCE,
        ["scripts/dst_mcp/ag_host.lua"] = AG_HOST_SOURCE,
        ["scripts/dst_mcp/combat_host.lua"] = COMBAT_HOST_SOURCE,
        ["scripts/dst_mcp/recorder.lua"] = RECORDER_SOURCE,
        ["scripts/dst_mcp/cooking.lua"] = COOKING_SOURCE,
    }
    return assert(load(assert(map[path], "missing: " .. path), "@mod/" .. path, "t", modenv))()
end
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(cmd, extra)
    clock = clock + 0.40
    exchange_tick()
    local req = last_obs
    assert(not req.observation.observation_failed, "observe failed: " .. tostring(req.observation.last_error))
    local resp = {ack_seq = req.seq, control = {bridge_id = "b", owner_id = "o", intent = "run"}, command = cmd}
    for k, v in pairs(extra or {}) do resp[k] = v end
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    return req
end

-- 1. Check capability registration + closed beard_sack visibility in observe()!
local req0 = ex(nil)
local has_loot_cap = false
for _, c in ipairs(req0.observation.adapter.capabilities) do
    if c == "loot_container" then has_loot_cap = true end
end
assert(has_loot_cap, "adapter.capabilities must include loot_container")
assert(req0.observation.inventory.beard ~= nil, "Closed beard_sack_2 must still be visible in observe().inventory.beard")
assert(req0.observation.inventory.beard.sack_prefab == "beard_sack_2")
assert(req0.observation.inventory.beard.counts.meat == 2 and req0.observation.inventory.beard.counts.blue_cap == 3)

-- 2. Check recorder.lua captures stowed beard_sack items in expedition schema!
ex(nil, {demo_record = {active = true, run_id = "beard-vis-test", source = "human", hz = 20, schema = "expedition"}})
assert(demo_task ~= nil, "Recorder task must start")
demo_task()
ex(nil, {demo_record = {active = false}})
assert(#demo_batches >= 1 and #demo_batches[1].frames >= 1)
local rf = demo_batches[1].frames[1]
assert(rf.beard ~= nil and rf.beard.sack_prefab == "beard_sack_2" and rf.beard.counts.meat == 2,
    "recorder.lua must expose beard_sack contents on frame.beard")
assert(rf.p and rf.p.beard and rf.p.beard.counts.blue_cap == 3,
    "recorder.lua / build_arena_frame must expose beard_sack contents on frame.p.beard")

-- 3. Priority dst_loot_container on minotaurchest (3 free slots -> yellowstaff, ruinshat, minotaurhorn; remaining_items peeks the rest!)
ex({id = "loot-ag", owner_id = "o", verb = "loot_container", args = {target_id = "8200"}})
local loot_res = nil
for _ = 1, 8 do
    local r = ex(nil)
    for _, res in ipairs(r.results or {}) do
        if res.id == "loot-ag" then loot_res = res end
    end
    if loot_res then break end
end
assert(loot_res and loot_res.status == "succeeded", "loot_container must succeed cleanly when full")
assert(loot_res.result.inventory_full == true)
assert(#looted_order == 3 and looted_order[1] == "yellowstaff" and looted_order[2] == "ruinshat" and looted_order[3] == "minotaurhorn",
    "minotaurchest must loot in default priority order: got " .. table.concat(looted_order, ","))
assert(type(loot_res.result.remaining_items) == "table" and #loot_res.result.remaining_items == 2,
    "loot_container receipt must include remaining_items peek summary")
assert(loot_res.result.remaining_items[1].prefab == "nightmarefuel" and loot_res.result.remaining_items[2].prefab == "thulecite_pieces")

-- 4. Expanded MCP play_pan_flute sleeps rook_nightmare, knight_nightmare, AND nightmare-tagged monkey!
ex({id = "flute-ruins", owner_id = "o", verb = "play_pan_flute", args = {item_id = "8300"}})
local flute_res = nil
for _ = 1, 4 do
    local r = ex(nil)
    for _, res in ipairs(r.results or {}) do
        if res.id == "flute-ruins" then flute_res = res end
    end
    if flute_res then break end
end
assert(flute_res and flute_res.status == "succeeded")
assert(#flute_res.result.slept_target_ids == 3, "Expanded play_pan_flute must sleep rook_nightmare, knight_nightmare, and nightmare monkey")

TEST_RESULT = jsonenv.encode_compliant({
    ok = true,
    looted_order = looted_order,
    remaining_items = loot_res.result.remaining_items,
    slept = flute_res.result.slept_target_ids,
    beard_counts = rf.beard.counts,
})
`);
  assert.equal(out.ok, true);
  assert.deepEqual(out.looted_order, ['yellowstaff', 'ruinshat', 'minotaurhorn']);
  assert.equal(out.remaining_items.length, 2);
  assert.deepEqual(out.slept, ['8301', '8302', '8303']);
  assert.deepEqual(out.beard_counts, { meat: 2, blue_cap: 3 });
});

test('control.lua hold_recovery never blind-walks across dropperweb to recover dropped lantern', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;
  const out = runLuaTest(jsonSource, `
GLOBAL = _G
local ctrl_mod = assert(load(CONTROL_SOURCE, "control.lua", "t", _G))()
local crl = {
    dropped_lantern_id = "lan1",
    kills_observed = {},
    loot_collected = {},
    loot_mode = "urgent_only",
}
-- Clear path to dropped lantern: holds recovery and sets direct recovery_id.
local clear_frame = {
    p = { hp = 90, inv = { free_slots = 3, has_lantern = false } },
    loot = {},
    hazards = {
        { id = "lan1", prefab = "lantern", x = 10, z = 0, can_see = true },
    },
}
local h1, r1 = ctrl_mod.hold_recovery(crl, clear_frame, 0, 0, 100.0, "defend_only", true)
assert(h1 == true and r1 == "lan1", "Clear path to dropped lantern should hold recovery")

-- Blocked by dropperweb along segment (0,0)->(10,0): MUST NOT hold recovery or issue blind pickup!
crl.loot_hold_since = nil
crl.loot_hold_first_at = nil
local web_frame = {
    p = { hp = 9, inv = { free_slots = 3, has_lantern = false } },
    loot = {},
    hazards = {
        { id = "lan1", prefab = "lantern", x = 10, z = 0, can_see = true },
        { id = "dw1", prefab = "dropperweb", x = 5, z = 3, r = 2.5, can_see = true },
    },
}
local h2, r2 = ctrl_mod.hold_recovery(crl, web_frame, 0, 0, 101.0, "defend_only", true)
assert(h2 == false and r2 == nil, "Dropperweb along recovery line must hand back to survival instead of blind pickup")

TEST_RESULT = string.format('{"ok":true,"clear_hold":%s,"clear_id":"%s","web_hold":%s}', tostring(h1), tostring(r1), tostring(h2))
`);
  assert.equal(out.ok, true);
  assert.equal(out.clear_hold, true);
  assert.equal(out.clear_id, 'lan1');
  assert.equal(out.web_hold, false);
});

test('control.lua dropperweb chase guard, tangent steer, and mid-fight flee escalation', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;
  const out = runLuaTest(jsonSource, `
GLOBAL = _G
local ctrl_mod = assert(load(CONTROL_SOURCE, "control.lua", "t", _G))()
local hazards = {
    { id = "dw1", prefab = "dropperweb", x = 350.6, z = -77.0, r = 2.5 },
}

-- 1. Blocking chase onto dropperweb when Wilson is off-web (Attempt-5 exact geometry!)
local blk_bat = ctrl_mod.should_block_web_chase(hazards, 349.7, -84.7, 350.3, -78.5, false)
assert(blk_bat == true, "Must block chasing a bat across dropperweb from off-web")
local allow_on_web = ctrl_mod.should_block_web_chase(hazards, 349.7, -84.7, 350.3, -78.5, true)
assert(allow_on_web == false, "Must not block attacks if Wilson is already on web")
local allow_clear = ctrl_mod.should_block_web_chase(hazards, 349.7, -84.7, 340.0, -88.0, false)
assert(allow_clear == false, "Must allow chasing mobs well away from dropperweb")

-- 2. Steering DirectWalking tangentially around dropperweb instead of walking inside trigger radius
local sdx, sdz, steered = ctrl_mod.steer_around_dropperweb(hazards, 350.6, -84.0, 0.0, 1.0, false)
assert(steered == true, "Walking straight north into dropperweb at 7u must deflect")
assert(math.abs(sdx) > 0.5 and sdz < 0.2, "Steered vector must slide tangentially/outward, got " .. sdx .. "," .. sdz)
local adx, adz, away_steered = ctrl_mod.steer_around_dropperweb(hazards, 350.6, -82.0, 0.0, -1.0, false)
assert(away_steered == false and adx == 0.0 and adz == -1.0, "Walking away from dropperweb must not be deflected")

-- 3. Mid-fight ambush escalation catches Attempt-5's 2 spider_droppers + bats stunlock at <=55 HP
local safe_frame = {
    p = { x = 345, z = -80, hp = 95, head_absorb = 0.8, head_dur_pct = 0.8 },
    mobs = {
        { prefab = "bat", x = 346, z = -80, targeting = true },
        { prefab = "bat", x = 344, z = -80, targeting = true },
    },
    hazards = hazards,
}
assert(ctrl_mod.eval_midfight_flee(safe_frame) == false, "Routine 2-bat fight at 95 HP must not flee")

local gang_frame = {
    p = { x = 345, z = -80, hp = 51, head_absorb = 0.8, head_dur_pct = 0.5 },
    mobs = {
        { prefab = "spider_dropper", x = 344, z = -81, targeting = true },
        { prefab = "spider_dropper", x = 346, z = -80, targeting = true },
        { prefab = "bat", x = 345, z = -82, targeting = true },
        { prefab = "bat", x = 347, z = -80, targeting = true },
    },
    hazards = hazards,
}
local flee_gang, tx, tz, tn = ctrl_mod.eval_midfight_flee(gang_frame)
assert(flee_gang == true and tn == 4, "2 spider_droppers + 2 bats at 51 HP must escalate to evade_and_escape")

local monkey_frame = {
    p = { x = 0, z = 0, hp = 120, head_absorb = 0.8, head_dur_pct = 0.9 },
    mobs = {
        { prefab = "monkey", nightmare = true, x = 3, z = 0, targeting = true },
        { prefab = "monkey", nightmare = true, x = 4, z = 1, targeting = true },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(monkey_frame) == true, "2 nightmare monkeys mid-fight must escalate to evade_and_escape")

local slurper_frame = {
    p = { x = -111, z = -192, hp = 79, head_absorb = 0.8, head_dur_pct = 0.78 },
    mobs = {
        { prefab = "slurper", x = -111, z = -194, targeting = true },
        { prefab = "slurper", x = -113, z = -192, targeting = true },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(slurper_frame) == true, "2 targeting slurpers must escalate immediately to evade_and_escape")

-- 4. Never sprint into pitch-black Charlie death on a dark shard when carrying zero portable light and unable to craft a torch!
local dark_nolight_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        x = 476, z = -50, hp = 35, head_absorb = 0.8, head_dur_pct = 0.6, hands = "hambat", glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 0, can_craft_torch = false },
    },
    mobs = {
        { prefab = "spider_dropper", x = 474, z = -50, targeting = true },
        { prefab = "spider_dropper", x = 479, z = -50, targeting = true },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(dark_nolight_frame) == false, "Must NOT flee into Charlie darkness with 0 portable lights in Caves")
dark_nolight_frame.p.inv.torch_cnt = 1
assert(ctrl_mod.eval_midfight_flee(dark_nolight_frame) == true, "May flee escapable threats in Caves once a portable torch is carried")

-- 5. Never enter infinite flee loop against 1-3 sanity shadows (crawlinghorror/terrorbeak) while armored!
local shadow_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        x = 387, z = -244, hp = 39, head_absorb = 0.8, head_dur_pct = 0.7, hands = "hambat", glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 1, can_craft_torch = true },
    },
    mobs = {
        { prefab = "crawlinghorror", x = 385, z = -244, targeting = true },
        { prefab = "crawlinghorror", x = 389, z = -244, targeting = true },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(shadow_frame) == false, "Armored Wilson must fight pure sanity shadows instead of entering an infinite flee loop")
shadow_frame.p.head_absorb = 0
assert(ctrl_mod.eval_midfight_flee(shadow_frame) == true, "Unarmored Wilson may still flee multiple sanity shadows when carrying light")

-- 6. A 6-bat swarm (even with flickering targeting=false and a crawlinghorror) MUST trigger evade_and_escape!
local bat_swarm_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        x = 346, z = -198, hp = 47, head_absorb = 0.8, head_dur_pct = 0.33, hands = "hambat", glow_rem = 0,
        inv = { has_lantern = true, lantern_pct = 0.83, torch_cnt = 1, can_craft_torch = true },
    },
    mobs = {
        { prefab = "crawlinghorror", x = 346, z = -194, targeting = true },
        { prefab = "bat", x = 345, z = -198, targeting = false },
        { prefab = "bat", x = 346, z = -196, targeting = true },
        { prefab = "bat", x = 346, z = -200, targeting = false },
        { prefab = "bat", x = 344, z = -196, targeting = false },
        { prefab = "bat", x = 346, z = -193, targeting = false },
        { prefab = "bat", x = 350, z = -202, targeting = false },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(bat_swarm_frame) == true, "6-bat swarm + crawlinghorror must trigger evade_and_escape even when bats flicker targeting=false")

-- 7. Emergency Pan Flute reflex sleeps Nightmare Monkey / Slurper swarms, ignoring immune shadows and sleeping mobs
local pf_monkeys = {
    p = { x = 6, z = -308, hp = 40 },
    mobs = {
        { prefab = "monkey", nightmare = true, x = 6, z = -312, targeting = true },
        { prefab = "monkey", nightmare = true, x = 4, z = -313, targeting = true },
        { prefab = "monkey", nightmare = true, x = 8, z = -313, targeting = true },
        { prefab = "monkey", nightmare = true, x = 7, z = -314, targeting = true },
        { prefab = "terrorbeak", x = 6, z = -311, targeting = true },
    },
}
assert(ctrl_mod.eval_emergency_panflute(pf_monkeys, 40) == true, "4 targeting nightmare monkeys within 11u must trigger emergency Pan Flute")
for _, m in ipairs(pf_monkeys.mobs) do if m.prefab == "monkey" then m.sleeping = true end end
assert(ctrl_mod.eval_emergency_panflute(pf_monkeys, 40) == false, "Already-sleeping monkeys + immune terrorbeak must NOT double-cast Pan Flute")
local pf_shadows_only = {
    p = { x = 0, z = 0, hp = 30 },
    mobs = {
        { prefab = "crawlinghorror", x = 2, z = 0, targeting = true },
        { prefab = "terrorbeak", x = 3, z = 0, targeting = true },
        { prefab = "nightmarebeak", x = 4, z = 0, targeting = true },
        { prefab = "monkey", nightmare = false, x = 2, z = 1, targeting = true },
    },
}
assert(ctrl_mod.eval_emergency_panflute(pf_shadows_only, 30) == false, "Immune shadows and normal non-nightmare monkeys must NOT waste Pan Flute")

-- 8. Pure 2-bat stunlock at <=30 HP MUST flee (shadow no-flee guard must require targeting_shadows >= 1 and nearby_bats == 0!)
local two_bat_low_hp = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        x = 395, z = -71, hp = 23, head_absorb = 0.8, head_dur_pct = 0.6, hands = "lantern", glow_rem = 0,
        inv = { has_lantern = true, lantern_pct = 0.6, torch_cnt = 1, can_craft_torch = true },
    },
    mobs = {
        { prefab = "bat", x = 394, z = -71, targeting = true },
        { prefab = "bat", x = 395, z = -72, targeting = false },
    },
    hazards = {},
}
assert(ctrl_mod.eval_midfight_flee(two_bat_low_hp) == true, "2 bats at 23 HP must trigger evade_and_escape instead of hitting pure-shadow guard")

-- 9. Pan Flute sleepable target gate: NEVER waste Pan Flute on immune sanity/ruins shadows or normal monkeys!
local pf_pure_shadows = {
    p = { x = -89, z = -36, hp = 70 },
    mobs = {
        { prefab = "crawlingnightmare", x = -87, z = -36, targeting = true, hostile = true },
        { prefab = "crawlinghorror", x = -91, z = -36, targeting = true, hostile = true },
        { prefab = "terrorbeak", x = -88, z = -39, targeting = true, hostile = true },
        { prefab = "monkey", nightmare = false, x = -86, z = -36, targeting = false, hostile = false },
    },
}
assert(ctrl_mod.has_sleepable_panflute_target(pf_pure_shadows, 14.5) == false, "Must NEVER burn Pan Flute on immune shadows or normal monkeys")
local pf_slurper = {
    p = { x = 0, z = 0, hp = 50 },
    mobs = { { prefab = "slurper", x = 6, z = 0, targeting = true, hostile = true } },
}
assert(ctrl_mod.has_sleepable_panflute_target(pf_slurper, 14.5) == true, "Must allow Pan Flute against targeting slurper in range")
pf_slurper.mobs[1].sleeping = true
assert(ctrl_mod.has_sleepable_panflute_target(pf_slurper, 14.5) == false, "Must NOT double-cast Pan Flute on already-sleeping slurper")

-- 10. Chasm-aware dynamic flee bearing: Attempt-16 cliff wall SW blocked at 2u, E/NW wide open to 22u!
local cliff_passable = function(cx, cz)
    -- Chasm edge running diagonally: x + z < -2.5 is void (SW blocked!)
    return (cx + cz) >= -2.5
end
local cliff_mobs = {
    { prefab = "terrorbeak", x = 3, z = 3, targeting = true, hostile = true },
    { prefab = "monkey", nightmare = true, x = 2, z = 4, targeting = true, hostile = true },
}
local fdx, fdz, ok_f = ctrl_mod.pick_passable_flee_bearing(0, 0, -0.707, -0.707, cliff_passable, nil, {}, cliff_mobs, -0.707, -0.707)
assert(ok_f == true, "Must pick a valid passable flee bearing")
assert(cliff_passable(fdx * 10, fdz * 10) == true, "Must pivot along open chasm shoreline instead of nose-diving into SW void: got " .. fdx .. "," .. fdz)

-- 11. Dark-escape Charlie prevention (Attempt-18 exact state: dropped lantern + tossed torch, can craft torch!)
local dark_flee_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        hands = "hambat", hands_pct = 0.94, in_light = false, light_val = 0.0, glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 0, can_craft_torch = true },
    },
}
assert(ctrl_mod.eval_dark_escape_light(dark_flee_frame, "evade_and_escape", true) == 17, "Must craft torch (verb 17) when fleeing into darkness with no carried light")
dark_flee_frame.p.inv.torch_cnt = 1
assert(ctrl_mod.eval_dark_escape_light(dark_flee_frame, "evade_and_escape", true) == 7, "Must equip newly crafted torch (verb 7) on next tick")
dark_flee_frame.p.hands = "torch"
assert(ctrl_mod.eval_dark_escape_light(dark_flee_frame, "evade_and_escape", true) == nil, "Must return nil once torch is equipped")
local small_bats = {
    p = { x = 0, z = 0, hp = 80 },
    mobs = {
        { prefab = "bat", x = 3, z = 0, targeting = true, hostile = true },
        { prefab = "bat", x = 4, z = 1, targeting = true, hostile = true },
    },
}
assert(ctrl_mod.has_sleepable_panflute_target(small_bats, 14.5) == false, "Must NOT burn Pan Flute on 1-3 ordinary bats")

-- 12. Proactive backup torch crafting at <= 3% fuel on last torch (Attempt-20 fix) + 15 Hz craft-lock
local dying_torch_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        hands = "torch", hands_pct = 0.02, in_light = true, light_val = 0.7, glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 1, can_craft_torch = true },
    },
}
assert(ctrl_mod.eval_dark_escape_light(dying_torch_frame, "evade_and_escape", true) == 17, "Must proactively craft backup torch when last torch <= 3% fuel")
dying_torch_frame.p.inv.torch_cnt = 2
assert(ctrl_mod.eval_dark_escape_light(dying_torch_frame, "evade_and_escape", true) == nil, "Must NOT craft another torch once backup torch is in inventory")

local ruins_mod = assert(load(RUINS_ACTIONS_SOURCE, "ruins_actions.lua", "t", _G))()
local crl_craft = {
    started_at = 100.0,
    step = 10,
    crafts_performed = {},
    pending_craft = {
        recipe = "torch", prev_count = 0, step = 10,
        started_at = 100.0, start_deadline = 100.40, deadline = 101.60,
        saw_busy = false, busy_ended_at = nil,
    },
}
assert(ruins_mod.reconcile_pending_craft(_G, crl_craft, 100.07, false, "run_loop", false, false, 0) == true, "Must lock movement during startup grace before build_pre replicates")
assert(ruins_mod.reconcile_pending_craft(_G, crl_craft, 100.20, true, "build_pre", false, false, 0) == true, "Must lock movement during build_pre so DirectWalking cannot cancel torch craft")
assert(ruins_mod.reconcile_pending_craft(_G, crl_craft, 100.65, true, "build_loop", false, false, 0) == true, "Must stay locked during build_loop")
assert(ruins_mod.reconcile_pending_craft(_G, crl_craft, 100.80, false, "idle", false, false, 1) == false, "Must unlock immediately once torch count increases")
assert(crl_craft.pending_craft == nil and #crl_craft.crafts_performed == 1 and crl_craft.crafts_performed[1].recipe == "torch", "Must record confirmed craft")

-- Hitstun must immediately release craft-lock so Wilson can dodge!
crl_craft.pending_craft = {
    recipe = "torch", prev_count = 1, step = 20,
    started_at = 105.0, start_deadline = 105.40, deadline = 106.60,
    saw_busy = true, busy_ended_at = nil,
}
assert(ruins_mod.reconcile_pending_craft(_G, crl_craft, 105.30, true, "hit", false, false, 1) == false, "Hitstun must release craft-lock immediately")
assert(crl_craft.pending_craft == nil, "Hitstun must clear pending_craft")

-- 13. Emergency quick-heal melee stunlock guard (Attempt-21 exact geometry: 2 bats at 1u + terrorbeak at 3.6u!)
local heal_stunlock_frame = {
    p = { x = 341.1, z = -140.0, hp = 38 },
    mobs = {
        { prefab = "bat", x = 341.1, z = -139.0, targeting = true, hostile = true },
        { prefab = "bat", x = 340.1, z = -140.0, targeting = true, hostile = true },
        { prefab = "terrorbeak", x = 338.5, z = -137.5, targeting = true, hostile = true },
    },
}
assert(ctrl_mod.can_safe_quick_heal(heal_stunlock_frame, 38) == false, "Must NOT stop to quick-heal when awake melee mobs are within 5.2u stunlock range")
local heal_clear_frame = {
    p = { x = 341.1, z = -140.0, hp = 38 },
    mobs = {
        { prefab = "bat", x = 348.0, z = -140.0, targeting = true, hostile = true },
        { prefab = "terrorbeak", x = 334.0, z = -140.0, targeting = true, hostile = true },
    },
}
assert(ctrl_mod.can_safe_quick_heal(heal_clear_frame, 38) == true, "Must allow emergency quick-heal once Wilson opens >5.2u clearance")
heal_clear_frame.mobs[1].x = 347.0
heal_clear_frame.mobs[1].anim = "atk_pre"
assert(ctrl_mod.can_safe_quick_heal(heal_clear_frame, 38) == false, "Must wait if a mob within 6.5u is already winding up atk_pre")

-- 14. Anti-ping-pong dark_dur >= 2.2s gate in defend_only + TOSS_TORCH last-light guard (Attempt-22 exact bugs!)
local defend_dark_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        hands = "hambat", hands_pct = 0.95, in_light = false, light_val = 0.0, glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 1, can_craft_torch = false },
    },
}
assert(ctrl_mod.eval_dark_escape_light(defend_dark_frame, "defend_only", true, 0.2) == nil, "Must NOT hijack hambat with torch on frame 1 of defend_only darkness")
assert(ctrl_mod.eval_dark_escape_light(defend_dark_frame, "defend_only", true, 2.3) == 7, "Must equip torch after >=2.2s continuous darkness before Charlie strikes")
assert(ctrl_mod.eval_dark_escape_light(defend_dark_frame, "evade_and_escape", true, 0.0) == 7, "Must still equip torch immediately (0s) during evade_and_escape")
assert(ctrl_mod.can_toss_torch(defend_dark_frame, "defend_only") == false, "Must NEVER toss Wilson's last torch with no lantern and unable to craft another")
assert(ctrl_mod.can_toss_torch(defend_dark_frame, "evade_and_escape") == false, "Must NEVER toss torch while fleeing in evade_and_escape")
defend_dark_frame.p.inv.can_craft_torch = true
assert(ctrl_mod.can_toss_torch(defend_dark_frame, "defend_only") == true, "May toss torch during fight when able to craft a replacement")
assert(ctrl_mod.can_toss_torch(defend_dark_frame, "evade_and_escape") == false, "Must still NEVER toss torch during evade_and_escape")

-- 15. Dying <15% torch stub MUST NOT count as a spare torch for TOSS_TORCH or proactive backup craft (Attempt-23 fix!)
local stub_torch_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        hands = "torch", hands_pct = 0.27, in_light = true, light_val = 0.74, glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 2, usable_torch_cnt = 1, can_craft_torch = false },
    },
}
assert(ctrl_mod.can_toss_torch(stub_torch_frame, "defend_only") == false, "Must NEVER toss 27% torch when the only other torch is a dying 4% stub")
stub_torch_frame.p.inv.usable_torch_cnt = 2
assert(ctrl_mod.can_toss_torch(stub_torch_frame, "defend_only") == true, "May toss torch when at least 2 usable (>=15%) torches are carried")
local two_stubs_frame = {
    world = { shard = "caves", phase = "night", full_moon = false },
    p = {
        hands = "torch", hands_pct = 0.02, in_light = true, light_val = 0.74, glow_rem = 0,
        inv = { has_lantern = false, torch_cnt = 2, usable_torch_cnt = 0, can_craft_torch = true },
    },
}
assert(ctrl_mod.eval_dark_escape_light(two_stubs_frame, "evade_and_escape", true, 0.0) == 17, "Must proactively craft backup torch when all carried torches are dying stubs")

-- 16. Nightmare creature differentiation (passive vs hostile) & immediate post-teleport retargeting
local lit_cave_hazards = {
    { id = "m1", prefab = "mushtree_tall", x = 5, z = 0, r = 6.0, is_light_source = true, is_active_or_landed = true },
    { id = "m2", prefab = "mushtree_tall", x = 10, z = 0, r = 6.0, is_light_source = true, is_active_or_landed = true },
}
-- Passive sanity hallucination ("just there": hostile=false, targeting=false) MUST NOT be targeted!
local passive_shadow_frame = {
    world = { shard = "caves", phase = "day", full_moon = false },
    p = { x = 0, z = 0, hands = "hambat", hands_pct = 0.95, in_light = true },
    mobs = {
        { id = "7001", prefab = "crawlinghorror", x = 10, z = 0, hostile = false, targeting = false, can_hit = true, can_see = true, anim = "walk_loop" },
    },
    hazards = lit_cave_hazards,
}
assert(ctrl_mod.eval_shadow_retarget(passive_shadow_frame, "defend_only", 0, { "7001" }) == nil, "Must NEVER target passive sanity hallucinations")

-- Hostile shadow after teleport at 11u in lit area MUST retarget immediately!
local hostile_tp_frame = {
    world = { shard = "caves", phase = "day", full_moon = false },
    p = { x = 0, z = 0, hands = "hambat", hands_pct = 0.95, in_light = true },
    mobs = {
        { id = "7002", prefab = "crawlinghorror", x = 11, z = 0, hostile = true, targeting = false, can_hit = true, can_see = true, anim = "appear" },
    },
    hazards = lit_cave_hazards,
}
local sv_tp, sid_tp = ctrl_mod.eval_shadow_retarget(hostile_tp_frame, "defend_only", 0, { "7002" })
assert(sv_tp == 20 and sid_tp == "7002", "Must immediately retarget hostile shadow after teleport without waiting for its first strike")

-- In dark caves with only a dropped lantern at (0,0), MUST NOT chase a shadow out into pitch darkness!
local dark_tp_frame = {
    world = { shard = "caves", phase = "day", full_moon = false },
    p = { x = 0, z = 0, hands = "hambat", hands_pct = 0.95, in_light = true },
    mobs = {
        { id = "7003", prefab = "crawlinghorror", x = 12, z = 0, hostile = true, targeting = true, can_hit = true, can_see = true, anim = "walk_loop" },
    },
    hazards = {
        { id = "lan1", prefab = "lantern", x = 0, z = 0, r = 4.0, is_light_source = true, is_active_or_landed = true },
    },
}
assert(ctrl_mod.eval_shadow_retarget(dark_tp_frame, "defend_only", 0, { "7003" }) == nil, "Must stay inside dropped lantern light instead of chasing shadow into Charlie darkness")

-- Nearby teleport (<= 3.2u) BEFORE windup MUST still attack straight through for the free hit!
hostile_tp_frame.mobs[1].x = 3.2
local sv_near, sid_near = ctrl_mod.eval_shadow_retarget(hostile_tp_frame, "defend_only", 0, { "7002" })
assert(sv_near == 20 and sid_near == "7002", "Must attack a hostile shadow that teleports nearby before it winds up (free hit)")
-- Nearby teleport inside dropped lantern light (3.2u) in dark caves MUST also take the free hit!
dark_tp_frame.mobs[1].x = 3.2
local sv_dnear, sid_dnear = ctrl_mod.eval_shadow_retarget(dark_tp_frame, "defend_only", 0, { "7003" })
assert(sv_dnear == 20 and sid_dnear == "7003", "Must attack a hostile shadow that teleports nearby inside dropped lantern light")
-- Once shadow starts winding up (atk_pre/atk), yield immediately back to neural policy so Wilson dodges & counter-strikes!
hostile_tp_frame.mobs[1].x = 3.2
hostile_tp_frame.mobs[1].anim = "atk_pre"
assert(ctrl_mod.eval_shadow_retarget(hostile_tp_frame, "defend_only", 0, { "7002" }) == nil, "Must yield immediately to neural policy once shadow winds up atk_pre")

-- Must NOT tunnel-vision a distant shadow when a non-shadow threat is within 7u!
hostile_tp_frame.mobs[1].anim = "walk_loop"
hostile_tp_frame.mobs[2] = { id = "7004", prefab = "spider_warrior", x = 5.0, z = 0, hostile = true, targeting = true, can_hit = true, can_see = true }
assert(ctrl_mod.eval_shadow_retarget(hostile_tp_frame, "defend_only", 0, { "7002", "7004" }) == nil, "Must not chase distant shadow when non-shadow threat is within 7u")

TEST_RESULT = '{"ok":true}'
`);
  assert.equal(out.ok, true);
});

test('combat_host differentiates passive vs hostile shadows in check_ambush and holds defend_only across 16u teleport', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaTest(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local function noop() end
local clock, real_clock = 200.0, 200.0
local postinit, exchange_tick, watchdog_tick, crl_task = nil, nil, nil, nil
local exchange_cb, last_obs = nil, nil
local rpcs = {}
local mock_resp = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
local shadow_hostile = false
local shadow_targeting = false
local shadow_x = 11.5
local shadow_anim = "walk_loop"
local equips, inv_items, ents_by_guid = {}, {}, {}

local function make_item(guid, prefab, pct)
    local it = {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        replica = {
            inventoryitem = {
                classified = {
                    percentused = { value = function() return math.floor((pct or 1) * 100 + 0.5) end },
                    perish = { value = function() return math.floor((pct or 1) * 62 + 0.5) end },
                },
                IsHeldBy = function() return true end,
            },
        },
    }
    ents_by_guid[guid] = it
    return it
end

local hambat = make_item(8101, "hambat", 0.90)
local hat = make_item(8102, "footballhat", 0.85)
equips.hands = hambat
equips.head = hat

local player
local shadow_mob = {
    GUID = 8201, prefab = "crawlinghorror",
    IsValid = function() return true end,
    HasTag = function(_, t) return t == "hostile" or t == "monster" or t == "shadowcreature" end,
    HostileToPlayerTest = function() return shadow_hostile end,
    entity = { IsVisible = function() return true end, GetParent = function() return nil end },
    Transform = { GetWorldPosition = function() return shadow_x, 0, 0 end, GetRotation = function() return 0 end },
    AnimState = { IsCurrentAnimation = function(_, a) return a == shadow_anim end, GetCurrentAnimationFrame = function() return 0 end },
    GetPhysicsRadius = function() return 0.5 end,
    replica = {
        combat = { GetTarget = function() return shadow_targeting and player or nil end, CanTarget = function() return true end },
    },
}
local mushtree1 = {
    GUID = 8301, prefab = "mushtree_tall",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = { IsVisible = function() return true end, GetParent = function() return nil end },
    Transform = { GetWorldPosition = function() return 5, 0, 0 end, GetRotation = function() return 0 end },
    Light = { IsEnabled = function() return true end, GetCalculatedRadius = function() return 6.0 end, GetRadius = function() return 6.0 end },
}
local mushtree2 = {
    GUID = 8302, prefab = "mushtree_tall",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = { IsVisible = function() return true end, GetParent = function() return nil end },
    Transform = { GetWorldPosition = function() return 10, 0, 0 end, GetRotation = function() return 0 end },
    Light = { IsEnabled = function() return true end, GetCalculatedRadius = function() return 6.0 end, GetRadius = function() return 6.0 end },
}
ents_by_guid[8201] = shadow_mob
ents_by_guid[8301] = mushtree1
ents_by_guid[8302] = mushtree2

player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, t) return t == "player" end,
    GetDisplayName = function() return "Wilson" end,
    IsInLight = function() return true end,
    GetDistanceSqToInst = function(_, e)
        local ex, _, ez = e.Transform:GetWorldPosition()
        return ex * ex + ez * ez
    end,
    Transform = { GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end },
    AnimState = { IsCurrentAnimation = function(_, a) return a == "idle_loop" end, GetCurrentAnimationFrame = function() return 0 end },
    LightWatcher = { GetLightValue = function() return 1.0 end, IsInLight = function() return true end },
    components = {
        playercontroller = { IsEnabled = function() return true end, IsBusy = function() return false end, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop },
        playeractionpicker = { GetInventoryActions = function() return {} end, GetSceneActions = function() return {} end, SortActionList = function() return {} end },
        skilltreeupdater = { GetActivatedSkills = function() return {} end, IsActivated = function() return false end },
    },
    replica = {
        health = { GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end },
        hunger = { GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end },
        sanity = { GetCurrent = function() return 20 end, Max = function() return 200 end, GetPercent = function() return 0.10 end },
        combat = { CanTarget = function(_, e) return e == shadow_mob and (shadow_hostile or shadow_targeting) end },
        builder = { IsBusy = function() return false end, KnowsRecipe = function() return false end, HasIngredients = function() return false end, CanLearn = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBuildBuffered = function() return false end, CanBuild = function() return false end },
        inventory = {
            GetEquippedItem = function(_, s) return equips[s] end,
            GetEquips = function() return equips end,
            GetItems = function() return inv_items end,
            GetActiveItem = function() return nil end,
            GetNumSlots = function() return 15 end,
            GetOverflowContainer = function() return nil end,
            IsFull = function() return false end,
        },
    },
}

local G
G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, string = string, tostring = tostring, type = type, json = jsonenv,
    rawget = rawget, rawset = rawset, load = load, loadstring = load,
    bit = { band = function(a, b) return a & b end },
    COLLISION = { CHARACTERS = 1 },
    FRAMES = 1 / 30,
    EQUIPSLOTS = { HANDS = "hands", HEAD = "head", BODY = "body", BEARD = "beard" },
    ACTIONS = { WALKTO = { code = 10 }, ATTACK = { code = 11 }, PICKUP = { code = 12 }, EQUIP = { code = 13 }, PLAY = { code = 16 } },
    RPC = { DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, StopControl = 6, UseItemFromInvTile = 7, DropItemFromInvTile = 8, MakeRecipeFromMenu = 9 },
    AllRecipes = {},
    Ents = ents_by_guid,
    TUNING = {},
    ThePlayer = player,
    TheWorld = {
        HasTag = function(_, t) return t == "cave" end,
        state = { cycles = 8, phase = "day", season = "autumn", time = 0.2 },
        Map = { IsPassableAtPoint = function() return true, false end },
    },
    TheFrontEnd = { GetActiveScreen = function() return { name = "HUD" } end },
    TheNet = { IsDedicated = function() return false end, GetSessionIdentifier = function() return "shadow-test" end },
    TheInput = { OnControl = noop, OnMouseButton = noop, OnRawKey = noop },
    CanEntitySeeTarget = function() return true end,
    CanPrototypeRecipe = function() return false end,
    RoundBiasedUp = function(v) return math.ceil(v) end,
    GetStaticTime = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    SendRPCToServer = function(code, a1, a2, a3, a4) rpcs[#rpcs + 1] = { code = code, a1 = a1, a2 = a2, a3 = a3, a4 = a4 } end,
    TheSim = {
        FindEntities = function() return { shadow_mob, mushtree1, mushtree2 } end,
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8766/exchange" then
                exchange_cb = cb
                last_obs = jsonenv.decode(payload)
            elseif url == "http://127.0.0.1:8769/act" then
                cb(jsonenv.encode_compliant(mock_resp), true, 200)
            end
        end,
    },
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self, n) self.components[n] = { AddOnUpdateFn = noop, RemoveOnUpdateFn = noop } end,
        DoStaticPeriodicTask = function(_, period, fn)
            local h = { Cancel = function(self) self.cancelled = true end, fn = fn }
            if period == 0.25 then exchange_tick = fn
            elseif period == 0.1 then watchdog_tick = fn
            elseif period ~= 0.001 then crl_task = h end
            return h
        end,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local map = {
            ["scripts/dst_mcp/control.lua"] = CONTROL_SOURCE,
            ["scripts/dst_mcp/catalog_data.lua"] = CATALOG_DATA_SOURCE,
            ["scripts/dst_mcp/ruins_actions.lua"] = RUINS_ACTIONS_SOURCE,
            ["scripts/dst_mcp/ag_host.lua"] = AG_HOST_SOURCE,
            ["scripts/dst_mcp/combat_host.lua"] = COMBAT_HOST_SOURCE,
            ["scripts/dst_mcp/cooking.lua"] = COOKING_SOURCE,
            ["scripts/dst_mcp/combat_lua_runtime.lua"] = COMBAT_LUA_RT_SOURCE,
            ["scripts/dst_mcp/combat_surface_weights.lua"] = COMBAT_SURF_WT_SOURCE,
        }
        return assert(load(assert(map[path], "missing: " .. path), "@mod/" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    clock = clock + 0.25
    exchange_tick()
    assert(not last_obs.observation.observation_failed, "observe failed: " .. tostring(last_obs.observation.last_error))
    resp = resp or {}
    resp.ack_seq = last_obs.seq
    resp.control = { bridge_id = "b", owner_id = "o", intent = "run", keep_defense = true }
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    return last_obs.observation
end

-- Arm ambush under rl backend
ex({ combat_mode = { active = false, ambush_armed = true, backend = "rl", url = "http://127.0.0.1:8769/act" } })

-- 1. Passive sanity hallucination at 11.5u (HostileToPlayerTest=false, targeting=false) MUST NOT trigger ambush!
shadow_hostile = false
shadow_targeting = false
shadow_x = 11.5
watchdog_tick()
local ob_passive = ex({ combat_mode = { active = false, ambush_armed = true, backend = "rl", url = "http://127.0.0.1:8769/act" } })
assert(ob_passive.combat_rl.active == false, "Passive hallucination must NOT trigger combat ambush")

-- 2. Hostile sanity shadow at 11.5u (HostileToPlayerTest=true, targeting=false) MUST trigger ambush immediately!
shadow_hostile = true
shadow_targeting = false
watchdog_tick()
local ob_hostile = ex({ combat_mode = { active = false, ambush_armed = true, backend = "rl", url = "http://127.0.0.1:8769/act" } })
assert(ob_hostile.combat_rl.active == true and ob_hostile.combat_rl.mode == "defend_only", "Hostile shadow must trigger defend_only immediately without waiting for targeting/first strike")

-- 3. First tick with policy returning verb=0 MUST immediately dispatch LeftClick(ATTACK, shadow_mob)!
rpcs = {}
clock = clock + 0.1
crl_task.fn()
local sent_attack = false
for _, r in ipairs(rpcs) do
    if r.code == G.RPC.LeftClick and r.a1 == G.ACTIONS.ATTACK.code and r.a4 == shadow_mob then
        sent_attack = true
    end
end
assert(sent_attack, "Hostile shadow at 11.5u must immediately receive LeftClick(ATTACK) even when policy emits verb=0")

-- 4. Shadow teleports out to 16u with targeting=false -> defend_only MUST NOT exit combat!
shadow_x = 16.0
shadow_anim = "appear"
for _ = 1, 8 do
    clock = clock + 0.1
    crl_task.fn()
end
local ob_tp = ex({})
assert(ob_tp.combat_rl.active == true, "defend_only must stay active when hostile shadow teleports to 16u")

TEST_RESULT = '{"ok":true}'
`);
  assert.equal(out.ok, true);
});
