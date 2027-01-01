import { test } from 'node:test';
import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync } from 'node:fs';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { unzipSync } from 'fflate';
import fengari from 'fengari';
import { Client } from '@modelcontextprotocol/sdk/client/index.js';
import { InMemoryTransport } from '@modelcontextprotocol/sdk/inMemory.js';
import { GameBridge } from '../src/bridge.mjs';
import { createMcp } from '../src/tools.mjs';
import { createSurvivalMemory, planSurvival, rlManageableMobs } from '../src/survival.mjs';
import { computeRuntimeBuild } from '../src/runtime-build.mjs';
import { gameContents } from '../scripts/paths.mjs';
import { scenarios, validateOperation, operationLua, isEvadeScenario } from '../scripts/server-operations.mjs';
import { buildIdentity, CombatTrial, detectTrialInterruption, hasExpectedSpeciesMultiset, readExpectedLuaWeightsSha256, rlScenarioTimeoutSeconds, runTrialSeries, scoreAttempt, selectObservedTarget, verifyLoadout, verifyLuaPolicy, verifyPolicyHealth } from '../scripts/combat-trial.mjs';
import { ObservedBeefaloPair, scoreHerdSplit } from '../scripts/beefalo-pair.mjs';

const { lua, lauxlib, lualib, to_luastring, to_jsstring } = fengari;
const project = fileURLToPath(new URL('../', import.meta.url));

function loadInstalledJson(t) {
  if (!['darwin', 'win32'].includes(process.platform) && !process.env.DST_GAME_DIR) {
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return null;
  }
  const contents = ['darwin', 'win32'].includes(process.platform)
    ? gameContents()
    : process.env.DST_GAME_DIR;
  const archive = join(contents, 'data/databundles/scripts.zip');
  if (!existsSync(archive)) {
    assert.equal(process.env.DST_GAME_DIR, undefined, `Missing DST scripts.zip: ${archive}`);
    t.skip('Local integration requires installed DST; set DST_GAME_DIR to its Steam installation directory');
    return null;
  }
  const entries = unzipSync(readFileSync(archive), {
    filter: entry => entry.name === 'scripts/json.lua',
  });
  return Buffer.from(entries['scripts/json.lua']).toString('utf8');
}

function runLuaSandbox(jsonSource, script) {
  const L = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(L);
  lua.lua_pushstring(L, to_luastring(jsonSource));
  lua.lua_setglobal(L, to_luastring('DST_JSON_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/modmain.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('MODMAIN_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('CONTROL_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('CATALOG_DATA_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('RUINS_ACTIONS_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('AG_HOST_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('COMBAT_HOST_SOURCE'));
  lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')));
  lua.lua_setglobal(L, to_luastring('COOKING_SOURCE'));

  const status = lauxlib.luaL_dostring(L, to_luastring(script));
  const err = status === 0 ? '' : to_jsstring(lua.lua_tostring(L, -1));
  assert.equal(status, 0, err);
  lua.lua_getglobal(L, to_luastring('TEST_RESULT'));
  const raw = lua.lua_isstring(L, -1) ? to_jsstring(lua.lua_tostring(L, -1)) : '{}';
  return JSON.parse(raw);
}

test('modmain build_combat_frame emits full combat_v2 schema with abstract gear/craft, loot[8], FX hazards, 40-species tags, clr16 proj>0, and blue_cap_cooked exclusion', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const luaScript = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 200.0
local postinit = nil
local exchange_tick, crl_task = nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local crl_frames = {}
local function noop() end

local function make_item(guid, prefab, pct, stack, tags)
    local tset = {}
    for _, tg in ipairs(tags or {}) do tset[tg] = true end
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function(_, tg) return tset[tg] == true end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {
                percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end},
            }},
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 40 end} or nil,
        },
    }
end

local it_hambat = make_item(201, "hambat", 0.80)
local it_spear = make_item(202, "spear", 0.90)
local it_gaxe = make_item(203, "goldenaxe", 1.0)
local it_cane = make_item(222, "cane", 1.0)
local it_pick = make_item(204, "pickaxe", 0.50)
local it_hat_eq = make_item(205, "footballhat", 0.70)
local it_hat_sp = make_item(206, "footballhat", 1.0)
local it_suit_sp = make_item(207, "armorwood", 0.95)
local it_pack = make_item(208, "backpack", 1.0)
local it_lantern = make_item(209, "lantern", 0.65)
local it_torch = make_item(210, "torch", 0.85)
local it_glow = make_item(211, "wormlight_lesser", 0.90, 2)
local it_bulb = make_item(212, "lightbulb", 1.0, 6)
local it_blue_raw = make_item(213, "blue_cap", 0.90, 2)
local it_blue_cooked = make_item(214, "blue_cap_cooked", 0.90, 5) -- TRAP: must NOT count as quick_heal!
local it_pierogi = make_item(215, "perogies", 0.90, 3) -- MEAT heal + triggers carrying_meat!
local it_flute = make_item(216, "panflute", 0.80)
local it_grass = make_item(217, "cutgrass", 1.0, 6)
local it_twigs = make_item(218, "twigs", 1.0, 4)
local it_skin = make_item(219, "pigskin", 1.0, 2)
local it_log = make_item(220, "log", 1.0, 10)
local it_rope = make_item(221, "rope", 1.0, 2)
local it_flint = make_item(223, "flint", 1.0, 3)

local cur_anim = "run_loop"
local px, pz = 0.0, 0.0
local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tg) return tg == "moving" end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, other)
        local ox, _, oz = other.Transform:GetWorldPosition()
        return (ox - px)^2 + (oz - pz)^2
    end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 45.0 end,
    GetMaxMoisture = function() return 100.0 end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 0.82 end},
    Transform = {GetWorldPosition = function() return px, 0, pz end, GetRotation = function() return 90 end},
    AnimState = {
        IsCurrentAnimation = function(_, name) return name == cur_anim end,
        GetCurrentAnimationFrame = function() return 6 end,
    },
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end,
            IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop,
        },
        skilltreeupdater = {
            IsActivated = function(_, sk) return sk == "wilson_torch_7" end,
            GetActivatedSkills = function() return {wilson_torch_7 = true} end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 132.0 end, Max = function() return 150.0 end, GetPercent = function() return 0.88 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 105.0 end, Max = function() return 150.0 end, GetPercent = function() return 0.70 end},
        sanity = {GetCurrent = function() return 70.0 end, Max = function() return 200.0 end, GetPercent = function() return 0.35 end}, -- <= 40% triggers beardlord!
        moisture = {IsWet = function() return true end}, -- Real DST moisture_replica ONLY has IsWet() (CX-M1)!
        combat = {CanTarget = function(_, ent) return not ent:HasTag("noattack") and not ent:HasTag("invisible") end},
        builder = {KnowsRecipe = function(_, name) return name ~= "armorwood" end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 25 end,
            IsFull = function() return false end,
            GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = it_hambat, head = it_hat_eq, body = it_pack} end,
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return it_hambat
                elseif slot == "head" then return it_hat_eq
                elseif slot == "body" then return it_pack end
                return nil
            end,
            GetItems = function()
                return {it_spear, it_gaxe, it_cane, it_pick, it_hat_sp, it_suit_sp, it_lantern, it_torch, it_glow, it_bulb, it_blue_raw, it_blue_cooked, it_pierogi, it_flute, it_grass, it_twigs, it_skin, it_log, it_rope, it_flint}
            end,
        },
    },
}

local function make_ent(guid, prefab, x, z, opts)
    opts = opts or {}
    local tags = {}
    for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return opts.valid ~= false end,
        HasTag = function(_, tg) return tags[tg] == true end,
        GetDisplayName = function() return prefab end,
        entity = {IsVisible = function() return true end},
        Transform = {GetWorldPosition = function() return x, opts.y or 0, z end, GetRotation = function() return opts.rot or 0 end},
        GetPhysicsRadius = function(_, def) return opts.phys_r or def or 0.5 end,
        AnimState = {
            IsCurrentAnimation = function(_, name) return name == opts.anim end,
            GetCurrentAnimationFrame = function() return opts.frame or 0 end,
        },
        Light = opts.light_r and {IsEnabled = function() return true end, GetRadius = function() return opts.light_r end, GetCalculatedRadius = function() return opts.light_r end} or nil,
        replica = opts.combat and {combat = {GetTarget = function() return opts.target end}} or {},
        _tags = tags,
    }
end

local e_franken = make_ent(3001, "pigman", 5, 0, {tags = {"monster", "hostile"}, combat = true, target = player_ent, anim = "were_atk_pre", frame = 7})
local e_monkey_nm = make_ent(3002, "monkey", -4, 3, {tags = {"nightmare", "hostile"}, combat = true, target = player_ent, anim = "atk", frame = 9, phys_r = 0.25})
local e_monkey_norm = make_ent(3012, "monkey", -3, 2, {tags = {"animal", "attack"}, combat = true, target = player_ent, anim = "throw", frame = 5, phys_r = 0.25})
local e_bunny = make_ent(3003, "bunnyman", 6, 4, {tags = {"character", "monster"}, combat = true, anim = "walk_loop", frame = 5})
local e_rook = make_ent(3004, "rook_nightmare", 10, 0, {tags = {"chess", "hostile", "monster"}, combat = true, target = player_ent, anim = "paw_loop", frame = 12, rot = 180, phys_r = 1.5})
local e_knight_stun = make_ent(3015, "knight", -5, -4, {tags = {"chess", "hostile", "monster"}, combat = true, anim = "stun_pre", frame = 3})
local e_frog = make_ent(3016, "frog", -2, -3, {tags = {"animal"}, combat = true, anim = "idle_loop", frame = 1})
local e_worm = make_ent(3005, "worm", -7, -2, {tags = {"invisible", "hostile", "monster"}, combat = true, anim = "mound_idle", frame = 3})
local e_slurtle = make_ent(3006, "slurtle", 8, -4, {tags = {"hiding", "shell", "monster"}, combat = true, anim = "hide_loop", frame = 4})
local e_icehound = make_ent(3007, "icehound", 2, 1, {tags = {"hostile", "monster"}, combat = true, target = player_ent, anim = "atk", frame = 10})
local e_werepig = make_ent(3010, "pigman", 9, -2, {tags = {"werepig", "hostile"}, combat = true, anim = "were_idle_loop", frame = 2})
local e_mermguard = make_ent(3011, "mermguard", 11, -3, {tags = {"hostile", "monster"}, combat = true, anim = "idle_loop", frame = 1})
local e_spring_bee = make_ent(3013, "bee", -6, 5, {tags = {"scarytoprey", "hostile"}, combat = true, anim = "idle_loop", frame = 1})
local e_mating_beef = make_ent(3014, "beefalo", -8, -5, {tags = {"scarytoprey", "animal"}, combat = true, anim = "idle_loop", frame = 1})
local e_ag = make_ent(3008, "minotaur", 3, 0, {tags = {"hostile", "monster"}, combat = true, target = player_ent}) -- MUST be excluded from combat_rl!
local e_far = make_ent(3009, "spider", 32.5, 0, {tags = {"hostile", "monster"}, combat = true}) -- > 32u non-goal MUST be excluded!
local e_beehive = make_ent(3017, "beehive", 5.5, 2.0, {tags = {"structure", "hive"}, combat = true}) -- structure MUST be excluded from mobs!
local e_robin = make_ent(3018, "robin", 4.0, -1.0, {tags = {"animal", "bird", "_inventoryitem"}, combat = true}) -- ambient bird with _inventoryitem MUST be excluded from BOTH mobs AND loot!
local e_ambient_bfly = make_ent(3019, "butterfly", 3.5, 1.5, {tags = {"animal"}, combat = true}) -- peaceful non-goal butterfly MUST be excluded!
local e_ambient_bee = make_ent(3020, "bee", 6.0, 1.5, {tags = {"animal"}, combat = true}) -- peaceful non-goal autumn bee MUST be excluded!

-- Whitelisted FX hazards WITH HasTag("FX")!
local h_b_tgt = make_ent(4001, "bishop_targeting_fx", 1.5, 0.5, {tags = {"FX"}})
local h_b_blast = make_ent(4002, "bishop_charge2_fx", 2.0, 0.5, {tags = {"FX"}})
local h_horn = make_ent(4003, "ruinsnightmare_horn_attack", -3.0, 1.0, {tags = {"FX"}})
local h_spit = make_ent(4004, "spitter_spit", 4.0, 2.0, {tags = {"FX"}})
local h_poop = make_ent(4005, "monkeyprojectile", -2.0, 2.0, {tags = {"FX"}})
local h_fire = make_ent(4006, "houndfire", 3.5, -2.5, {tags = {"FX", "fire"}, light_r = 3.0})
local h_fire_child = make_ent(4012, "fire", 3.5, -2.5, {tags = {"FX", "fire"}, light_r = 3.0})
h_fire_child.entity.GetParent = function() return h_fire end -- Child "fire" FX on houndfire MUST be deduplicated (0.20.4)!
local h_fire_standalone = make_ent(4013, "fire", -3.5, -2.5, {tags = {"FX", "fire"}, light_r = 3.0}) -- Standalone fire MUST remain!
local h_den = make_ent(4007, "spiderden_2", 9.0, 6.0, {tags = {"structure"}})
local h_dropperweb = make_ent(4010, "dropperweb", 4.5, -4.5, {tags = {"structure"}})
local h_hat_drop = make_ent(4008, "footballhat", 1.0, -1.0, {tags = {"_inventoryitem"}})
local h_stolen_pierogi_opts = {tags = {"_inventoryitem"}, valid = false}
local h_stolen_pierogi = make_ent(4011, "perogies", 2.0, -1.0, h_stolen_pierogi_opts)
h_stolen_pierogi.replica.inventoryitem = {}
local l_meat_fire = make_ent(4014, "meat", 3.0, -2.0, {tags = {"_inventoryitem", "edible_MEAT"}}) -- urgent meat near houndfire (in_fire_danger=true) & icehound (contested=true)!
local l_silk = make_ent(4015, "silk", 2.5, 1.5, {tags = {"_inventoryitem"}}) -- wanted optional drop!
-- Pillar brushed directly to the East (+x) at dist 2.7 < rad+0.5 (2.85): East ray blocked, West ray MUST stay open (proj > 0)!
local o_pillar = make_ent(4009, "pillar_ruins", 2.7, 0.0, {tags = {"blocker"}, phys_r = 2.35})

local world_ents = {player_ent, e_franken, e_monkey_nm, e_monkey_norm, e_bunny, e_rook, e_knight_stun, e_frog, e_worm, e_slurtle, e_icehound, e_werepig, e_mermguard, e_spring_bee, e_mating_beef, e_ag, e_far,
    e_beehive, e_robin, e_ambient_bfly, e_ambient_bee,
    h_b_tgt, h_b_blast, h_horn, h_spit, h_poop, h_fire, h_fire_child, h_fire_standalone, h_den, h_dropperweb, h_hat_drop, h_stolen_pierogi, l_meat_fire, l_silk, o_pillar}
local ents_by_guid = {}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(name)
        if name == "screens/redux/scrapbookdata" then return {} end
        return function() return {SetHAnchor = noop, SetVAnchor = noop, SetScaleMode = noop, SetPosition = noop, SetClickable = noop, SetString = noop, SetColour = noop} end
    end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x = x, y = y, z = z} end,
    BufferedAction = function(doer, target, action, invobject, pos) return {doer = doer, target = target, action = action, invobject = invobject, pos = pos} end,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, UseItemFromInvTile = 6, DropItemFromInvTile = 7, MakeRecipeFromMenu = 8, StopControl = 9, EquipActiveItem = 10, ReturnActiveItem = 11},
    ACTIONS = {WALKTO = {code = 1}, ATTACK = {code = 2}, EQUIP = {code = 3}, UNEQUIP = {code = 4}, PICKUP = {code = 5}, EAT = {code = 6}, PLAY = {code = 7}, TOSS = {code = 8}, ADDFUEL = {code = 9}, ADDWETFUEL = {code = 10}},
    AllRecipes = {
        torch = {name = "torch", product = "torch", ingredients = {}, rpc_id = 101},
        rope = {name = "rope", product = "rope", ingredients = {}, rpc_id = 102},
        footballhat = {name = "footballhat", product = "footballhat", ingredients = {}, rpc_id = 103},
        armorwood = {name = "armorwood", product = "armorwood", ingredients = {}, rpc_id = 104},
        spear = {name = "spear", product = "spear", ingredients = {}, rpc_id = 105},
        axe = {name = "axe", product = "axe", ingredients = {}, rpc_id = 106},
    },
    CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    TUNING = {SPEAR_DAMAGE = 34, HAMBAT_DAMAGE = 59.5, HAMBAT_MIN_DAMAGE_MODIFIER = 0.5, CALORIES_TINY = 9.375, CALORIES_SMALL = 12.5, CALORIES_MED = 25, HEALING_TINY = 1, HEALING_SMALL = 3, HEALING_MEDSMALL = 8, HEALING_MED = 20, HEALING_LARGE = 40, SANITY_TINY = 5, SANITY_SMALL = 10, SANITY_MED = 15, PERISH_FAST = 2880, PERISH_MED = 4800, PERISH_TWO_DAY = 960, PERISH_SUPERSLOW = 19200},
    Ents = ents_by_guid,
    ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    RoadManager = {IsOnRoad = function(_, x, y, z) return x < -1.5 and math.abs(z) < 0.5 end},
    TheWorld = {
        HasTag = function(_, tg) return tg == "cave" end,
        state = {cycles = 4, time = 0.5, phase = "night", isfullmoon = false, season = "autumn", nightmarephase = "wild"},
        Map = {IsPassableAtPoint = function(_, x, y, z) return x > -12 and x < 18 and z > -18 and z < 18 end},
        GroundCreep = {OnCreep = function(_, x, y, z) return z > 4.5 and math.abs(x) < 2.0 end},
    },
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                local ex, _, ez = e.Transform:GetWorldPosition()
                if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
            end
            return out
        end,
        GetLightAtPoint = function(_, x, y, z) return 1.0 end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then
                last_exchange_obs = jsonenv.decode(body)
                exchange_cb = cb
            elseif url:find(":8769/act") then
                crl_frames[#crl_frames + 1] = jsonenv.decode(body)
                cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = noop,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = function(_, fn) combat_update_fn = fn end, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local handle = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 and crl_task == nil and last_exchange_obs ~= nil then crl_task = fn; crl_period = period end
            return handle
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- Trigger one exchange and arm combat_rl via combat_mode sync.
exchange_tick()
assert(not last_exchange_obs.observation.observation_failed, "observe() failed: " .. tostring(last_exchange_obs.observation.last_error))
assert(last_exchange_obs.observation.adapter.version == "0.30.0", "Expected adapter version 0.30.0")
local has_cap, has_v2, has_lua = false, false, false
for _, c in ipairs(last_exchange_obs.observation.adapter.capabilities) do
    if c == "combat_rl" then has_cap = true end
    if c == "combat_v2" then has_v2 = true end
    if c == "combat_lua" then has_lua = true end
end
assert(has_cap and has_v2 and has_lua, "Expected combat_rl, combat_v2, and combat_lua capabilities")

exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target",
        target_ids = {"3001"}, allow_heal = true, allow_craft = true, allow_panflute = true,
        loot_mode = "wanted", want_loot_urgent = {"meat", "pigskin"}, want_loot_optional = {"silk"},
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "act-1",
    },
}), true, 200)
assert(crl_task ~= nil, "Expected 10Hz combat_rl periodic task")

-- Frame 1: capture initial snapshot (h_stolen_pierogi not dropped yet; l_silk already on ground).
crl_task()
-- Frame 2: advance 0.1s, kill icehound within 4u, simulate REAL frog theft (perogies stack 3->2 + perogies drops on ground), move Wilson slightly!
clock = clock + 0.1
px = 0.5
e_icehound._tags.isdead = true
it_pierogi.replica.stackable.StackSize = function() return 2 end
h_stolen_pierogi_opts.valid = true
cur_anim = "build_loop" -- Test crafting busy mask!
crl_task()
-- Frame 3: +3.1s -> Build 768999 freezable.lua decays coldness -1 per 3.0s (2 -> 1, NOT wiped to 0!), plus hit_darkness flinching!
clock = clock + 3.1
cur_anim = "hit_darkness"
crl_task()
-- Frame 4: +3.1s -> second 3.0s step decays coldness 1 -> 0, plus frozen_loop_pst (thawing) -> frozen=true!
clock = clock + 3.1
cur_anim = "frozen_loop_pst"
crl_task()

TEST_RESULT = jsonenv.encode_compliant({
    adapter_version = last_exchange_obs.observation.adapter.version,
    crl_period = crl_period,
    frame1 = crl_frames[1],
    frame2 = crl_frames[2],
    frame3 = crl_frames[3],
    frame4 = crl_frames[4],
})
`;

  const out = runLuaSandbox(jsonSource, luaScript);
  assert.equal(out.adapter_version, '0.30.0');
  assert.ok(out.crl_period >= 0.090 && out.crl_period <= 0.096, `0.20.4: 10 Hz task period must be ~0.095s (2.85*FRAMES) to prevent 8.82 Hz 4-tick slip, got ${out.crl_period}`);
  const f1 = out.frame1;
  const f2 = out.frame2;
  assert.equal(f1.schema_version, 'combat_v2');
  assert.ok(Number.isInteger(f1.combat_gen) && f1.combat_gen >= 1, 'CX-M4: frame must emit positive integer combat_gen');
  assert.equal(f1.goal.mode, 'engage_target');
  assert.deepEqual(f1.goal.target_ids, ['3001']);
  assert.equal(f1.goal.loot_mode, 'wanted');
  assert.deepEqual(f1.goal.want_loot_urgent, ['meat', 'pigskin']);
  assert.deepEqual(f1.goal.want_loot_optional, ['silk']);

  // combat_v2 abstract equipment & craft summary checks
  assert.equal(f1.p.hands_role, 1);
  assert.ok(Math.abs(f1.p.eq_dmg - (29.75 + 29.75 * 0.80)) < 0.1, `Expected 80% hambat damage ~53.55, got ${f1.p.eq_dmg}`);
  assert.equal(f1.p.best_inv_dmg, 34, 'Best stowed melee weapon is spear (34 dmg)');
  assert.equal(f1.p.has_speed_item, true);
  assert.equal(f1.p.speed_item_bonus, 0.25);
  assert.equal(f1.p.head_absorb, 0.8);
  assert.equal(f1.p.body_absorb, 0);
  assert.equal(f1.p.spare_head_cnt, 1);
  assert.equal(f1.p.best_spare_head_abs, 0.8);
  assert.equal(f1.p.spare_body_cnt, 1);
  assert.equal(f1.p.best_spare_body_abs, 0.8);
  assert.equal(f1.p.inv.can_craft_head_armor, true);
  assert.equal(f1.p.inv.can_craft_body_armor, false);
  assert.equal(f1.p.inv.can_craft_weapon, true);
  assert.equal(f1.p.inv.best_craft_weapon_dmg, 34);

  // combat_v2 loot[8] array: dropped_gear > urgent meat > wanted silk; live robin bird strictly EXCLUDED!
  assert.ok(Array.isArray(f1.loot) && f1.loot.length >= 3 && f1.loot.length <= 8);
  assert.equal(f1.loot.some(l => l.prefab === 'robin'), false, 'combat_v2: live bird with _inventoryitem MUST strictly be excluded from frame.loot');
  assert.equal(f1.loot[0].prefab, 'footballhat');
  assert.equal(f1.loot[0].kind, 0);
  assert.equal(f1.loot[0].dropped_gear, true);
  const meatLoot = f1.loot.find(l => l.prefab === 'meat');
  assert.ok(meatLoot, 'urgent meat drop must appear in frame.loot');
  assert.equal(meatLoot.kind, 1);
  assert.equal(meatLoot.urgent, true);
  assert.equal(meatLoot.in_fire_danger, true, 'meat near houndfire (<=3.5u) must flag in_fire_danger=true');
  assert.equal(meatLoot.contested_by_mob, true, 'meat near icehound/werepig must flag contested_by_mob=true');
  const silkLoot = f1.loot.find(l => l.prefab === 'silk');
  assert.ok(silkLoot && silkLoot.kind === 2 && silkLoot.wanted === true, 'silk in want_loot_optional with loot_mode=wanted must flag kind=2 wanted=true');

  // Player state checks
  assert.equal(f1.p.hp, 132);
  assert.equal(f1.p.max_hp, 150);
  assert.equal(f1.p.wetness, 0.45, 'CX-M1: wetness must read player:GetMoisture()/GetMaxMoisture(), not nonexistent moisture_replica:GetMoisturePercent()');
  assert.equal(f1.p.carrying_meat, true); // pierogi
  assert.equal(f1.p.head_slurper, false);
  assert.equal(f1.p.wearing_backpack, true);
  assert.equal(f1.p.body_pct, 0, 'body_pct must emit 0 when wearing backpack (Rust obs.rs parity)');
  assert.ok(Math.abs(f1.p.head_pct - 0.7) < 1e-6, 'head_pct must report footballhat durability');
  assert.equal(f1.p.inv.quick_heal_cnt, 2); // ONLY 2 raw blue_cap; 5 blue_cap_cooked strictly EXCLUDED!
  assert.equal(f1.p.inv.meat_heal_cnt, 3); // 3 perogies
  assert.equal(f1.p.inv.panflute_uses, 8);
  assert.equal(f1.p.inv.can_craft_torch, true);
  assert.equal(f1.p.inv.can_craft_footballhat, true);
  assert.equal(f1.p.inv.can_craft_armorwood, false, 'CX-M7: KnowsRecipe=false must stay false even if CanBuild=true');
  assert.equal(f1.p.inv.has_hambat, true);
  assert.equal(f1.p.inv.has_spear, true);
  assert.equal(f1.p.inv.best_axe, 'goldenaxe');
  assert.equal(f1.p.inv.spare_hats, 1);
  assert.equal(f1.p.inv.spare_armorwood, 1);

  // clr16 escape-hemisphere & multi-channel checks
  assert.equal(f1.p.clr16.length, 16);
  // Ray 1 (index 0, angle 0 = +x East) points into hugged pillar at (2.7, 0) rad 2.85 -> 0 clearance
  assert.equal(f1.p.clr16[0][0], 0);
  // Ray 9 (index 8, angle pi = -x West) points AWAY from hugged pillar -> MUST remain open (> 0.5) AND detects road ahead!
  assert.ok(f1.p.clr16[8][0] > 0.5, `West escape ray must stay open (proj > 0), got ${f1.p.clr16[8][0]}`);
  assert.equal(f1.p.clr16[8][3], 1, 'West ray must detect road_ahead');
  // Ray 5 (index 4, angle pi/2 = +z North) hits spiderweb creep at z=5
  assert.ok(f1.p.clr16[4][1] <= 0.3, `North ray must detect web clearance, got ${f1.p.clr16[4][1]}`);

  // Mobs: minotaur and >30u spider excluded; frankenpig/nightmare/beardlord/shell/invisible tags present!
  const mobById = Object.fromEntries(f1.mobs.map(m => [m.id, m]));
  assert.equal(mobById['3008'], undefined, 'minotaur must be excluded from combat_rl');
  assert.equal(mobById['3009'], undefined, '>32u non-goal spider must be excluded');
  assert.equal(mobById['3017'], undefined, 'beehive structure must be excluded from combat_rl mobs');
  assert.equal(mobById['3018'], undefined, 'ambient robin bird must be excluded from combat_rl mobs');
  assert.equal(mobById['3019'], undefined, 'peaceful non-goal butterfly must be excluded from combat_rl mobs');
  assert.equal(mobById['3020'], undefined, 'peaceful non-goal autumn bee must be excluded from combat_rl mobs');
  assert.equal(f1.mobs[0].id, '3001', 'Goal target frankenpig must sort into slot 0');
  assert.equal(mobById['3001'].monster, true);
  assert.equal(mobById['3001'].variant, true, 'frankenpig must set variant=true');
  assert.equal(mobById['3002'].nightmare, true);
  assert.equal(mobById['3002'].hostile, true, 'monkey_nightmare must be hostile=true');
  assert.equal(mobById['3002'].variant, false, 'monkey_nightmare must set variant=false (Rust mobs.rs parity)');
  assert.equal(mobById['3012'].prefab, 'monkey');
  assert.equal(mobById['3012'].nightmare, false);
  assert.equal(mobById['3012'].hostile, false, 'ordinary monkey must strictly remain hostile=false even if targeting/attacking');
  assert.equal(mobById['3003'].beardlord, true); // sanity 35% <= 40%
  assert.equal(mobById['3003'].vampire_bunny, true, 'CX-M6: bunnyman+monster tag must emit vampire_bunny=true');
  assert.equal(mobById['3003'].variant, true, 'beardlord must set variant=true');
  assert.equal(mobById['3004'].prefab, 'rook_nightmare');
  assert.equal(mobById['3004'].variant, true, 'rook_nightmare must set variant=true');
  assert.equal(mobById['3004'].anim, 'paw_loop');
  assert.equal(mobById['3004'].rot, 180);
  assert.equal(mobById['3015'].anim, 'stun_pre', 'CX-M7: stun_pre anim must be detected on clockworks');
  assert.equal(mobById['3005'].invisible, true);
  assert.equal(mobById['3006'].hiding, true);
  assert.equal(mobById['3006'].shell, true);
  assert.equal(mobById['3006'].variant, true, 'hiding slurtle with shell tag must set variant=true (mobs.rs:455)');
  assert.equal(mobById['3010'].werepig, true);
  assert.equal(mobById['3010'].variant, false, 'werepig must set variant=false (Rust mobs.rs parity)');
  assert.equal(mobById['3011'].variant, false, 'mermguard must set variant=false (Rust mobs.rs parity)');
  assert.equal(mobById['3013'].variant, true, 'spring bee with scarytoprey must set variant=true (mobs.rs:1417)');
  assert.equal(mobById['3014'].variant, true, 'mating beefalo with scarytoprey must set variant=true (mobs.rs:1411)');

  // Hazards: whitelisted FX + fire + web zones (cap 12; P0-5: dropped gear & frog-stolen items live EXCLUSIVELY in frame.loot, NEVER in frame.hazards!)
  assert.ok(f1.hazards.length <= 12);
  const hazByPrefab = Object.fromEntries(f1.hazards.map(h => [h.prefab, h]));
  for (const required of ['bishop_targeting_fx', 'bishop_charge2_fx', 'ruinsnightmare_horn_attack', 'spitter_spit', 'monkeyprojectile', 'houndfire', 'fire', 'dropperweb']) {
    assert.ok(hazByPrefab[required], `Missing required combat_v1 hazard: ${required}`);
  }
  assert.equal(hazByPrefab.footballhat, undefined, 'P0-5: dropped gear (footballhat) MUST NOT consume a frame.hazards[12] slot');
  assert.ok(!f1.hazards.some(h => h.id === '4012'), '0.20.4: child "fire" FX parented to houndfire MUST be deduplicated');
  assert.ok(f1.hazards.some(h => h.id === '4013' && h.prefab === 'fire'), '0.20.4: standalone "fire" without houndfire parent MUST be preserved');
  assert.equal(hazByPrefab.bishop_charge2_fx.is_light_source, true, 'bishop_charge2_fx must emit is_light_source=true');
  assert.equal(hazByPrefab.dropperweb.r, 2.5, 'dropperweb must emit r=2.5');
  assert.equal(hazByPrefab.dropperweb.is_destructible, false, 'dropperweb must emit is_destructible=false');
  assert.equal(hazByPrefab.dropperweb.destructible, false, 'dropperweb must emit destructible=false');
  // Frame 2: after frog seen on Frame 1, frog-stolen perogies (_inventoryitem) MUST be captured EXCLUSIVELY in frame.loot (kind=0, dropped_gear=true, wanted=true), NEVER in frame.hazards, and spiderden_2 emits r=9.0!
  const haz2ByPrefab = Object.fromEntries(f2.hazards.map(h => [h.prefab, h]));
  assert.equal(haz2ByPrefab.perogies, undefined, 'P0-5: frog-stolen perogies MUST NOT consume a frame.hazards[12] slot');
  const stolenLoot2 = f2.loot.find(l => l.prefab === 'perogies');
  assert.ok(stolenLoot2 && stolenLoot2.kind === 0 && stolenLoot2.dropped_gear === true && stolenLoot2.wanted === true,
    'P0-5/P0-2: frog-stolen _inventoryitem correlated with inventory loss must appear in frame.loot as kind=0 dropped_gear=true wanted=true');
  const silkLoot2 = f2.loot.find(l => l.prefab === 'silk');
  assert.equal(silkLoot2?.dropped_gear, false, 'P0-2: pre-existing ground silk near frog MUST NOT be blanket-tagged as dropped_gear');
  assert.equal(hazByPrefab.spiderden_2.r, 9.0, 'CX-M7: spiderden_2 web radius must be 9.0');

  // Frame 2: finite-diff velocity, build_loop busy mask, and icehound death +2 coldness!
  assert.ok(f2.p.vx > 4.0, `Expected positive finite-diff vx, got ${f2.p.vx}`);
  assert.equal(f2.p.busy, true, 'build_loop must set p.busy=true');
  assert.equal(f2.p.crafting, true);
  assert.equal(f2.p.coldness, 2, 'Icehound death within 4u must add +2 coldness');
  // Frame 3 (+3.1s): coldness decays -1 (2 -> 1), NOT full wipe; hit_darkness sets flinching=true!
  assert.equal(out.frame3.p.coldness, 1, 'P1-8: coldness must decay -1 per 3.0s (2 -> 1 at +3.1s)');
  assert.equal(out.frame3.p.flinching, true, 'P1-15: hit_darkness must set flinching=true');
  // Frame 4 (+6.2s): coldness decays 1 -> 0, and frozen_loop_pst (thawing) sets frozen=true (coldness=4)!
  assert.equal(out.frame4.p.frozen, true, 'P1-15: frozen_loop_pst (thawing) must set frozen=true');
  assert.equal(out.frame4.p.coldness, 4);

  // Live Lua -> Python combat_v2 E2E parity: feed build_combat_frame() JSON directly into CombatFrameObsTracker & CombatLivePolicyEngine!
  let pyOut = null;
  try {
    pyOut = execFileSync(process.execPath, [join(project, 'scripts/map-python.mjs'), '-c', `
import json, sys, numpy as np
from sim.combat_train.dataset import CombatFrameObsTracker
from sim.combat_train.model import CombatActorCritic
from sim.combat_train.serve import CombatLivePolicyEngine
frame = json.loads(sys.stdin.read())
tr = CombatFrameObsTracker()
res = tr.extract_frame(frame)
assert res.obs.shape == (965,) and np.all(np.isfinite(res.obs))
assert res.verb_mask.shape == (44,) and res.move_mask.shape == (17,)
assert res.slot_guids[0] == '3001'
assert res.loot_guids[0] == '4008'
assert 'robin' not in [p for p in res.loot_prefabs if p]
assert res.verb_mask[20] == 1 and res.verb_mask[36] == 1 and res.verb_mask[2] == 1
eng = CombatLivePolicyEngine(CombatActorCritic(), device='cpu', deterministic=True)
resp = eng.step(frame)
assert resp['ok'] is True and 'loot_target_id' in resp and 'target_id' in resp
print(json.dumps({
  'obs_dim': int(res.obs.shape[0]),
  'slot0': res.slot_guids[0],
  'loot0': res.loot_guids[0],
  'eq_dmg_norm': round(float(res.obs[30]), 4),
  'best_inv_dmg_norm': round(float(res.obs[36]), 4),
  'has_speed': float(res.obs[40]),
  'can_craft_weapon': float(res.obs[65]),
  'legal_verbs': resp['legal_verbs'],
}))
`], { cwd: project, input: JSON.stringify(f1), encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (err) {
    if (!/No module named|python|ENOENT/i.test(String(err.stderr ?? err.message))) throw err;
  }
  if (pyOut) {
    const parsed = JSON.parse(pyOut.trim());
    assert.equal(parsed.obs_dim, 965);
    assert.equal(parsed.slot0, '3001');
    assert.equal(parsed.loot0, '4008');
    assert.equal(parsed.has_speed, 1);
    assert.equal(parsed.can_craft_weapon, 1);
    assert.ok(parsed.legal_verbs.includes(20) && parsed.legal_verbs.includes(36) && parsed.legal_verbs.includes(2));
  }
});

test('modmain combat_rl dispatches all 44 combat_v2 verbs, holds handoff for reachable loot, honors mob_policy/disengage/max_hits_abort/targets_lost, handles manual takeover, and runs ambush trigger', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const luaScript = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 100.0, 500.0
local postinit, exchange_tick, watchdog_tick, crl_task = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local sent_rpcs = {}
local sent_frames = {}
local next_resp_queue = {}
local function noop() end

local function make_item(guid, prefab, pct)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100) end}}}},
    }
end

local it_hambat = make_item(201, "hambat", 0.9)
local it_spear = make_item(202, "spear", 0.9)
local it_axe = make_item(203, "axe", 0.9)
local it_cane = make_item(223, "cane", 1.0)
local it_pick = make_item(204, "pickaxe", 0.9)
local it_hat = make_item(205, "footballhat", 0.9)
local it_suit = make_item(206, "armorwood", 0.9)
local it_pack = make_item(207, "backpack", 1.0)
local it_slurper_head = make_item(208, "slurper", 1.0)
local it_lantern = make_item(209, "lantern", 0.5)
local it_torch = make_item(210, "torch", 0.8)
local it_bulb = make_item(211, "lightbulb", 1.0)
local it_glow = make_item(212, "wormlight_lesser", 0.9)
local it_blue_cooked = make_item(213, "blue_cap_cooked", 1.0) -- MUST BE SKIPPED by verb 14!
local it_trailmix = make_item(214, "trailmix", 0.9)
local it_pierogi = make_item(215, "perogies", 0.9)
local it_baconeggs = make_item(222, "baconeggs", 0.9)
local it_flute = make_item(216, "panflute", 0.8)
local it_grass = make_item(217, "cutgrass", 1.0)
local it_twigs = make_item(218, "twigs", 1.0)
local it_skin = make_item(219, "pigskin", 1.0)
local it_log = make_item(220, "log", 1.0)
local it_rope = make_item(221, "rope", 1.0)
local it_flint = make_item(224, "flint", 1.0)
it_grass.replica.stackable = {StackSize = function() return 6 end}
it_twigs.replica.stackable = {StackSize = function() return 4 end}
it_log.replica.stackable = {StackSize = function() return 10 end}
it_rope.replica.stackable = {StackSize = function() return 2 end}
it_flint.replica.stackable = {StackSize = function() return 3 end}

local inv_items = {it_hambat, it_spear, it_axe, it_cane, it_pick, it_hat, it_suit, it_lantern, it_torch, it_bulb, it_glow, it_blue_cooked, it_trailmix, it_pierogi, it_baconeggs, it_flute, it_grass, it_twigs, it_skin, it_log, it_rope, it_flint}
local next_mock_guid = 9000
local eq_hands, eq_head, eq_body = it_axe, it_slurper_head, it_pack
local player_attacking = false
local player_hp = 120

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tg) return (tg == "attack" and player_attacking) or false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, other)
        local ox, _, oz = other.Transform:GetWorldPosition()
        return ox * ox + oz * oz
    end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 45.0 end,
    GetMaxMoisture = function() return 100.0 end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 0.9 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end,
            IsEnabled = function() return true end,
            ismastersim = false,
            ClearActionHold = noop,
            RemoteStopAllControls = noop,
            RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
        skilltreeupdater = {IsActivated = function(_, sk) return sk == "wilson_torch_7" end, GetActivatedSkills = function() return {wilson_torch_7 = true} end},
    },
    replica = {
        health = {GetCurrent = function() return player_hp end, Max = function() return 150 end, GetPercent = function() return player_hp / 150 end},
        hunger = {GetCurrent = function() return 100 end, Max = function() return 150 end, GetPercent = function() return 0.67 end},
        sanity = {GetCurrent = function() return 120 end, Max = function() return 200 end, GetPercent = function() return 0.6 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 30 end, IsFull = function() return false end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = eq_hands, head = eq_head, body = eq_body} end,
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return eq_hands elseif slot == "head" then return eq_head elseif slot == "body" then return eq_body end
            end,
            GetItems = function()
                return inv_items
            end,
        },
    },
}

local spider_dead = false
local normal_monkey_ent = {
    GUID = 5003, prefab = "monkey",
    IsValid = function() return true end,
    GetDisplayName = function() return "Splumonkey" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "animal" or tg == "attack" end,
    Transform = {GetWorldPosition = function() return 3.0, 0, 1.0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.25 end,
    AnimState = {IsCurrentAnimation = function(_, n) return n == "throw" end, GetCurrentAnimationFrame = function() return 5 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local spider_ent = {
    GUID = 5001, prefab = "spider",
    IsValid = function() return true end,
    GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg)
        if tg == "isdead" then return spider_dead end
        return tg == "hostile" or tg == "monster" or tg == "attack"
    end,
    Transform = {GetWorldPosition = function() return 2.0, 0, 0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function(_, n) return n == "atk" end, GetCurrentAnimationFrame = function() return 10 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local beefalo_ent = {
    GUID = 5002, prefab = "beefalo",
    IsValid = function() return true end,
    GetDisplayName = function() return "Beefalo" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "animal" end,
    Transform = {GetWorldPosition = function() return 4.0, 0, 0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function(_, n) return n == "idle_loop" end, GetCurrentAnimationFrame = function() return 1 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local ground_hat_valid = true
local ground_hat = {
    GUID = 6001, prefab = "footballhat",
    IsValid = function() return ground_hat_valid end,
    GetDisplayName = function() return "Football Helmet" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "inventoryitem" end,
    Transform = {GetWorldPosition = function() return 1.5, 0, 0 end},
}
local ground_meat_valid = true
local ground_meat = {
    GUID = 6005, prefab = "meat",
    IsValid = function() return ground_meat_valid end,
    GetDisplayName = function() return "Meat" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "inventoryitem" or tg == "edible_MEAT" end,
    Transform = {GetWorldPosition = function() return 2.2, 0, 0 end},
}
local ground_lantern_full = {
    GUID = 6004, prefab = "lantern",
    IsValid = function() return true end,
    GetDisplayName = function() return "Full Lantern" end,
    entity = {IsVisible = function() return true end},
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return 0.8, 0, 0 end},
    Light = {IsEnabled = function() return true end, GetRadius = function() return 5.0 end, GetCalculatedRadius = function() return 5.0 end},
}
local ground_lantern = {
    GUID = 6002, prefab = "lantern",
    IsValid = function() return true end,
    GetDisplayName = function() return "Lantern" end,
    entity = {IsVisible = function() return true end},
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return 1.2, 0, 0 end},
    Light = {IsEnabled = function() return true end, GetRadius = function() return 4.0 end, GetCalculatedRadius = function() return 4.0 end},
}
local ground_torch = {
    GUID = 6003, prefab = "torch",
    IsValid = function() return true end,
    GetDisplayName = function() return "Torch" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "fire" end,
    Transform = {GetWorldPosition = function() return 1.8, 0, 0 end},
    Light = {IsEnabled = function() return true end, GetRadius = function() return 2.0 end, GetCalculatedRadius = function() return 2.0 end},
}
local world_ents = {player_ent, spider_ent, beefalo_ent, normal_monkey_ent, ground_hat, ground_meat, ground_lantern_full, ground_lantern, ground_torch}
local ents_by_guid = {}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local rpc_names = {
    [1] = "DirectWalking", [2] = "StopWalking", [3] = "LeftClick", [4] = "RightClick",
    [5] = "AttackButton", [6] = "UseItemFromInvTile", [7] = "DropItemFromInvTile",
    [8] = "MakeRecipeFromMenu", [9] = "StopControl", [10] = "EquipActiveItem",
    [11] = "ReturnActiveItem", [12] = "ControllerUseItemOnItemFromInvTile", [13] = "ControllerUseItemOnSceneFromInvTile",
}
local action_names = {[1]="WALKTO",[2]="ATTACK",[3]="EQUIP",[4]="UNEQUIP",[5]="PICKUP",[6]="EAT",[7]="PLAY",[8]="TOSS",[9]="ADDFUEL",[10]="ADDWETFUEL"}
local recipe_names = {[101]="torch",[102]="rope",[103]="footballhat",[104]="armorwood",[105]="spear",[106]="axe"}

local input_obj = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop}

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(name)
        if name == "screens/redux/scrapbookdata" then return {} end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x = x, y = y, z = z} end,
    BufferedAction = function(doer, target, action, invobject, pos) return {doer = doer, target = target, action = action, invobject = invobject, pos = pos} end,
    EQUIPSLOTS = {HANDS = "hands", HEAD = "head", BODY = "body"},
    CONTROL_MOVE_UP = 99, CONTROL_ATTACK = 100, MOUSEBUTTON_LEFT = 1000,
    RPC = {
        DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5,
        UseItemFromInvTile = 6, DropItemFromInvTile = 7, MakeRecipeFromMenu = 8, StopControl = 9,
        EquipActiveItem = 10, ReturnActiveItem = 11,
        ControllerUseItemOnItemFromInvTile = 12, ControllerUseItemOnSceneFromInvTile = 13,
    },
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},EQUIP={code=3},UNEQUIP={code=4},PICKUP={code=5},EAT={code=6},PLAY={code=7},TOSS={code=8},ADDFUEL={code=9},ADDWETFUEL={code=10}},
    AllRecipes = {
        torch={name="torch",product="torch",ingredients={},rpc_id=101},
        rope={name="rope",product="rope",ingredients={},rpc_id=102},
        footballhat={name="footballhat",product="footballhat",ingredients={},rpc_id=103},
        armorwood={name="armorwood",product="armorwood",ingredients={},rpc_id=104},
        spear={name="spear",product="spear",ingredients={},rpc_id=105},
        axe={name="axe",product="axe",ingredients={},rpc_id=106},
    },
    CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = input_obj,
    TheWorld = {
        HasTag = function() return false end,
        state = {cycles = 1, time = 0.2, phase = "day", season = "autumn"},
        Map = {IsPassableAtPoint = function() return true end},
    },
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                local ex, _, ez = e.Transform:GetWorldPosition()
                if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
            end
            return out
        end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then
                last_exchange_obs = jsonenv.decode(body)
                exchange_cb = cb
            elseif url:find(":8769/act") then
                sent_frames[#sent_frames + 1] = jsonenv.decode(body)
                local r = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                cb(jsonenv.encode_compliant(r), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2, a3, a4, a5, a6, a7)
        local rec = {rpc = rpc_names[code] or tostring(code)}
        if rec.rpc == "UseItemFromInvTile" then
            rec.action = action_names[a1] or a1
            rec.item = a2 and a2.prefab or nil
        elseif rec.rpc == "DropItemFromInvTile" then
            rec.item = a1 and a1.prefab or nil
        elseif rec.rpc == "MakeRecipeFromMenu" then
            rec.recipe = recipe_names[a1] or a1
            -- Simulate server completing footballhat and spear crafts (inventory gain), while torch craft fails/cancels!
            if rec.recipe == "footballhat" or rec.recipe == "spear" then
                next_mock_guid = next_mock_guid + 1
                inv_items[#inv_items + 1] = make_item(next_mock_guid, rec.recipe, 1.0)
            end
        elseif rec.rpc == "LeftClick" then
            rec.action = action_names[a1] or a1
            rec.target = a4 and a4.prefab or nil
            rec.controlmods = a6
            rec.noforce = a7
        elseif rec.rpc == "RightClick" then
            rec.action = action_names[a1] or a1
        elseif rec.rpc == "AttackButton" then
            rec.target = a1 and a1.prefab or nil
            rec.force = a2 == true
        elseif rec.rpc == "ControllerUseItemOnItemFromInvTile" then
            rec.action = action_names[a1] or a1
            rec.target = a2 and a2.prefab or nil
            rec.fuel = a3 and a3.prefab or nil
        elseif rec.rpc == "ControllerUseItemOnSceneFromInvTile" then
            rec.action = action_names[a1] or a1
            rec.fuel = a2 and a2.prefab or nil
            rec.target = a3 and a3.prefab or nil
            rec.target_guid = a3 and a3.GUID or nil
        elseif rec.rpc == "DirectWalking" then
            rec.dx, rec.dz = a1, a2
        end
        sent_rpcs[#sent_rpcs + 1] = rec
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = function(_, fn) combat_update_fn = fn end, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local handle = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 then
                if watchdog_tick == nil then watchdog_tick = fn else crl_task = fn end
            end
            return handle
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- 1) Arm combat_rl explicitly and exercise key verbs across the 44-verb combat_v2 space.
exchange_tick()
assert(not last_exchange_obs.observation.observation_failed, "observe() failed: " .. tostring(last_exchange_obs.observation.last_error))
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "clear_hostiles",
        allow_heal = true, allow_craft = true, allow_panflute = true,
        loot_mode = "urgent_only", want_loot_urgent = {"meat", "pigskin"},
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "verbs-act",
    },
}), true, 200)

local verb_steps = {
    {ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 5}, -- DETACH_HEAD slurper (instant UNEQUIP!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 4}, -- EQUIP_BEST_BODY_ARMOR (armorwood displaces backpack!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 1}, -- EQUIP_BEST_WEAPON (hambat > axe!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 2}, -- EQUIP_SPEED_ITEM (cane!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 14}, -- EAT_HEAL_QUICK -> trailmix (NOT blue_cap_cooked!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 15}, -- EAT_HEAL_MEAT -> perogies
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 16}, -- PLAY_PANFLUTE
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 17}, -- CRAFT_TORCH
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 12}, -- REFUEL_LANTERN
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 8}, -- DROP_LANTERN
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 9}, -- PICKUP_LANTERN
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 11}, -- PICKUP_TORCH
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 36, loot_target_id = "6001"}, -- PICKUP_LOOT slot 0 (footballhat)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 37, loot_target_id = "6005"}, -- PICKUP_LOOT slot 1 (urgent meat)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 20, target_id = "5001"}, -- ATTACK spider (hostile, controlmods=0)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 21, target_id = "5002"}, -- ATTACK beefalo (neutral, controlmods=2!)
    {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 22, target_id = "5003"}, -- ATTACK ordinary monkey bystander -> MUST be suppressed!
}
for _, step in ipairs(verb_steps) do
    next_resp_queue[#next_resp_queue + 1] = step
    clock = clock + 1.5
    crl_task()
end
-- #471: CRAFT_ARMOR (18) & CRAFT_WEAPON (19) MUST be blocked when carrying spare armor/weapons, and allowed when stripped low!
local saved_inv, saved_hands = inv_items, eq_hands
local rpcs_pre_craft_guard = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 18}
clock = clock + 1.5; crl_task()
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 19}
clock = clock + 1.5; crl_task()
assert(#sent_rpcs == rpcs_pre_craft_guard, "#471: CRAFT_ARMOR/CRAFT_WEAPON must be blocked while holding/carrying healthy gear")
eq_hands = nil
inv_items = {it_grass, it_twigs, it_skin, it_log, it_rope, it_flint}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 18} -- CRAFT_ARMOR -> footballhat
clock = clock + 1.5; crl_task()
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 19} -- CRAFT_WEAPON -> spear
clock = clock + 1.5; crl_task()
inv_items, eq_hands = saved_inv, saved_hands
-- Chain AttackButton while attacking in melee range, AND verify PLAY_PANFLUTE (verb 16) interrupts non-busy attack (P0-2)!
player_attacking = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 20, target_id = "5001"}
clock = clock + 1.5
crl_task()
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 16}
clock = clock + 1.5
crl_task()
player_attacking = false

-- Verify CX-M7(e): with carried lantern full (1.0), verb 12 skips full ground lantern (6004 at 0.8u) and refuels half-empty lantern (6002 at 1.2u)!
it_lantern.replica.inventoryitem.classified.percentused.value = function() return 100 end
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 12}
clock = clock + 1.5
crl_task()
it_lantern.replica.inventoryitem.classified.percentused.value = function() return 50 end

-- 2) Test manual takeover revokes combat_rl cleanly!
input_obj:OnControl(G.CONTROL_MOVE_UP, true)
exchange_tick()
local revoked_snap = last_exchange_obs.observation.combat_rl

-- 3) Re-arm backend="rl" with ambush_armed=true (active=false); first verify ordinary monkey alone NEVER triggers ambush!
spider_dead = true
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = false, backend = "rl", ambush_armed = true,
        url = "http://127.0.0.1:8769/act", hz = 10,
    },
}), true, 200)
clock = clock + 0.5
watchdog_tick()
exchange_tick()
local normal_monkey_ambush = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
assert(normal_monkey_ambush == false, "Ordinary monkey must NEVER trigger combat_rl ambush!")

-- Verify mob_policy="safe" on spider suppresses ambush trigger!
spider_dead = false
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "safe-1", intent = "run", mob_policy = {prefabs = {spider = "safe"}}},
}), true, 200)
clock = clock + 0.5
watchdog_tick()
exchange_tick()
local safe_policy_ambush = last_exchange_obs.observation.combat_rl.active
assert(safe_policy_ambush == false, "combat_v2: mob_policy=safe must suppress ambush trigger!")
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Now clear mob_policy -> watchdog detects attacking spider targeting Wilson -> ambush triggers -> spider kill -> holds for slurper & urgent loot -> picks up loot -> handoff receipt!
clock = clock + 0.5
watchdog_tick()
exchange_tick()
assert(not last_exchange_obs.observation.observation_failed, "observe() failed: " .. tostring(last_exchange_obs.observation.last_error))
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
local ambush_snap = last_exchange_obs.observation.combat_rl
assert(ambush_snap.active == true and ambush_snap.ambush_triggered == true and ambush_snap.mode == "defend_only",
    "Expected ambush trigger to engage defend_only locally")

-- Simulate taking 20 damage and killing the spider while slurper is STILL latched on head (CX-M3):
-- NEITHER local clearance NOR a pipelined server resp.handoff_ready="threats_cleared" may declare cleared while head_slurper == true!
player_hp = 100
crl_task()
spider_dead = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "threats_cleared", handoff_outcome = "cleared", move = 0, verb = 0}
clock = clock + 0.2
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local slurper_held_active = last_exchange_obs.observation.combat_rl.active
assert(slurper_held_active == true, "CX-M3: combat_rl must NOT hand off cleared (locally or via pipelined resp.handoff_ready) while head_slurper is latched!")
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Detach slurper -> combat_v2 MUST STILL HOLD while reachable dropped_gear (6001) & urgent meat (6005) sit on ground!
eq_head = nil
clock = clock + 0.1
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local loot_held_active = last_exchange_obs.observation.combat_rl.active
assert(loot_held_active == true, "combat_v2: crl_check_handoff must hold while reachable dropped_gear / urgent meat remains on ground!")
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Pick up urgent meat (verb 37 -> 6005) and remove ground hat -> handoff completes with loot_collected populated!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 37, loot_target_id = "6005"}
clock = clock + 0.1
crl_task()
ground_meat_valid = false
ground_hat_valid = false
next_mock_guid = next_mock_guid + 1
inv_items[#inv_items + 1] = make_item(next_mock_guid, "meat", 1.0)
clock = clock + 0.1
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local handoff_snap = last_exchange_obs.observation.combat_rl
ground_meat_valid = true
ground_hat_valid = true

-- 4) Test server handoff_ready without explicit handoff_outcome maps player_dead -> death/failed,
--    time_budget_expired -> timeout/failed, and start_for_job honors mode + multi-target target_ids!
spider_dead = false
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-dead-1", intent = "run"},
    command = {
        id = "job-dead-1", owner_id = "job-dead-1", verb = "attack",
        args = {target_id = "5001", backend = "rl", mode = "clear_hostiles", target_ids = {"5001", "5002"}, port = 8769, hz = 10},
    },
}), true, 200)
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "player_dead", move = 0, verb = 0}
clock = clock + 0.5
crl_task()
local dead_job_frame = sent_frames[#sent_frames]
exchange_tick()
local dead_job_results = last_exchange_obs.results
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Also verify time_budget_expired (without handoff_outcome) -> timeout/failed!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-to-1", intent = "run"},
    command = {
        id = "job-to-1", owner_id = "job-to-1", verb = "attack",
        args = {target_id = "5001", backend = "rl", port = 8769, hz = 10},
    },
}), true, 200)
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "time_budget_expired", move = 0, verb = 0}
clock = clock + 0.5
crl_task()
exchange_tick()
local timeout_job_results = last_exchange_obs.results
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- 5) Test combat_v2: targets_lost (target entity vanishes without observed death), max_hits_abort, and control.intent="disengage"!
ground_hat_valid = false
ground_meat_valid = false
local orig_spider = ents_by_guid[5001]
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "none", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "v2-lost",
    },
}), true, 200)
-- Target despawns without dying (removed from world_ents & Ents)
ents_by_guid[5001] = nil
local saved_spider = table.remove(world_ents, 2)
clock = clock + 0.2
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local lost_snap = last_exchange_obs.observation.combat_rl
ents_by_guid[5001] = orig_spider
table.insert(world_ents, 2, saved_spider)
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Test max_hits_abort = 2!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "none", max_hits_abort = 2, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "v2-abort",
    },
}), true, 200)
crl_task()
player_hp = 90 -- hit 1
clock = clock + 0.1
crl_task()
player_hp = 80 -- hit 2 -> MUST abort with outcome="aborted", handoff_reason="max_hits_abort"!
clock = clock + 0.1
crl_task()
exchange_tick()
local abort_snap = last_exchange_obs.observation.combat_rl
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Test control.intent = "disengage" switches active combat_rl into evade_and_escape!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "run"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "urgent_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "v2-disengage",
    },
}), true, 200)
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "disengage"},
}), true, 200)
exchange_tick()
local disengage_snap = last_exchange_obs.observation.combat_rl

TEST_RESULT = jsonenv.encode_compliant({
    first_frame = sent_frames[1],
    rpcs = sent_rpcs,
    revoked = revoked_snap,
    ambush = ambush_snap,
    handoff = handoff_snap,
    dead_job_frame = dead_job_frame,
    dead_job_results = dead_job_results,
    timeout_job_results = timeout_job_results,
    lost_snap = lost_snap,
    abort_snap = abort_snap,
    disengage_snap = disengage_snap,
})
`;

  const out = runLuaSandbox(jsonSource, luaScript);
  assert.equal(out.first_frame.schema_version, 'combat_v2');
  assert.equal(out.first_frame.p.head_slurper, true);
  assert.equal(out.first_frame.p.head_pct, 0, 'head_pct must emit 0 when slurper is latched on head');
  assert.equal(out.first_frame.p.wearing_backpack, true);
  assert.equal(out.first_frame.p.body_pct, 0, 'body_pct must emit 0 when backpack is worn');
  assert.equal(out.first_frame.p.carrying_meat, true);
  const rpcs = out.rpcs;
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'UNEQUIP' && r.item === 'slurper'), 'DETACH_HEAD (v5) must send instant UNEQUIP on slurper');
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EQUIP' && r.item === 'armorwood'), 'EQUIP_BEST_BODY_ARMOR (v4) must equip log suit');
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EQUIP' && r.item === 'hambat'), 'EQUIP_BEST_WEAPON (v1) must equip hambat');
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EQUIP' && r.item === 'cane'), 'EQUIP_SPEED_ITEM (v2) must equip cane');
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EAT' && r.item === 'trailmix'), 'EAT_HEAL_QUICK (v14) must pick trailmix and NEVER blue_cap_cooked');
  assert.ok(!rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EAT' && r.item === 'blue_cap_cooked'), 'blue_cap_cooked must NEVER be eaten as HP heal');
  assert.ok(rpcs.some(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EAT' && r.item === 'perogies'), 'EAT_HEAL_MEAT (v15) must eat perogies');
  assert.ok(rpcs.filter(r => r.rpc === 'UseItemFromInvTile' && r.action === 'PLAY' && r.item === 'panflute').length >= 2, 'PLAY_PANFLUTE (v16) must play panflute both idle and mid-attack (P0-2)');
  assert.ok(rpcs.some(r => r.rpc === 'MakeRecipeFromMenu' && r.recipe === 'torch'), 'CRAFT_TORCH (v17) must build torch');
  assert.ok(rpcs.some(r => r.rpc === 'MakeRecipeFromMenu' && r.recipe === 'footballhat'), 'CRAFT_ARMOR (v18) must prioritize footballhat');
  assert.ok(rpcs.some(r => r.rpc === 'MakeRecipeFromMenu' && r.recipe === 'spear'), 'CRAFT_WEAPON (v19) must build spear');
  assert.ok(rpcs.some(r => r.rpc === 'ControllerUseItemOnItemFromInvTile' && r.action === 'ADDFUEL' && r.target === 'lantern'), 'REFUEL_LANTERN (v12) must refuel carried lantern');
  assert.ok(rpcs.some(r => r.rpc === 'ControllerUseItemOnSceneFromInvTile' && r.action === 'ADDFUEL' && r.target === 'lantern' && r.target_guid === 6002), 'CX-M7: REFUEL_LANTERN (v12) must skip full nearer ground lantern (6004) and refuel half-empty ground lantern (6002)');
  assert.ok(rpcs.some(r => r.rpc === 'DropItemFromInvTile' && r.item === 'lantern'), 'DROP_LANTERN (v8) must drop lantern');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'lantern'), 'PICKUP_LANTERN (v9) must pickup lantern');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'torch'), 'PICKUP_TORCH (v11) must pickup torch');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'footballhat'), 'PICKUP_LOOT (v36) must pickup dropped footballhat');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'meat'), 'PICKUP_LOOT (v37) must pickup urgent meat');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'ATTACK' && r.target === 'spider' && r.controlmods === 0 && r.noforce === true), 'Hostile pointer ATTACK (v20) uses controlmods=0, noforce=true');
  assert.ok(rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'ATTACK' && r.target === 'beefalo' && r.controlmods === 2 && r.noforce === true), 'CX-M2: Neutral pointer ATTACK (v21) must use controlmods=2 AND noforce=true so Wilson approaches instead of swinging in place');
  assert.ok(!rpcs.some(r => r.target === 'monkey'), 'combat_rl must NEVER auto-attack an ordinary monkey bystander');
  assert.ok(out.dead_job_frame.combat_gen > out.first_frame.combat_gen, 'CX-M4: combat_gen must strictly increment across consecutive encounters');
  assert.ok(rpcs.some(r => r.rpc === 'AttackButton' && r.target === 'spider'), 'Mid-swing pointer ATTACK chains via AttackButton');

  // Manual takeover verification + confirmed crafts_performed in receipt (cancelled torch NOT credited!)
  assert.equal(out.revoked.active, false);
  assert.equal(out.revoked.revoked_activation_id, 'verbs-act');
  assert.equal(out.revoked.last_receipt.displaced_backpack_id, '207');
  assert.ok(out.revoked.last_receipt.crafts_performed.some(c => c.recipe === 'footballhat'), 'crafts_performed must record confirmed footballhat craft');
  assert.ok(out.revoked.last_receipt.crafts_performed.some(c => c.recipe === 'spear'), 'crafts_performed must record confirmed spear craft');
  assert.equal(out.revoked.last_receipt.crafts_performed.some(c => c.recipe === 'torch'), false, 'P1: cancelled/unconfirmed torch craft MUST NOT be credited in crafts_performed');

  // Ambush + loot hold + handoff receipt verification
  assert.equal(out.handoff.active, false);
  assert.equal(out.handoff.last_receipt.ambush_triggered, true);
  assert.equal(out.handoff.last_receipt.handoff_reason, 'threats_cleared');
  assert.equal(out.handoff.last_receipt.damage_taken, 20);
  assert.ok(out.handoff.last_receipt.kills_observed.some(k => k.target_id === '5001' && k.prefab === 'spider'));
  assert.ok(out.handoff.last_receipt.loot_collected.some(l => l.target_id === '6005' && l.prefab === 'meat'), 'combat_v2: loot_collected must record picked-up urgent meat');
  assert.ok(out.handoff.last_receipt.dropped_light.some(l => l.target_id === '6004' && l.prefab === 'lantern'));

  // targets_lost, max_hits_abort, and intent="disengage" verification
  assert.equal(out.lost_snap.active, false);
  assert.equal(out.lost_snap.last_receipt.outcome, 'targets_lost');
  assert.equal(out.lost_snap.last_receipt.handoff_reason, 'targets_lost');
  assert.equal(out.abort_snap.active, false);
  assert.equal(out.abort_snap.last_receipt.outcome, 'aborted');
  assert.equal(out.abort_snap.last_receipt.handoff_reason, 'max_hits_abort');
  assert.equal(out.abort_snap.last_receipt.hits_taken, 2);
  assert.equal(out.disengage_snap.active, true);
  assert.equal(out.disengage_snap.mode, 'evade_and_escape', 'combat_v2: control.intent=disengage must switch active combat_rl into evade_and_escape');

  // start_for_job mode + multi-target forwarding & fatal/timeout handoff_reason -> failed mapping!
  assert.equal(out.dead_job_frame.goal.mode, 'clear_hostiles');
  assert.deepEqual(out.dead_job_frame.goal.target_ids, ['5001', '5002']);
  const deadRes = out.dead_job_results.find(r => r.id === 'job-dead-1');
  assert.equal(deadRes.status, 'failed', 'player_dead handoff_reason must finish RL attack job as failed');
  assert.equal(deadRes.result.outcome, 'death');
  const toRes = out.timeout_job_results.find(r => r.id === 'job-to-1');
  assert.equal(toRes.status, 'failed', 'time_budget_expired handoff_reason must finish RL attack job as failed');
  assert.equal(toRes.result.outcome, 'timeout');
});

test('MCP dst_combat_mode, dst_attack routing, bridge deadline pause, and post-handoff survival recovery', async () => {
  let now = 10_000;
  const bridge = new GameBridge({ clock: () => now });
  const server = createMcp(bridge);
  const client = new Client({ name: 'test-combat-rl', version: '1.0.0' });
  const [a, b] = InMemoryTransport.createLinkedPair();
  await server.connect(a);
  await client.connect(b);
  try {
    const livingObs = {
      lifecycle: 'in_game',
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150, percent: 1 }, hunger: { current: 120, percent: 0.8 }, sanity: { current: 180, percent: 0.9 }, controls_enabled: true, movement_prediction: false, in_light: true, busy: false, moving: false },
      world: { day: 1, phase: 'day', shard: 'surface', server_name: 'dev', seed: '1' },
      inventory: { counts: { axe: 1, armorwood: 1, twigs: 2, cutgrass: 2, torch: 1 }, items: [{ item_id: '10', prefab: 'axe', percent: 1 }, { item_id: '11', prefab: 'torch', percent: 1 }], equipped: { hands: { item_id: '10', prefab: 'axe', percent: 1 } }, free_slots: 10 },
      mobs: [
        { target_id: '701', prefab: 'spider', x: 5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true },
        { target_id: '999', prefab: 'minotaur', x: 10, z: 0, distance: 10, attackable: true, hostile: true },
      ],
      threats: [{ target_id: '701', prefab: 'spider', x: 5, z: 0, distance: 5, attackable: true, hostile: true, targeting_player: true }],
      targets: [],
      structures: [],
      lights: [],
      exploration_points: [{ x: -10, z: 0, passable: true }],
      recipes: {},
    };
    bridge.exchange({ session: 's1', seq: 1, lifecycle: 'in_game', observation: livingObs, results: [] });

    // Rejects engage_target without target_ids and rejects minotaur!
    assert.equal((await client.callTool({ name: 'dst_combat_mode', arguments: { active: true, mode: 'engage_target' } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_combat_mode', arguments: { active: true, mode: 'engage_target', target_ids: ['999'] } })).isError, true);
    assert.equal((await client.callTool({ name: 'dst_attack', arguments: { target_id: '999', backend: 'rl' } })).isError, true);

    // Arms evade_and_escape cleanly with flee_bearing normalization!
    const evade = await client.callTool({ name: 'dst_combat_mode', arguments: { active: true, mode: 'evade_and_escape', flee_bearing: 90, port: 8769, hz: 10, expected_session: 's1' } });
    assert.equal(evade.isError, undefined);
    assert.equal(evade.structuredContent.active, true);
    assert.equal(evade.structuredContent.backend, 'lua');
    assert.equal(evade.structuredContent.has_flee_bearing, true);
    assert.ok(Math.abs(evade.structuredContent.flee_dz - 1) < 1e-6);

    const ex1 = bridge.exchange({ session: 's1', seq: 2, lifecycle: 'in_game', observation: livingObs, results: [] });
    assert.equal(ex1.combat_mode.active, true);
    assert.equal(ex1.combat_mode.mode, 'evade_and_escape');

    // Disarm active while keeping backend="rl" + ambush_armed=true for task execution.
    await client.callTool({ name: 'dst_combat_mode', arguments: { active: false, combat_backend: 'rl', ambush_armed: true } });

    // Start a gather task with a 30s deadline, then pause deadline across a 10s combat_rl encounter + ingest handoff receipt!
    const startedTask = await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'gather', product: 'twigs', count: 10 }, timeout_seconds: 30, combat_backend: 'rl' } });
    assert.equal(startedTask.isError, undefined);
    const initialDeadline = bridge.tasks.active.deadline;

    now += 8_000;
    bridge.exchange({
      session: 's1', seq: 3, lifecycle: 'in_game',
      observation: { ...livingObs, combat_rl: { active: true, mode: 'defend_only', ambush_triggered: true, encounter: { active: true } } },
      results: [],
    });
    assert.equal(bridge.tasks.active.deadline, initialDeadline + 8_000, 'Task deadline must pause during active combat_rl encounter');

    // Deliver handoff receipt with dropped helmet, lantern, and displaced backpack -> survival planner immediately recovers dropped gear!
    now += 2_000;
    const clearObs = {
      ...livingObs,
      mobs: [], threats: [],
      targets: [
        { target_id: '801', prefab: 'footballhat', product: 'footballhat', action: 'PICKUP', x: 1, z: 0, distance: 1, approach: { reachable: true } },
        { target_id: '802', prefab: 'backpack', product: 'backpack', action: 'PICKUP', x: 1, z: 1, distance: 1.4, approach: { reachable: true } },
      ],
      combat_rl: {
        active: false,
        encounter: { active: false },
        last_receipt: {
          receipt_seq: 1, outcome: 'cleared', handoff_reason: 'threats_cleared',
          kills_observed: [{ target_id: '701', prefab: 'spider' }],
          damage_taken: 10,
          displaced_backpack_id: '802',
          ground_lantern_id: '803',
          dropped_gear: [{ target_id: '801', prefab: 'footballhat', x: 1, z: 0 }],
        },
      },
    };
    bridge.exchange({ session: 's1', seq: 4, lifecycle: 'in_game', observation: clearObs, results: [] });
    assert.equal(bridge.lastCombatRlReceipt.receipt_seq, 1);
    assert.equal(bridge.tasks.active.memory.parked_backpack.target_id, '802');
    assert.ok(bridge.tasks.active.memory.placed_lights.some(l => l.target_id === '803'));
    assert.equal(bridge.active.verb, 'harvest', 'Planner must immediately recover dropped gear after combat_rl handoff');
    assert.equal(bridge.active.args.target_id, '801');

    // Survival planner RL routing check for newly covered cave mob (bunnyman):
    assert.ok(rlManageableMobs.has('bunnyman') && !rlManageableMobs.has('minotaur'));
    const bunnyObs = {
      ...clearObs,
      threats: [{ target_id: '901', prefab: 'bunnyman', x: 4, z: 0, distance: 4, attackable: true, hostile: true, targeting_player: true }],
      targets: [],
    };
    const mem = createSurvivalMemory(bunnyObs, { type: 'gather', product: 'twigs', count: 10 }, bridge.tasks.navigation, { combat_backend: 'rl' });
    const rlPlan = planSurvival(bunnyObs, { type: 'gather', product: 'twigs', count: 10 }, mem);
    assert.equal(rlPlan.command?.verb, 'attack');
    assert.equal(rlPlan.command?.args.backend, 'rl');
    assert.equal(rlPlan.combat_mode?.mode, 'defend_only');

    // Ordinary monkey must NOT be auto-attacked by RL survival planner, whereas nightmare monkey MUST be fought!
    const ordinaryMonkeyObs = {
      ...clearObs,
      threats: [{ target_id: '905', prefab: 'monkey', nightmare_corrupted: false, x: 4, z: 0, distance: 4, attackable: true, hostile: false, targeting_player: true }],
      targets: [],
    };
    const ordinaryMonkeyPlan = planSurvival(ordinaryMonkeyObs, { type: 'gather', product: 'twigs', count: 10 }, mem);
    assert.notEqual(ordinaryMonkeyPlan.command?.verb, 'attack', 'Ordinary monkey must never be auto-attacked by survival.mjs');
    const nightmareMonkeyObs = {
      ...clearObs,
      threats: [{ target_id: '906', prefab: 'monkey', nightmare_corrupted: true, x: 4, z: 0, distance: 4, attackable: true, hostile: true, targeting_player: true }],
      targets: [],
    };
    const nightmareMonkeyPlan = planSurvival(nightmareMonkeyObs, { type: 'gather', product: 'twigs', count: 10 }, mem);
    assert.equal(nightmareMonkeyPlan.command?.verb, 'attack');
    assert.equal(nightmareMonkeyPlan.command?.args.target_id, '906');
    assert.equal(nightmareMonkeyPlan.command?.args.backend, 'rl');

    // Verify tasks.mjs forwards multi-target clear_hostiles mode & target_ids onto attack command args!
    await client.callTool({ name: 'dst_stop', arguments: {} });
    const stopId = bridge.active.id;
    const multiBunnyObs = {
      ...clearObs,
      threats: [
        { target_id: '901', prefab: 'bunnyman', x: 4, z: 0, distance: 4, attackable: true, hostile: true, targeting_player: true },
        { target_id: '902', prefab: 'spider', x: 5, z: 1, distance: 5.1, attackable: true, hostile: true, targeting_player: true },
      ],
      mobs: [
        { target_id: '901', prefab: 'bunnyman', x: 4, z: 0, distance: 4, attackable: true, hostile: true, targeting_player: true },
        { target_id: '902', prefab: 'spider', x: 5, z: 1, distance: 5.1, attackable: true, hostile: true, targeting_player: true },
      ],
      targets: [],
    };
    bridge.exchange({
      session: 's1', seq: 5, lifecycle: 'in_game', observation: multiBunnyObs,
      results: [{ id: stopId, status: 'succeeded', result: { stopped: true } }],
    });
    await client.callTool({ name: 'dst_task_start', arguments: { goal: { type: 'gather', product: 'twigs', count: 10 }, timeout_seconds: 30, combat_backend: 'rl' } });
    const ex6 = bridge.exchange({ session: 's1', seq: 6, lifecycle: 'in_game', observation: multiBunnyObs, results: [] });
    assert.equal(bridge.active.verb, 'attack');
    assert.equal(bridge.active.args.backend, 'rl');
    assert.equal(bridge.active.args.mode, 'clear_hostiles');
    assert.deepEqual(bridge.active.args.target_ids, ['901', '902']);
    assert.equal(ex6.command.args.mode, 'clear_hostiles');
    assert.deepEqual(ex6.command.args.target_ids, ['901', '902']);

    // dst_stop disarms combat_rl cleanly.
    await client.callTool({ name: 'dst_stop', arguments: {} });
    assert.equal(bridge.combatMode.active, false);
    assert.equal(bridge.combatMode.ambush_armed, false);
  } finally {
    await client.close();
    await server.close();
  }
});

test('combat-trial supports all 22 new roster scenarios, selectable weapon/armor, and --backend rl execution', async () => {
  const newScenarios = [
    'spider_hider', 'spider_spitter', 'spider_dropper', 'cave_spiders',
    'bunnyman', 'bunnyman_pair', 'slurtle', 'worm', 'worm_wave',
    'monkey_nightmare', 'monkey_pack', 'hound', 'hound_wave', 'firehound', 'icehound',
    'slurper', 'bat', 'merm', 'frog', 'bee_group', 'werepig', 'evade_ruins',
  ];
  for (const name of newScenarios) {
    assert.ok(Object.hasOwn(scenarios, name), `Missing scenario: ${name}`);
    const req = {
      id: `spawn-${name}`, op: 'trial_spawn', run_id: 'r1', round_id: 'rd1',
      scenario: name, distance: 14, bearing: 90, weapon: 'hambat', armor: 'footballhat',
    };
    const q = validateOperation(req, { trial: true });
    assert.ok(q.prefabs.length >= 1);
    const luaCode = operationLua(req, { trial: true });
    assert.ok(luaCode.includes(name));
  }
  assert.equal(isEvadeScenario('evade_ruins'), true);

  // Selectable weapon/armor in verifyLoadout & scoreAttempt
  const hatObs = {
    lifecycle: 'in_game',
    player: { prefab: 'wilson', health: { current: 150 }, controls_enabled: true, movement_prediction: false },
    inventory: { equipped: { hands: { prefab: 'spear', percent: 0.9 }, head: { prefab: 'footballhat', percent: 0.85 } } },
    local_control: { encounter: { active: false } },
    combat_rl: { active: false },
  };
  const base = verifyLoadout(hatObs, null, { weapon: 'spear', armor: 'footballhat' });
  assert.equal(base.weapon, 'spear');
  assert.equal(base.armor_prefab, 'footballhat');

  // Target selection for werepig requires werepig=true tag!
  assert.equal(selectObservedTarget({ mobs: [{ target_id: '1', prefab: 'pigman', attackable: true, distance: 5 }] }, 'werepig'), null);
  assert.equal(selectObservedTarget({ mobs: [{ target_id: '2', prefab: 'pigman', werepig: true, attackable: true, distance: 5 }] }, 'werepig').target_id, '2');

  // Scoring evade_ruins escape win with footballhat (both pursuit_dropped and serve.py's escaped_pursuit) + server evade validation (P0-3)!
  const okEvadeServer = { pursuing: 0, pursuing_within_22: 0, nearest_awake: 18, projected_displacement: 20, electrocuted_or_frozen: false };
  const evadeScore = scoreAttempt({
    scenario: 'evade_ruins',
    server: { kills: 0, player_kills: 0, hits: 1, damage: 10, healing: 0, player_dead: false, evade: okEvadeServer },
    final: hatObs,
    actionResults: [],
    timedOut: false,
    armor: 'footballhat',
    rlReceipt: { outcome: 'escaped', handoff_reason: 'pursuit_dropped' },
  });
  assert.equal(evadeScore.outcome, 'low_damage_win');
  assert.equal(evadeScore.victory, true);
  assert.deepEqual(evadeScore.evade, okEvadeServer);
  const evadeScoreServe = scoreAttempt({
    scenario: 'evade_ruins',
    server: { kills: 0, player_kills: 0, hits: 0, damage: 0, healing: 0, player_dead: false, evade: { pursuing: 1, pursuing_within_22: 0, nearest_awake: 24, projected_displacement: 19.5, electrocuted_or_frozen: false } },
    final: hatObs,
    actionResults: [],
    timedOut: false,
    armor: 'footballhat',
    rlReceipt: { outcome: 'policy_handoff', handoff_reason: 'escaped_pursuit' },
  });
  assert.equal(evadeScoreServe.outcome, 'low_damage_win');
  assert.equal(evadeScoreServe.victory, true);
  for (const badEvade of [
    undefined,
    { pursuing: 0, nearest_awake: 20, projected_displacement: 22, electrocuted_or_frozen: false }, // P0-C: missing pursuing_within_22 must NOT pass via pursuing fallback!
    { pursuing: 2, pursuing_within_22: 2, nearest_awake: 15, projected_displacement: 10, electrocuted_or_frozen: false },
    { pursuing: 1, pursuing_within_22: 1, nearest_awake: 16, projected_displacement: 25, electrocuted_or_frozen: false }, // P0-C: displacement MUST NOT override active pursuit <= 22u!
    { pursuing: 0, pursuing_within_22: 0, nearest_awake: 11, projected_displacement: 22, electrocuted_or_frozen: false },
    { pursuing: 0, pursuing_within_22: 0, nearest_awake: 20, projected_displacement: 22, electrocuted_or_frozen: true },
  ]) {
    const rejected = scoreAttempt({
      scenario: 'evade_ruins',
      server: { kills: 0, player_kills: 0, hits: 0, damage: 0, healing: 0, player_dead: false, ...(badEvade ? { evade: badEvade } : {}) },
      final: hatObs,
      actionResults: [],
      timedOut: false,
      armor: 'footballhat',
      rlReceipt: { outcome: 'escaped', handoff_reason: 'pursuit_dropped' },
    });
    assert.equal(rejected.outcome, 'failed', `P0-3: evade_ruins must fail when server.evade=${JSON.stringify(badEvade)}`);
  }

  const mockPolicyHealth = async port => ({
    port, obs_schema_version: 'combat_v1', obs_schema_hash: '0x979c26400f3bd3f6',
    engine_fingerprint: '0x5cc4cb54e076bb13', ckpt_sha256: 'a'.repeat(64), deterministic: true,
  });

  // CombatTrial.attempt with backend="rl" arms dst_combat_mode on port 8769 and scores handoff receipt!
  const root = await mkdtemp(join(tmpdir(), 'dst-combat-rl-trial-'));
  try {
    const adapter = /local adapter_version = "([^"]+)"/.exec(readFileSync(join(project, 'mod/modmain.lua'), 'utf8'))[1];
    const baseObs = {
      lifecycle: 'in_game',
      adapter: { version: adapter },
      world: { day: 1, phase: 'day' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } } },
      local_control: { encounter: { active: false } },
      combat_rl: { active: false },
      mobs: [{ target_id: '42', prefab: 'hound', attackable: true, distance: 12 }],
    };
    const finalObs = {
      ...baseObs,
      mobs: [{ target_id: '42', prefab: 'hound', dead: true, distance: 4 }],
      combat_rl: {
        active: false,
        last_receipt: { activation_id: 'rl-act-1', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [{ target_id: '42', prefab: 'hound' }], damage_taken: 0 },
      },
    };
    const runtimeBuild = await computeRuntimeBuild();
    const obsQueue = [baseObs, baseObs, finalObs];
    const server = new EventEmitter();
    server.request = async ({ op }) => {
      if (op === 'trial_score') return { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, elapsed: 4.2 };
      return {};
    };
    const toolCalls = [];
    const client = {
      callTool: async ({ name, arguments: args }) => {
        toolCalls.push({ name, args });
        if (name === 'dst_observe') {
          const obs = obsQueue.shift() ?? finalObs;
          return { isError: false, structuredContent: { connected: true, session: 's1', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') {
          return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-act-1' : null, port: args.port ?? 8769 } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    const trial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'rl-run', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server, client, onProgress: () => {}, checkPolicyHealth: mockPolicyHealth,
    });
    const res = await trial.attempt('hound', 0, { backend: 'rl', policyPort: 8769 });
    assert.equal(res.outcome, 'low_damage_win');
    assert.equal(res.backend, 'rl');
    assert.equal(res.policy_port, 8769);
    assert.equal(res.policy_health.ckpt_sha256, 'a'.repeat(64));
    const armCall = toolCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === true);
    assert.ok(armCall, 'Expected dst_combat_mode activation call');
    assert.equal(armCall.args.port, 8769);
    assert.deepEqual(armCall.args.target_ids, ['42']);
    assert.equal(armCall.args.allow_heal, false);
    assert.equal(armCall.args.allow_craft, true);
    assert.equal(armCall.args.allow_panflute, true);
    assert.equal(armCall.args.preserve_backpack, false);
    assert.equal(armCall.args.ambush_armed, false);
    assert.equal(armCall.args.timeout_seconds, 180);
    const disarmCall = toolCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === false);
    assert.equal(disarmCall.args.expected_activation_id, 'rl-act-1');
    assert.equal(disarmCall.args.expected_session, 's1');
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('SCEN-01: combat-trial RL backend waits for all fixture mobs, arms engage_target on neutral pairs, and scores RL herd splits without legacy trace events', async () => {
  const root = await mkdtemp(join(tmpdir(), 'dst-scen01-rl-'));
  try {
    const adapter = /local adapter_version = "([^"]+)"/.exec(readFileSync(join(project, 'mod/modmain.lua'), 'utf8'))[1];
    const runtimeBuild = await computeRuntimeBuild();
    const base = {
      lifecycle: 'in_game',
      adapter: { version: adapter },
      world: { day: 1, phase: 'dusk' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } } },
      local_control: { encounter: { active: false } },
      combat_rl: { active: false },
    };

    // 1) beefalo_pair_dusk: Frame 1 has only 1 neutral beefalo -> MUST wait; Frame 2 has both -> arms engage_target with ['A','B']!
    //    After RL kills both without emitting legacy combat.lua trace events, scoreHerdSplit + scoreAttempt pass low_damage_win!
    const pairObsQueue = [
      { ...base, mobs: [] }, // baseline check before spawn
      { ...base, mobs: [{ target_id: 'A', prefab: 'beefalo', x: 10, z: 0, distance: 10, attackable: true, hostile: false }] }, // only 1 replicated so far -> MUST WAIT!
      { ...base, mobs: [
        { target_id: 'A', prefab: 'beefalo', x: 10, z: 0, distance: 10, attackable: true, hostile: false },
        { target_id: 'B', prefab: 'beefalo', x: 22, z: 0, distance: 22, attackable: true, hostile: false },
      ] },
      { ...base, world: { day: 1, phase: 'night' },
        mobs: [
          { target_id: 'A', prefab: 'beefalo', dead: true, distance: 4 },
          { target_id: 'B', prefab: 'beefalo', dead: true, distance: 6 },
        ],
        combat_rl: {
          active: false,
          last_receipt: {
            activation_id: 'rl-pair-1', outcome: 'cleared', handoff_reason: 'targets_eliminated',
            kills_observed: [{ target_id: 'A', prefab: 'beefalo' }, { target_id: 'B', prefab: 'beefalo' }],
            damage_taken: 0,
          },
        },
      },
    ];
    const pairServer = new EventEmitter();
    pairServer.request = async ({ op }) => op === 'trial_score'
      ? {
          kills: 2, player_kills: 2, hits: 1, damage: 10, healing: 0, player_dead: false, elapsed: 28.5,
          herd: {
            same_herd: true, both_chased: true, split_seen: true, hits_after_split: 10,
            group_hits: 0, group_hits_after_split: 0, first_split_hit_partner_distance: 33.4,
            first_both_phase: 'dusk', dusk_seen: true, night_seen: true, first_split_hit_phase: 'night',
          },
        }
      : {};
    const pairCalls = [];
    const pairClient = {
      callTool: async ({ name, arguments: args }) => {
        pairCalls.push({ name, args });
        if (name === 'dst_observe') {
          const obs = pairObsQueue.shift() ?? { ...base, world: { day: 1, phase: 'night' }, mobs: [] };
          return { isError: false, structuredContent: { connected: true, session: 's-pair', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') {
          return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-pair-1' : null, port: args.port ?? 8769 } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    const mockPolicyHealth = async port => ({
      port, obs_schema_version: 'combat_v1', obs_schema_hash: '0x979c26400f3bd3f6',
      engine_fingerprint: '0x5cc4cb54e076bb13', ckpt_sha256: 'b'.repeat(64), deterministic: true,
    });
    const pairTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'rl-pair', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: pairServer, client: pairClient, onProgress: () => {}, checkPolicyHealth: mockPolicyHealth,
    });
    const pairRes = await pairTrial.attempt('beefalo_pair_dusk', 0, { backend: 'rl', policyPort: 8769 });
    const pairArm = pairCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === true);
    assert.ok(pairArm, 'Expected dst_combat_mode activation once both beefalo replicated');
    assert.equal(pairArm.args.mode, 'engage_target', 'Neutral beefalo_pair MUST arm engage_target (not clear_hostiles)');
    assert.deepEqual(pairArm.args.target_ids, ['A', 'B'], 'Must wait until both beefalo replicate before arming');
    assert.equal(pairArm.args.timeout_seconds, 260, 'P1-F: beefalo_pair_dusk must pass 260s horizon');
    assert.equal(pairArm.args.allow_panflute, true, 'P1-D: allow_panflute must match scenarios.rs obs[68]=1.0');
    assert.equal(pairRes.outcome, 'low_damage_win', 'RL herd split must pass without legacy combat.lua trace events');
    assert.equal(pairRes.herd.complete, true);
    assert.equal(pairRes.herd.backend, 'rl');
    assert.equal(pairRes.herd.crossed_night, true);

    // Negative checks on RL herd scoring: reject group_hits > 0, partner distance <= 30u, and uncrossed night phase!
    const rlPairEv = { client_ids: ['A', 'B'], client_deaths: ['A', 'B'], events: [] };
    const rlFinal = { ...base, world: { day: 1, phase: 'night' } };
    const goodHerd = {
      same_herd: true, both_chased: true, split_seen: true, hits_after_split: 10,
      group_hits: 0, group_hits_after_split: 0, first_split_hit_partner_distance: 32,
      first_both_phase: 'dusk', dusk_seen: true, night_seen: true, first_split_hit_phase: 'night',
    };
    for (const bad of [{ group_hits: 1 }, { first_split_hit_partner_distance: 29.5 }, { first_split_hit_partner_distance: null }, { first_split_hit_phase: 'dusk' }, { split_seen: false }]) {
      const s = scoreAttempt({
        scenario: 'beefalo_pair_dusk', backend: 'rl', final: rlFinal, actionResults: [], timedOut: false,
        pair: rlPairEv, observedDeaths: [{ target_id: 'A', prefab: 'beefalo' }, { target_id: 'B', prefab: 'beefalo' }],
        server: { kills: 2, player_kills: 2, hits: 0, healing: 0, player_dead: false, herd: { ...goodHerd, ...bad } },
      });
      assert.equal(s.outcome, 'failed', `Expected RL herd scoring failure for ${JSON.stringify(bad)}`);
    }

    // 2) clockwork_trio: Frame 1 has only 2 hostile clockworks -> MUST wait for rook (+6u); Frame 2 has all 3 -> arms clear_hostiles with all 3 IDs!
    const cwObsQueue = [
      { ...base, world: { day: 1, phase: 'day' }, mobs: [] },
      { ...base, world: { day: 1, phase: 'day' }, mobs: [
        { target_id: 'c1', prefab: 'bishop', distance: 12, attackable: true, hostile: true },
        { target_id: 'c2', prefab: 'knight', distance: 13, attackable: true, hostile: true },
      ] },
      { ...base, world: { day: 1, phase: 'day' }, mobs: [
        { target_id: 'c1', prefab: 'bishop', distance: 12, attackable: true, hostile: true },
        { target_id: 'c2', prefab: 'knight', distance: 13, attackable: true, hostile: true },
        { target_id: 'c3', prefab: 'rook', distance: 18, attackable: true, hostile: true },
      ] },
      { ...base, world: { day: 1, phase: 'day' }, mobs: [],
        combat_rl: {
          active: false,
          last_receipt: {
            activation_id: 'rl-cw-1', outcome: 'cleared', handoff_reason: 'hostiles_cleared',
            kills_observed: [
              { target_id: 'c1', prefab: 'bishop' }, { target_id: 'c2', prefab: 'knight' }, { target_id: 'c3', prefab: 'rook' },
            ],
            damage_taken: 0,
          },
        },
      },
    ];
    const cwServer = new EventEmitter();
    cwServer.request = async ({ op }) => op === 'trial_score'
      ? { kills: 3, player_kills: 3, hits: 1, damage: 12, healing: 0, player_dead: false, clockwork: { rook_kills: 0, hits_on_wilson: {} } }
      : {};
    const cwCalls = [];
    const cwClient = {
      callTool: async ({ name, arguments: args }) => {
        cwCalls.push({ name, args });
        if (name === 'dst_observe') {
          const obs = cwObsQueue.shift() ?? { ...base, world: { day: 1, phase: 'day' }, mobs: [] };
          return { isError: false, structuredContent: { connected: true, session: 's-cw', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') {
          return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-cw-1' : null, port: args.port ?? 8769 } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    const cwTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'rl-cw', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: cwServer, client: cwClient, onProgress: () => {}, checkPolicyHealth: mockPolicyHealth,
    });
    const cwRes = await cwTrial.attempt('clockwork_trio', 0, { backend: 'rl', policyPort: 8769 });
    const cwArm = cwCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === true);
    assert.ok(cwArm, 'Expected dst_combat_mode activation once all 3 clockworks replicated');
    assert.equal(cwArm.args.mode, 'engage_target', 'Adapter 0.22.5 (#353): fixed-spawn clockwork_trio arms engage_target with explicit target_ids');
    assert.deepEqual(cwArm.args.target_ids, ['c1', 'c2', 'c3'], 'Adapter 0.22.5 (#353): clockwork_trio passes all 3 replicated clockwork GUIDs');
    assert.equal(cwArm.args.preserve_backpack, false);
    assert.equal(cwArm.args.allow_panflute, true);
    assert.equal(cwArm.args.allow_craft, true);
    assert.equal(cwArm.args.allow_heal, false);
    assert.equal(cwArm.args.timeout_seconds, 240);
    assert.equal(cwRes.outcome, 'low_damage_win');

    // 3) frankenpig_house with backend='rl': set combat_backend='rl' BEFORE dst_work -> hammer house -> equip spear -> arm dst_combat_mode engage_target -> low_damage_win!
    let housePhase = 0;
    let fpBackend = 'legacy';
    const fpBase = {
      ...base,
      world: { day: 1, phase: 'day' },
      inventory: {
        equipped: { hands: { prefab: 'hammer', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } },
        items: [{ prefab: 'spear', item_id: 'sp-1', percent: 1 }],
      },
      targets: [{ target_id: 'h-1', prefab: 'pighouse', action: 'HAMMER', approach: { reachable: true } }],
      mobs: [],
    };
    const fpServer = new EventEmitter();
    fpServer.request = async ({ op }) => op === 'trial_score'
      ? {
          kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false,
          house: { form: 'frankenpig', released: true, hammer_hits: 4, house_loot: { pigskin: 2 }, resident_loot: { pigskin: 1, monstermeat: 2 } },
        }
      : {};
    const fpCalls = [];
    const fpClient = {
      callTool: async ({ name, arguments: args }) => {
        fpCalls.push({ name, args });
        if (name === 'dst_observe') {
          let obs;
          if (housePhase === 0) obs = { ...base, world: { day: 1, phase: 'day' }, mobs: [], combat_rl: { active: false, backend: fpBackend } }; // baseline verifyLoadout (axe/armorwood)
          else if (housePhase === 1) obs = { ...fpBase, combat_rl: { active: false, backend: fpBackend } }; // hammer house
          else if (housePhase === 2) obs = { ...fpBase, targets: [], mobs: [{ target_id: 'fp-1', prefab: 'pigman', frankenpig: true, attackable: true, distance: 3 }], combat_rl: { active: false, backend: fpBackend } }; // equip spear
          else if (housePhase === 3) obs = {
            ...fpBase, targets: [],
            inventory: { ...fpBase.inventory, equipped: { hands: { prefab: 'spear', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } } },
            mobs: [{ target_id: 'fp-1', prefab: 'pigman', frankenpig: true, attackable: true, distance: 3 }],
            combat_rl: { active: false, backend: fpBackend },
          }; // arm combat_rl
          else obs = {
            ...fpBase, targets: [],
            inventory: { ...fpBase.inventory, equipped: { hands: { prefab: 'spear', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } } },
            mobs: [{ target_id: 'fp-1', prefab: 'pigman', frankenpig: true, dead: true, distance: 3 }],
            combat_rl: {
              active: false, backend: fpBackend,
              last_receipt: {
                activation_id: 'rl-fp-1', outcome: 'cleared', handoff_reason: 'targets_eliminated',
                kills_observed: [{ target_id: 'fp-1', prefab: 'pigman', frankenpig: true }], damage_taken: 0,
              },
            },
          };
          if (housePhase === 0) housePhase = 1;
          return { isError: false, structuredContent: { connected: true, session: 's-fp', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_work') return { isError: false, structuredContent: { id: 'act-hammer', owner_id: 'act-hammer' } };
        if (name === 'dst_equip') return { isError: false, structuredContent: { id: 'act-spear', owner_id: 'act-spear' } };
        if (name === 'dst_action_status') {
          if (args.id === 'act-hammer') {
            housePhase = 2;
            return { isError: false, structuredContent: { action: { id: 'act-hammer', status: 'succeeded', result: { action: 'HAMMER', depleted: true } } } };
          }
          housePhase = 3;
          return { isError: false, structuredContent: { action: { id: 'act-spear', status: 'succeeded', result: { equipped: 'hands' } } } };
        }
        if (name === 'dst_combat_mode') {
          if (args.combat_backend) fpBackend = args.combat_backend;
          if (args.active) housePhase = 4;
          return { isError: false, structuredContent: { active: args.active, backend: fpBackend, activation_id: args.active ? 'rl-fp-1' : null, port: args.port ?? 8769 } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    const fpTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'rl-fp', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: fpServer, client: fpClient, onProgress: () => {}, checkPolicyHealth: mockPolicyHealth,
    });
    const fpRes = await fpTrial.attempt('frankenpig_house', 0, { backend: 'rl', policyPort: 8769 });
    const fpPreBackendIdx = fpCalls.findIndex(c => c.name === 'dst_combat_mode' && c.args.active === false && c.args.combat_backend === 'rl');
    const fpWorkIdx = fpCalls.findIndex(c => c.name === 'dst_work' && c.args.target_id === 'h-1');
    assert.ok(fpPreBackendIdx >= 0 && fpWorkIdx > fpPreBackendIdx, '0.20.4: frankenpig_house RL must switch combat_backend="rl" BEFORE hammering so legacy combat.lua cannot hijack');
    const fpArm = fpCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === true);
    assert.ok(fpCalls.some(c => c.name === 'dst_work' && c.args.target_id === 'h-1'), 'frankenpig_house RL must hammer the house first');
    assert.ok(fpCalls.some(c => c.name === 'dst_equip' && c.args.item_id === 'sp-1'), 'frankenpig_house RL must equip spear before combat');
    assert.ok(fpArm, 'frankenpig_house RL must arm dst_combat_mode on released frankenpig');
    assert.equal(fpArm.args.mode, 'engage_target');
    assert.deepEqual(fpArm.args.target_ids, ['fp-1']);
    assert.equal(fpArm.args.preserve_backpack, false);
    assert.equal(fpArm.args.allow_panflute, true);
    assert.equal(fpArm.args.timeout_seconds, 180);
    assert.equal(fpRes.outcome, 'low_damage_win');

    // 4) 0.20.4: bunnyman_pair (hostile=false even with targeting_player=true) and daytime spiders MUST arm engage_target with explicit target_ids!
    for (const [scen, mobs] of [
      ['bunnyman_pair', [
        { target_id: 'b1', prefab: 'bunnyman', distance: 12, attackable: true, hostile: false, targeting_player: true },
        { target_id: 'b2', prefab: 'bunnyman', distance: 14, attackable: true, hostile: false, targeting_player: true },
      ]],
      ['spiders', [
        { target_id: 's1', prefab: 'spider', distance: 12, attackable: true, hostile: true, targeting_player: true },
        { target_id: 's2', prefab: 'spider', distance: 13, attackable: true, hostile: true, targeting_player: true },
        { target_id: 's3', prefab: 'spider', distance: 14, attackable: true, hostile: true, targeting_player: true },
      ]],
    ]) {
      const mCalls = [];
      let step = 0;
      const mServer = new EventEmitter();
      mServer.request = async ({ op }) => op === 'trial_score'
        ? { kills: mobs.length, player_kills: mobs.length, hits: 0, damage: 0, healing: 0, player_dead: false }
        : {};
      const mClient = {
        callTool: async ({ name, arguments: args }) => {
          mCalls.push({ name, args });
          if (name === 'dst_observe') {
            step += 1;
            const obs = step === 1 ? base
              : step === 2 ? { ...base, mobs }
              : {
                  ...base,
                  mobs: mobs.map(m => ({ ...m, dead: true })),
                  combat_rl: {
                    active: false,
                    last_receipt: {
                      activation_id: `rl-${scen}`, outcome: 'cleared', handoff_reason: 'targets_eliminated',
                      kills_observed: mobs.map(m => ({ target_id: m.target_id, prefab: m.prefab })), damage_taken: 0,
                    },
                  },
                };
            return { isError: false, structuredContent: { connected: true, session: `s-${scen}`, lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
          }
          if (name === 'dst_combat_mode') {
            return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? `rl-${scen}` : null, port: args.port ?? 8769 } };
          }
          return { isError: false, structuredContent: {} };
        },
      };
      const mTrial = new CombatTrial({
        manifest: { storage_root: root, run_id: `rl-${scen}`, baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
        server: mServer, client: mClient, onProgress: () => {}, checkPolicyHealth: mockPolicyHealth,
      });
      const mRes = await mTrial.attempt(scen, 0, { backend: 'rl', policyPort: 8769 });
      const mArm = mCalls.find(c => c.name === 'dst_combat_mode' && c.args.active === true);
      assert.equal(mArm?.args?.mode, 'engage_target', `0.20.4: ${scen} must arm engage_target instead of premature clear_hostiles`);
      assert.deepEqual(mArm?.args?.target_ids, mobs.map(m => m.target_id));
      assert.equal(mRes.outcome, 'low_damage_win');
    }

    // 5) 0.20.4: trial_place_arena excludes beehive/wasphive/bee/killerbee/pond/frog/spiderden/hive within 86u!
    const arenaLua = operationLua({ id: 'op-arena-1', op: 'trial_place_arena', run_id: 'arena-check' }, { trial: true });
    for (const token of ['"beehive"', '"wasphive"', '"bee"', '"killerbee"', '"pond"', '"frog"', '"spiderden"', 'HasTag("hive")']) {
      assert.ok(arenaLua.includes(token), `0.20.4: trial_place_arena must exclude ${token} within 86u`);
    }
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('REV-6 Lua regressions: P0-1 hazard veto, P0-3 evade_and_escape, P1-8 gear/torch priority & RTT neutral-step protection', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const luaScript = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 200.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local sent_rpcs = {}
local next_resp_queue = {}
local hold_act_cbs = false
local held_cbs = {}
local function noop() end

local player_electrocuted = false
local player_moving = false
local player_attacking = false
local player_x = 0.0
local spider_dead = false
local spider_x = 12.0
local fire_active = true
local hat_valid = true

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function(_, tg)
        if tg == "electrocute" then return player_electrocuted end
        if tg == "moving" then return player_moving end
        if tg == "attack" then return player_attacking end
        return false
    end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, other) local ox, _, oz = other.Transform:GetWorldPosition(); local dx = ox - player_x; return dx*dx + oz*oz end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 0 end, GetMaxMoisture = function() return 100 end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 1.0 end},
    Transform = {GetWorldPosition = function() return player_x, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function(_, n) return player_electrocuted and n == "shock" end, GetCurrentAnimationFrame = function() return 1 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end,
            IsEnabled = function() return true end,
            ismastersim = false,
            ClearActionHold = noop,
            RemoteStopAllControls = noop,
            RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
        skilltreeupdater = {IsActivated = function() return false end, GetActivatedSkills = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 100 end, Max = function() return 150 end, GetPercent = function() return 0.67 end},
        sanity = {GetCurrent = function() return 150 end, Max = function() return 200 end, GetPercent = function() return 0.75 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end},
    },
}

local spider_ent = {
    GUID = 5001, prefab = "spider",
    IsValid = function() return true end, GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) if tg == "isdead" then return spider_dead end return tg == "hostile" or tg == "monster" end,
    Transform = {GetWorldPosition = function() return spider_x, 0, 0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local houndfire_ent = {
    GUID = 5010, prefab = "houndfire",
    IsValid = function() return fire_active end, GetDisplayName = function() return "Fire" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "FX" or tg == "fire" end,
    Transform = {GetWorldPosition = function() return 1.8, 0, 0 end, GetRotation = function() return 0 end},
    Light = {IsEnabled = function() return true end, GetRadius = function() return 3.0 end, GetCalculatedRadius = function() return 3.0 end},
}
local close_twig = {
    GUID = 6101, prefab = "twigs",
    IsValid = function() return true end, GetDisplayName = function() return "Twigs" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "_inventoryitem" end,
    Transform = {GetWorldPosition = function() return 0.5, 0, 0 end},
}
local ground_hat = {
    GUID = 6102, prefab = "footballhat",
    IsValid = function() return hat_valid end, GetDisplayName = function() return "Football Helmet" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "_inventoryitem" end,
    Transform = {GetWorldPosition = function() return 2.0, 0, 0 end},
}
local flying_torch = {
    GUID = 6103, prefab = "torch",
    IsValid = function() return true end, GetDisplayName = function() return "Flying Torch" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "activeprojectile" or tg == "fire" end,
    Transform = {GetWorldPosition = function() return 0.6, 0, 0 end},
}
local landed_torch = {
    GUID = 6104, prefab = "torch",
    IsValid = function() return true end, GetDisplayName = function() return "Landed Torch" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "fire" end,
    Transform = {GetWorldPosition = function() return 2.1, 0, 0 end},
}
local world_ents = {player_ent, spider_ent, houndfire_ent, close_twig, ground_hat, flying_torch, landed_torch}
local ents_by_guid = {}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local rpc_names = {[1]="DirectWalking",[2]="StopWalking",[3]="LeftClick",[4]="RightClick",[5]="AttackButton",[9]="StopControl"}
local action_names = {[1]="WALKTO",[2]="ATTACK",[5]="PICKUP"}

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(name)
        if name == "screens/redux/scrapbookdata" then return {} end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end, walltime = function() return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end,
    BufferedAction = function(d,t,a,i,p) return {doer=d,target=t,action=a,invobject=i,pos=p} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"},
    CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},PICKUP={code=5}},
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheWorld = {HasTag = function() return false end, state = {cycles = 1, time = 0.2, phase = "day", season = "autumn"}, Map = {IsPassableAtPoint = function() return true end}},
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                if e:IsValid() then
                    local ex, _, ez = e.Transform:GetWorldPosition()
                    if (ex-cx)^2 + (ez-cz)^2 <= r*r then out[#out+1] = e end
                end
            end
            return out
        end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then
                if hold_act_cbs then
                    held_cbs[#held_cbs + 1] = cb
                else
                    local r = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                    cb(jsonenv.encode_compliant(r), true, 200)
                end
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2, a3, a4)
        local rec = {rpc = rpc_names[code] or tostring(code)}
        if rec.rpc == "LeftClick" then rec.action = action_names[a1] or a1; rec.target = a4 and a4.prefab or nil; rec.target_guid = a4 and a4.GUID or nil
        elseif rec.rpc == "DirectWalking" then rec.dx, rec.dz = a1, a2 end
        sent_rpcs[#sent_rpcs + 1] = rec
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = function(_, fn) combat_update_fn = fn end, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local handle = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 and last_exchange_obs ~= nil then crl_task = fn end
            return handle
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path) local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE; assert(load(src, "@" .. path, "t", modenv))() end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- 1) Arm clear_hostiles: verify P1-8 gear priority (footballhat over closer twigs), torch activeprojectile skip, and RTT neutral-step protection!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "rev6-1"},
}), true, 200)

-- Verb 36 (PICKUP_LOOT slot 0): loot[1] sorts footballhat (tier 0, 6102 at 2.0u) ahead of closer twigs (tier 3, 6101 at 0.5u)!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 36}
crl_task()
-- Neutral (move=0, verb=0) 0.1s later MUST NOT cancel in-flight PICKUP pursuit with StopWalking/WALKTO!
local rpcs_after_pickup = #sent_rpcs
clock = clock + 0.1
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
crl_task()
local rpcs_after_pickup_neutral = #sent_rpcs

-- Verb 11 (PICKUP_TORCH): MUST pick up landed_torch (6104 at 2.1u), NOT closer activeprojectile flying_torch (6103 at 0.6u)!
hat_valid = false
clock = clock + 0.5
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 11}
crl_task()

-- Verb 20 (ATTACK spider): neutral (move=0, verb=0) 0.1s later MUST NOT send StopControl/StopWalking/WALKTO;
-- P1-E: a progressing long approach (> 0.50s while moving and closing distance!) MUST stay alive until stall or explicit move=1!
clock = clock + 0.5
spider_x = 10.0
player_moving = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 20, target_id = "5001"}
crl_task()
local rpcs_after_atk = #sent_rpcs
clock = clock + 0.1
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
crl_task()
local rpcs_after_atk_neutral = #sent_rpcs
-- Progressing approach at +0.4s and +0.8s (> 0.50s initial deadline!) while closing 10u -> 8u -> 6u MUST NOT cancel!
clock = clock + 0.35
spider_x = 8.0
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
crl_task()
clock = clock + 0.35
spider_x = 6.0
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
crl_task()
local rpcs_after_long_approach = #sent_rpcs
-- Explicit move=1 MUST immediately cancel and DirectWalk!
clock = clock + 0.1
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}
crl_task()
local rpcs_after_explicit_move = #sent_rpcs
player_moving = false

-- P0-B: Non-fatal async handoff_ready MUST NOT bypass current-frame live threats or 0.4s continuous clear_since!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "hostiles_cleared", handoff_outcome = "cleared", move = 0, verb = 0}
clock = clock + 0.2
crl_task()
exchange_tick()
local active_async_with_live_mob = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- P0-D (Lua side): Scoped disarm_activation_id for a stale activation MUST NOT stop active "rev6-1" OR mutate backend/allow_*!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = false, backend = "legacy", allow_heal = false, disarm_activation_id = "stale-other-act"},
}), true, 200)
exchange_tick()
local snap_after_wrong_disarm = last_exchange_obs.observation.combat_rl
local active_after_wrong_disarm = snap_after_wrong_disarm.active
local backend_after_wrong_disarm = snap_after_wrong_disarm.backend
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- 2) P0-1 Hazard veto: kill spider while houndfire is at 1.8u (< 3.0u)! Neither local clearance nor pipelined resp.handoff_ready may clear!
spider_dead = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "hostiles_cleared", handoff_outcome = "cleared", move = 0, verb = 0}
clock = clock + 0.6
crl_task()
clock = clock + 0.6
crl_task()
exchange_tick()
local active_under_fire = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Extinguish houndfire -> P0-B: delayed async handoff_ready arriving +0.5s AFTER spider re-enters MUST NOT use stale cached frame!
fire_active = false
-- First clear tick sets clear_since = clock, while keeping async callback pending
local delayed_cb = nil
local orig_query = G.TheSim.QueryServer
G.TheSim.QueryServer = function(self, url, cb, method, body)
    if url:find(":8769/act") then delayed_cb = cb; return end
    return orig_query(self, url, cb, method, body)
end
clock = clock + 0.1
crl_task()
-- Now advance +0.5s (would satisfy 0.4s clear_since on stale cached frame!) AND respawn spider live at 8u BEFORE delayed callback fires!
clock = clock + 0.5
spider_dead = false
spider_x = 8.0
delayed_cb(jsonenv.encode_compliant({ok = true, active = false, handoff_ready = true, handoff_reason = "hostiles_cleared", handoff_outcome = "cleared", move = 0, verb = 0}), true, 200)
G.TheSim.QueryServer = orig_query
exchange_tick()
local active_after_stale_delayed_cb = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
-- Fresh tick sees live spider at 8u -> clears pending_async_handoff & resets clear_since!
crl_task()
-- Kill spider again -> first clear tick (+0.1s, elapsed=0 < 0.4s) MUST stay active; +0.5s completes cleanly!
spider_dead = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "hostiles_cleared", handoff_outcome = "cleared", move = 0, verb = 0}
clock = clock + 0.1
crl_task()
exchange_tick()
local active_async_before_04s = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
clock = clock + 0.5
crl_task()
exchange_tick()
local after_fire_snap = last_exchange_obs.observation.combat_rl
-- Live catch regression: a follow-up exchange reply carrying the SAME already-completed activation_id ("rev6-1") MUST NOT re-start combat_rl!
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "rev6-1"},
}), true, 200)
exchange_tick()
local active_after_completed_resync = last_exchange_obs.observation.combat_rl.active

-- 3) P0-3 Unified evade_and_escape: blocked while targeting <= 22u, while electrocuted, or < 1.0s active!
spider_dead = false
spider_x = 21.0
player_electrocuted = true
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "evade_and_escape", flee_dx = -1, flee_dz = 0, has_flee_bearing = true, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "rev6-evade"},
}), true, 200)
-- At 21u (<= 22u) AND electrocuted, even pipelined escaped_pursuit is vetoed!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "escaped_pursuit", handoff_outcome = "escaped", move = 0, verb = 0}
clock = clock + 0.5
crl_task()
-- Move spider to 25u (> 22u) while STILL electrocuted -> MUST STILL BE VETOED!
spider_x = 25.0
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = false, handoff_ready = true, handoff_reason = "escaped_pursuit", handoff_outcome = "escaped", move = 0, verb = 0}
clock = clock + 1.2
crl_task()
exchange_tick()
local active_while_elec = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Clear electrocution, but keep escaped_proj = 4.0 < 6.0 (flee_dx = -1) -> MUST STAY ACTIVE (P0-2 rev 7 parity)!
player_electrocuted = false
player_x = -4.0
clock = clock + 0.1
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local active_before_6u_proj = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- Reach escaped_proj = 6.5 >= 6.0 and hold >= 0.4s -> escapes cleanly!
player_x = -6.5
clock = clock + 0.1
crl_task()
clock = clock + 0.5
crl_task()
exchange_tick()
local after_evade_snap = last_exchange_obs.observation.combat_rl
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- P0-2 rev 7: clear_since MUST NOT pre-accumulate before active_s >= 1.0!
player_x = 0.0
spider_x = 40.0
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "evade_and_escape", flee_dx = -1, flee_dz = 0, has_flee_bearing = true, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "rev7-evade-mintime"},
}), true, 200)
player_x = -8.0 -- Already past 6u and no pursuer, at t = +0.5s (< 1.0s)!
clock = clock + 0.5
crl_task()
-- At t = +1.1s (only 0.1s after active_s >= 1.0): if clear_since pre-accumulated at 0.5s, this would falsely exit!
clock = clock + 0.6
crl_task()
exchange_tick()
local active_evade_at_11s = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
-- After +0.45s more (>= 0.4s continuous clearance AFTER active_s >= 1.0) -> escapes cleanly!
clock = clock + 0.45
crl_task()
exchange_tick()
local after_evade_mintime_snap = last_exchange_obs.observation.combat_rl
player_x = 0.0

-- 0.20.5: Raise inflight_count cap 2 -> 4 and guard resp.stale so stale replies do not advance last_applied!
spider_dead = false
spider_x = 12.0
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"}, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "v0205-inflight"},
}), true, 200)
hold_act_cbs = true
held_cbs = {}
for i = 1, 5 do
    clock = clock + 0.1
    crl_task()
end
local inflight_sent = #held_cbs
local rpcs_before_stale = #sent_rpcs
-- Deliver req #3 as stale=true FIRST, then req #2 with move=1 (dx=1, dz=0) -> req #2 MUST still execute!
held_cbs[3](jsonenv.encode_compliant({ok = true, active = false, stale = true, move = 0, verb = 0}), true, 200)
held_cbs[2](jsonenv.encode_compliant({ok = true, active = true, move = 1, move_dx = 1, move_dz = 0, verb = 0}), true, 200)
local rpcs_after_stale_then_valid = #sent_rpcs
-- Flush remaining held callbacks cleanly
held_cbs[1](jsonenv.encode_compliant({ok = true, active = true, move = 0, verb = 0}), true, 200)
held_cbs[4](jsonenv.encode_compliant({ok = true, active = true, move = 0, verb = 0}), true, 200)
hold_act_cbs = false

-- 0.20.4: Suppress legacy combat:update() whenever combat_rl.backend == "rl" even with active=false, ambush_armed=false!
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "work-1", intent = "run", keep_defense = true},
    combat_mode = {active = false, backend = "rl", ambush_armed = false, url = "http://127.0.0.1:8769/act", hz = 10},
}), true, 200)
spider_dead = false
spider_x = 1.5
clock = clock + 0.2
if combat_update_fn then combat_update_fn() end
exchange_tick()
local legacy_enc_while_rl_backend = last_exchange_obs.observation.local_control
    and last_exchange_obs.observation.local_control.encounter
    and last_exchange_obs.observation.local_control.encounter.active == true or false

TEST_RESULT = jsonenv.encode_compliant({
    rpcs = sent_rpcs,
    rpcs_after_pickup = rpcs_after_pickup,
    rpcs_after_pickup_neutral = rpcs_after_pickup_neutral,
    rpcs_after_atk = rpcs_after_atk,
    rpcs_after_atk_neutral = rpcs_after_atk_neutral,
    rpcs_after_long_approach = rpcs_after_long_approach,
    rpcs_after_explicit_move = rpcs_after_explicit_move,
    active_async_with_live_mob = active_async_with_live_mob,
    active_after_wrong_disarm = active_after_wrong_disarm,
    backend_after_wrong_disarm = backend_after_wrong_disarm,
    active_after_stale_delayed_cb = active_after_stale_delayed_cb,
    active_async_before_04s = active_async_before_04s,
    active_under_fire = active_under_fire,
    after_fire_snap = after_fire_snap,
    active_after_completed_resync = active_after_completed_resync,
    active_while_elec = active_while_elec,
    active_before_6u_proj = active_before_6u_proj,
    after_evade_snap = after_evade_snap,
    active_evade_at_11s = active_evade_at_11s,
    after_evade_mintime_snap = after_evade_mintime_snap,
    inflight_sent = inflight_sent,
    rpcs_before_stale = rpcs_before_stale,
    rpcs_after_stale_then_valid = rpcs_after_stale_then_valid,
    legacy_enc_while_rl_backend = legacy_enc_while_rl_backend,
})
`;

  const out = runLuaSandbox(jsonSource, luaScript);
  assert.ok(out.rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'footballhat' && r.target_guid === 6102),
    'P1-8: verb 9 must prioritize combat gear (footballhat) over closer unrelated twigs');
  assert.ok(!out.rpcs.some(r => r.target === 'twigs'), 'P1-8: verb 9 must never pick up unrelated twigs over combat gear');
  assert.equal(out.rpcs_after_pickup_neutral, out.rpcs_after_pickup,
    'P1-8: neutral (move=0, verb=0) step during RTT must NOT cancel in-flight PICKUP pursuit');
  assert.ok(out.rpcs.some(r => r.rpc === 'LeftClick' && r.action === 'PICKUP' && r.target === 'torch' && r.target_guid === 6104),
    'P1-8: verb 15 must pick up landed torch and skip activeprojectile torch');
  assert.ok(!out.rpcs.some(r => r.target_guid === 6103), 'P1-8: verb 15 must skip activeprojectile torch');
  assert.equal(out.rpcs_after_atk_neutral, out.rpcs_after_atk,
    'P1-8: neutral (move=0, verb=0) step during RTT must NOT cancel in-flight ATTACK approach');
  assert.equal(out.rpcs_after_long_approach, out.rpcs_after_atk,
    'P1-E: progressing neutral (0,0) attack approach beyond 0.50s must stay alive while closing distance');
  assert.ok(out.rpcs_after_explicit_move > out.rpcs_after_long_approach
    && out.rpcs.slice(out.rpcs_after_long_approach, out.rpcs_after_explicit_move).some(r => r.rpc === 'DirectWalking' && r.dx === 1),
    'Explicit move > 0 must immediately cancel attack pursuit and DirectWalk');
  assert.equal(out.active_async_with_live_mob, true, 'P0-B: async non-fatal handoff_ready must NOT bypass current-frame live mob');
  assert.equal(out.active_after_wrong_disarm, true, 'P0-D: scoped disarm_activation_id for another activation must NOT stop active combat_rl');
  assert.equal(out.backend_after_wrong_disarm, 'rl', 'P0-D: stale scoped disarm must NOT overwrite combat_rl.backend to legacy');
  assert.equal(out.active_after_stale_delayed_cb, true, 'P0-B: delayed async handoff_ready must NOT clear against cached last_frame after mob re-enters');
  assert.equal(out.active_async_before_04s, true, 'P0-B: async non-fatal handoff_ready must still require >= 0.4s continuous clear_since');
  assert.equal(out.active_under_fire, true, 'P0-1: houndfire < 3.0u must veto both local clearance and pipelined resp.handoff_ready');
  assert.equal(out.after_fire_snap.active, false, 'Encounter must hand off once houndfire clears');
  assert.equal(out.after_fire_snap.last_receipt.outcome, 'cleared');
  assert.equal(out.active_after_completed_resync, false, 'Completed activation_id MUST NOT re-start on follow-up exchange sync');
  assert.equal(out.active_while_elec, true, 'P0-3: electrocution must veto evade_and_escape handoff even when pursuer > 22u');
  assert.equal(out.active_before_6u_proj, true, 'P0-2 rev7: evade_and_escape with flee_bearing MUST veto handoff while escaped_proj < 6.0u');
  assert.equal(out.after_evade_snap.active, false, 'evade_and_escape must hand off once clear of electrocution, pursuers, and >= 6.0u projected');
  assert.equal(out.after_evade_snap.last_receipt.outcome, 'escaped');
  assert.equal(out.active_evade_at_11s, true, 'P0-2 rev7: evade_and_escape clear_since MUST NOT pre-accumulate before active_s >= 1.0s');
  assert.equal(out.after_evade_mintime_snap.active, false, 'P0-2 rev7: evade_and_escape must hand off >= 0.4s after active_s >= 1.0s');
  assert.equal(out.after_evade_mintime_snap.last_receipt.outcome, 'escaped');
  assert.equal(out.inflight_sent, 4, '0.20.5: inflight_count cap must allow 4 concurrent 10 Hz /act requests and throttle the 5th');
  assert.ok(out.rpcs_after_stale_then_valid > out.rpcs_before_stale
    && out.rpcs.slice(out.rpcs_before_stale, out.rpcs_after_stale_then_valid).some(r => r.rpc === 'DirectWalking' && r.dx === 1),
    '0.20.5: resp.stale=true on req #3 must NOT advance last_applied and block req #2 DirectWalking');
  assert.equal(out.legacy_enc_while_rl_backend, false, '0.20.4: combat_update() MUST suppress legacy combat:update() whenever combat_rl.backend == "rl"');
});

test('REV-6 harness regressions: P0-2 pair reacquisition/0-death, P0-4 takeover & restore disarm, P1-5..8 multiset/health/recovery', async () => {
  // P1-5: Species multiset helper rejects wrong species even with matching length!
  assert.equal(hasExpectedSpeciesMultiset([
    { prefab: 'monkey' }, { prefab: 'monkey' }, { prefab: 'monkey' }, { prefab: 'monkey' },
  ], scenarios.evade_ruins), false);
  assert.equal(hasExpectedSpeciesMultiset([
    { prefab: 'bishop_nightmare' }, { prefab: 'rook_nightmare' }, { prefab: 'monkey' }, { prefab: 'monkey' },
  ], scenarios.evade_ruins), true);

  // P0-3: Server Lua operation includes round.evade sampling on evade_ruins & trial_score!
  const evadeSpawnLua = operationLua({ id: 'ev-sp', op: 'trial_spawn', run_id: 'r1', round_id: 'rd1', scenario: 'evade_ruins', distance: 12, bearing: 0 }, { trial: true });
  assert.ok(evadeSpawnLua.includes('round.evade') && evadeSpawnLua.includes('round.sample_evade'));
  const scoreLua = operationLua({ id: 'ev-sc', op: 'trial_score', run_id: 'r1', round_id: 'rd1' }, { trial: true });
  assert.ok(scoreLua.includes('round.sample_evade') && scoreLua.includes('evade = round.evade'));

  // P1-6 + P0-D: bridge.setCombatMode strips target_ids on clear_hostiles & enforces expected_activation_id on disarm!
  const bridge = new GameBridge();
  bridge.exchange({
    session: 's-strip', seq: 1, lifecycle: 'in_game',
    observation: {
      lifecycle: 'in_game',
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      mobs: [{ target_id: '1', prefab: 'spider' }],
    },
    results: [],
  });
  const stripped = bridge.setCombatMode({ active: true, mode: 'clear_hostiles', target_ids: ['1', '2'], combat_backend: 'rl' });
  assert.deepEqual(stripped.target_ids, [], 'P1-6: clear_hostiles must strip target_ids to []');
  assert.throws(() => bridge.setCombatMode({ active: false, combat_backend: 'legacy' }), /Unsupported combat_backend: legacy/);
  assert.throws(() => bridge.setCombatMode({ active: false, combat_backend: 'lua', expected_activation_id: 'wrong-act-id' }), /refusing unscoped disarm/);
  // Live catch regression: bridge auto-disarms combatMode when client reports last_receipt matching active activation_id!
  const exDone = bridge.exchange({
    session: 's-strip', seq: 2, lifecycle: 'in_game',
    observation: {
      lifecycle: 'in_game',
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      combat_rl: { active: false, last_receipt: { activation_id: stripped.activation_id, outcome: 'cleared', handoff_reason: 'targets_eliminated' } },
    },
    results: [],
  });
  assert.equal(exDone.combat_mode.active, false, 'Bridge must auto-disarm combatMode once matching activation_id receipt arrives');
  const scopedOff = bridge.setCombatMode({ active: false, combat_backend: 'lua', expected_activation_id: stripped.activation_id, expected_session: 's-strip' });
  assert.equal(scopedOff.active, false);
  assert.equal(scopedOff.disarm_activation_id, stripped.activation_id);
  bridge.disarmCombatMode('lifecycle_loss');
  assert.equal(bridge.combatModePayload().disarm_activation_id, null, 'P0-D minor: disarmCombatMode must clear stale disarm_activation_id');

  // P1-F: Scenario timeout horizons match scenarios.rs!
  assert.equal(rlScenarioTimeoutSeconds('evade_ruins'), 45);
  assert.equal(rlScenarioTimeoutSeconds('beefalo_pair'), 240);
  assert.equal(rlScenarioTimeoutSeconds('beefalo_pair_dusk'), 260);
  assert.equal(rlScenarioTimeoutSeconds('clockwork_trio'), 240);
  assert.equal(rlScenarioTimeoutSeconds('worm_wave'), 240);
  assert.equal(rlScenarioTimeoutSeconds('hound_wave'), 200);
  assert.equal(rlScenarioTimeoutSeconds('hound'), 180);

  // P1-7: verifyPolicyHealth checks ok, deterministic, ckpt_sha256, obs_schema_hash, engine_fingerprint!
  const expectedHashes = { obs_schema_hash: '0x1111222233334444', engine_fingerprint: '0x5555666677778888' };
  const okHealth = {
    ok: true, deterministic: true, ckpt_sha256: 'c'.repeat(64),
    obs_schema_version: 'combat_v1', ...expectedHashes, arch: 'mlp_gru', hidden_dim: 256, device: 'cpu',
  };
  const verified = await verifyPolicyHealth(8769, {
    expectedHashes,
    fetchFn: async () => ({ ok: true, status: 200, json: async () => okHealth }),
  });
  assert.equal(verified.ckpt_sha256, 'c'.repeat(64));
  for (const badPatch of [
    { deterministic: false },
    { ckpt_sha256: null },
    { engine_fingerprint: '0xdeadbeefcafebabe' },
    { obs_schema_hash: '0x0000000000000000' },
  ]) {
    await assert.rejects(verifyPolicyHealth(8769, {
      expectedHashes,
      fetchFn: async () => ({ ok: true, status: 200, json: async () => ({ ...okHealth, ...badPatch }) }),
    }));
  }

  const root = await mkdtemp(join(tmpdir(), 'dst-rev6-harness-'));
  try {
    const adapter = /local adapter_version = "([^"]+)"/.exec(readFileSync(join(project, 'mod/modmain.lua'), 'utf8'))[1];
    const runtimeBuild = await computeRuntimeBuild();
    const base = {
      lifecycle: 'in_game',
      adapter: { version: adapter },
      world: { day: 1, phase: 'day' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [] },
      local_control: { encounter: { active: false } },
      combat_rl: { active: false },
      mobs: [],
    };
    const okPolicy = async port => ({ port, ...expectedHashes, ckpt_sha256: 'd'.repeat(64), deterministic: true });

    // P1-8: Reject --recovery with --backend rl in attempt() and runTrialSeries()!
    const dummyServer = new EventEmitter();
    dummyServer.request = async () => { throw new Error('Should not spawn before validation'); };
    const dummyClient = { callTool: async () => { throw new Error('Should not call MCP before validation'); } };
    const rejectTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'rej', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: dummyServer, client: dummyClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    await assert.rejects(rejectTrial.attempt('spider', 0, { backend: 'legacy' }), /retired/i);
    await assert.rejects(runTrialSeries(rejectTrial, { scenario: 'spider', attempts: 1, backend: 'legacy' }), /retired/i);

    // P1-7: Failing /health check aborts BEFORE trial_spawn!
    const spawnOps = [];
    const healthServer = new EventEmitter();
    healthServer.request = async ({ op }) => { spawnOps.push(op); return {}; };
    const healthClient = {
      callTool: async ({ name }) => name === 'dst_observe'
        ? { isError: false, structuredContent: { connected: true, session: 's-h', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: base } }
        : { isError: false, structuredContent: {} },
    };
    const healthTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'hlth', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: healthServer, client: healthClient, onProgress: () => {},
      checkPolicyHealth: async () => { throw new Error('policy offline'); },
    });
    await assert.rejects(healthTrial.attempt('spider', 0, { backend: 'rl' }), /policy offline/);
    assert.deepEqual(spawnOps, [], 'P1-7: failing /health must abort BEFORE spawning fixture mobs');

    // P0-4: Cancelled RL receipt sets durable control_cancelled interruption and blocks rollback!
    const cancelOps = [];
    const cancelServer = new EventEmitter();
    cancelServer.request = async ({ op }) => {
      cancelOps.push(op);
      return op === 'trial_score' ? { kills: 0, player_kills: 0, hits: 0, damage: 0, healing: 0, player_dead: false, elapsed: 1.0 } : {};
    };
    const cancelObs = [
      base,
      { ...base, mobs: [{ target_id: '7', prefab: 'spider', distance: 10, attackable: true, hostile: true }] },
      { ...base, mobs: [{ target_id: '7', prefab: 'spider', distance: 10, attackable: true, hostile: true }],
        combat_rl: { active: false, last_receipt: { activation_id: 'rl-c1', outcome: 'cancelled', handoff_reason: 'manual_input' } } },
    ];
    const cancelClient = {
      callTool: async ({ name, arguments: args }) => {
        if (name === 'dst_observe') {
          const obs = cancelObs.shift() ?? base;
          return { isError: false, structuredContent: { connected: true, session: 's-c', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-c1' : null } };
        return { isError: false, structuredContent: {} };
      },
    };
    const cancelTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'cncl', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: cancelServer, client: cancelClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    const cancelRes = await cancelTrial.attempt('spider', 0, { backend: 'rl' });
    assert.equal(cancelRes.outcome, 'interrupted');
    assert.equal(cancelRes.interruption.kind, 'control_cancelled');
    assert.equal(cancelRes.interruption.restore_allowed, false);
    await assert.rejects(cancelTrial.restore(), /new explicit run/);
    assert.equal(cancelOps.includes('rollback'), false);

    // P0-4: restore() disarms active combat_rl and refuses rollback if combat_rl stays active!
    const stuckOps = [];
    const stuckServer = new EventEmitter();
    stuckServer.request = async ({ op }) => { stuckOps.push(op); return {}; };
    const stuckCalls = [];
    const stuckClient = {
      callTool: async ({ name, arguments: args }) => {
        stuckCalls.push({ name, args });
        if (name === 'dst_observe') {
          return { isError: false, structuredContent: { connected: true, session: 's-st', lifecycle: 'in_game', observation: { ...base, combat_rl: { active: true, activation_id: 'owned-1' } } } };
        }
        if (name === 'dst_combat_mode') return { isError: false, structuredContent: { active: false } };
        if (name === 'dst_stop') return { isError: false, structuredContent: { id: 'stop-1' } };
        if (name === 'dst_action_status') return { isError: false, structuredContent: { action: { id: 'stop-1', status: 'succeeded' } } };
        return { isError: false, structuredContent: {} };
      },
    };
    const stuckTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'stck', baseline: { world_id: 'w1', snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: stuckServer, client: stuckClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    stuckTrial.roundSession = 's-st';
    stuckTrial.roundOwnerIds = ['owned-1'];
    stuckTrial.roundBackend = 'rl';
    await assert.rejects(stuckTrial.restore(), /remained active after disarm/);
    assert.ok(stuckCalls.some(c => c.name === 'dst_combat_mode' && c.args.active === false && c.args.expected_activation_id === 'owned-1' && c.args.expected_session === 's-st'),
      'P0-D: restore() must use scoped dst_combat_mode disarm');
    assert.equal(stuckCalls.some(c => c.name === 'dst_stop'), false,
      'P0-D: restore() must NOT fire unconditional dst_stop for combat_rl.active');
    assert.equal(stuckOps.includes('rollback'), false);

    // P0-2: beefalo_pair 0-death cleared receipt fails explicitly instead of stalling to timeout!
    const zeroDeathServer = new EventEmitter();
    zeroDeathServer.request = async ({ op }) => op === 'trial_score'
      ? { kills: 0, player_kills: 0, hits: 0, damage: 0, healing: 0, player_dead: false, elapsed: 2.0, herd: { same_herd: true, both_chased: false, split_seen: false, hits_after_split: 0, group_hits: 0, group_hits_after_split: 0 } }
      : {};
    const zeroDeathObs = [
      base,
      { ...base, mobs: [
        { target_id: 'B1', prefab: 'beefalo', x: 10, z: 0, distance: 10, attackable: true, hostile: false },
        { target_id: 'B2', prefab: 'beefalo', x: 22, z: 0, distance: 22, attackable: true, hostile: false },
      ] },
      { ...base, mobs: [],
        combat_rl: { active: false, last_receipt: { activation_id: 'rl-z1', outcome: 'cleared', handoff_reason: 'targets_eliminated', kills_observed: [] } } },
    ];
    const zeroDeathClient = {
      callTool: async ({ name, arguments: args }) => {
        if (name === 'dst_observe') {
          const obs = zeroDeathObs.shift() ?? base;
          return { isError: false, structuredContent: { connected: true, session: 's-z', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-z1' : null } };
        return { isError: false, structuredContent: {} };
      },
    };
    const zeroDeathTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'zd', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: zeroDeathServer, client: zeroDeathClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    const zeroRes = await zeroDeathTrial.attempt('beefalo_pair', 0, { backend: 'rl', timeoutMs: 5_000 });
    assert.equal(zeroRes.outcome, 'failed');
    assert.match(zeroRes.failure, /before any beefalo kill was confirmed/);

    // P0-2: beefalo_pair_dusk 2nd duel reacquisition walks closer when 2nd beefalo is at 34u (> 32u) & checks night light before rearming!
    const reAcqCalls = [];
    const reAcqServer = new EventEmitter();
    reAcqServer.request = async ({ op }) => op === 'trial_score'
      ? {
          kills: 2, player_kills: 2, hits: 0, damage: 0, healing: 0, player_dead: false, elapsed: 15.0,
          herd: {
            same_herd: true, both_chased: true, split_seen: true, hits_after_split: 10,
            group_hits: 0, group_hits_after_split: 0, first_split_hit_partner_distance: 34.0,
            first_both_phase: 'dusk', dusk_seen: true, night_seen: true, first_split_hit_phase: 'night',
          },
        }
      : {};
    let reAcqStep = 0;
    let actSeq = 0;
    const reAcqClient = {
      callTool: async ({ name, arguments: args }) => {
        reAcqCalls.push({ name, args });
        if (name === 'dst_observe') {
          let obs;
          if (reAcqStep === 0) obs = { ...base, world: { day: 1, phase: 'dusk' } };
          else if (reAcqStep === 1) obs = {
            ...base, world: { day: 1, phase: 'dusk' },
            mobs: [
              { target_id: 'P1', prefab: 'beefalo', x: 10, z: 0, distance: 10, attackable: true, hostile: false },
              { target_id: 'P2', prefab: 'beefalo', x: 22, z: 0, distance: 22, attackable: true, hostile: false },
            ],
          };
          else if (reAcqStep === 2) obs = {
            ...base, world: { day: 1, phase: 'night' },
            player: { ...base.player, x: -20, z: 0 },
            mobs: [{ target_id: 'P1', prefab: 'beefalo', dead: true, distance: 3 }],
            combat_rl: { active: false, last_receipt: { activation_id: 'rl-re-1', outcome: 'cleared', kills_observed: [{ target_id: 'P1', prefab: 'beefalo' }] } },
          };
          else if (reAcqStep === 3) obs = {
            // 2nd beefalo visible at 34u (> 32u!) in night, unlit, with torch in inventory -> MUST equip torch first, NOT arm combat_rl!
            ...base, world: { day: 1, phase: 'night' },
            player: { ...base.player, x: -20, z: 0, in_light: true },
            inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [{ item_id: 't1', prefab: 'torch', percent: 1 }] },
            mobs: [{ target_id: 'P2', prefab: 'beefalo', x: 14, z: 0, distance: 34, attackable: true, hostile: false }],
            lights: [{ x: -20, z: 0, radius: 5 }],
          };
          else if (reAcqStep === 4) obs = {
            // Now holding torch, 2nd beefalo at 34u (> 32u) -> MUST dst_move_to closer, NOT arm combat_rl at 34u!
            ...base, world: { day: 1, phase: 'night' },
            player: { ...base.player, x: -20, z: 0, in_light: true },
            inventory: { equipped: { hands: { prefab: 'torch', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [{ item_id: 'ax1', prefab: 'axe', percent: 1 }] },
            mobs: [{ target_id: 'P2', prefab: 'beefalo', x: 14, z: 0, distance: 34, attackable: true, hostile: false }],
          };
          else if (reAcqStep === 5) obs = {
            // Now within 10u AND lit by campfire/dropped light AND holding axe -> NOW arm combat_rl on P2!
            ...base, world: { day: 1, phase: 'night' },
            player: { ...base.player, x: 6, z: 0, in_light: true },
            inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [] },
            mobs: [{ target_id: 'P2', prefab: 'beefalo', x: 14, z: 0, distance: 8, attackable: true, hostile: false }],
            lights: [{ x: 10, z: 0, radius: 8 }],
          };
          else obs = {
            ...base, world: { day: 1, phase: 'night' },
            mobs: [{ target_id: 'P2', prefab: 'beefalo', dead: true, distance: 3 }],
            combat_rl: { active: false, last_receipt: { activation_id: 'rl-re-2', outcome: 'cleared', kills_observed: [{ target_id: 'P2', prefab: 'beefalo' }] } },
          };
          if (reAcqStep === 0) reAcqStep = 1;
          return { isError: false, structuredContent: { connected: true, session: 's-re', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') {
          if (args.active) {
            const aid = `rl-re-${++actSeq}`;
            reAcqStep = actSeq === 1 ? 2 : 6;
            return { isError: false, structuredContent: { active: true, activation_id: aid } };
          }
          return { isError: false, structuredContent: { active: false, activation_id: null } };
        }
        if (name === 'dst_equip') { reAcqStep = 4; return { isError: false, structuredContent: { id: 'eq-t1', owner_id: 'eq-t1' } }; }
        if (name === 'dst_move_to') { reAcqStep = 5; return { isError: false, structuredContent: { id: 'mv-1', owner_id: 'mv-1' } }; }
        if (name === 'dst_action_status') {
          if (reAcqStep === 2) reAcqStep = 3;
          return { isError: false, structuredContent: { action: { id: args.id, status: 'succeeded', result: {} } } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    // Make observe advance step 2 -> 3 immediately after delivering receipt 1
    const origCall = reAcqClient.callTool;
    reAcqClient.callTool = async req => {
      const res = await origCall(req);
      if (req.name === 'dst_observe' && reAcqStep === 2) reAcqStep = 3;
      return res;
    };
    const reAcqTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'reacq', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: reAcqServer, client: reAcqClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    const reAcqRes = await reAcqTrial.attempt('beefalo_pair_dusk', 0, { backend: 'rl', timeoutMs: 10_000 });
    assert.equal(reAcqRes.outcome, 'low_damage_win');
    assert.ok(reAcqCalls.some(c => c.name === 'dst_equip' && c.args.item_id === 't1'), 'P0-2: must equip torch before closing at night');
    assert.ok(reAcqCalls.some(c => c.name === 'dst_move_to'), 'P0-2: must walk within <= 32u instead of arming combat_rl at 34u');
    const secondArm = reAcqCalls.filter(c => c.name === 'dst_combat_mode' && c.args.active === true)[1];
    assert.deepEqual(secondArm.args.target_ids, ['P2'], 'P0-2: must rearm combat_rl on remaining pair ID P2 once <= 32u and lit');

    // P0-4: Post-loop combat_rl disarm error MUST propagate into result.failure (never silently swallowed!)
    const disarmErrServer = new EventEmitter();
    disarmErrServer.request = async ({ op }) => op === 'trial_score'
      ? { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, elapsed: 2.0 }
      : {};
    const disarmErrObs = [
      base,
      { ...base, mobs: [{ target_id: '91', prefab: 'spider', distance: 8, attackable: true, hostile: true }] },
      { ...base, mobs: [{ target_id: '91', prefab: 'spider', dead: true, distance: 3 }],
        combat_rl: { active: false, last_receipt: { activation_id: 'rl-de-1', outcome: 'cleared', kills_observed: [{ target_id: '91', prefab: 'spider' }] } } },
    ];
    const disarmErrClient = {
      callTool: async ({ name, arguments: args }) => {
        if (name === 'dst_observe') {
          const obs = disarmErrObs.shift() ?? base;
          return { isError: false, structuredContent: { connected: true, session: 's-de', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') {
          if (args.active) return { isError: false, structuredContent: { active: true, activation_id: 'rl-de-1' } };
          return { isError: true, structuredContent: { error: 'Bridge refused disarm' } };
        }
        return { isError: false, structuredContent: {} };
      },
    };
    const disarmErrTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'de', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: disarmErrServer, client: disarmErrClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    const disarmErrRes = await disarmErrTrial.attempt('spider', 0, { backend: 'rl', timeoutMs: 5_000 });
    assert.equal(disarmErrRes.outcome, 'failed', 'P0-4: disarm failure must prevent a low_damage_win');
    assert.match(disarmErrRes.failure, /Combat RL disarm failed/);

    // P0-D: Pre-spawn ownership check refuses spawning if another combat_rl activation is already active,
    // AND restore() fails closed before rollback if RL telemetry is missing!
    const preSpawnOps = [];
    const preSpawnServer = new EventEmitter();
    preSpawnServer.request = async ({ op }) => { preSpawnOps.push(op); return {}; };
    const preSpawnClient = {
      callTool: async ({ name }) => name === 'dst_observe'
        ? { isError: false, structuredContent: { connected: true, session: 's-pre', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: { ...base, combat_rl: { active: true, activation_id: 'foreign-act' } } } }
        : { isError: false, structuredContent: {} },
    };
    const preSpawnTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'pre', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: preSpawnServer, client: preSpawnClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    await assert.rejects(preSpawnTrial.attempt('spider', 0, { backend: 'rl' }), /interrupted \(control_replaced\)|already active/);
    assert.deepEqual(preSpawnOps, [], 'P0-D: pre-spawn ownership conflict must abort BEFORE trial_spawn');

    const missTelemetryOps = [];
    const missTelemetryServer = new EventEmitter();
    missTelemetryServer.request = async ({ op }) => { missTelemetryOps.push(op); return {}; };
    const missTelemetryClient = {
      callTool: async ({ name }) => name === 'dst_observe'
        ? { isError: false, structuredContent: { connected: true, session: 's-mt', lifecycle: 'in_game', observation: { ...base, combat_rl: undefined } } }
        : { isError: false, structuredContent: {} },
    };
    const missTelemetryTrial = new CombatTrial({
      manifest: { storage_root: root, run_id: 'mt', baseline: { world_id: 'w1', snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: missTelemetryServer, client: missTelemetryClient, onProgress: () => {}, checkPolicyHealth: okPolicy,
    });
    missTelemetryTrial.roundSession = 's-mt';
    missTelemetryTrial.roundOwnerIds = ['rl-1'];
    missTelemetryTrial.roundBackend = 'rl';
    await assert.rejects(missTelemetryTrial.restore(), /telemetry is missing/);
    assert.equal(missTelemetryOps.includes('rollback'), false, 'P0-D: missing RL telemetry must refuse live rollback');

    // Live-caught regression: scoped cleanup disarm (backend_legacy / disabled) after timeout must NOT
    // self-interrupt restore(), whereas genuine manual_takeover MUST still interrupt even if disarmed!
    const cleanupState = {
      connected: true, session: 's-to', lifecycle: 'in_game',
      observation: {
        ...base,
        combat_rl: {
          active: false,
          last_receipt: { activation_id: 'rl-to-1', outcome: 'cancelled', handoff_reason: 'backend_legacy' },
        },
      },
    };
    assert.equal(
      detectTrialInterruption({ state: cleanupState, expectedSession: 's-to', ownerIds: ['rl-to-1'], expectedDisarmedIds: ['rl-to-1'] }),
      null,
      'own scoped cleanup disarm (backend_legacy) must not trigger false control_cancelled interruption',
    );
    assert.equal(
      detectTrialInterruption({ state: cleanupState, expectedSession: 's-to', ownerIds: ['rl-to-1'] })?.kind,
      'control_cancelled',
      'unexpected external backend_legacy cancellation during an active round must still interrupt',
    );
    const takeoverAfterDisarm = {
      connected: true, session: 's-to', lifecycle: 'in_game',
      observation: {
        ...base,
        combat_rl: {
          active: false,
          revoked_activation_id: 'rl-to-1',
          revoked_reason: 'manual_takeover',
          last_receipt: { activation_id: 'rl-to-1', outcome: 'cancelled', handoff_reason: 'manual_takeover' },
        },
      },
    };
    assert.equal(
      detectTrialInterruption({ state: takeoverAfterDisarm, expectedSession: 's-to', ownerIds: ['rl-to-1'], expectedDisarmedIds: ['rl-to-1'] })?.kind,
      'control_cancelled',
      'manual_takeover must ALWAYS interrupt even if expectedDisarmedIds contains the activation_id',
    );

    // 0.20.5: ObservedBeefaloPair client GUID re-replication rebind after >60u herd split!
    const pairRebind = new ObservedBeefaloPair(0);
    const makePairObs = (px, mobs) => ({
      player: { x: px, z: 0, health: { current: 150 }, skills: [] },
      world: { phase: 'day' },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 } }, items: [] },
      mobs,
      targets: [],
      lights: [],
      recipes: {},
    });
    pairRebind.observe(makePairObs(0, [
      { target_id: '101667', prefab: 'beefalo', x: 24, z: 0, distance: 24, attackable: true, dead: false },
      { target_id: '101668', prefab: 'beefalo', x: 12, z: 0, distance: 12, attackable: true, dead: false },
    ]), []);
    assert.deepEqual(pairRebind.ids, ['101667', '101668']);
    // Pull Beefalo #1 70u west (101667 leaves DST's ~64u replication ring) and kill #1
    for (const px of [-20, -45, -70]) {
      pairRebind.observe(makePairObs(px, [
        { target_id: '101668', prefab: 'beefalo', x: px + 4, z: 0, distance: 4, attackable: true, dead: false },
      ]), []);
    }
    assert.ok(pairRebind.receive({ result: { confirmed_kills: [{ target_id: '101668', prefab: 'beefalo' }] } }));
    // Walk back toward start; DST re-replicates Beefalo #2 near (24, 0) with brand-new local GUID '102036'!
    const reappearedObs = makePairObs(0, [
      { target_id: '102036', prefab: 'beefalo', x: 26, z: 2, distance: 26.1, attackable: true, dead: false },
    ]);
    pairRebind.observe(reappearedObs, []);
    assert.deepEqual(pairRebind.ids, ['102036', '101668'], '0.20.5: must rebind re-replicated surviving beefalo GUID after >40u split');
    assert.deepEqual(pairRebind.evidence().rebound_ids, [{ from: '101667', to: '102036' }]);
    assert.deepEqual(pairRebind.next(reappearedObs, { maxDistance: 32 }), { name: 'dst_attack', args: { target_id: '102036' } });
    // Kill rebound #2 -> scoreHerdSplit scores complete=true!
    assert.ok(pairRebind.receive({ result: { confirmed_kills: [{ target_id: '102036', prefab: 'beefalo' }] } }));
    const herdRes = scoreHerdSplit('beefalo_pair', pairRebind.evidence(), {
      herd: {
        same_herd: true, both_chased: true, split_seen: true, hits_after_split: 12,
        group_hits: 0, group_hits_after_split: 0, first_split_hit_partner_distance: 65.0,
      },
    }, { backend: 'rl' });
    assert.equal(herdRes.complete, true, '0.20.5: scoreHerdSplit must pass after rebound surviving beefalo is killed');

    // Negative guard: must NOT rebind to an unrelated beefalo when Wilson never left replication (<40u)!
    const pairNoRebind = new ObservedBeefaloPair(0);
    pairNoRebind.observe(makePairObs(0, [
      { target_id: '201', prefab: 'beefalo', x: 10, z: 0, distance: 10, attackable: true, dead: false },
      { target_id: '202', prefab: 'beefalo', x: 6, z: 0, distance: 6, attackable: true, dead: false },
    ]), []);
    pairNoRebind.observe(makePairObs(18, []), []);
    assert.ok(pairNoRebind.receive({ result: { confirmed_kills: [{ target_id: '202', prefab: 'beefalo' }] } }));
    pairNoRebind.observe(makePairObs(18, [
      { target_id: '999', prefab: 'beefalo', x: 19, z: 0, distance: 1, attackable: true, dead: false },
    ]), []);
    assert.deepEqual(pairNoRebind.ids, ['201', '202'], '0.20.5: must NOT rebind when partner never left replication (<40u)');
    // 0.21.0 combat_v2: new MCP dst_combat_mode loot_mode/want_loot_*/max_hits_abort, tasks receipt ingest, and 4 new live trial fixtures!
    const v2Bridge = new GameBridge({ clock: () => 20_000 });
    v2Bridge.exchange({
      session: 's-v2', seq: 1, lifecycle: 'in_game',
      observation: {
        lifecycle: 'in_game',
        world: { day: 1, phase: 'day', shard: 'surface', server_name: 'dev', seed: '1' },
        player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150, percent: 1 }, hunger: { current: 120, percent: 0.8 }, sanity: { current: 180, percent: 0.9 }, controls_enabled: true, movement_prediction: false, in_light: true, busy: false, moving: false },
        inventory: { counts: { axe: 1, armorwood: 1, twigs: 2, cutgrass: 2, torch: 1 }, items: [{ item_id: '10', prefab: 'axe', percent: 1 }], equipped: { hands: { item_id: '10', prefab: 'axe', percent: 1 } }, free_slots: 10 },
        mobs: [{ target_id: '701', prefab: 'beefalo', x: 5, z: 0, distance: 5, attackable: true, hostile: false }],
        threats: [{ target_id: '701', prefab: 'beefalo', x: 5, z: 0, distance: 5, attackable: true, hostile: false, targeting_player: true }],
        targets: [], structures: [], lights: [], exploration_points: [], recipes: {},
      },
      results: [],
    });
    const v2Mode = v2Bridge.setCombatMode({
      active: true, mode: 'engage_target', target_ids: ['701'], combat_backend: 'rl',
      loot_mode: 'wanted', want_loot_urgent: ['meat', 'pigskin'], want_loot_optional: ['silk', 'twigs'], max_hits_abort: 3,
    });
    assert.equal(v2Mode.loot_mode, 'wanted');
    assert.deepEqual(v2Mode.want_loot_urgent, ['meat', 'pigskin']);
    assert.deepEqual(v2Mode.want_loot_optional, ['silk', 'twigs']);
    assert.equal(v2Mode.max_hits_abort, 3);
    // Survival planner wires standing_orders/goal.product into combat_mode loot policy!
    const huntMem = createSurvivalMemory(v2Bridge.observation, { type: 'hunt', product: 'meat', count: 2 }, v2Bridge.tasks.navigation, { combat_backend: 'rl' });
    const huntPlan = planSurvival(v2Bridge.observation, { type: 'hunt', product: 'meat', count: 2 }, huntMem);
    assert.equal(huntPlan.combat_mode?.loot_mode, 'wanted');
    assert.deepEqual(huntPlan.combat_mode?.want_loot_urgent, ['meat', 'pigskin']);
    assert.ok(huntPlan.combat_mode?.want_loot_optional?.includes('twigs'));
    // Ingesting combat_v2 receipt records loot_collected, remaining_wanted_loot, and crafts_performed!
    v2Bridge.setCombatMode({ active: false, combat_backend: 'rl' });
    v2Bridge.tasks.start({ type: 'hunt', product: 'meat', count: 2 }, 60, { combat_backend: 'rl' });
    v2Bridge.tasks.ingestCombatRlReceipt({
      receipt_seq: 9, outcome: 'cleared', handoff_reason: 'targets_eliminated',
      kills_observed: [{ target_id: '701', prefab: 'beefalo' }],
      loot_collected: [{ target_id: '888', prefab: 'meat', kind: 1 }],
      remaining_wanted_loot: [{ target_id: '889', prefab: 'meat', kind: 1, x: 2, z: 0 }],
      crafts_performed: [{ recipe: 'footballhat', step: 14, t: 1.4 }],
    });
    assert.equal(v2Bridge.tasks.active.memory.combat_rl_loot.length, 1);
    assert.equal(v2Bridge.tasks.active.memory.remaining_wanted_loot.length, 1);
    assert.equal(v2Bridge.tasks.active.memory.combat_rl_crafts[0].recipe, 'footballhat');

    // 4 new combat_v2 live trial fixtures: low_armor_craft, low_dur_weapon, beefalo_meat_hunt, long_wave_gauntlet!
    for (const sc of ['low_armor_craft', 'low_dur_weapon', 'beefalo_meat_hunt', 'long_wave_gauntlet']) {
      assert.ok(Object.hasOwn(scenarios, sc), `Missing combat_v2 trial fixture: ${sc}`);
      const q = validateOperation({ id: `v2-${sc}`, op: 'trial_spawn', run_id: 'r2', round_id: 'rd2', scenario: sc, distance: 14, bearing: 90 }, { trial: true });
      assert.ok(q.prefabs.length >= 1);
      const luaCode = operationLua({ id: `v2-${sc}`, op: 'trial_spawn', run_id: 'r2', round_id: 'rd2', scenario: sc, distance: 14, bearing: 90 }, { trial: true });
      assert.ok(luaCode.includes(sc));
    }
    assert.equal(rlScenarioTimeoutSeconds('long_wave_gauntlet'), 240);
    // beefalo_meat_hunt requires collecting ALL dropped meats (4x Meat matching sid=72)!
    const meatFail = scoreAttempt({
      scenario: 'beefalo_meat_hunt', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, loot_hunt: { dropped: { meat: 4 }, collected: {} } },
      final: { ...base, inventory: { ...base.inventory, counts: { meat: 0 } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 'b1', prefab: 'beefalo' }] },
    });
    assert.equal(meatFail.outcome, 'failed', 'beefalo_meat_hunt MUST fail when no meat was picked up');
    const meatPartialFail = scoreAttempt({
      scenario: 'beefalo_meat_hunt', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, loot_hunt: { dropped: { meat: 4 }, collected: { meat: 1 } } },
      final: { ...base, inventory: { ...base.inventory, counts: { meat: 1 } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 'b1', prefab: 'beefalo' }] },
    });
    assert.equal(meatPartialFail.outcome, 'failed', 'beefalo_meat_hunt MUST fail when only 1/4 dropped meats was picked up');
    const meatWin = scoreAttempt({
      scenario: 'beefalo_meat_hunt', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, loot_hunt: { dropped: { meat: 4 }, collected: { meat: 4 } } },
      final: { ...base, inventory: { ...base.inventory, counts: { meat: 4 } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 'b1', prefab: 'beefalo' }] },
    });
    assert.equal(meatWin.outcome, 'low_damage_win', 'beefalo_meat_hunt passes once beefalo killed AND all 4 meats collected');
    // low_dur_weapon requires a weapon craft or swap when evaluator receipts are present!
    const lowDurFail = scoreAttempt({
      scenario: 'low_dur_weapon', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, crafts: {}, weapon_swaps: [] },
      final: { ...base, inventory: { equipped: { hands: null, body: { prefab: 'armorwood', percent: 0.9 } } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 't1', prefab: 'tallbird' }] },
    });
    assert.equal(lowDurFail.outcome, 'failed', 'low_dur_weapon must fail if no replacement weapon was crafted or swapped');
    const lowDurWin = scoreAttempt({
      scenario: 'low_dur_weapon', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, crafts: { spear: 1 }, weapon_swaps: [{ prefab: 'spear', elapsed: 4.2 }] },
      final: { ...base, inventory: { equipped: { hands: { prefab: 'spear', percent: 0.8 }, body: { prefab: 'armorwood', percent: 0.9 } } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 't1', prefab: 'tallbird' }] },
    });
    assert.equal(lowDurWin.outcome, 'low_damage_win', 'low_dur_weapon passes once replacement weapon is crafted/swapped');
    // low_armor_craft passes low_damage_win when crafted footballhat replaces broken armorwood!
    const craftWin = scoreAttempt({
      scenario: 'low_armor_craft', backend: 'rl',
      server: { kills: 1, player_kills: 1, hits: 1, damage: 10, healing: 0, player_dead: false, crafts: { footballhat: 1 } },
      final: { ...base, inventory: { equipped: { hands: { prefab: 'axe', percent: 0.8 }, head: { prefab: 'footballhat', percent: 0.9 } } } },
      actionResults: [], timedOut: false,
      rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 't1', prefab: 'tallbird' }] },
    });
    assert.equal(craftWin.outcome, 'low_damage_win', 'low_armor_craft must accept crafted replacement head armor');
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('REV-9 / Adapter 0.21.1 pre-training regressions: P0-3 verbs 2/3/4/18 & web>road, P0-4 job/ambush sync protection, P0-5 hazard-slot gear exclusion, RTT telemetry, loot parity, non-restartable 6s hold, disengage persistence, multi-meat single-credit, footballhat fixtures', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const luaScript = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 100.0
local postinit, exchange_tick, watchdog_tick, crl_task = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local sent_rpcs, sent_frames = {}, {}
local next_resp_queue = {}
local rtt_delays = {0.04, 0.08, 0.16}
local rtt_idx = 0
local function noop() end

local function make_item(guid, prefab, pct, stack, max_stack)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end}}},
            stackable = stack and {
                StackSize = function() return stack end,
                MaxSize = function() return max_stack or 40 end,
                IsFull = function() return stack >= (max_stack or 40) end,
            } or nil,
        },
    }
end

local it_spear = make_item(101, "spear", 1.0)
local it_rbat = make_item(102, "ruins_bat", 1.0)
local it_cane = make_item(103, "cane", 1.0)
local it_hat_50 = make_item(104, "footballhat", 0.50)
local it_hat_20 = make_item(105, "footballhat", 0.20)
local it_hat_30 = make_item(106, "footballhat", 0.30)
local it_hat_90 = make_item(107, "footballhat", 0.90)
local it_ruinshat = make_item(108, "ruinshat", 0.60)
local it_pack = make_item(109, "backpack", 1.0)
local it_wood = make_item(110, "armorwood", 0.90)
local it_twigs_full = make_item(111, "twigs", 1.0, 40, 40)
local it_grass_part = make_item(112, "cutgrass", 1.0, 10, 40)
local it_marble = make_item(113, "marble", 1.0, 6, 40)
local it_rope = make_item(114, "rope", 1.0, 2, 40)
local it_log = make_item(115, "log", 1.0, 8, 40)

local eq_hands, eq_head, eq_body = it_spear, it_hat_50, it_pack
local inv_items = {it_rbat, it_hat_90, it_wood, it_twigs_full, it_grass_part, it_marble, it_rope, it_log}
local inv_is_full = true
local ov_items = {}
local ov_slots = 0 -- toggled to 4 to test backpack overflow free slots!
local on_road_flag, on_web_flag = true, true
local px, pz = 0.0, 0.0

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, other)
        local ox, _, oz = other.Transform:GetWorldPosition()
        return (ox - px)^2 + (oz - pz)^2
    end,
    GetPhysicsRadius = function() return 0.5 end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 1.0 end},
    Transform = {GetWorldPosition = function() return px, 0, pz end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop,
            RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1.0 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end,
            IsFull = function() return inv_is_full end,
            GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = eq_hands, head = eq_head, body = eq_body} end,
            GetEquippedItem = function(_, slot)
                if slot == "hands" then return eq_hands elseif slot == "head" then return eq_head elseif slot == "body" then return eq_body end
            end,
            GetItems = function() return inv_items end,
            GetOverflowContainer = function()
                if ov_slots <= 0 then return nil end
                return {
                    GetNumSlots = function() return ov_slots end,
                    IsFull = function() return #ov_items >= ov_slots end,
                    GetItems = function() return ov_items end,
                }
            end,
        },
    },
}

local function make_ent(guid, prefab, x, z, opts)
    opts = opts or {}
    local tags = {}
    for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return opts.valid ~= false end,
        HasTag = function(_, tg) return tags[tg] == true end,
        GetDisplayName = function() return prefab end,
        entity = {IsVisible = function() return true end},
        Transform = {GetWorldPosition = function() return x, 0, z end, GetRotation = function() return 0 end},
        GetPhysicsRadius = function(_, def) return def or 0.5 end,
        AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
        replica = opts.combat and {combat = {GetTarget = function() return opts.target end}} or {},
        _opts = opts, _tags = tags,
    }
end

local spider = make_ent(5001, "spider", 3.0, 0, {tags = {"hostile", "monster", "attack"}, combat = true, target = player_ent})
local hound_25 = make_ent(5002, "hound", 25.0, 0, {tags = {"hostile", "monster"}, combat = true})
local l_twigs = make_ent(6001, "twigs", 2.0, 0, {tags = {"_inventoryitem", "stackable"}})
local l_grass = make_ent(6002, "cutgrass", 2.5, 0, {tags = {"_inventoryitem", "stackable"}})
local l_carrot = make_ent(6003, "carrot", 1.5, 0, {tags = {"_inventoryitem", "stackable"}})
local l_meat1 = make_ent(6004, "meat", 1.8, 0, {tags = {"_inventoryitem", "edible_MEAT"}})
local l_meat2 = make_ent(6005, "meat", 2.2, 0, {tags = {"_inventoryitem", "edible_MEAT"}})
local world_ents = {player_ent, spider, hound_25, l_twigs, l_grass, l_carrot, l_meat1, l_meat2}
local ents_by_guid = {}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local rpc_names = {[1]="DirectWalking",[2]="StopWalking",[3]="LeftClick",[4]="RightClick",[5]="AttackButton",[6]="UseItemFromInvTile",[7]="DropItemFromInvTile",[8]="MakeRecipeFromMenu",[9]="StopControl"}
local action_names = {[1]="WALKTO",[2]="ATTACK",[3]="EQUIP",[4]="UNEQUIP",[5]="PICKUP"}
local recipe_names = {[101]="torch",[102]="rope",[103]="footballhat",[104]="armorwood",[105]="armorgrass",[106]="armormarble"}

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(name) if name == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x=x,y=y,z=z} end,
    BufferedAction = function(doer, target, action, invobject, pos) return {doer=doer,target=target,action=action,invobject=invobject,pos=pos} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"},
    CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,UseItemFromInvTile=6,DropItemFromInvTile=7,MakeRecipeFromMenu=8,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},EQUIP={code=3},UNEQUIP={code=4},PICKUP={code=5}},
    AllRecipes = {
        torch={name="torch",product="torch",ingredients={},rpc_id=101},
        rope={name="rope",product="rope",ingredients={},rpc_id=102},
        footballhat={name="footballhat",product="footballhat",ingredients={},rpc_id=103},
        armorwood={name="armorwood",product="armorwood",ingredients={},rpc_id=104},
        armorgrass={name="armorgrass",product="armorgrass",ingredients={},rpc_id=105},
        armormarble={name="armormarble",product="armormarble",ingredients={},rpc_id=106},
    },
    CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    RoadManager = {IsOnRoad = function() return on_road_flag end},
    TheWorld = {
        HasTag = function() return false end,
        state = {cycles=1,time=0.2,phase="day",season="autumn"},
        Map = {IsPassableAtPoint = function() return true end},
        GroundCreep = {OnCreep = function() return on_web_flag end},
    },
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                if e:IsValid() then
                    local ex, _, ez = e.Transform:GetWorldPosition()
                    if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
                end
            end
            return out
        end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then
                last_exchange_obs = jsonenv.decode(body)
                exchange_cb = cb
            elseif url:find(":8769/act") then
                sent_frames[#sent_frames + 1] = jsonenv.decode(body)
                local r = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                rtt_idx = (rtt_idx % #rtt_delays) + 1
                clock = clock + rtt_delays[rtt_idx]
                cb(jsonenv.encode_compliant(r), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2)
        local rec = {rpc = rpc_names[code] or tostring(code)}
        if rec.rpc == "UseItemFromInvTile" then rec.action = action_names[a1] or a1; rec.item = a2 and a2.prefab or nil
        elseif rec.rpc == "MakeRecipeFromMenu" then rec.recipe = recipe_names[a1] or a1 end
        sent_rpcs[#sent_rpcs + 1] = rec
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn=noop,RemoveOnUpdateFn=noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local h = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 then
                if watchdog_tick == nil then watchdog_tick = fn else crl_task = fn end
            end
            return h
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- 1) P0-4: Start dst_attack(backend="rl") job while persistent combat_mode is legacy/active=false -> next sync MUST NOT stop or clobber it!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-rl-1", intent = "run"},
    combat_mode = {active = false, backend = "legacy", ambush_armed = false, allow_heal = false, loot_mode = "none"},
    command = {
        id = "job-rl-1", owner_id = "job-rl-1", verb = "attack",
        args = {target_id = "5001", backend = "rl", allow_heal = true, loot_mode = "all_drops", port = 8769, hz = 10},
    },
}), true, 200)
-- Poll exchange again with persistent legacy/active=false combat_mode!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-rl-1", intent = "run"},
    combat_mode = {active = false, backend = "legacy", ambush_armed = false, allow_heal = false, loot_mode = "none"},
}), true, 200)
exchange_tick()
local job_after_legacy_sync = last_exchange_obs.observation.combat_rl
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "job-rl-1", intent = "run"}}), true, 200)

-- Frame 1: check web-overrides-road (0.60!), full-stack twigs=false vs partial cutgrass=true, hound 25u contested meat, carrot edible, all_drops twigs kind=3 wanted=true!
crl_task()
local f_loot_full = sent_frames[#sent_frames]

-- Now enable backpack overflow (4 slots, 0 used) while main inv is STILL full -> twigs can_pickup_now MUST become true!
ov_slots = 4
clock = clock + 0.2
crl_task()
local f_loot_ov = sent_frames[#sent_frames]
ov_slots = 0

-- 2) P0-3 Verbs 2, 3, 4 & 18 alignment checks!
local rpcs_before_v = #sent_rpcs
-- Verb 2: equips ruins_bat (1.10x) over spear (1.0x)!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 2}
clock = clock + 0.5; crl_task()
-- Now holding ruins_bat with cane in inv -> verb 2 upgrades to cane (1.25x > 1.10 + 0.01)!
eq_hands = it_rbat
inv_items = {it_cane, it_hat_90, it_wood, it_marble, it_rope, it_log}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 2}
clock = clock + 0.5; crl_task()
-- Verb 3: wearing 50% footballhat, spare 90% footballhat -> MUST NOT swap (cur >= 0.25, same absorb)!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 3}
clock = clock + 0.5; crl_task()
-- Verb 3: wearing 20% footballhat, spare 30% footballhat -> MUST NOT swap (best <= cur + 0.15)!
eq_head = it_hat_20
inv_items = {it_hat_30, it_wood, it_marble, it_rope, it_log}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 3}
clock = clock + 0.5; crl_task()
-- Verb 3: wearing 20% footballhat, spare 90% footballhat -> MUST swap (cur < 0.25 && best > cur + 0.15)!
inv_items = {it_hat_90, it_wood, it_marble, it_rope, it_log}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 3}
clock = clock + 0.5; crl_task()
-- Verb 3: wearing 50% footballhat, spare 60% ruinshat -> MUST swap (best_abs 0.90 > cur_abs 0.80 + 0.01)!
eq_head = it_hat_50
inv_items = {it_ruinshat, it_wood, it_marble, it_rope, it_log}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 3}
clock = clock + 0.5; crl_task()
-- Verb 4: preserve_backpack=true, wearing backpack + 50% footballhat -> MUST block displacing backpack!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 4}
clock = clock + 0.5; crl_task()
-- Verb 18: preserve_backpack=true, wearing backpack + 50% footballhat, no pigskin (only logs+marble+rope) -> MUST block body armor craft!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 18}
clock = clock + 0.5; crl_task()
-- Verb 18: remove head armor, only marble+rope (no pigskin, no logs, no grass) -> armormarble MUST BE EXCLUDED!
eq_head = nil
inv_items = {it_marble, it_rope}
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 18}
clock = clock + 0.5; crl_task()
local rpcs_v = {}
for i = rpcs_before_v + 1, #sent_rpcs do rpcs_v[#rpcs_v + 1] = sent_rpcs[i] end

-- 3) Multi-meat disappearance single-credit: BOTH l_meat1 & l_meat2 vanish simultaneously,
--    but Wilson's inventory only gains +1 meat (second meat eaten by hound) -> MUST credit ONLY 1!
inv_is_full = false
l_meat1._opts.valid = false
l_meat2._opts.valid = false
inv_items[#inv_items + 1] = make_item(9901, "meat", 1.0)
clock = clock + 0.2; crl_task()

-- Check RTT telemetry recorded from our 40ms/80ms/160ms QueryServer delays!
exchange_tick()
local rtt_snap = last_exchange_obs.observation.combat_rl.rtt

-- Cancel job via explicit stop, then test control.intent="disengage" surviving combat_rl.sync AND non-restartable 6.0s loot_hold!
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    command = {id = "stop-1", verb = "stop", args = {}},
}), true, 200)
exchange_tick()
local job_receipt = last_exchange_obs.observation.combat_rl.last_receipt

-- 4) Test control.intent="disengage" NOT overwritten by subsequent combat_mode sync with same activation_id!
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "run"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "urgent_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "dis-persist-1",
    },
}), true, 200)
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "disengage"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "urgent_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "dis-persist-1",
    },
}), true, 200)
-- Poll AGAIN with the same combat_mode engage_target + run control -> MUST STAY evade_and_escape & loot_mode="none"!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "run"},
    combat_mode = {
        active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "urgent_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "dis-persist-1",
    },
}), true, 200)
crl_task()
local disengage_persisted_frame = sent_frames[#sent_frames]

-- 5) Test non-restartable 6.0s loot_hold_since: unreachable urgent meat flickers out of sight/range at t+3s -> STILL exits by t+6.5s!
spider._tags.isdead = true
hound_25._tags.isdead = true
l_meat1._opts.valid = true
l_twigs._opts.valid = false
l_grass._opts.valid = false
l_carrot._opts.valid = false
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "clear_hostiles",
        loot_mode = "urgent_only", want_loot_urgent = {"meat"},
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "hold-cap-1",
    },
}), true, 200)
-- Start holding at t0
clock = clock + 0.5; crl_task()
-- Advance 3.0s -> still holding
clock = clock + 3.0; crl_task()
-- Flicker meat away for 1 tick (previously reset loot_hold_since = nil!)
l_meat1._opts.valid = false
clock = clock + 0.2; crl_task()
-- Meat returns -> MUST NOT restart 6.0s clock! Advance 3.0s more (total 6.2s since first hold) + 0.5s clear_since -> MUST hand off!
l_meat1._opts.valid = true
clock = clock + 3.0; crl_task()
clock = clock + 0.5; crl_task()
exchange_tick()
local hold_after_6s = last_exchange_obs.observation.combat_rl

-- 6) P0-4: Locally-triggered ambush MUST also survive persistent bridge legacy/active=false sync!
spider._tags.isdead = false
l_meat1._opts.valid = false
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = false, backend = "rl", ambush_armed = true,
        allow_heal = true, loot_mode = "wanted",
        url = "http://127.0.0.1:8769/act", hz = 10,
    },
}), true, 200)
clock = clock + 0.5; watchdog_tick()
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = false, backend = "legacy", ambush_armed = false, allow_heal = false, loot_mode = "none"},
}), true, 200)
exchange_tick()
local ambush_after_legacy_sync = last_exchange_obs.observation.combat_rl

TEST_RESULT = jsonenv.encode_compliant({
    job_after_legacy_sync = job_after_legacy_sync,
    f_loot_full = f_loot_full,
    f_loot_ov = f_loot_ov,
    rpcs_v = rpcs_v,
    rtt_snap = rtt_snap,
    job_receipt = job_receipt,
    disengage_persisted_frame = disengage_persisted_frame,
    hold_after_6s = hold_after_6s,
    ambush_after_legacy_sync = ambush_after_legacy_sync,
})
`;

  const out = runLuaSandbox(jsonSource, luaScript);
  // P0-4: dst_attack(backend="rl") job survived legacy/active=false persistent bridge sync!
  assert.equal(out.job_after_legacy_sync.active, true, 'P0-4: persistent legacy sync MUST NOT kill active dst_attack(backend="rl") job');
  assert.equal(out.job_after_legacy_sync.backend, 'rl', 'P0-4: persistent legacy sync MUST NOT overwrite backend during active job');
  assert.equal(out.f_loot_full.goal.allow_heal, true, 'P0-4: persistent sync MUST NOT clobber job allow_heal');
  assert.equal(out.f_loot_full.goal.loot_mode, 'all_drops', 'P0-4: persistent sync MUST NOT clobber job loot_mode');

  // P0-3 Road + Web: web overrides road (0.60, NOT 0.78)!
  assert.equal(out.f_loot_full.p.move_speed_mult, 0.6, 'P0-3: web must override road (0.60, not 1.30*0.60=0.78)');

  // P1 Loot parity: full-stack twigs cannot be picked up when free_slots==0; partial cutgrass CAN; backpack overflow enables twigs!
  const twigsFull = out.f_loot_full.loot.find(l => l.prefab === 'twigs');
  const grassPart = out.f_loot_full.loot.find(l => l.prefab === 'cutgrass');
  const carrotLoot = out.f_loot_full.loot.find(l => l.prefab === 'carrot');
  const meat1Loot = out.f_loot_full.loot.find(l => l.prefab === 'meat');
  assert.equal(twigsFull.can_pickup_now, false, 'P1: full stack of 40/40 twigs with 0 free slots MUST report can_pickup_now=false');
  assert.equal(twigsFull.kind, 3, 'P1: supply twigs under all_drops keeps kind=3 (LOOT_SUPPLY)');
  assert.equal(twigsFull.wanted, true, 'P1: twigs under all_drops sets wanted=true');
  assert.equal(grassPart.can_pickup_now, true, 'P1: partial stack of 10/40 cutgrass with 0 free slots MUST report can_pickup_now=true');
  assert.equal(carrotLoot.edible_by_mobs, true, 'P1: carrot must flag edible_by_mobs=true (MOB_EDIBLE_LOOT_PREFABS parity)');
  assert.equal(carrotLoot.contested_by_mob, false, 'P1 rev11: carnivore hound/spider MUST NOT contest veggie carrot (meat_edible only)');
  assert.equal(meat1Loot.contested_by_mob, true, 'P1: hound at 25u (<= 30u) MUST contest edible meat');
  const twigsOv = out.f_loot_ov.loot.find(l => l.prefab === 'twigs');
  assert.equal(out.f_loot_ov.p.inv.free_slots, 4, 'P1: backpack overflow must contribute free_slots when main inventory is full');
  assert.equal(twigsOv.can_pickup_now, true, 'P1: backpack overflow free slot enables picking up twigs even when main inventory is full');

  // P0-3 Verbs 2, 3, 4 & 18 alignment!
  const eqItems = out.rpcs_v.filter(r => r.rpc === 'UseItemFromInvTile' && r.action === 'EQUIP').map(r => r.item);
  assert.deepEqual(eqItems, ['ruins_bat', 'cane', 'footballhat', 'ruinshat'],
    `P0-3: expected exact equip sequence [ruins_bat, cane, footballhat(20%->90%), ruinshat(0.90>0.80)] with 50%->90%, 20%->30%, and preserve_backpack verb-4 blocked, got ${JSON.stringify(eqItems)}`);
  const craftRecipes = out.rpcs_v.filter(r => r.rpc === 'MakeRecipeFromMenu').map(r => r.recipe);
  assert.deepEqual(craftRecipes, [], 'P0-3: verb 18 MUST block body craft under preserve_backpack and MUST exclude armormarble');

  // P1 Multi-meat single-credit!
  const meatCredits = out.job_receipt.loot_collected.filter(l => l.prefab === 'meat');
  assert.equal(meatCredits.length, 1, `P1: 2 vanished meats with +1 inventory gain MUST credit only 1 pickup, got ${meatCredits.length}`);

  // P1 RTT telemetry!
  assert.ok(out.rtt_snap.samples >= 10, `Expected RTT samples >= 10, got ${out.rtt_snap.samples}`);
  assert.ok(out.rtt_snap.p50_ms >= 40 && out.rtt_snap.p50_ms <= 160, `Expected RTT p50_ms in [40,160], got ${out.rtt_snap.p50_ms}`);
  assert.ok(out.rtt_snap.max_ms >= 159 && out.rtt_snap.max_ms <= 161, `Expected RTT max_ms ~160ms, got ${out.rtt_snap.max_ms}`);
  assert.equal(out.job_receipt.rtt.samples, out.rtt_snap.samples);

  // P1 control.intent="disengage" persists across combat_rl.sync!
  assert.equal(out.disengage_persisted_frame.goal.mode, 'evade_and_escape', 'P1: combat_rl.sync MUST NOT overwrite disengage back to engage_target');
  assert.equal(out.disengage_persisted_frame.goal.loot_mode, 'none', 'P1: combat_rl.sync MUST NOT overwrite disengage loot_mode=none');

  // P1 Non-restartable 6.0s loot_hold_since!
  assert.equal(out.hold_after_6s.active, false, 'P1: flickering unreachable loot MUST NOT restart 6.0s loot_hold timer');
  assert.equal(out.hold_after_6s.last_receipt.outcome, 'cleared');

  // P0-4 Ambush survival under persistent legacy sync!
  assert.equal(out.ambush_after_legacy_sync.active, true, 'P0-4: persistent legacy sync MUST NOT kill active ambush encounter');
  assert.equal(out.ambush_after_legacy_sync.ambush_triggered, true);
  assert.equal(out.ambush_after_legacy_sync.backend, 'rl', 'P0-4: persistent legacy sync MUST NOT mutate backend during active ambush');

  // P1 combat-trial & server-operations --armor footballhat assertions for low_armor_craft & long_wave_gauntlet!
  const lowHatLua = operationLua({ id: 'hat-low', op: 'trial_spawn', run_id: 'r1', round_id: 'rd1', scenario: 'low_armor_craft', distance: 12, bearing: 0, armor: 'footballhat' }, { trial: true });
  assert.ok(lowHatLua.includes('q.armor == "footballhat" and EQUIPSLOTS.HEAD or EQUIPSLOTS.BODY'), 'P1: low_armor_craft must lower EQUIPSLOTS.HEAD durability when --armor footballhat');
  const rootHat = await mkdtemp(join(tmpdir(), 'dst-rev9-hat-'));
  try {
    const adapter = /local adapter_version = "([^"]+)"/.exec(readFileSync(join(project, 'mod/modmain.lua'), 'utf8'))[1];
    const runtimeBuild = await computeRuntimeBuild();
    const hatBase = {
      lifecycle: 'in_game',
      adapter: { version: adapter },
      world: { day: 1, phase: 'day' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [] },
      local_control: { encounter: { active: false } },
      combat_rl: { active: false },
      mobs: [],
    };
    const hatObs = [
      hatBase,
      {
        ...hatBase,
        inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, head: { prefab: 'footballhat', percent: 0.12 } }, items: [] },
        mobs: [{ target_id: 'tb1', prefab: 'tallbird', distance: 12, attackable: true, hostile: true }],
      },
      {
        ...hatBase,
        inventory: { equipped: { hands: { prefab: 'axe', percent: 0.9 }, head: { prefab: 'footballhat', percent: 0.95 } }, items: [] },
        mobs: [{ target_id: 'tb1', prefab: 'tallbird', dead: true, distance: 4 }],
        combat_rl: { active: false, last_receipt: { activation_id: 'rl-hat-1', outcome: 'cleared', kills_observed: [{ target_id: 'tb1', prefab: 'tallbird' }] } },
      },
    ];
    const hatServer = new EventEmitter();
    hatServer.request = async ({ op }) => op === 'trial_score'
      ? { kills: 1, player_kills: 1, hits: 1, damage: 10, healing: 0, player_dead: false, crafts: { footballhat: 1 }, elapsed: 5.0 }
      : {};
    const hatClient = {
      callTool: async ({ name, arguments: args }) => {
        if (name === 'dst_observe') {
          const obs = hatObs.shift() ?? hatObs[hatObs.length - 1];
          return { isError: false, structuredContent: { connected: true, session: 's-hat', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
        }
        if (name === 'dst_combat_mode') return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'rl-hat-1' : null } };
        return { isError: false, structuredContent: {} };
      },
    };
    const hatTrial = new CombatTrial({
      manifest: { storage_root: rootHat, run_id: 'hat', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: hatServer, client: hatClient, onProgress: () => {},
      checkPolicyHealth: async port => ({ port, obs_schema_hash: '0xa80246017155474f', engine_fingerprint: '0x0', ckpt_sha256: 'a'.repeat(64), deterministic: true }),
    });
    const hatRes = await hatTrial.attempt('low_armor_craft', 0, { backend: 'rl', armor: 'footballhat', timeoutMs: 5_000 });
    assert.equal(hatRes.outcome, 'low_damage_win', 'P1: low_armor_craft with --armor footballhat must check eqHead.percent (not eqBody.percent) and succeed');
  } finally {
    await rm(rootHat, { recursive: true, force: true });
  }
});

test('REV-10 / Adapter 0.21.2 surgical regressions: P0-2 PICKUP_LOOT fail-closed & 8.0u/capacity & frog loss correlation, P1-1 beefalo stack-merge, P1-2 scoped disarm job+ambush, P1-4 serve.py loot hold, P1-5 contested parity, P1-11 DefendOnly clear, P2 low_dur_weapon', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const luaScript = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 100.0
local postinit, exchange_tick, watchdog_tick, crl_task = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local sent_rpcs, sent_frames = {}, {}
local next_resp_queue = {}
local function noop() end

local function make_item(guid, prefab, pct, stack)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end}}},
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 40 end, IsFull = function() return stack >= 40 end} or nil,
        },
    }
end

local inv_items = {make_item(101, "axe", 1.0)}
local inv_full_flag = false
local px, pz = 0.0, 0.0
local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return (ox - px)^2 + (oz - pz)^2 end,
    GetPhysicsRadius = function() return 0.5 end,
    IsInLight = function() return true end,
    LightWatcher = {GetLightValue = function() return 1.0 end},
    Transform = {GetWorldPosition = function() return px, 0, pz end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1.0 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end, IsFull = function() return inv_full_flag end, GetActiveItem = function() return nil end,
            GetEquips = function() return {} end, GetEquippedItem = function() return nil end,
            GetItems = function() return inv_items end,
        },
    },
}

local function make_ent(guid, prefab, x, z, opts)
    opts = opts or {}
    local tags = {}
    for _, tg in ipairs(opts.tags or {}) do tags[tg] = true end
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return opts.valid ~= false end,
        HasTag = function(_, tg) return tags[tg] == true end,
        GetDisplayName = function() return prefab end,
        entity = {IsVisible = function() return true end},
        Transform = {GetWorldPosition = function() return opts.x or x, 0, opts.z or z end, GetRotation = function() return 0 end},
        GetPhysicsRadius = function(_, def) return def or 0.5 end,
        AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
        replica = opts.combat and {combat = {GetTarget = function() return opts.target end}} or {},
        _opts = opts, _tags = tags,
    }
end

local frog = make_ent(5001, "frog", 4.0, 0, {tags = {"animal"}, combat = true})
local hound_aggro = make_ent(5002, "hound", 18.0, 0, {tags = {"hostile", "monster"}, combat = true, target = player_ent})
local hound_idle = make_ent(5003, "hound", -24.0, 0, {tags = {"hostile", "monster"}, combat = true, target = nil})
local werepig_aggro = make_ent(5004, "pigman", 0, 12.0, {tags = {"werepig", "hostile"}, combat = true, target = player_ent})
local monkey_idle = make_ent(5005, "monkey", -6.0, 6.0, {tags = {"animal"}, combat = true, target = nil})
local monkey_aggro = make_ent(5006, "monkey", 6.0, -6.0, {tags = {"animal"}, combat = true, target = player_ent})
local spider_ambush = make_ent(5007, "spider", 3.0, 0, {tags = {"hostile", "monster", "attack"}, combat = true, target = player_ent, valid = false})

local l_meat_near_aggro_hound = make_ent(6001, "meat", 14.0, 0, {tags = {"_inventoryitem", "edible_MEAT"}})
local l_meat_near_werepig = make_ent(6002, "meat", 0, 6.0, {tags = {"_inventoryitem", "edible_MEAT"}})
local l_twigs_near_idle_monkey = make_ent(6003, "twigs", -4.0, 4.0, {tags = {"_inventoryitem", "stackable"}})
local l_twigs_near_aggro_monkey = make_ent(6004, "twigs", 4.0, -4.0, {tags = {"_inventoryitem", "stackable"}})
local l_meat_82u = make_ent(6005, "meat", 8.2, 0, {tags = {"_inventoryitem", "edible_MEAT"}})
local l_meat_untracked = make_ent(6006, "meat", 1.5, 0, {tags = {"_inventoryitem", "edible_MEAT"}}) -- loot_mode="none" or missing meta!
local l_meat_ok = make_ent(6007, "meat", 2.0, 0, {tags = {"_inventoryitem", "edible_MEAT"}})

local world_ents = {player_ent, frog, hound_aggro, hound_idle, werepig_aggro, monkey_idle, monkey_aggro, spider_ambush,
    l_meat_near_aggro_hound, l_meat_near_werepig, l_twigs_near_idle_monkey, l_twigs_near_aggro_monkey, l_meat_82u, l_meat_ok}
local ents_by_guid = {[6006] = l_meat_untracked}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local rpc_names = {[1]="DirectWalking",[2]="StopWalking",[3]="LeftClick",[4]="RightClick",[5]="AttackButton",[6]="UseItemFromInvTile",[7]="DropItemFromInvTile",[8]="MakeRecipeFromMenu",[9]="StopControl"}
local action_names = {[1]="WALKTO",[2]="ATTACK",[3]="EQUIP",[4]="UNEQUIP",[5]="PICKUP"}

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(name) if name == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x=x,y=y,z=z} end,
    BufferedAction = function(doer, target, action, invobject, pos) return {doer=doer,target=target,action=action,invobject=invobject,pos=pos} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"},
    CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,UseItemFromInvTile=6,DropItemFromInvTile=7,MakeRecipeFromMenu=8,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},EQUIP={code=3},UNEQUIP={code=4},PICKUP={code=5}},
    AllRecipes = {}, CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    TheWorld = {HasTag = function() return false end, state = {cycles=1,time=0.2,phase="day",season="autumn"}, Map = {IsPassableAtPoint = function() return true end}},
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                if e:IsValid() then
                    local ex, _, ez = e.Transform:GetWorldPosition()
                    if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
                end
            end
            return out
        end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then
                last_exchange_obs = jsonenv.decode(body)
                exchange_cb = cb
            elseif url:find(":8769/act") then
                sent_frames[#sent_frames + 1] = jsonenv.decode(body)
                local r = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                cb(jsonenv.encode_compliant(r), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2, a3, a4)
        local rec = {rpc = rpc_names[code] or tostring(code)}
        if rec.rpc == "LeftClick" then rec.action = action_names[a1] or a1; rec.guid = a4 and a4.GUID or nil end
        sent_rpcs[#sent_rpcs + 1] = rec
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn=noop,RemoveOnUpdateFn=noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local h = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 then
                if watchdog_tick == nil then watchdog_tick = fn else crl_task = fn end
            end
            return h
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- 1) P0-2 + #334 P1: Arm with loot_mode="none" while frog is present -> ground meat/twigs MUST NOT be emitted as ambient supply clutter or blanket-tagged as dropped_gear!
hound_idle._opts.valid = false -- first check aggro hound alone vs l_meat_near_aggro_hound!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "clear_hostiles", loot_mode = "none",
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "r10-0",
    },
}), true, 200)
crl_task()
clock = clock + 0.2; crl_task()
local f_none = sent_frames[#sent_frames]

-- Switch to loot_mode="all_drops" to check 3-way contested-loot parity (aggro hound=false, aggro werepig=true, idle monkey twigs=true, aggro monkey twigs=false)!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "clear_hostiles", loot_mode = "all_drops",
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "r10-1",
    },
}), true, 200)
crl_task()
clock = clock + 0.2; crl_task()
local f_parity = sent_frames[#sent_frames]

-- Switch to loot_mode="urgent_only" and verify P0-2 PICKUP_LOOT fail-closed on missing meta (6006), >8.0u (6005 at 8.2u), and full inv on 6007!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "clear_hostiles", loot_mode = "urgent_only", want_loot_urgent = {"meat"},
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "r10-2",
    },
}), true, 200)
local rpcs_before_pickup = #sent_rpcs
-- Try missing metadata GUID 6006 -> MUST fail CLOSED!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 36, loot_target_id = "6006"}
clock = clock + 0.5; crl_task()
-- Try 8.2u meat GUID 6005 -> MUST reject (> 8.0u)!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 36, loot_target_id = "6005"}
clock = clock + 0.5; crl_task()
-- Fill inventory before trying 2.0u meat 6007 -> MUST reject (capacity)!
inv_full_flag = true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 36, loot_target_id = "6007"}
clock = clock + 0.5; crl_task()
-- Now free inventory and retry 6007 -> MUST succeed!
inv_full_flag = false
clock = clock + 0.5; crl_task() -- refresh can_pickup_now=true
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 36, loot_target_id = "6007"}
clock = clock + 0.5; crl_task()
local pickup_rpcs = {}
for i = rpcs_before_pickup + 1, #sent_rpcs do
    if sent_rpcs[i].rpc == "LeftClick" and sent_rpcs[i].action == "PICKUP" then pickup_rpcs[#pickup_rpcs + 1] = sent_rpcs[i].guid end
end

-- 2) P1-11: DefendOnly unified clear predicate: awake targeting hound at 20u (<=22u) keeps defend_only active; moving it to 24u clears!
frog._opts.valid = false; werepig_aggro._opts.valid = false; monkey_idle._opts.valid = false; monkey_aggro._opts.valid = false
l_meat_near_aggro_hound._opts.valid = false; l_meat_near_werepig._opts.valid = false; l_twigs_near_idle_monkey._opts.valid = false
l_twigs_near_aggro_monkey._opts.valid = false; l_meat_82u._opts.valid = false; l_meat_ok._opts.valid = false
hound_aggro._opts.x = 20.0
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "rl", mode = "defend_only", loot_mode = "none",
        url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "r10-defend",
    },
}), true, 200)
clock = clock + 0.5; crl_task()
clock = clock + 0.5; crl_task()
exchange_tick()
local defend_active_at_20u = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
-- Move hound to 24u (>22u) -> must clear!
hound_aggro._opts.x = 24.0
clock = clock + 0.2; crl_task()
clock = clock + 0.5; crl_task()
exchange_tick()
local defend_after_24u = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- 3) P1-2a: Matching scoped disarm on active job_id MUST finish active MCP job as cancelled!
spider_ambush._opts.valid = true
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-sd-1", intent = "run"},
    command = {id = "job-sd-1", owner_id = "job-sd-1", verb = "attack", args = {target_id = "5007", backend = "rl", port = 8769, hz = 10}},
}), true, 200)
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", owner_id = "job-sd-1", intent = "run"},
    combat_mode = {active = false, backend = "legacy", disarm_activation_id = "job:job-sd-1"},
}), true, 200)
exchange_tick()
local scoped_disarm_job_results = last_exchange_obs.results
local scoped_disarm_job_active = last_exchange_obs.observation.combat_rl.active
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- 4) P1-2b: Matching scoped disarm on active ambush_triggered MUST clear ambush_armed=false so watchdog does NOT re-trigger!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = false, backend = "rl", ambush_armed = true, url = "http://127.0.0.1:8769/act", hz = 10},
}), true, 200)
clock = clock + 0.5; watchdog_tick()
exchange_tick()
local amb_act_id = last_exchange_obs.observation.combat_rl.activation_id
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = false, backend = "rl", ambush_armed = false, disarm_activation_id = amb_act_id},
}), true, 200)
clock = clock + 0.5; watchdog_tick()
exchange_tick()
local ambush_after_scoped_disarm = last_exchange_obs.observation.combat_rl

TEST_RESULT = jsonenv.encode_compliant({
    f_none = f_none,
    f_parity = f_parity,
    pickup_rpcs = pickup_rpcs,
    defend_active_at_20u = defend_active_at_20u,
    defend_after_24u = defend_after_24u,
    scoped_disarm_job_results = scoped_disarm_job_results,
    scoped_disarm_job_active = scoped_disarm_job_active,
    ambush_after_scoped_disarm = ambush_after_scoped_disarm,
})
`;

  const out = runLuaSandbox(jsonSource, luaScript);
  // #334 P1 + P0-2: Under loot_mode="none", ambient supply clutter (twigs/meat) MUST NOT be emitted into frame.loot, and frog presence MUST NOT blanket-tag ground items as dropped_gear!
  assert.equal(out.f_none.loot.length, 0, `#334 P1: loot_mode="none" must emit 0 ambient supply tokens, got ${JSON.stringify(out.f_none.loot)}`);
  assert.equal(out.f_parity.loot.some(l => l.dropped_gear === true), false, 'P0-2: frog presence alone must NEVER blanket-tag ground items as dropped_gear');
  // P1-5: 3-way contested-loot parity!
  const byId = Object.fromEntries(out.f_parity.loot.map(l => [l.id, l]));
  assert.equal(byId['6001'].contested_by_mob, false, 'P1-5: aggroed hound targeting player does NOT contest meat');
  assert.equal(byId['6002'].contested_by_mob, true, 'P1-5: aggroed werepig within 10u STILL contests meat');
  assert.equal(byId['6003'].contested_by_mob, true, 'P1-5: unaggroed normal monkey within 10u contests non-edible twigs');
  assert.equal(byId['6004'].contested_by_mob, false, 'P1-5: aggroed normal monkey targeting player does NOT contest twigs');
  // P0-2: PICKUP_LOOT failed CLOSED on missing meta (6006), rejected >8.0u (6005), rejected full inv, succeeded ONLY on legal 6007!
  assert.deepEqual(out.pickup_rpcs, [6007], `P0-2: expected ONLY legal PICKUP [6007], got ${JSON.stringify(out.pickup_rpcs)}`);
  // P1-11: DefendOnly unified 22u targeting / 14u hostile clear predicate!
  assert.equal(out.defend_active_at_20u, true, 'P1-11: DefendOnly MUST remain active when targeting mob is at 20u (<= 22u)');
  assert.equal(out.defend_after_24u, false, 'P1-11: DefendOnly MUST clear once targeting mob is at 24u (> 22u)');
  // P1-2: Scoped disarm finishes active MCP job as cancelled AND clears ambush_armed so ambush does not re-trigger!
  assert.equal(out.scoped_disarm_job_active, false);
  const sdRes = out.scoped_disarm_job_results.find(r => r.id === 'job-sd-1');
  assert.ok(sdRes && sdRes.status === 'cancelled', `P1-2: scoped disarm on active job_id MUST finish job as cancelled, got ${JSON.stringify(sdRes)}`);
  assert.equal(out.ambush_after_scoped_disarm.active, false, 'P1-2: scoped disarm on ambush MUST clear ambush_armed and NOT re-trigger');
  assert.equal(out.ambush_after_scoped_disarm.ambush_armed, false);

  // P1-1 & P2: server-operations.mjs & combat-trial.mjs regressions (beefalo stack-merge + 3-use pickaxe + non-light swap)!
  const huntLua = operationLua({ id: 'h-1', op: 'trial_spawn', run_id: 'r1', round_id: 'rd1', scenario: 'beefalo_meat_hunt', distance: 12, bearing: 0 }, { trial: true });
  assert.ok(huntLua.includes('count_hunt_items') && huntLua.includes('stacksizechange') && huntLua.includes('sample_loot_hunt'),
    'P1-1: beefalo_meat_hunt must track inventory delta across stacksizechange + overflow');
  const scoreLua = operationLua({ id: 's-1', op: 'trial_score', run_id: 'r1', round_id: 'rd1' }, { trial: true });
  assert.ok(scoreLua.includes('sample_loot_hunt'), 'P1-1: trial_score must sample loot_hunt delta before returning');
  const lowDurLua = operationLua({ id: 'ld-1', op: 'trial_spawn', run_id: 'r1', round_id: 'rd1', scenario: 'low_dur_weapon', distance: 12, bearing: 0 }, { trial: true });
  assert.ok(lowDurLua.includes('SetUses(3)') && lowDurLua.includes('pr == "torch" or pr == "lantern"'),
    'P2: low_dur_weapon must start with 3-use pickaxe and filter light equips out of weapon_swaps');
  const torchOnlySwap = scoreAttempt({
    scenario: 'low_dur_weapon', backend: 'rl',
    server: { kills: 1, player_kills: 1, hits: 0, damage: 0, healing: 0, player_dead: false, crafts: {}, weapon_swaps: [{ prefab: 'torch', elapsed: 1.0 }] },
    final: { player: { health: { current: 150 } }, inventory: { equipped: { hands: { prefab: 'torch', percent: 0.9 }, body: { prefab: 'armorwood', percent: 0.9 } } } },
    actionResults: [], timedOut: false,
    rlReceipt: { outcome: 'cleared', kills_observed: [{ target_id: 't1', prefab: 'tallbird' }] },
  });
  assert.equal(torchOnlySwap.outcome, 'failed', 'P2: low_dur_weapon must NOT pass on torch-only weapon swap');

  // P1-4 rev11: serve.py loot_hold handles sim_t=0.0, ignores can_see=False, does NOT restart on visibility flicker,
  // ordinary weapon swap (spear->cane), or a living mob walking out of 32u scan radius!
  let pyOut = null;
  try {
    pyOut = execFileSync(process.execPath, [join(project, 'scripts/map-python.mjs'), '-c', `
import json
from sim.combat_train.model import CombatActorCritic
from sim.combat_train.serve import CombatLivePolicyEngine
eng = CombatLivePolicyEngine(CombatActorCritic(), device='cpu', deterministic=True)
base = {'schema_version':'combat_v2','session':'s0','combat_gen':1,'lc':'in_game','goal':{'mode':'clear_hostiles','loot_mode':'urgent_only','want_loot_urgent':['meat']},'p':{'x':0,'z':0,'hp':150,'max_hp':150,'hands':'spear','head':None,'inv':{'free_slots':5,'meat_cnt':0,'spear_cnt':1,'footballhat_cnt':1,'items':[{'prefab':'cane','count':1},{'prefab':'footballhat','count':1}]}},'mobs':[],'hazards':[]}
m1 = {'id':'m1','prefab':'meat','x':2,'z':0,'kind':1,'urgent':True,'wanted':True,'can_pickup_now':True,'can_see':True}
m2 = {'id':'m2','prefab':'meat','x':3,'z':0,'kind':1,'urgent':True,'wanted':True,'can_pickup_now':True,'can_see':True}
far_mob = {'id':'99','prefab':'beefalo','x':30,'z':0,'dead':False,'hostile':False,'targeting':False}
# Start at sim_t = 0.0 (previously falsy in loot_hold_first_t or now_t!)
assert not eng.step({**base,'seq':1,'sim_t':0.0,'mobs':[far_mob],'loot':[m1, m2]})['handoff_ready']
assert not eng.step({**base,'seq':2,'sim_t':3.0,'mobs':[far_mob],'loot':[m1, m2]})['handoff_ready']
# P1-1 (#289): Swap cane<->spear with ownership-inclusive spear_cnt=1 AND equip stowed footballhat into empty head slot -> MUST NOT double-count or reset timer!
p_cane = {**base['p'], 'hands': 'cane', 'head': 'footballhat', 'inv': {'free_slots': 5, 'meat_cnt': 0, 'spear_cnt': 1, 'footballhat_cnt': 1, 'items': [{'prefab': 'spear', 'count': 1}]}}
assert not eng.step({**base,'p':p_cane,'seq':3,'sim_t':3.5,'mobs':[],'loot':[m1]})['handoff_ready']
# Swap back cane -> spear (spear_cnt=1) -> previously double-counted spear 1->2! MUST NOT reset timer!
p_spear2 = {**base['p'], 'hands': 'spear', 'head': 'footballhat', 'inv': {'free_slots': 5, 'meat_cnt': 0, 'spear_cnt': 1, 'footballhat_cnt': 1, 'items': [{'prefab': 'cane', 'count': 1}]}}
assert not eng.step({**base,'p':p_spear2,'seq':4,'sim_t':4.5,'mobs':[],'loot':[m1, m2]})['handoff_ready']
# At 6.2s + 0.5s clear_since -> MUST hand off (timer never restarted!)
eng.step({**base,'p':p_spear2,'seq':5,'sim_t':6.2,'mobs':[],'loot':[m1, m2]})
r_done = eng.step({**base,'p':p_spear2,'seq':6,'sim_t':6.7,'mobs':[],'loot':[m1, m2]})
assert r_done['handoff_ready'], f'Expected handoff after 6s without swap/walkout/flicker reset, got {r_done}'
# Hidden item (can_see=False) at 5u MUST NOT hold handoff!
eng2 = CombatLivePolicyEngine(CombatActorCritic(), device='cpu', deterministic=True)
hidden = {'id':'h1','prefab':'meat','x':5,'z':0,'kind':1,'urgent':True,'wanted':True,'can_pickup_now':False,'can_see':False}
eng2.step({**base,'seq':1,'sim_t':1.0,'loot':[hidden]})
r_vis = eng2.step({**base,'seq':2,'sim_t':1.5,'loot':[hidden]})
assert r_vis['handoff_ready'], f'Expected can_see=False item not to hold handoff, got {r_vis}'
print(json.dumps({'ok': True}))
`], { cwd: project, encoding: 'utf8', stdio: ['pipe', 'pipe', 'pipe'] });
  } catch (err) {
    if (!/No module named|python|ENOENT/i.test(String(err.stderr ?? err.message))) throw err;
  }
  if (pyOut) assert.equal(JSON.parse(pyOut.trim()).ok, true);

  // P1-2 rev11: bridge.setCombatMode scoped ambush disarm omitting ambush_armed MUST default ambush_armed=false!
  const ambBridge = new GameBridge();
  ambBridge.exchange({
    session: 's-amb', seq: 1, lifecycle: 'in_game',
    observation: {
      lifecycle: 'in_game',
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      combat_rl: { active: true, backend: 'rl', ambush_armed: true, ambush_triggered: true, activation_id: 'ambush:2' },
    },
    results: [],
  });
  ambBridge.combatMode.backend = 'rl';
  ambBridge.combatMode.ambush_armed = true;
  const disarmedAmb = ambBridge.setCombatMode({ active: false, combat_backend: 'rl', expected_activation_id: 'ambush:2', expected_session: 's-amb' });
  assert.equal(disarmedAmb.ambush_armed, false, 'rev11: scoped ambush disarm omitting ambush_armed MUST default ambush_armed=false');
});

test('Adapter 0.22.0 combat_backend="lua": 15 Hz in-frame int8 RK E2E (0 HTTP calls), trailmix edible_by_mobs, missing-weights fail-fast, MCP/bridge routing, and verifyLuaPolicy', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  // 1) Load the committed dual-shard combat_surface_weights.lua bundle directly
  const root = await mkdtemp(join(tmpdir(), 'dst-combat-lua-'));
  let weightsSource = null;
  let exportedMeta = null;
  try {
    weightsSource = readFileSync(join(project, 'mod/scripts/dst_mcp/combat_surface_weights.lua'), 'utf8');
    const shaM = weightsSource.match(/weights_sha256\s*=\s*"([0-9a-fA-F]{64})"/);
    const archM = weightsSource.match(/arch_variant\s*=\s*"([^"]+)"/);
    const obsM = weightsSource.match(/obs_schema_hash\s*=\s*"(0x[0-9a-fA-F]+)"/);
    const engM = weightsSource.match(/engine_fingerprint\s*=\s*"(0x[0-9a-fA-F]+)"/);
    exportedMeta = {
      weights_sha256: shaM?.[1]?.toLowerCase() ?? null,
      arch_variant: archM?.[1] ?? null,
      obs_schema_hash: obsM?.[1]?.toLowerCase() ?? '0xa80246017155474f',
      engine_fingerprint: engM?.[1]?.toLowerCase() ?? '0xefc7d59bdea84cfa',
    };

    const runtimeSource = readFileSync(join(project, 'mod/scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8');

    const runLuaBackendSandbox = (includeWeights) => {
      const L = lauxlib.luaL_newstate();
      lualib.luaL_openlibs(L);
      lua.lua_pushstring(L, to_luastring(jsonSource));
      lua.lua_setglobal(L, to_luastring('DST_JSON_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/modmain.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('MODMAIN_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/control.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('CONTROL_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/catalog_data.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('CATALOG_DATA_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/ruins_actions.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('RUINS_ACTIONS_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/ag_host.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('AG_HOST_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/combat_host.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('COMBAT_HOST_SOURCE'));
      lua.lua_pushstring(L, to_luastring(readFileSync(join(project, 'mod/scripts/dst_mcp/cooking.lua'), 'utf8')));
      lua.lua_setglobal(L, to_luastring('COOKING_SOURCE'));
      lua.lua_pushstring(L, to_luastring(runtimeSource));
      lua.lua_setglobal(L, to_luastring('LUA_RUNTIME_SOURCE'));
      if (includeWeights && weightsSource) {
        lua.lua_pushstring(L, to_luastring(weightsSource));
        lua.lua_setglobal(L, to_luastring('LUA_WEIGHTS_SOURCE'));
      }
      const script = `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 200.0
local postinit, exchange_tick, crl_task, crl_period = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local http_act_calls = 0
local sent_rpcs = {}
local function noop() end

local function make_item(guid, prefab, pct, stack)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end, HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end}}},
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 40 end, IsFull = function() return false end} or nil,
        },
    }
end

local it_spear = make_item(101, "spear", 0.90)
local it_armor = make_item(102, "armorwood", 0.90)
local it_hat = make_item(103, "footballhat", 0.90)
local px, pz = 0.0, 0.0
local spider_dead = false
local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return (ox - px)^2 + (oz - pz)^2 end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 0 end, GetMaxMoisture = function() return 100 end,
    IsInLight = function() return true end, LightWatcher = {GetLightValue = function() return 1.0 end},
    Transform = {GetWorldPosition = function() return px, 0, pz end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1.0 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = it_spear, body = it_armor, head = it_hat} end,
            GetEquippedItem = function(_, s) if s == "hands" then return it_spear elseif s == "body" then return it_armor elseif s == "head" then return it_hat end return nil end,
            GetItems = function() return {} end,
        },
    },
}

local spider = {
    GUID = 5001, prefab = "spider",
    IsValid = function() return true end, GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) if tg == "isdead" then return spider_dead end return tg == "hostile" or tg == "monster" end,
    Transform = {GetWorldPosition = function() return 5.0, 0, 0.0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local werepig = {
    GUID = 5002, prefab = "pigman",
    IsValid = function() return not spider_dead end, GetDisplayName = function() return "Werepig" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "werepig" or tg == "hostile" end,
    Transform = {GetWorldPosition = function() return 0.0, 0, 7.0 end, GetRotation = function() return 0 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local trailmix_valid = true
local l_trailmix = {
    GUID = 6001, prefab = "trailmix",
    IsValid = function() return trailmix_valid end, GetDisplayName = function() return "Trail Mix" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "_inventoryitem" end,
    Transform = {GetWorldPosition = function() return 0.0, 0, 4.0 end, GetRotation = function() return 0 end},
    GetPhysicsRadius = function() return 0.25 end,
}

local world_ents = {player_ent, spider, werepig, l_trailmix}
local ents_by_guid = {}
for _, e in ipairs(world_ents) do ents_by_guid[e.GUID] = e end

local loaded_mods = {}
local G
G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, string = string, tostring = tostring, type = type, rawget = rawget,
    loadstring = load, load = load, json = jsonenv, FRAMES = 1 / 30,
    require = function(name)
        if name == "screens/redux/scrapbookdata" then return {} end
        if name == "dst_mcp/combat_lua_runtime" then
            if not loaded_mods[name] then
                local r_env = setmetatable({GLOBAL = G}, {__index = _G})
                loaded_mods[name] = assert(load(LUA_RUNTIME_SOURCE, "@mod/scripts/dst_mcp/combat_lua_runtime.lua", "t", r_env))()
            end
            return loaded_mods[name]
        end
        if name == "dst_mcp/combat_surface_weights" then
            if LUA_WEIGHTS_SOURCE == nil then error("module 'dst_mcp/combat_surface_weights' not found") end
            if not loaded_mods[name] then
                loaded_mods[name] = assert(load(LUA_WEIGHTS_SOURCE, "@mod/scripts/dst_mcp/combat_surface_weights.lua", "t", {}))()
            end
            return loaded_mods[name]
        end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    Vector3 = function(x, y, z) return {x=x,y=y,z=z} end,
    BufferedAction = function(doer, target, action, invobject, pos) return {doer=doer,target=target,action=action,invobject=invobject,pos=pos} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"},
    CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,UseItemFromInvTile=6,DropItemFromInvTile=7,MakeRecipeFromMenu=8,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},EQUIP={code=3},UNEQUIP={code=4},PICKUP={code=5}},
    AllRecipes = {}, CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    TheWorld = {HasTag = function() return false end, state = {cycles=1,time=0.2,phase="day",season="autumn"}, Map = {IsPassableAtPoint = function() return true end}},
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                if e:IsValid() then
                    local ex, _, ez = e.Transform:GetWorldPosition()
                    if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
                end
            end
            return out
        end,
        QueryServer = function(_, url, cb, method, body)
            if url:find(":8766/exchange") then last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then http_act_calls = http_act_calls + 1; cb("{}", true, 200) end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2) sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = a1, a2 = a2} end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn=noop,RemoveOnUpdateFn=noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            local h = {Cancel = function() end}
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn; crl_period = period end
            return h
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- Pre-warm combat_backend="lua" (without hz -> must auto-default to 15 Hz!)
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = false, backend = "lua", ambush_armed = false},
}), true, 200)
exchange_tick()
local prewarm_snap = last_exchange_obs.observation.combat_rl

-- Arm engage_target on spider 5001 (omitting hz -> must schedule 15 Hz = 1.85*FRAMES)
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {
        active = true, backend = "lua", mode = "engage_target", target_ids = {"5001"},
        loot_mode = "wanted", want_loot_optional = {"trailmix"},
        activation_id = "lua-e2e-1",
    },
}), true, 200)
exchange_tick()
local armed_snap = last_exchange_obs.observation.combat_rl
local armed_err = last_exchange_obs.observation.last_error
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

local after_steps_snap, after_steps_err, after_kill_snap, after_resync_snap = nil, nil, nil, nil
if crl_task then
    for i = 1, 4 do
        crl_task()
        clock = clock + (1 / 15)
    end
    exchange_tick()
    after_steps_snap = last_exchange_obs.observation.combat_rl
    after_steps_err = last_exchange_obs.observation.last_error
    exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
    -- Kill spider + despawn werepig -> while wanted trailmix remains at 4u, 6s loot hold keeps backend="lua" active!
    spider_dead = true
    crl_task()
    clock = clock + 0.5
    crl_task()
    exchange_tick()
    after_kill_hold_snap = last_exchange_obs.observation.combat_rl
    exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
    -- Pick up trailmix -> advance >0.4s -> verify clean handoff receipt!
    trailmix_valid = false
    crl_task()
    clock = clock + 0.5
    crl_task()
    exchange_tick()
    after_kill_snap = last_exchange_obs.observation.combat_rl
    -- Resync same completed activation_id -> must NOT restart!
    exchange_cb(jsonenv.encode_compliant({
        ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
        combat_mode = {active = true, backend = "lua", mode = "engage_target", target_ids = {"5001"}, activation_id = "lua-e2e-1"},
    }), true, 200)
    exchange_tick()
    after_resync_snap = last_exchange_obs.observation.combat_rl
else
    -- Missing-weights case: resync same activation_id -> must NOT re-emit receipt!
    exchange_tick()
    exchange_cb(jsonenv.encode_compliant({
        ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
        combat_mode = {active = true, backend = "lua", mode = "engage_target", target_ids = {"5001"}, activation_id = "lua-e2e-1"},
    }), true, 200)
    exchange_tick()
    after_resync_snap = last_exchange_obs.observation.combat_rl
end

TEST_RESULT = jsonenv.encode_compliant({
    prewarm = prewarm_snap,
    armed = armed_snap,
    armed_err = armed_err,
    crl_period = crl_period,
    http_act_calls = http_act_calls,
    rpc_count = #sent_rpcs,
    after_steps = after_steps_snap,
    after_steps_err = after_steps_err,
    after_kill_hold = after_kill_hold_snap,
    after_kill = after_kill_snap,
    after_resync = after_resync_snap,
})
`;
      const status = lauxlib.luaL_dostring(L, to_luastring(script));
      const err = status === 0 ? '' : to_jsstring(lua.lua_tostring(L, -1));
      assert.equal(status, 0, err);
      lua.lua_getglobal(L, to_luastring('TEST_RESULT'));
      return JSON.parse(to_jsstring(lua.lua_tostring(L, -1)));
    };

    // 2) Full 15 Hz in-frame Lua E2E (when Python/torch exported weights)
    if (weightsSource && exportedMeta) {
      const okOut = runLuaBackendSandbox(true);
      assert.equal(okOut.prewarm.backend, 'lua');
      assert.equal(okOut.prewarm.hz, 15, 'switching to backend="lua" without explicit hz must default to policy_hz=15');
      assert.equal(okOut.prewarm.lua.ready, true);
      assert.equal(okOut.prewarm.lua.shard, 'surface');
      assert.equal(okOut.prewarm.lua.obs_schema_version, 'combat_v2');
      assert.equal(okOut.prewarm.lua.obs_schema_hash, '0xa80246017155474f');
      assert.equal(okOut.prewarm.lua.engine_fingerprint, '0xefc7d59bdea84cfa');
      assert.equal(okOut.prewarm.lua.weights_sha256, exportedMeta.weights_sha256);
      assert.equal(okOut.prewarm.lua.arch_variant, exportedMeta.arch_variant);
      assert.equal(okOut.armed.active, true);
      assert.ok(okOut.crl_period >= 0.060 && okOut.crl_period <= 0.063, `15 Hz Lua period must be 1.85*FRAMES (~0.0617s), got ${okOut.crl_period}`);
      assert.equal(okOut.http_act_calls, 0, 'combat_backend="lua" must make ZERO HTTP calls to :8769/act');
      assert.equal(okOut.after_steps_err, undefined, `unexpected Lua step error: ${okOut.after_steps_err}`);
      assert.equal(okOut.after_steps.rtt.samples, 4, '4 synchronous Lua steps must record 4 latency samples');
      assert.equal(okOut.after_kill_hold.active, true, 'combat_backend="lua" must hold handoff while wanted reachable trailmix remains');
      assert.equal(okOut.after_kill.active, false);
      assert.equal(okOut.after_kill.last_receipt.outcome, 'cleared');
      assert.equal(okOut.after_kill.last_receipt.handoff_reason, 'targets_eliminated');
      assert.equal(okOut.after_kill.last_receipt.backend, 'lua');
      assert.equal(okOut.after_kill.last_receipt.lua.ready, true);
      assert.equal(okOut.after_kill.last_receipt.kills_observed[0].target_id, '5001');
      assert.equal(okOut.after_resync.active, false, 'resyncing completed lua activation_id must NOT restart');

      // verifyLuaPolicy accepts valid lua metadata and rejects mismatched hashes
      const verified = await verifyLuaPolicy(okOut.prewarm.lua, {
        expectedHashes: { obs_schema_hash: '0xa80246017155474f', engine_fingerprint: '0xefc7d59bdea84cfa' },
        expectedWeightsSha256: exportedMeta.weights_sha256,
      });
      assert.equal(verified.weights_sha256, exportedMeta.weights_sha256);
      await assert.rejects(() => verifyLuaPolicy(okOut.prewarm.lua, {
        expectedHashes: { obs_schema_hash: '0xdeadbeef', engine_fingerprint: '0xefc7d59bdea84cfa' },
        expectedWeightsSha256: exportedMeta.weights_sha256,
      }), /obs_schema_hash/);
      await assert.rejects(() => verifyLuaPolicy(okOut.prewarm.lua, {
        expectedHashes: { obs_schema_hash: '0xa80246017155474f', engine_fingerprint: '0xdeadbeef' },
        expectedWeightsSha256: exportedMeta.weights_sha256,
      }), /engine_fingerprint/);
    }

    // 3) Missing weights fail-fast test (always runs even without Python!)
    const missOut = runLuaBackendSandbox(false);
    assert.equal(missOut.prewarm.lua.ready, false);
    assert.match(missOut.prewarm.lua.error, /combat_surface_weights\.lua/);
    assert.equal(missOut.armed.active, false);
    assert.equal(missOut.armed.last_receipt.outcome, 'cancelled');
    assert.match(missOut.armed.last_receipt.handoff_reason, /lua_policy_unavailable/);
    assert.equal(missOut.after_resync.last_receipt.receipt_seq, missOut.armed.last_receipt.receipt_seq, 'missing-weights resync must not spam receipts');
    await assert.rejects(() => verifyLuaPolicy(missOut.prewarm.lua), /combat_surface_weights\.lua/);

    // 4) trailmix edible_by_mobs (P2 #280): trailmix near aggroed werepig MUST flag contested_by_mob=true!
    const trailOut = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()
local clock, real_clock, postinit, exchange_tick, crl_task, exchange_cb, last_exchange_obs = 50.0, 200.0, nil, nil, nil, nil, nil
local frames = {}
local function noop() end
local player_ent = {
    GUID = 1001, prefab = "wilson", IsValid = function() return true end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return ox*ox + oz*oz end,
    GetPhysicsRadius = function() return 0.5 end, IsInLight = function() return true end, LightWatcher = {GetLightValue = function() return 1 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
    replica = {
        health = {GetCurrent = function() if throw_health_getter then error("broken_health_replica") end return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end},
    },
}
local werepig = {
    GUID = 5002, prefab = "pigman", IsValid = function() return true end, GetDisplayName = function() return "Werepig" end,
    entity = {IsVisible = function() return true end}, HasTag = function(_, tg) return tg == "werepig" or tg == "hostile" end,
    Transform = {GetWorldPosition = function() return 0, 0, 6 end, GetRotation = function() return 0 end},
    GetPhysicsRadius = function() return 0.5 end, AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local trailmix = {
    GUID = 6001, prefab = "trailmix", IsValid = function() return true end, GetDisplayName = function() return "Trail Mix" end,
    entity = {IsVisible = function() return true end}, HasTag = function(_, tg) return tg == "_inventoryitem" end,
    Transform = {GetWorldPosition = function() return 0, 0, 3 end, GetRotation = function() return 0 end},
}
local ents = {player_ent, werepig, trailmix}
local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end, walltime = function() return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end, BufferedAction = function() return {} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"}, CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},PICKUP={code=5}}, AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    Ents = {[1001]=player_ent,[5002]=werepig,[6001]=trailmix}, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end}, TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    TheWorld = {HasTag = function() return false end, state = {cycles=1,time=0.2,phase="day",season="autumn"}, Map = {IsPassableAtPoint = function() return true end}},
    TheSim = {
        FindEntities = function() return ents end,
        QueryServer = function(_, url, cb, _, body)
            if url:find(":8766/exchange") then last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then frames[#frames + 1] = jsonenv.decode(body); cb('{"ok":true,"active":true,"move":0,"verb":0}', true, 200) end
        end,
    },
    CanEntitySeeTarget = function() return true end, SendRPCToServer = noop, OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn=noop,RemoveOnUpdateFn=noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
local modenv
modenv = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end, modimport = function(p) assert(load(p:find("control") and CONTROL_SOURCE or p:find("catalog_data") and CATALOG_DATA_SOURCE or p:find("ruins_actions") and RUINS_ACTIONS_SOURCE or p:find("ag_host") and AG_HOST_SOURCE or p:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE, "@"..p, "t", modenv))() end}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()
exchange_tick()
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}, combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", loot_mode = "wanted", want_loot_optional = {"trailmix"}, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "tm-1"}}), true, 200)
crl_task()
TEST_RESULT = jsonenv.encode_compliant({loot = frames[1].loot})
`);
    const tm = trailOut.loot.find(l => l.prefab === 'trailmix');
    assert.ok(tm && tm.contested_by_mob === true, '#280 P2: trailmix must be treated as mob-edible (contested near werepig)');

    // 5) MCP dst_combat_mode / dst_attack / GameBridge / scoreHerdSplit wiring for backend="lua"
    const bridge = new GameBridge();
    bridge.exchange({
      session: 's-lua', seq: 1, lifecycle: 'in_game',
      observation: {
        lifecycle: 'in_game',
        player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
        mobs: [
          { target_id: '5001', prefab: 'spider', x: 5, z: 0, distance: 5, attackable: true, hostile: true },
          { target_id: '9001', prefab: 'minotaur', x: 10, z: 0, distance: 10, attackable: true, hostile: true },
        ],
      },
      results: [],
    });
    const mcp = createMcp(bridge);
    const [clientTransport, serverTransport] = InMemoryTransport.createLinkedPair();
    const mcpClient = new Client({ name: 'test-lua-backend', version: '1.0.0' });
    await Promise.all([mcp.connect(serverTransport), mcpClient.connect(clientTransport)]);

    const armedLua = await mcpClient.callTool({
      name: 'dst_combat_mode',
      arguments: { active: true, combat_backend: 'lua', mode: 'engage_target', target_ids: ['5001'] },
    });
    assert.ok(!armedLua.isError);
    assert.equal(armedLua.structuredContent.backend, 'lua');
    assert.equal(armedLua.structuredContent.hz, 15, 'dst_combat_mode(combat_backend="lua") must default hz=15');
    await mcpClient.callTool({ name: 'dst_combat_mode', arguments: { active: false, combat_backend: 'lua' } });

    const agReject = await mcpClient.callTool({
      name: 'dst_attack',
      arguments: { target_id: '9001', backend: 'lua' },
    });
    assert.equal(agReject.isError, true, 'dst_attack(backend="lua") must reject Ancient Guardian minotaur');

    const herdLua = scoreHerdSplit('beefalo_pair', { client_ids: ['1', '2'], client_deaths: ['1', '2'], events: [] }, {
      herd: { both_chased: true, same_herd: true, split_seen: true, hits_after_split: 2, group_hits: 0, group_hits_after_split: 0, first_split_hit_partner_distance: 35 },
    }, { backend: 'lua' });
    assert.equal(herdLua.complete, true);
    assert.equal(herdLua.backend, 'lua');

    await mcpClient.close();
  } finally {
    await rm(root, { recursive: true, force: true });
  }
});

test('Adapter 0.22.1 (#289) regressions: P1-2 legacy attack under neural backend, P1-3 throwing step_frame cancels job, P1-4 ambush/receipt cleanliness, P1-5 warm-up session immutability, P2 hz & weights_sha256', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  // 1) Lua sandbox: P1-2 (dst_attack legacy while backend="lua"), P1-3 (throwing step_frame cancels MCP job),
  //    P1-4 (no stats leaked on failed Lua start + ambush disarms cleanly without suspending active walk),
  //    P2 (modimport fallback setting DST_MCP_CombatLuaWeights without returning value).
  const luaOut = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 200.0
local G
local postinit, exchange_tick, crl_task, combat_update_fn = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local stop_calls, legacy_attack_calls = 0, 0
local throw_step = false
local throw_health_getter = false
local weights_available = false
local function noop() end

local it_spear = {
    GUID = 101, prefab = "spear", IsValid = function() return true end, HasTag = function() return false end,
    GetDisplayName = function() return "Spear" end,
    replica = {inventoryitem = {classified = {percentused = {value = function() return 90 end}}}},
}
local player_ent = {
    GUID = 1001, prefab = "wilson", IsValid = function() return true end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return ox*ox + oz*oz end,
    GetPhysicsRadius = function() return 0.5 end, IsInLight = function() return true end, LightWatcher = {GetLightValue = function() return 1 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false,
            ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = function() stop_calls = stop_calls + 1 end,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
            DoAction = function(_, ba) if ba and ba.action and ba.action.id == "ATTACK" then legacy_attack_calls = legacy_attack_calls + 1 end end,
        },
        playeractionpicker = {
            GetLeftClickActions = function(_, pos, tgt)
                if tgt and tgt.prefab == "spider" then return {{action = G.ACTIONS.ATTACK, target = tgt, pos = pos}} end
                return {}
            end,
            GetRightClickActions = function() return {} end,
            SortActionList = function(_, acts, tgt)
                local out = {}
                for i, a in ipairs(acts or {}) do out[i] = {action = a, target = tgt} end
                return out
            end,
        },
    },
    replica = {
        health = {GetCurrent = function() if throw_health_getter then error("broken_health_replica") end return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        combat = {CanTarget = function() return true end, GetAttackRangeWithWeapon = function() return 3.0 end, InCooldown = function() return false end, MinAttackPeriod = function() return 0.4 end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = it_spear} end,
            GetEquippedItem = function(_, s) return s == "hands" and it_spear or nil end,
            GetItems = function() return {} end,
        },
    },
}
local spider_dead, spider_attacking = false, true
local spider = {
    GUID = 5001, prefab = "spider", IsValid = function() return true end, GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) if tg == "isdead" then return spider_dead elseif tg == "attack" then return spider_attacking end return tg == "hostile" or tg == "monster" end,
    Transform = {GetWorldPosition = function() return 2.2, 0, 0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local ents = {player_ent, spider}
G = setmetatable({
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, string = string, tostring = tostring, type = type, rawget = rawget, json = jsonenv, FRAMES = 1/30,
    require = function(n)
        if n == "screens/redux/scrapbookdata" then return {} end
        if n == "dst_mcp/combat_lua_runtime" or n == "dst_mcp/combat_surface_weights" or n == "dst_mcp/combat_caves_weights" then error("force modimport fallback") end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end,
    BufferedAction = function(d,t,a,i,p) return {doer=d,target=t,action=a,invobject=i,pos=p} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"}, CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,StopControl=9},
    ACTIONS = {WALKTO={id="WALKTO",code=1},ATTACK={id="ATTACK",code=2},PICKUP={id="PICKUP",code=5}},
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    Ents = {[1001]=player_ent,[5001]=spider}, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end}, TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    TheWorld = {HasTag = function() return false end, state = {cycles=1,time=0.2,phase="day",season="autumn"}, Map = {IsPassableAtPoint = function() return true end}},
    TheSim = {
        FindEntities = function() return ents end,
        QueryServer = function(_, url, cb, _, body)
            if url:find(":8766/exchange") then last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then cb('{"ok":true,"active":true,"move":0,"verb":0}', true, 200) end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1)
        if code == 2 then stop_calls = stop_calls + 1
        elseif code == 3 and a1 == 2 then legacy_attack_calls = legacy_attack_calls + 1
        elseif code == 5 then legacy_attack_calls = legacy_attack_calls + 1 end
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = function(_, fn) combat_update_fn = fn end, RemoveOnUpdateFn = function() combat_update_fn = nil end}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}, {
    __index = function(_, k)
        if k == "DST_MCP_CombatLua" or k == "DST_MCP_CombatLuaWeights" or k == "DST_MCP_CombatSurfaceWeights" or k == "DST_MCP_CombatCavesWeights" or k == "DST_MCP_Control" then
            error("variable '" .. tostring(k) .. "' is not declared")
        end
        return nil
    end,
})
local modenv
modenv = setmetatable({
    GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        if path:find("combat_lua_runtime") then
            modenv.DST_MCP_CombatLua = {
                create_engine = function(spec)
                    return {
                        reset = noop,
                        step_frame = function()
                            if throw_step then error("boom_step") end
                            return {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0, latency_ms = 1.0}
                        end,
                        info = {
                            arch_variant = "cross_attn_lr_gru", actor_params = 89800,
                            weights_sha256 = spec.weights_sha256, policy_hz = spec.policy_hz, load_ms = 12.0,
                            obs_schema_version = spec.obs_schema_version, obs_schema_hash = spec.obs_schema_hash,
                            engine_fingerprint = spec.engine_fingerprint,
                        },
                    }
                end,
            }
            return nil -- Build 768999 modimport discards return values!
        elseif path:find("combat_surface_weights") or path:find("combat_caves_weights") then
            if not weights_available then error("missing weights") end
            modenv.DST_MCP_CombatLuaWeights = {
                obs_schema_version = "combat_v2",
                obs_schema_hash = "0xa80246017155474f",
                engine_fingerprint = "0xefc7d59bdea84cfa",
                weights_sha256 = string.rep("b", 64),
                policy_hz = 15,
            }
            return nil -- Build 768999 modimport discards return values!
        end
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}, {
    __index = function(_, k)
        if k == "DST_MCP_CombatLua" or k == "DST_MCP_CombatLuaWeights" or k == "DST_MCP_CombatSurfaceWeights" or k == "DST_MCP_CombatCavesWeights" or k == "DST_MCP_Control" then
            error("variable '" .. tostring(k) .. "' is not declared")
        end
        return nil
    end,
})
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- A) P1-4 + #295 P1 #1: Missing Lua weights + armed ambush while Wilson has an active move_to -> check_ambush MUST disarm ambush_armed=false WITHOUT calling stop_player, AND subsequent inactive /exchange sync sending ambush_armed=true MUST NOT re-arm while lua_error ~= nil!
exchange_tick()
assert(not last_exchange_obs.observation.observation_failed, "observe failed: " .. tostring(last_exchange_obs.observation.last_error))
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "mv-1", intent = "run"},
    command = {id = "mv-1", owner_id = "mv-1", verb = "move_to", args = {x = 10, z = 0}},
    combat_mode = {active = false, backend = "lua", ambush_armed = true},
}), true, 200)
local stops_before_ambush = stop_calls
if combat_update_fn then combat_update_fn() end
local stops_after_ambush = stop_calls
exchange_tick()
local ambush_disarmed_snap = last_exchange_obs.observation.combat_rl
-- Follow-up inactive poll from bridge still sending ambush_armed=true MUST stay disarmed while lua_error ~= nil!
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "mv-1", intent = "run"},
    combat_mode = {active = false, backend = "lua", ambush_armed = true},
}), true, 200)
exchange_tick()
local ambush_after_poll_snap = last_exchange_obs.observation.combat_rl
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    command = {id = "st-0", verb = "stop", args = {}},
}), true, 200)

-- B) P1-4 receipt cleanliness: run a quick RL encounter (steps > 0), then fail Lua start -> cancelled receipt MUST NOT leak prior steps/kills!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"5001"}, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "prev-rl"},
}), true, 200)
crl_task(); crl_task()
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "lua", mode = "engage_target", target_ids = {"5001"}, activation_id = "fail-lua-1"},
}), true, 200)
exchange_tick()
local failed_lua_receipt = last_exchange_obs.observation.combat_rl.last_receipt
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- C) Adapter 0.23.0: Explicit dst_attack(backend="legacy") fails fast cleanly (legacy combat.lua retired)
spider_attacking = false
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "leg-1", intent = "run"},
    command = {id = "leg-1", owner_id = "leg-1", verb = "attack", args = {target_id = "5001", backend = "legacy"}},
}), true, 200)
exchange_tick()
local leg_results = last_exchange_obs.results
local leg_err = last_exchange_obs.observation.last_error
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
}), true, 200)

-- D) P2 modimport fallback + P1-3 throwing step_frame + #295 P1 #2 throwing crl_build_receipt STILL stops encounter and cancels MCP job!
weights_available = true
throw_step = true
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "lua-job-1", intent = "run"},
    command = {id = "lua-job-1", owner_id = "lua-job-1", verb = "attack", args = {target_id = "5001", backend = "lua"}},
}), true, 200)
crl_task()
exchange_tick()
local after_throw_obs = last_exchange_obs
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)

-- E) #295 P1 #2: Even when health:GetCurrent() throws inside crl_build_receipt during tick cleanup, crl_finish_encounter MUST still stop & cancel MCP job!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", owner_id = "lua-job-2", intent = "run"},
    command = {id = "lua-job-2", owner_id = "lua-job-2", verb = "attack", args = {target_id = "5001", backend = "lua"}},
}), true, 200)
throw_health_getter = true
crl_task()
throw_health_getter = false
exchange_tick()
local after_broken_receipt_obs = last_exchange_obs

TEST_RESULT = jsonenv.encode_compliant({
    stops_before_ambush = stops_before_ambush,
    stops_after_ambush = stops_after_ambush,
    ambush_armed_after_fail = ambush_disarmed_snap.ambush_armed,
    ambush_armed_after_poll = ambush_after_poll_snap.ambush_armed,
    failed_lua_receipt = failed_lua_receipt,
    leg_results = leg_results,
    leg_err = leg_err,
    after_throw_active = after_throw_obs.observation.combat_rl.active,
    after_throw_receipt = after_throw_obs.observation.combat_rl.last_receipt,
    after_throw_results = after_throw_obs.results,
    after_broken_active = after_broken_receipt_obs.observation.combat_rl.active,
    after_broken_receipt = after_broken_receipt_obs.observation.combat_rl.last_receipt,
    after_broken_results = after_broken_receipt_obs.results,
    modimport_lua_ready = after_throw_obs.observation.combat_rl.lua.ready,
})
`);
  assert.equal(luaOut.stops_after_ambush, luaOut.stops_before_ambush, 'P1-4: failed Lua ambush MUST NOT call stop_player / suspend active move');
  assert.equal(luaOut.ambush_armed_after_fail, false, 'P1-4: failed Lua ambush MUST disarm ambush_armed=false');
  assert.equal(luaOut.ambush_armed_after_poll, false, '#295 P1 #1: follow-up inactive /exchange poll MUST NOT re-arm ambush while lua_error ~= nil');
  assert.equal(luaOut.failed_lua_receipt.outcome, 'cancelled');
  assert.equal(luaOut.failed_lua_receipt.steps, 0, 'P1-4: failed Lua start receipt must reset prior encounter steps=0');
  assert.equal(luaOut.failed_lua_receipt.rtt.samples, 0, 'P1-4: failed Lua start receipt must reset prior encounter rtt.samples=0');
  const legRes = (luaOut.leg_results ?? []).find(r => r.id === 'leg-1');
  assert.ok(legRes && legRes.status === 'failed' && /retired/i.test(legRes.error ?? ''), `Adapter 0.23.0: dst_attack(backend="legacy") must fail fast after combat.lua retirement, got ${JSON.stringify(legRes)}`);
  assert.equal(luaOut.modimport_lua_ready, true, 'P2: Build 768999 modimport fallback setting DST_MCP_CombatLuaWeights (returning nil) must load cleanly');
  assert.equal(luaOut.after_throw_active, false, 'P1-3: throwing step_frame must terminate encounter immediately');
  assert.equal(luaOut.after_throw_receipt.outcome, 'cancelled');
  assert.match(luaOut.after_throw_receipt.handoff_reason, /combat_lua_step_failed/);
  const cancelledJob = luaOut.after_throw_results.find(r => r.id === 'lua-job-1');
  assert.ok(cancelledJob && cancelledJob.status === 'cancelled', `P1-3: throwing step_frame must cancel MCP job immediately, got ${JSON.stringify(cancelledJob)}`);
  assert.equal(luaOut.after_broken_active, false, '#295 P1 #2: throwing crl_build_receipt MUST still stop encounter');
  assert.equal(luaOut.after_broken_receipt.outcome, 'cancelled');
  assert.match(luaOut.after_broken_receipt.receipt_error, /broken_health_replica/);
  const cancelledJob2 = luaOut.after_broken_results.find(r => r.id === 'lua-job-2');
  assert.ok(cancelledJob2 && cancelledJob2.status === 'cancelled', `#295 P1 #2: throwing crl_build_receipt MUST still cancel MCP job, got ${JSON.stringify(cancelledJob2)}`);

  // 1b) #295 P2 + #334 P2: combat_lua_runtime.lua MUST require numeric qweight_bytes AND map SGtallbird idle_blink/hungry -> ANIM_IDLE(0)!
  const runtimeSrc = readFileSync(join(project, 'mod/scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8');
  const qwbL = lauxlib.luaL_newstate();
  lualib.luaL_openlibs(qwbL);
  lua.lua_pushstring(qwbL, to_luastring(runtimeSrc));
  lua.lua_setglobal(qwbL, to_luastring('RT_SRC'));
  const qwbStatus = lauxlib.luaL_dostring(qwbL, to_luastring(`
local G = {loadstring = load, load = load, math = math, string = string, table = table, error = error, pairs = pairs, ipairs = ipairs, type = type, tonumber = tonumber, tostring = tostring, rawget = rawget}
local M = assert(load(RT_SRC, "@rt", "t", setmetatable({GLOBAL = G}, {__index = _G})))()
local ok, err = pcall(M.load, {
    obs_schema_version = "combat_v2",
    obs_schema_hash = "0xa80246017155474f",
    engine_fingerprint = "0xefc7d59bdea84cfa",
    config = {arch_variant = "cross_attn_lr_gru", d_model = 64, hidden_dim = 64, gru_rank = 16, num_heads = 4, ray_conv_ch = 16, ray_feat_dim = 16, species_emb_dim = 8, anim_emb_dim = 8, hazard_emb_dim = 8, loot_emb_dim = 8, ptr_dim = 32},
    qweights_b64 = "AAAA",
    layers = {}, norms = {}, scalars = {},
}, G)
assert(not ok and tostring(err):find("qweight_bytes"), "Expected qweight_bytes rejection, got: " .. tostring(err))
local enc = M.create_encoder(G)
local fr_tb = enc.extract_frame({
    sim_t = 1.0, goal = {mode = "engage_target", target_ids = {"11"}},
    p = {x = 0, z = 0, hp = 150, max_hp = 150, inv = {}},
    mobs = {
        {id = "11", prefab = "tallbird", x = 8, z = 0, anim = "idle_blink", can_see = true},
        {id = "12", prefab = "tallbird", x = 9, z = 0, anim = "hungry", can_see = true},
    },
    hazards = {}, loot = {},
})
-- rev 14: MOB_OFFSET=85 (+1 in Lua = 86), anim one-hot starts at +16 (0-based) => index 86+16=102 for ANIM_IDLE(0), slot 1 = 102+33=135
assert(fr_tb.obs[102] == 1.0, "Expected idle_blink -> ANIM_IDLE(0), got " .. tostring(fr_tb.obs[102]))
assert(fr_tb.obs[135] == 1.0, "Expected hungry -> ANIM_IDLE(0), got " .. tostring(fr_tb.obs[135]))
`));
  assert.equal(qwbStatus, 0, qwbStatus === 0 ? '' : to_jsstring(lua.lua_tostring(qwbL, -1)));

  // 2) P2: verifyLuaPolicy rejects mismatched expectedWeightsSha256 + GameBridge.armCombatBackend updates hz 10 -> 15 on tasks/play transition!
  const goodLuaInfo = {
    ready: true, shard: 'surface', obs_schema_version: 'combat_v2', obs_schema_hash: '0xa80246017155474f',
    engine_fingerprint: '0xefc7d59bdea84cfa', weights_sha256: 'a'.repeat(64), policy_hz: 15,
  };
  await assert.rejects(() => verifyLuaPolicy(goodLuaInfo, {
    expectedHashes: { obs_schema_hash: '0xa80246017155474f', engine_fingerprint: '0xefc7d59bdea84cfa' },
    expectedWeightsSha256: 'b'.repeat(64),
  }), /weights_sha256/);

  const hzBridge = new GameBridge();
  hzBridge.exchange({
    session: 's-hz', seq: 1, lifecycle: 'in_game',
    observation: {
      lifecycle: 'in_game', world: { shard: 'surface', day: 1, phase: 'day', world_id: 'w1' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150, max: 150 }, hunger: { current: 150, max: 150 }, sanity: { current: 200, max: 200 }, controls_enabled: true, movement_prediction: false, in_light: true, busy: false },
      inventory: { items: [], counts: {}, equipped: {}, free_slots: 15 }, targets: [], mobs: [], threats: [],
    },
    results: [],
  });
  hzBridge.setCombatMode({ active: false, combat_backend: 'rl', hz: 10 });
  assert.equal(hzBridge.combatMode.hz, 10);
  hzBridge.tasks.start({ type: 'survive', until_day: 2 }, 60, { combat_backend: 'lua' });
  assert.equal(hzBridge.combatMode.backend, 'lua');
  assert.equal(hzBridge.combatMode.hz, 15, 'P2: tasks.start switching rl -> lua must default combatMode.hz to 15');
  hzBridge.tasks.cancel();
  hzBridge.armCombatBackend('rl', { ambushArmed: false });
  assert.equal(hzBridge.combatMode.hz, 10, 'P2: armCombatBackend switching lua -> rl must default combatMode.hz to 10');

  // 3) P1-5 + #295 P1 #3 + P2 Steam weights fallback:
  //    a) readExpectedLuaWeightsSha256 falls back to installed Steam weights and fails closed on workspace/installed mismatch;
  //    b) verifyLuaPolicy(..., { requirePinnedWeights: true }) fails closed when no weights exist on disk;
  //    c) CombatTrial Lua warm-up MUST reject a client session change before calling trial_spawn!
  const rootWarm = await mkdtemp(join(tmpdir(), 'dst-lua-warm-'));
  try {
    const fakeWs = join(rootWarm, 'ws_weights.lua');
    const fakeInst = join(rootWarm, 'inst_weights.lua');
    await writeFile(fakeInst, `return { weights_sha256 = "${'c'.repeat(64)}" }\n`, 'utf8');
    assert.equal(
      await readExpectedLuaWeightsSha256({ workspacePath: join(rootWarm, 'missing.lua'), installedPath: fakeInst }),
      'c'.repeat(64),
      '#295 P2: readExpectedLuaWeightsSha256 must fall back to installed Steam mod weights',
    );
    await writeFile(fakeWs, `return { weights_sha256 = "${'d'.repeat(64)}" }\n`, 'utf8');
    await assert.rejects(
      () => readExpectedLuaWeightsSha256({ workspacePath: fakeWs, installedPath: fakeInst }),
      /differs from installed Steam mod/,
      '#295 P2: readExpectedLuaWeightsSha256 must fail closed when workspace and installed weights diverge',
    );
    await assert.rejects(
      () => verifyLuaPolicy(goodLuaInfo, {
        expectedHashes: { obs_schema_hash: '0xa80246017155474f', engine_fingerprint: '0xefc7d59bdea84cfa' },
        expectedWeightsSha256: null,
        requirePinnedWeights: true,
      }),
      /Could not pin combat_surface_weights\.lua/,
      '#295 P2: verifyLuaPolicy(requirePinnedWeights=true) must fail closed when no weights file exists',
    );

    const runtimeBuild = await computeRuntimeBuild();
    let spawnCalled = false;
    let obsCount = 0;
    const warmServer = new EventEmitter();
    warmServer.request = async ({ op }) => { if (op === 'trial_spawn') spawnCalled = true; return {}; };
    const baseObs = {
      lifecycle: 'in_game', adapter: { version: '0.30.0' },
      world: { day: 1, phase: 'day', shard: 'surface' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [], counts: { axe: 1, armorwood: 1 } },
      mobs: [], targets: [], threats: [],
      combat_rl: { active: false, backend: 'legacy', lua: { ready: false } },
    };
    const warmClient = {
      callTool: async ({ name }) => {
        if (name === 'dst_observe') {
          obsCount += 1;
          const session = obsCount === 1 ? 's-initial' : 's-changed';
          return {
            isError: false,
            structuredContent: {
              connected: true, session, lifecycle: 'in_game', runtime_build: runtimeBuild,
              observation: obsCount === 1 ? baseObs : { ...baseObs, combat_rl: { active: false, backend: 'lua', lua: goodLuaInfo } },
            },
          };
        }
        return { isError: false, structuredContent: { active: false, backend: 'lua' } };
      },
    };
    const warmTrial = new CombatTrial({
      manifest: { storage_root: rootWarm, run_id: 'warm-sess', baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
      server: warmServer, client: warmClient, onProgress: () => {},
    });
    await assert.rejects(
      () => warmTrial.attempt('spider', 0, { backend: 'lua', timeoutMs: 5_000 }),
      /session|interrupt/i,
      'P1-5: Lua warm-up must interrupt/reject when client session changes before trial_spawn',
    );
    assert.equal(spawnCalled, false, 'P1-5: trial_spawn must NEVER be called after session change during Lua warm-up');
  } finally {
    await rm(rootWarm, { recursive: true, force: true });
  }
});

test('Adapter 0.22.5 (#353): clear_hostiles 36u/1.5s handoff, clockwork_pair explicit targets, and standalone + side-by-side control.lua infrastructure', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  // A) clear_hostiles 36u scan (covering 32..36u beyond frame.mobs) + 1.5s no-kill / 0.4s post-kill debounce
  const clearOut = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 100.0, 200.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local function noop() end

local knight_x, knight_dead = 34.0, false
local knight = {
    GUID = 4101, prefab = "knight",
    IsValid = function() return true end,
    GetDisplayName = function() return "Clockwork Knight" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg)
        if tg == "isdead" then return knight_dead end
        return tg == "hostile" or tg == "chess" or tg == "monster" or tg == "_combat"
    end,
    HostileToPlayerTest = function() return not knight_dead end,
    GetPhysicsRadius = function() return 0.75 end,
    Transform = {GetWorldPosition = function() return knight_x, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == "idle_loop" end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    GetDisplayName = function() return "Wilson" end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    HasTag = function() return false end,
    IsInLight = function() return true end,
    GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, inst)
        local x, _, z = inst.Transform:GetWorldPosition()
        return x * x + z * z
    end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 1.0 end, IsInLight = function() return true end},
    components = {playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop}},
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        moisture = {GetMoisture = function() return 0 end},
        combat = {GetTarget = function() return nil end, CanTarget = function(_, inst) return not inst:HasTag("isdead") end, GetAttackRangeWithWeapon = function() return 3.0 end, InCooldown = function() return false end, MinAttackPeriod = function() return 0.4 end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end, GetActiveItem = function() return nil end, GetOverflowContainer = function() return nil end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
    },
    HUD = {name = "HUD"},
}
local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, tostring = tostring, type = type, rawget = rawget,
    json = jsonenv,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x = x, y = y, z = z} end,
    BufferedAction = function() return {} end,
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    CanEntitySeeTarget = function() return true end, OnNetworkDisconnect = noop,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
    ACTIONS = {WALKTO = {code = 1}, ATTACK = {code = 2}},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, StopControl = 4},
    CONTROL_ATTACK = 31,
    SendRPCToServer = noop,
    Ents = {[1] = player, [4101] = knight},
    ThePlayer = player,
    TheWorld = {
        ismastersim = false,
        HasTag = function() return false end,
        Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, GetTileAtPoint = function() return 6 end},
        GroundCreep = {OnCreep = function() return false end},
        state = {cycles = 1, time = 0.25, phase = "day", season = "autumn", isday = true},
    },
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end, GetServerGameMode = function() return "survival" end},
    TheFrontEnd = {GetActiveScreen = function() return player.HUD end},
    TheInput = {AddControlHandler = noop, OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheSim = {
        FindEntities = function(_, px, _, pz, rad)
            local out = {player}
            local dx = knight_x - px
            if dx * dx + pz * pz <= rad * rad then out[#out + 1] = knight end
            return out
        end,
        QueryServer = function(_, url, cb, _, payload)
            if url:find("/exchange") then
                exchange_cb = cb
                last_exchange_obs = jsonenv.decode(payload)
            elseif url:find("/act") then
                cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
            end
        end,
    },
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function poll(cm)
    exchange_tick()
    exchange_cb(jsonenv.encode_compliant({
        ack_seq = last_exchange_obs.seq,
        control = {bridge_id = "b-clr", intent = "release"},
        combat_mode = cm,
    }), true, 200)
    exchange_tick()
    return last_exchange_obs.observation.combat_rl
end

-- 1) Knight kited at 34u (beyond 32u frame.mobs cap, inside 36u FindEntities scan): MUST NOT hand off for > 2s!
poll({active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "clr-1"})
for i = 1, 22 do
    clock = clock + 0.1; real_clock = real_clock + 0.1
    if crl_task then crl_task() end
end
local st_at_34u = poll({active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "clr-1"})

-- 2) Move knight out to 38u (> 36u, 0 kills): MUST stay active at +0.8s (< 1.5s no-kill debounce), then clear at +1.6s!
knight_x = 38.0
for i = 1, 8 do
    clock = clock + 0.1; real_clock = real_clock + 0.1
    if crl_task then crl_task() end
end
local st_38u_08s = poll({active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "clr-1"})
for i = 1, 9 do
    clock = clock + 0.1; real_clock = real_clock + 0.1
    if crl_task then crl_task() end
end
local st_38u_17s = poll({active = false, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10})

-- 3) Second arm with 1 observed kill: MUST clear promptly at +0.5s (>= 0.4s post-kill debounce, NOT 1.5s)!
knight_x = 10.0; knight_dead = false
poll({active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "clr-2"})
clock = clock + 0.1; real_clock = real_clock + 0.1; crl_task()
knight_dead = true
for i = 1, 6 do
    clock = clock + 0.1; real_clock = real_clock + 0.1
    if crl_task then crl_task() end
end
local st_post_kill_06s = poll({active = false, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10})

TEST_RESULT = jsonenv.encode_compliant({
    active_at_34u = st_at_34u.active,
    active_at_38u_08s = st_38u_08s.active,
    active_at_38u_17s = st_38u_17s.active,
    reason_nokill = st_38u_17s.last_receipt and st_38u_17s.last_receipt.handoff_reason,
    active_post_kill_06s = st_post_kill_06s.active,
    reason_kill = st_post_kill_06s.last_receipt and st_post_kill_06s.last_receipt.handoff_reason,
    kills_n = st_post_kill_06s.last_receipt and #(st_post_kill_06s.last_receipt.kills_observed or {}),
})
`);
  assert.equal(clearOut.active_at_34u, true, 'Adapter 0.22.5: hostile kited at 34u (within 36u scan) must keep clear_hostiles active');
  assert.equal(clearOut.active_at_38u_08s, true, 'Adapter 0.22.5: clear_hostiles with 0 kills must not clear before 1.5s debounce (still active at 0.8s)');
  assert.equal(clearOut.active_at_38u_17s, false, 'Adapter 0.22.5: clear_hostiles with 0 kills clears once empty >= 1.5s');
  assert.equal(clearOut.reason_nokill, 'hostiles_cleared');
  assert.equal(clearOut.active_post_kill_06s, false, 'Adapter 0.22.5: clear_hostiles after >=1 kill still clears promptly after 0.4s debounce');
  assert.equal(clearOut.reason_kill, 'hostiles_cleared');
  assert.equal(clearOut.kills_n, 1);

  // B) CombatTrial: clockwork_pair arms engage_target + explicit target_ids; hound_wave still arms clear_hostiles with no target_ids
  const rootTrial = await mkdtemp(join(tmpdir(), 'dst-0225-trial-'));
  try {
    const runtimeBuild = await computeRuntimeBuild();
    const base = {
      lifecycle: 'in_game', adapter: { version: '0.30.0' },
      world: { day: 1, phase: 'day', shard: 'surface' },
      player: { prefab: 'wilson', x: 0, z: 0, health: { current: 150 }, controls_enabled: true, movement_prediction: false },
      inventory: { equipped: { hands: { prefab: 'axe', percent: 1 }, body: { prefab: 'armorwood', percent: 1 } }, items: [], counts: { axe: 1, armorwood: 1 } },
      targets: [], threats: [],
    };
    const mockHealth = async () => ({ ok: true, engine_fingerprint: '0xefc7d59bdea84cfa', obs_schema_hash: '0xa80246017155474f' });

    const runMockScenario = async (scenarioName, initialMobs, receiptReason, killCount, armorPct = 1) => {
      const armedBase = {
        ...base,
        inventory: {
          ...base.inventory,
          equipped: { ...base.inventory.equipped, body: { prefab: 'armorwood', percent: armorPct } },
        },
      };
      const obsQueue = [
        { ...base, mobs: [] }, // baseline verifyLoadout
        { ...armedBase, mobs: initialMobs },
        {
          ...armedBase, mobs: [],
          combat_rl: {
            active: false,
            last_receipt: {
              activation_id: 'act-1', outcome: 'cleared', handoff_reason: receiptReason,
              kills_observed: initialMobs.map(m => ({ target_id: m.target_id, prefab: m.prefab })), damage_taken: 0,
            },
          },
        },
      ];
      const server = new EventEmitter();
      server.request = async ({ op }) => op === 'trial_score'
        ? { kills: killCount, player_kills: killCount, hits: 0, damage: 0, healing: 0, player_dead: false }
        : {};
      const calls = [];
      const client = {
        callTool: async ({ name, arguments: args }) => {
          calls.push({ name, args });
          if (name === 'dst_observe') {
            const obs = obsQueue.shift() ?? { ...base, mobs: [] };
            return { isError: false, structuredContent: { connected: true, session: 's-1', lifecycle: 'in_game', runtime_build: runtimeBuild, observation: obs } };
          }
          if (name === 'dst_combat_mode') {
            return { isError: false, structuredContent: { active: args.active, activation_id: args.active ? 'act-1' : null, port: args.port ?? 8769 } };
          }
          return { isError: false, structuredContent: {} };
        },
      };
      const trial = new CombatTrial({
        manifest: { storage_root: rootTrial, run_id: `r-${scenarioName}`, baseline: { snapshot_id: 1, player: { health: 150, axe: 1, armor: 1 } } },
        server, client, onProgress: () => {}, checkPolicyHealth: mockHealth,
      });
      const res = await trial.attempt(scenarioName, 0, { backend: 'rl', policyPort: 8769 });
      return { res, arm: calls.find(c => c.name === 'dst_combat_mode' && c.args.active === true) };
    };

    const cp = await runMockScenario('clockwork_pair', [
      { target_id: 'cp-1', prefab: 'knight', distance: 12, attackable: true, hostile: true },
      { target_id: 'cp-2', prefab: 'bishop', distance: 13, attackable: true, hostile: true },
    ], 'targets_eliminated', 2);
    assert.equal(cp.arm.args.mode, 'engage_target', 'Adapter 0.22.5: clockwork_pair must arm engage_target');
    assert.deepEqual(cp.arm.args.target_ids, ['cp-1', 'cp-2'], 'Adapter 0.22.5: clockwork_pair must pass explicit target_ids');
    assert.equal(cp.res.outcome, 'low_damage_win');

    const hw = await runMockScenario('hound_wave', [
      { target_id: 'h-1', prefab: 'hound', distance: 12, attackable: true, hostile: true },
      { target_id: 'h-2', prefab: 'hound', distance: 14, attackable: true, hostile: true },
      { target_id: 'h-3', prefab: 'firehound', distance: 15, attackable: true, hostile: true },
      { target_id: 'h-4', prefab: 'icehound', distance: 16, attackable: true, hostile: true },
    ], 'hostiles_cleared', 4);
    assert.equal(hw.arm.args.mode, 'clear_hostiles', 'Wave scenario hound_wave must stay in clear_hostiles mode');
    assert.equal(hw.arm.args.target_ids, undefined, 'Wave scenario hound_wave must omit target_ids');
    assert.equal(hw.res.outcome, 'low_damage_win');

    const lwg = await runMockScenario('long_wave_gauntlet', [
      { target_id: 'g-1', prefab: 'spider', distance: 12, attackable: true, hostile: true },
      { target_id: 'g-2', prefab: 'spider_warrior', distance: 13, attackable: true, hostile: true },
      { target_id: 'g-3', prefab: 'hound', distance: 14, attackable: true, hostile: true },
      { target_id: 'g-4', prefab: 'firehound', distance: 15, attackable: true, hostile: true },
      { target_id: 'g-5', prefab: 'worm', distance: 16, attackable: true, hostile: true },
    ], 'targets_eliminated', 5, 0.4);
    assert.equal(lwg.arm.args.mode, 'engage_target', 'long_wave_gauntlet spawns all 5 mobs upfront and must arm engage_target');
    assert.deepEqual(lwg.arm.args.target_ids, ['g-1', 'g-2', 'g-3', 'g-4', 'g-5']);
    assert.equal(lwg.res.outcome, 'low_damage_win');
  } finally {
    await rm(rootTrial, { recursive: true, force: true });
  }

  // C) control.lua infrastructure (post-cutover Adapter 0.23.0 under strict.lua!)
  const runControlHarness = () => runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 100.0
local postinit, exchange_tick, crl_task, update_fn = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local screen_name = "HUD"
local player_hp = 150
local show_warning = false
local sent_rpcs = {}
local function noop() end

local warning_ent = {
    GUID = 7777, prefab = "warningshadow",
    IsValid = function() return show_warning end,
    GetDisplayName = function() return "Warning Shadow" end,
    entity = {IsVisible = function() return show_warning end},
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return 0.5, 0, 0.5 end},
}
local spider_ent = {
    GUID = 7778, prefab = "spider",
    IsValid = function() return true end,
    GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "hostile" or tg == "monster" or tg == "_combat" end,
    HostileToPlayerTest = function() return true end,
    GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return 6.0, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function(_, a) return a == "idle" end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local cur_world = {
    ismastersim = false,
    HasTag = function(_, tg) return tg == "cave" end,
    Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, GetTileAtPoint = function() return 6 end},
    GroundCreep = {OnCreep = function() return false end},
    state = {cycles = 1, time = 0.25, phase = "day", season = "autumn", isday = true},
}
local player = {
    GUID = 1, prefab = "wilson",
    IsValid = function() return true end,
    GetDisplayName = function() return "Wilson" end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    HasTag = function() return false end,
    IsInLight = function() return true end,
    GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, inst)
        local x, _, z = inst.Transform:GetWorldPosition()
        return x * x + z * z
    end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 1.0 end, IsInLight = function() return true end},
    components = {
        playercontroller = {
            IsBusy = function() return false end,
            IsEnabled = function() return true end,
            ismastersim = false,
            ClearActionHold = noop,
            RemoteStopAllControls = noop,
            RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
        playeractionpicker = {
            SortActionList = function(_, actions) return actions or {} end,
            GetLeftClickActions = function(_, _, tgt)
                if tgt == spider_ent then return {{action = {id = "ATTACK", code = 2}, target = spider_ent}} end
                return {{action = {id = "WALKTO", code = 1}}}
            end,
            GetRightClickActions = function() return {} end,
        },
    },
    replica = {
        health = {GetCurrent = function() return player_hp end, Max = function() return 150 end, GetPercent = function() return player_hp / 150 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        moisture = {GetMoisture = function() return 0 end},
        combat = {GetTarget = function() return nil end, CanTarget = function() return true end, GetAttackRangeWithWeapon = function() return 3.0 end, InCooldown = function() return false end, MinAttackPeriod = function() return 0.4 end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end, GetActiveItem = function() return nil end, GetOverflowContainer = function() return nil end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
    },
    HUD = {name = "HUD"},
}
local G = setmetatable({
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, tostring = tostring, type = type, rawget = rawget,
    json = jsonenv,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() return real_clock end,
    Vector3 = function(x, y, z) return {x = x, y = y, z = z} end,
    BufferedAction = function(doer, tgt, act, inv, pos) return {doer = doer, target = tgt, action = act, invobject = inv, pos = pos} end,
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    CanEntitySeeTarget = function() return true end, OnNetworkDisconnect = noop,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
    ACTIONS = {WALKTO = {id = "WALKTO", code = 1}, ATTACK = {id = "ATTACK", code = 2}},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, StopControl = 4},
    CONTROL_ATTACK = 31, CONTROL_PRIMARY = 29, KEY_1 = 49,
    SendRPCToServer = function(code, a1, a2, a3)
        sent_rpcs[#sent_rpcs + 1] = {code = code, a1 = a1, a2 = a2, a3 = a3}
    end,
    Ents = {[1] = player, [7777] = warning_ent, [7778] = spider_ent},
    ThePlayer = player,
    TheWorld = cur_world,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end, GetServerGameMode = function() return "survival" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = screen_name} end},
    TheInput = {AddControlHandler = noop, OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheSim = {
        FindEntities = function()
            if show_warning then return {player, warning_ent, spider_ent} end
            return {player, spider_ent}
        end,
        QueryServer = function(_, url, cb, _, payload)
            if url:find("/exchange") then
                exchange_cb = cb
                last_exchange_obs = jsonenv.decode(payload)
            elseif url:find("/act") then
                cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200)
            end
        end,
    },
    TheGlobalInstance = {
        components = {updatelooper = {
            AddOnUpdateFn = function(_, fn) update_fn = fn end,
            RemoveOnUpdateFn = function() update_fn = nil end,
        }},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}, {
    __index = function(_, k)
        if k == "DST_MCP_Control" or k == "DST_MCP_Combat" then
            error("variable '" .. tostring(k) .. "' is not declared")
        end
        return nil
    end,
})
local modenv
modenv = setmetatable({
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        if path:find("control%.lua$") then
            assert(load(CONTROL_SOURCE, "@" .. path, "t", modenv))()
            return nil -- Build 768999 modimport discards return values!
        elseif path:find("catalog_data%.lua$") then
            assert(load(CATALOG_DATA_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("ruins_actions%.lua$") then
            assert(load(RUINS_ACTIONS_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("ag_host%.lua$") then
            assert(load(AG_HOST_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("combat_host%.lua$") then
            assert(load(COMBAT_HOST_SOURCE, "@" .. path, "t", modenv))()
            return nil
        end
        assert(load(COOKING_SOURCE, "@" .. path, "t", modenv))()
    end,
}, {
    __index = function(_, k)
        if k == "DST_MCP_Control" or k == "DST_MCP_Combat" then
            error("variable '" .. tostring(k) .. "' is not declared")
        end
        return nil
    end,
})
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    exchange_tick()
    resp.ack_seq = last_exchange_obs.seq
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    exchange_tick()
    return last_exchange_obs
end

-- 1) Initial boot state
local boot_req = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}})
assert(not boot_req.observation.observation_failed, "observe failed: " .. tostring(boot_req.observation.last_error))
local boot_backend = boot_req.observation.combat_rl.backend
local boot_hz = boot_req.observation.combat_rl.hz
local owner_after_claim = boot_req.observation.local_control.owner_id
assert(update_fn ~= nil, "updatelooper must attach when owner_id is active")

-- Ensure neural backend ("rl") is active for transit tests in side-by-side mode too
ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}, combat_mode = {active = false, backend = "rl", url = "http://127.0.0.1:8769/act", hz = 10}})

-- 2) UI pause/resume
screen_name = "MapScreen"
clock = clock + 0.2; update_fn()
local paused_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation.local_control
screen_name = "HUD"
clock = clock + 2.0; update_fn()
local resumed_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation.local_control

-- 3) Cave-in falling-debris floor_escape during neural transit (combat_rl.active == false)
show_warning = true
local rpcs_before_debris = #sent_rpcs
clock = clock + 0.2; update_fn()
local debris_active_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation.local_control
local debris_dodged = false
for i = rpcs_before_debris + 1, #sent_rpcs do
    if sent_rpcs[i].code == 3 and sent_rpcs[i].a1 == 1 then debris_dodged = true end
end
show_warning = false
clock = clock + 0.5; update_fn()
local debris_clear_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation.local_control

-- 4) Bridge restart during active combat_rl MUST set orphaned=true WITHOUT emitting StopWalking or killing combat_rl,
--    and MUST clear orphaned once combat_rl ends so b2 can claim o2!
ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}, combat_mode = {active = true, backend = "rl", mode = "defend_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "crl-br-1"}})
local rpcs_before_restart = #sent_rpcs
local during_restart_req = ex({control = {bridge_id = "b2", intent = "run", owner_id = "o2", keep_defense = true}, combat_mode = {active = true, backend = "rl", mode = "defend_only", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "crl-br-1"}})
local restart_emitted_stop = false
for i = rpcs_before_restart + 1, #sent_rpcs do
    if sent_rpcs[i].code == 2 then restart_emitted_stop = true end
end
local orphaned_during = during_restart_req.observation.local_control.orphaned
local crl_still_active = during_restart_req.observation.combat_rl.active
-- Disarm combat_rl -> orphaned clears and b2 claims o2!
ex({control = {bridge_id = "b2", intent = "run", owner_id = "o2", keep_defense = true}, combat_mode = {active = false, backend = "rl", disarm_activation_id = "crl-br-1"}})
local after_crl_req = ex({control = {bridge_id = "b2", intent = "run", owner_id = "o2", keep_defense = true}})
local orphaned_after = after_crl_req.observation.local_control.orphaned
local owner_after_reclaim = after_crl_req.observation.local_control.owner_id

-- 5) Manual takeover revokes owner_id
G.TheInput:OnRawKey(G.KEY_1, true)
local after_manual_obs = ex({control = {bridge_id = "b2", intent = "run", owner_id = "o2", keep_defense = true}}).observation.local_control

-- 6) Death disarm
ex({control = {bridge_id = "b2", intent = "run", owner_id = "o3", keep_defense = true}})
player_hp = 0
clock = clock + 0.1; update_fn()
local after_death_obs = ex({control = {bridge_id = "b2", intent = "run", owner_id = "o3", keep_defense = true}}).observation.local_control
player_hp = 150

-- 7) World-change disarm
ex({control = {bridge_id = "b2", intent = "run", owner_id = "o4", keep_defense = true}})
clock = clock + 0.1; update_fn()
G.TheWorld = {ismastersim = false, HasTag = function() return false end, Map = cur_world.Map, GroundCreep = cur_world.GroundCreep, state = cur_world.state}
clock = clock + 0.1; update_fn()
local after_world_obs = ex({control = {bridge_id = "b2", intent = "run", owner_id = "o4", keep_defense = true}}).observation.local_control
G.TheWorld = cur_world

-- 8) Legacy dst_attack fails fast cleanly after combat.lua retirement
local legacy_err = nil
do
    local atk_req = ex({
        control = {bridge_id = "b2", intent = "run", owner_id = "o5", keep_defense = false},
        command = {id = "cmd-legacy-atk", verb = "attack", owner_id = "o5", args = {target_id = "7778", backend = "legacy"}},
    })
    for _, res in ipairs(atk_req.results or {}) do
        if res.id == "cmd-legacy-atk" then legacy_err = res.error end
    end
end

TEST_RESULT = jsonenv.encode_compliant({
    boot_backend = boot_backend,
    boot_hz = boot_hz,
    owner_after_claim = owner_after_claim,
    paused = paused_obs.paused,
    resumed = resumed_obs.paused,
    debris_active = debris_active_obs.avoiding_falling_debris,
    debris_owns_move = debris_active_obs.passage.defense_owns_movement,
    debris_dodged = debris_dodged,
    debris_cleared = not debris_clear_obs.avoiding_falling_debris,
    orphaned_during = orphaned_during,
    crl_still_active = crl_still_active,
    restart_emitted_stop = restart_emitted_stop,
    orphaned_after = orphaned_after,
    owner_after_reclaim = owner_after_reclaim,
    revoked_owner = after_manual_obs.revoked_owner_id,
    owner_after_manual = after_manual_obs.owner_id,
    owner_after_death = after_death_obs.owner_id,
    owner_after_world = after_world_obs.owner_id,
    legacy_err = legacy_err,
})
`);

  // C) Standalone control.lua (Adapter 0.23.0 post-cutover)
  const solo = runControlHarness();
  assert.equal(solo.boot_backend, 'lua', 'Adapter 0.23.0: modmain must default combat_rl.backend to "lua"');
  assert.equal(solo.boot_hz, 15, 'Adapter 0.23.0: modmain must default combat_rl.hz to 15');
  assert.equal(solo.owner_after_claim, 'o1');
  assert.equal(solo.paused, true, 'control.lua must pause on non-HUD screen');
  assert.equal(solo.resumed, false, 'control.lua must resume cleanly on HUD');
  assert.equal(solo.debris_active, true, 'control.lua must activate floor_escape on cave warningshadow');
  assert.equal(solo.debris_owns_move, true);
  assert.equal(solo.debris_dodged, true, 'control.lua must issue WALKTO dodge away from falling debris');
  assert.equal(solo.debris_cleared, true, 'control.lua must clear floor_escape once warningshadow clears');
  assert.equal(solo.orphaned_during, true, 'Bridge restart during active combat_rl must mark orphaned=true');
  assert.equal(solo.crl_still_active, true, 'Bridge restart must keep active combat_rl running');
  assert.equal(solo.restart_emitted_stop, false, 'Bridge restart during active combat_rl must NOT emit StopWalking');
  assert.equal(solo.orphaned_after, false, 'orphaned must clear cleanly once combat_rl ends');
  assert.equal(solo.owner_after_reclaim, 'o2', 'New bridge b2 must reclaim ownership after orphaned combat_rl ends');
  assert.equal(solo.revoked_owner, 'o2', 'Manual takeover must revoke active owner_id');
  assert.equal(solo.owner_after_manual ?? null, null);
  assert.equal(solo.owner_after_death ?? null, null, 'Player death (hp=0) must disarm local_control');
  assert.equal(solo.owner_after_world ?? null, null, 'World change must disarm local_control');
  assert.match(solo.legacy_err ?? '', /Legacy combat\.lua has been retired/i, 'Legacy dst_attack must fail fast cleanly');
});

test('Adapter 0.22.6+ / 0.23.0 P1-1..P1-4 regressions: 36u exclusions, UI pause & world-change cancel for combat_rl, owner hijack guard, and committed combat_lua_weights buildIdentity + mole routing', async t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  // P1-4a: buildIdentity hashes committed control.lua + combat_lua_runtime.lua + dual-shard combat_{surface,caves}_weights.lua
  const idInfo = await buildIdentity();
  assert.match(idInfo.sha256, /^[a-f0-9]{64}$/);
  assert.match(idInfo.files['mod/scripts/dst_mcp/control.lua'], /^[a-f0-9]{64}$/);
  assert.match(idInfo.files['mod/scripts/dst_mcp/combat_lua_runtime.lua'], /^[a-f0-9]{64}$/);
  assert.match(idInfo.files['mod/scripts/dst_mcp/combat_surface_weights.lua'], /^[a-f0-9]{64}$/);
  assert.match(idInfo.files['mod/scripts/dst_mcp/combat_caves_weights.lua'], /^[a-f0-9]{64}$/);
  assert.equal(Object.hasOwn(idInfo.files, 'mod/scripts/dst_mcp/combat_lua_weights.lua'), false);
  assert.equal(Object.hasOwn(idInfo.files, 'mod/scripts/dst_mcp/combat.lua'), false);

  // P1-1: 36u clear_hostiles fallback excludes harmless sanity shadows, hostile-tagged structures/hives, and mob_policy ignored mobs
  const p11 = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 100.0, 200.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local shadow_hostile = false
local function noop() end

local shadow_ent = {
    GUID = 6101, prefab = "crawlinghorror",
    IsValid = function() return true end, GetDisplayName = function() return "Crawling Horror" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "hostile" or tg == "shadowcreature" or tg == "_combat" end,
    HostileToPlayerTest = function() return shadow_hostile end,
    GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return 34.0, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local hive_ent = {
    GUID = 6102, prefab = "spiderden",
    IsValid = function() return true end, GetDisplayName = function() return "Spider Den" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "hostile" or tg == "structure" or tg == "hive" or tg == "_combat" end,
    HostileToPlayerTest = function() return true end,
    GetPhysicsRadius = function() return 1.0 end,
    Transform = {GetWorldPosition = function() return 34.0, 0, 2.0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local ignored_knight = {
    GUID = 6103, prefab = "knight",
    IsValid = function() return true end, GetDisplayName = function() return "Knight" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "hostile" or tg == "chess" or tg == "_combat" end,
    HostileToPlayerTest = function() return true end,
    GetPhysicsRadius = function() return 0.75 end,
    Transform = {GetWorldPosition = function() return 34.0, 0, -2.0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local player = {
    GUID = 1, prefab = "wilson", IsValid = function() return true end, GetDisplayName = function() return "Wilson" end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    HasTag = function() return false end, IsInLight = function() return true end, GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, inst) local x, _, z = inst.Transform:GetWorldPosition(); return x*x + z*z end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 1 end, IsInLight = function() return true end},
    components = {playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end}},
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        moisture = {GetMoisture = function() return 0 end},
        combat = {GetTarget = function() return nil end, CanTarget = function() return true end, GetAttackRangeWithWeapon = function() return 3 end, InCooldown = function() return false end, MinAttackPeriod = function() return 0.4 end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end, GetActiveItem = function() return nil end, GetOverflowContainer = function() return nil end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
    },
    HUD = {name = "HUD"},
}
local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, tostring = tostring, type = type, rawget = rawget, json = jsonenv,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end, walltime = function() return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end, BufferedAction = function(d,t,a,i,p) return {doer=d,target=t,action=a,invobject=i,pos=p} end,
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil, CanEntitySeeTarget = function() return true end, OnNetworkDisconnect = noop,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}, ACTIONS = {WALKTO = {code = 1}, ATTACK = {code = 2}},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, StopControl = 4}, CONTROL_ATTACK = 31, SendRPCToServer = noop,
    Ents = {[1] = player, [6101] = shadow_ent, [6102] = hive_ent, [6103] = ignored_knight}, ThePlayer = player,
    TheWorld = {ismastersim = false, HasTag = function() return false end, Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, GetTileAtPoint = function() return 6 end}, GroundCreep = {OnCreep = function() return false end}, state = {cycles = 1, time = 0.25, phase = "day", season = "autumn", isday = true}},
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return player.HUD end},
    TheInput = {AddControlHandler = noop, OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheSim = {
        FindEntities = function() return {player, shadow_ent, hive_ent, ignored_knight} end,
        QueryServer = function(_, url, cb, _, payload)
            if url:find("/exchange") then exchange_cb = cb; last_exchange_obs = jsonenv.decode(payload)
            elseif url:find("/act") then cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200) end
        end,
    },
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
local modenv
modenv = {
    GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    exchange_tick()
    resp.ack_seq = last_exchange_obs.seq
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    exchange_tick()
    return last_exchange_obs.observation.combat_rl
end

-- All 3 decoys at 34u are excluded -> clear_hostiles hands off cleanly after 1.5s!
ex({
    control = {bridge_id = "b-p11", intent = "run", owner_id = "o1", mob_policy = {prefabs = {knight = "ignore"}}},
    combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "p11-1"},
})
for i = 1, 18 do clock = clock + 0.1; real_clock = real_clock + 0.1; if crl_task then crl_task() end end
local after_decoys = ex({control = {bridge_id = "b-p11", intent = "run", owner_id = "o1", mob_policy = {prefabs = {knight = "ignore"}}}, combat_mode = {active = false, backend = "rl"}})

-- Now flip sanity shadow at 34u to genuinely hostile (HostileToPlayerTest == true) -> MUST keep clear_hostiles active!
shadow_hostile = true
ex({
    control = {bridge_id = "b-p11", intent = "run", owner_id = "o1", mob_policy = {prefabs = {knight = "ignore"}}},
    combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "p11-2"},
})
for i = 1, 22 do clock = clock + 0.1; real_clock = real_clock + 0.1; if crl_task then crl_task() end end
local with_real_shadow = ex({control = {bridge_id = "b-p11", intent = "run", owner_id = "o1", mob_policy = {prefabs = {knight = "ignore"}}}, combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "p11-2"}})

TEST_RESULT = jsonenv.encode_compliant({
    decoys_cleared = not after_decoys.active,
    decoys_reason = after_decoys.last_receipt and after_decoys.last_receipt.handoff_reason,
    real_shadow_active = with_real_shadow.active,
})
`);
  assert.equal(p11.decoys_cleared, true, 'P1-1: harmless sanity shadow, hive structure, and ignored mob at 34u must not stall clear_hostiles');
  assert.equal(p11.decoys_reason, 'hostiles_cleared');
  assert.equal(p11.real_shadow_active, true, 'P1-1: genuinely hostile sanity shadow at 34u must keep clear_hostiles active');

  // P1-2, P1-3, P1-4b: UI pause/extend, world-change & left_world cancel, manual takeover revoke order, owner hijack guard, and mole routing (Adapter 0.23.0)
  const runP123 = () => runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 100.0
local postinit, exchange_tick, crl_task, update_fn = nil, nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local screen_name = "HUD"
local act_calls = 0
local in_world = true
local function noop() end

local spider_ent = {
    GUID = 7778, prefab = "spider", IsValid = function() return true end, GetDisplayName = function() return "Spider" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "hostile" or tg == "monster" or tg == "_combat" end,
    HostileToPlayerTest = function() return true end, GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return 6.0, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local mole_ent = {
    GUID = 7779, prefab = "mole", IsValid = function() return true end, GetDisplayName = function() return "Moleworm" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "animal" or tg == "_combat" end,
    HostileToPlayerTest = function() return false end, GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return 5.0, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return nil end}},
}
local cur_world = {
    ismastersim = false, HasTag = function() return false end,
    Map = {IsPassableAtPoint = function() return true end, IsVisualGroundAtPoint = function() return true end, GetTileAtPoint = function() return 6 end},
    GroundCreep = {OnCreep = function() return false end},
    state = {cycles = 1, time = 0.25, phase = "day", season = "autumn", isday = true},
}
local player = {
    GUID = 1, prefab = "wilson", IsValid = function() return in_world end, GetDisplayName = function() return "Wilson" end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    HasTag = function() return false end, IsInLight = function() return true end, GetPhysicsRadius = function() return 0.5 end,
    GetDistanceSqToInst = function(_, inst) local x, _, z = inst.Transform:GetWorldPosition(); return x*x + z*z end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    LightWatcher = {GetLightValue = function() return 1 end, IsInLight = function() return true end},
    components = {
        playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end},
        playeractionpicker = {SortActionList = function(_, a) return a or {} end, GetLeftClickActions = function() return {} end, GetRightClickActions = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end, IsTakingFireDamage = function() return false end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1 end},
        moisture = {GetMoisture = function() return 0 end},
        combat = {GetTarget = function() return nil end, CanTarget = function() return true end, GetAttackRangeWithWeapon = function() return 3 end, InCooldown = function() return false end, MinAttackPeriod = function() return 0.4 end},
        inventory = {GetNumSlots = function() return 15 end, IsFull = function() return false end, GetEquips = function() return {} end, GetEquippedItem = function() return nil end, GetItems = function() return {} end, GetActiveItem = function() return nil end, GetOverflowContainer = function() return nil end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
    },
    HUD = {name = "HUD"},
}
local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs,
    print = noop, math = math, table = table, tostring = tostring, type = type, rawget = rawget, json = jsonenv,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end, walltime = function() return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end, BufferedAction = function(d,t,a,i,p) return {doer=d,target=t,action=a,invobject=i,pos=p} end,
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil, CanEntitySeeTarget = function() return true end, OnNetworkDisconnect = noop,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}, ACTIONS = {WALKTO = {id = "WALKTO", code = 1}, ATTACK = {id = "ATTACK", code = 2}},
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, StopControl = 4}, CONTROL_ATTACK = 31, KEY_1 = 49, SendRPCToServer = noop,
    Ents = {[1] = player, [7778] = spider_ent, [7779] = mole_ent}, ThePlayer = player, TheWorld = cur_world,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = screen_name} end},
    TheInput = {AddControlHandler = noop, OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheSim = {
        FindEntities = function() return {player, spider_ent, mole_ent} end,
        QueryServer = function(_, url, cb, _, payload)
            if url:find("/exchange") then exchange_cb = cb; last_exchange_obs = jsonenv.decode(payload)
            elseif url:find("/act") then act_calls = act_calls + 1; cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}), true, 200) end
        end,
    },
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = function(_, fn) update_fn = fn end, RemoveOnUpdateFn = function() update_fn = nil end}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
local modenv
modenv = {
    GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        if path:find("control%.lua$") then
            assert(load(CONTROL_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("catalog_data%.lua$") then
            assert(load(CATALOG_DATA_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("ruins_actions%.lua$") then
            assert(load(RUINS_ACTIONS_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("ag_host%.lua$") then
            assert(load(AG_HOST_SOURCE, "@" .. path, "t", modenv))()
            return nil
        elseif path:find("combat_host%.lua$") then
            assert(load(COMBAT_HOST_SOURCE, "@" .. path, "t", modenv))()
            return nil
        end
        assert(load(COOKING_SOURCE, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function ex(resp)
    exchange_tick()
    assert(last_exchange_obs, "Expected in-flight exchange observation")
    local prev_seq = last_exchange_obs.seq
    resp.ack_seq = prev_seq
    exchange_cb(jsonenv.encode_compliant(resp), true, 200)
    exchange_tick()
    assert(last_exchange_obs.seq > prev_seq, "Expected fresh exchange observation after ack (got stale seq " .. tostring(last_exchange_obs.seq) .. ")")
    return last_exchange_obs
end

-- 1) P1-2a: UI pause skips combat_rl ticks AND extends combat_rl.started_at on resume (no timeout!)
ex({
    control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true},
    combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"7778"}, url = "http://127.0.0.1:8769/act", hz = 10, timeout_seconds = 5, activation_id = "p12-pause", ambush_armed = true},
})
clock = clock + 0.1; real_clock = real_clock + 0.1; crl_task()
local calls_before_pause = act_calls
screen_name = "MapScreen"
clock = clock + 0.1; update_fn()
for i = 1, 5 do clock = clock + 0.6; real_clock = real_clock + 0.6; crl_task() end -- +3.0s paused!
local calls_while_paused = act_calls - calls_before_pause
-- Close MapScreen after 3s pause -> extend shifts started_at by +3.0s!
screen_name = "HUD"
clock = clock + 0.1; update_fn()
-- Poll once mid-way so transport stays fresh (<8s), then advance past original 5s timeout (into extended 8s window)!
ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}})
clock = clock + 3.0; real_clock = real_clock + 3.0; crl_task()
local after_resume_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation
local active_after_extended_timeout = after_resume_obs.combat_rl.active
local resumed_calls = act_calls - calls_before_pause

-- 2) P1-3: Second owner ("o2") MUST NOT hijack combat.owner_id while combat_rl is active!
local hijack_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o2", keep_defense = true}}).observation
local owner_after_hijack = hijack_obs.local_control.owner_id

-- 3) P1-2b: World change while combat_rl active cancels combat_rl & disarms ambush_armed cleanly!
G.TheWorld = {ismastersim = false, HasTag = function() return false end, Map = cur_world.Map, GroundCreep = cur_world.GroundCreep, state = cur_world.state}
clock = clock + 0.1; update_fn()
local after_world_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o1", keep_defense = true}}).observation
local crl_after_world = after_world_obs.combat_rl.active
local ambush_after_world = after_world_obs.combat_rl.ambush_armed
G.TheWorld = cur_world

-- 4) P1-2c: Manual takeover revokes BOTH combat_rl.revoked_activation_id AND local_control.revoked_owner_id cleanly with 1 job receipt!
ex({
    control = {bridge_id = "b1", intent = "run", owner_id = "o-mt", keep_defense = true},
    command = {id = "cmd-mt", verb = "attack", owner_id = "o-mt", args = {target_id = "7778", backend = "rl"}},
})
G.TheInput:OnRawKey(G.KEY_1, true)
local mt_req = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o-mt", keep_defense = true}})
local mt_cmd_results = 0
for _, r in ipairs(mt_req.results or {}) do if r.id == "cmd-mt" then mt_cmd_results = mt_cmd_results + 1 end end
local mt_revoked_act = mt_req.observation.combat_rl.revoked_activation_id
local mt_revoked_owner = mt_req.observation.local_control.revoked_owner_id

-- 5) P1-2d: lifecycle() ~= "in_game" inside crl_task cancels cleanly with "left_world"!
ex({
    control = {bridge_id = "b1", intent = "run", owner_id = "o-lw", keep_defense = false},
    combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"7778"}, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "p12-lw"},
})
in_world = false
G.ThePlayer = nil
crl_task()
G.ThePlayer = player; in_world = true
local lw_obs = ex({control = {bridge_id = "b1", intent = "run", owner_id = "o-lw", keep_defense = false}}).observation
local lw_active = lw_obs.combat_rl.active
local lw_reason = lw_obs.combat_rl.last_receipt and lw_obs.combat_rl.last_receipt.handoff_reason

-- 6) P1-4b: mole target routes cleanly to combat_rl!
local mole_active = nil
do
    local mole_req = ex({
        control = {bridge_id = "b1", intent = "run", owner_id = "o-mole", keep_defense = false},
        command = {id = "cmd-mole", verb = "attack", owner_id = "o-mole", args = {target_id = "7779", backend = "rl"}},
    })
    mole_active = mole_req.observation.combat_rl.active
end

TEST_RESULT = jsonenv.encode_compliant({
    calls_while_paused = calls_while_paused,
    active_after_extended_timeout = active_after_extended_timeout,
    resumed_calls = resumed_calls,
    owner_after_hijack = owner_after_hijack,
    crl_after_world = crl_after_world,
    ambush_after_world = ambush_after_world,
    mt_cmd_results = mt_cmd_results,
    mt_revoked_act = mt_revoked_act,
    mt_revoked_owner = mt_revoked_owner,
    lw_active = lw_active,
    lw_reason = lw_reason,
    mole_active = mole_active,
})
`);

  const out = runP123();
  assert.equal(out.calls_while_paused, 0, 'P1-2: combat_rl_tick must skip inference while UI is paused');
  assert.equal(out.active_after_extended_timeout, true, 'P1-2: UI resume must extend combat_rl.started_at so encounter does not time out');
  assert.equal(out.resumed_calls, 1, 'P1-2: combat_rl_tick must resume cleanly after UI unpauses');
  assert.equal(out.owner_after_hijack, 'o1', 'P1-3: second owner must NOT hijack combat.owner_id during active combat_rl');
  assert.equal(out.crl_after_world, false, 'P1-2: world change must stop active combat_rl');
  assert.equal(out.ambush_after_world, false, 'P1-2: world change must disarm combat_rl.ambush_armed');
  assert.equal(out.mt_cmd_results, 1, 'P1-2: manual takeover must emit exactly 1 job receipt (no double-finish)');
  assert.ok(typeof out.mt_revoked_act === 'string' && out.mt_revoked_act.length > 0, 'P1-2: manual takeover must record combat_rl.revoked_activation_id');
  assert.equal(out.mt_revoked_owner, 'o-mt', 'P1-2: manual takeover must record local_control.revoked_owner_id');
  assert.equal(out.lw_active, false, 'P1-2: non-in_game lifecycle in crl_task must cancel combat_rl');
  assert.equal(out.lw_reason, 'left_world');
  assert.equal(out.mole_active, true, 'P1-4: mole dst_attack must route cleanly to combat_rl');
});

test('#459: modmain combat_rl live glowberry guard prevents stack spam in ground-lantern light and detects active wormlight_light_lesser', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock = 100.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local sent_rpcs, sent_frames = {}, {}
local function noop() end

local function make_item(guid, prefab, pct, stack)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        replica = {
            inventoryitem = {
                classified = {
                    percentused = {value = function() return math.floor((pct or 1) * 100) end},
                    perish = {value = function() return math.floor((pct or 1) * 62) end},
                },
            },
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 40 end, IsFull = function() return false end} or nil,
        },
    }
end

local it_hambat = make_item(301, "hambat", 0.9)
local it_lantern = make_item(302, "lantern", 0.8)
local it_glow = make_item(303, "wormlight_lesser", 0.9, 20)
local eq_hands = it_hambat
local is_in_light = true
local wormlight_radius = 0.0

local player
local wormlight_ent = {
    GUID = 399, prefab = "wormlight_light_lesser",
    IsValid = function() return wormlight_radius > 0.0 end,
    HasTag = function(_, tg) return tg == "FX" end,
    entity = {IsVisible = function() return true end, GetParent = function() return player end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end},
    Light = {IsEnabled = function() return wormlight_radius > 0.0 end, GetRadius = function() return wormlight_radius end},
}
local spider = {
    GUID = 5001, prefab = "spider",
    IsValid = function() return true end,
    HasTag = function(_, tg) return tg == "hostile" or tg == "monster" or tg == "_combat" end,
    entity = {IsVisible = function() return true end},
    GetPhysicsRadius = function() return 0.5 end,
    Transform = {GetWorldPosition = function() return 4, 0, 0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    replica = {combat = {GetTarget = function() return player end}},
}
player = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end,
    HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetPhysicsRadius = function() return 0.5 end,
    IsInLight = function() return is_in_light end,
    LightWatcher = {IsInLight = function() return is_in_light end, GetLightValue = function() return is_in_light and 0.9 or 0.0 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    HUD = {name = "HUD"},
    children = {[wormlight_ent] = true},
    components = {
        playercontroller = {IsBusy = function() return false end, IsEnabled = function() return true end, ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop, GetPlatformRelativePosition = function(_, x, z) return nil, x, z end},
        playeractionpicker = {SortActionList = function(_, a) return a or {} end, GetLeftClickActions = function() return {} end, GetRightClickActions = function() return {} end},
        skilltreeupdater = {IsActivated = function() return false end, GetActivatedSkills = function() return {} end},
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1 end},
        sanity = {GetCurrent = function() return 150 end, Max = function() return 200 end, GetPercent = function() return 0.75 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = eq_hands} end,
            GetEquippedItem = function(_, slot) return slot == "hands" and eq_hands or nil end,
            GetItems = function() return {it_hambat, it_lantern, it_glow} end,
        },
    },
}
local world_ents = {player, spider, wormlight_ent}

local G = {
    json = jsonenv,
    pairs = pairs, ipairs = ipairs, next = next, type = type, tostring = tostring, tonumber = tonumber,
    pcall = pcall, error = error, math = math, table = table, string = string, select = select, rawget = rawget,
    print = noop, GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end,
    GetTime = function() return clock end, walltime = function() return clock end, FRAMES = 1/30,
    require = function(n) if n == "screens/redux/scrapbookdata" then return {} end return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end end,
    TheNet = {IsDedicated = function() return false end, GetIsClient = function() return true end, GetSessionIdentifier = function() return "s-glow" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    ThePlayer = player,
    Ents = {[1001] = player, [5001] = spider, [399] = wormlight_ent},
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"},
    RPC = {DirectWalking = 1, StopWalking = 2, UseItemFromInvTile = 7},
    ACTIONS = {EAT = {code = 25}},
    AllRecipes = {},
    TheInput = {OnControl = noop, OnMouseButton = noop, OnRawKey = noop},
    TheWorld = {
        HasTag = function(_, tg) return tg == "cave" end,
        state = {cycles = 1, time = 0.5, phase = "night", season = "autumn", isfullmoon = false},
        Map = {IsPassableAtPoint = function() return true end},
    },
    TheSim = {
        FindEntities = function(_, cx, cy, cz, r)
            local out = {}
            for _, e in ipairs(world_ents) do
                if e:IsValid() then
                    local ex, _, ez = e.Transform:GetWorldPosition()
                    if (ex - cx)^2 + (ez - cz)^2 <= r * r then out[#out + 1] = e end
                end
            end
            return out
        end,
        QueryServer = function(_, url, cb, _, body)
            if url:find(":8766/exchange") then
                last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then
                sent_frames[#sent_frames + 1] = jsonenv.decode(body)
                -- Malicious/buggy policy requesting verb=13 (EAT_GLOWBERRY) EVERY single tick!
                cb(jsonenv.encode_compliant({ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 13}), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2)
        if code == 7 and a1 == 25 then
            sent_rpcs[#sent_rpcs + 1] = a2 and a2.prefab or "unknown"
        end
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif math.abs(period - 0.1) < 0.01 then
                if crl_task == nil then crl_task = "watchdog" else crl_task = fn end
            end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- Arm combat_rl in caves (clear_hostiles)
exchange_tick()
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq,
    control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "clear_hostiles", url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "glow-guard"},
}), true, 200)

-- 1) Standing in ground-lantern light with hambat -> 5 ticks of verb=13 MUST send 0 EAT RPCs!
for _ = 1, 5 do clock = clock + 0.1; crl_task() end
local eats_in_ground_light = #sent_rpcs

-- 2) Step into darkness -> verb=13 sends 1 EAT RPC, then 0.5s later (during 2.0s cooldown) sends 0 more!
is_in_light = false
clock = clock + 0.1; crl_task()
local eats_after_first_dark = #sent_rpcs
clock = clock + 0.5; crl_task()
local eats_during_cd = #sent_rpcs

-- 3) Active wormlight_light_lesser (radius=2.5 -> glow_rem=50.0s > 22s) -> frame emits glow_rem=50.0 AND past 2.0s cd sends 0 EAT RPCs!
wormlight_radius = 2.5
clock = clock + 3.0; crl_task()
local detected_glow_rem = sent_frames[#sent_frames].p.glow_rem
local eats_while_glowing = #sent_rpcs

-- 4) Glow fades to radius=0.8 (glow_rem=16.0s <= 22s) & Wilson holds lantern in light -> verb=13 cleanly sends 1 EAT RPC!
wormlight_radius = 0.8
is_in_light = true
eq_hands = it_lantern
clock = clock + 3.0; crl_task()
local faded_glow_rem = sent_frames[#sent_frames].p.glow_rem
local eats_after_fade_lantern = #sent_rpcs

TEST_RESULT = jsonenv.encode_compliant({
    eats_in_ground_light = eats_in_ground_light,
    eats_after_first_dark = eats_after_first_dark,
    eats_during_cd = eats_during_cd,
    detected_glow_rem = detected_glow_rem,
    eats_while_glowing = eats_while_glowing,
    faded_glow_rem = faded_glow_rem,
    eats_after_fade_lantern = eats_after_fade_lantern,
})
`);

  assert.equal(out.eats_in_ground_light, 0, '#459: Standing hands-free in ground-lantern light must send 0 glowberry EAT RPCs');
  assert.equal(out.eats_after_first_dark, 1, '#459: Darkness with no glowberry buff must allow 1 EAT RPC');
  assert.equal(out.eats_during_cd, 1, '#459: 2.0s cooldown must prevent double-eating before inventory confirms');
  assert.equal(out.detected_glow_rem, 50, '#459: build_combat_frame must detect active wormlight_light_lesser radius -> glow_rem=50s');
  assert.equal(out.eats_while_glowing, 1, '#459: Active glowberry light (>22s) must block EAT_GLOWBERRY even past 2.0s cooldown');
  assert.equal(out.faded_glow_rem, 16, '#459: Faded wormlight_light_lesser radius=0.8 must report glow_rem=16s');
  assert.equal(out.eats_after_fade_lantern, 2, '#459: Holding lantern with glow_rem<=22s must cleanly permit 1 fresh glowberry eat');
});

test('Adapter 0.25.0 (rev 14): dual-shard surface/caves weight loader + eager unload, Marotter (otter) + anims + neutral force, orangestaff passive-only, yellowamulet/eyebrellahat/raincoat protection, and #558 lantern guard', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const out = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

local clock, real_clock = 50.0, 200.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local is_cave_shard = false
local sent_rpcs = {}
local sent_frames = {}
local next_resp_queue = {}
local import_log = {}
local function noop() end

local function make_item(guid, prefab, pct, stack)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end}}},
            stackable = stack and {StackSize = function() return stack end, MaxSize = function() return 40 end, IsFull = function() return false end} or nil,
        },
    }
end

local it_spear = make_item(301, "spear", 0.90)
local it_orangestaff = make_item(302, "orangestaff", 0.50)
local it_eyebrella = make_item(303, "eyebrellahat", 0.90)
local it_yellowamulet = make_item(304, "yellowamulet", 0.85)
local it_raincoat = make_item(305, "raincoat", 0.85)
local it_hat = make_item(306, "footballhat", 0.95)
local it_suit = make_item(307, "armorwood", 0.95)
local it_lantern = make_item(308, "lantern", 0.70)

local eq_hands, eq_head, eq_body = it_spear, it_eyebrella, it_suit
local inv_items = {it_orangestaff, it_hat, it_suit, it_lantern}

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return ox * ox + oz * oz end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 0 end, GetMaxMoisture = function() return 100 end,
    IsInLight = function() return true end, LightWatcher = {GetLightValue = function() return 0.9 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1.0 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return true end, CanBuild = function() return true end, CanLearn = function() return true end, IsBuildBuffered = function() return false end, HasIngredients = function() return true end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return 15 end, IsFull = function() return false end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = eq_hands, head = eq_head, body = eq_body} end,
            GetEquippedItem = function(_, s) if s == "hands" then return eq_hands elseif s == "head" then return eq_head elseif s == "body" then return eq_body end return nil end,
            GetItems = function() return inv_items end,
        },
    },
}

local otter_valid = true
local otter_anim = "bite"
local otter_ent = {
    GUID = 7001, prefab = "otter",
    IsValid = function() return otter_valid end, GetDisplayName = function() return "Marotter" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) return tg == "animal" or tg == "attack" end,
    Transform = {GetWorldPosition = function() return 3.0, 0, 0.0 end, GetRotation = function() return 180 end},
    GetPhysicsRadius = function() return 0.5 end,
    AnimState = {IsCurrentAnimation = function(_, n) return n == otter_anim end, GetCurrentAnimationFrame = function() return 4 end},
    replica = {combat = {GetTarget = function() return player_ent end}},
}
local ground_lantern = {
    GUID = 7002, prefab = "lantern",
    IsValid = function() return true end, GetDisplayName = function() return "Lantern" end,
    entity = {IsVisible = function() return true end},
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return 1.5, 0, 0.0 end, GetRotation = function() return 0 end},
    Light = {IsEnabled = function() return true end, GetRadius = function() return 4.2 end, GetCalculatedRadius = function() return 4.2 end},
}
local world_ents = {player_ent, otter_ent, ground_lantern}
local ents_by_guid = {[1001] = player_ent, [7001] = otter_ent, [7002] = ground_lantern}

local rpc_names = {[1]="DirectWalking",[2]="StopWalking",[3]="LeftClick",[4]="RightClick",[5]="AttackButton",[6]="UseItemFromInvTile",[7]="DropItemFromInvTile",[8]="MakeRecipeFromMenu",[9]="StopControl"}
local action_names = {[1]="WALKTO",[2]="ATTACK",[3]="EQUIP",[4]="UNEQUIP",[5]="PICKUP"}

local G = {
    pcall = pcall, error = error, tonumber = tonumber, pairs = pairs, ipairs = ipairs, print = noop,
    math = math, table = table, string = string, tostring = tostring, type = type, rawget = rawget, rawset = rawset,
    loadstring = load, load = load, json = jsonenv, FRAMES = 1/30,
    package = {loaded = {}},
    require = function(n)
        if n == "screens/redux/scrapbookdata" then return {} end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    GetStaticTime = function() return clock end, GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    Vector3 = function(x,y,z) return {x=x,y=y,z=z} end,
    BufferedAction = function(d,t,a,i,p) return {doer=d,target=t,action=a,invobject=i,pos=p} end,
    EQUIPSLOTS = {HANDS="hands",HEAD="head",BODY="body"}, CONTROL_ATTACK = 100,
    RPC = {DirectWalking=1,StopWalking=2,LeftClick=3,RightClick=4,AttackButton=5,UseItemFromInvTile=6,DropItemFromInvTile=7,MakeRecipeFromMenu=8,StopControl=9},
    ACTIONS = {WALKTO={code=1},ATTACK={code=2},EQUIP={code=3},UNEQUIP={code=4},PICKUP={code=5}},
    AllRecipes = {armorwood={name="armorwood",product="armorwood",ingredients={},rpc_id=104}},
    CanPrototypeRecipe = function() return true end, RoundBiasedUp = math.ceil,
    Ents = ents_by_guid, ThePlayer = player_ent,
    TheNet = {IsDedicated = function() return false end, GetServerName = function() return "dev" end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {OnControl=noop,OnMouseButton=noop,OnRawKey=noop},
    TheWorld = {
        HasTag = function(_, tg) return tg == "cave" and is_cave_shard end,
        state = {cycles=1,time=0.2,phase="night",isfullmoon=false,season="autumn"},
        Map = {IsPassableAtPoint = function() return true end},
    },
    TheSim = {
        FindEntities = function()
            local out = {}
            for _, e in ipairs(world_ents) do if e:IsValid() then out[#out + 1] = e end end
            return out
        end,
        GetLightAtPoint = function() return 1.0 end,
        QueryServer = function(_, url, cb, _, body)
            if url:find(":8766/exchange") then last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find(":8769/act") then
                sent_frames[#sent_frames + 1] = jsonenv.decode(body)
                local r = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                cb(jsonenv.encode_compliant(r), true, 200)
            end
        end,
    },
    CanEntitySeeTarget = function() return true end,
    SendRPCToServer = function(code, a1, a2, a3, a4, a5, a6)
        local r = {rpc = rpc_names[code] or tostring(code)}
        if r.rpc == "UseItemFromInvTile" then r.action = action_names[a1] or a1; r.item = a2 and a2.prefab or nil
        elseif r.rpc == "DropItemFromInvTile" then r.item = a1 and a1.prefab or nil
        elseif r.rpc == "LeftClick" then r.action = action_names[a1] or a1; r.target = a4 and a4.prefab or nil; r.controlmods = a6 end
        sent_rpcs[#sent_rpcs + 1] = r
    end,
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn=noop,RemoveOnUpdateFn=noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}

local modenv
modenv = {
    GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(path)
        import_log[#import_log + 1] = path
        if path:find("combat_lua_runtime") then
            modenv.DST_MCP_CombatLua = {
                create_engine = function(spec)
                    return {
                        reset = noop,
                        step_frame = function() return {ok=true,active=true,move=0,move_dx=0,move_dz=0,verb=0,latency_ms=0.5} end,
                        info = {
                            arch_variant = "self_attn_gru", actor_params = 275000,
                            weights_sha256 = spec.weights_sha256, policy_hz = 15, load_ms = 10.0,
                            obs_schema_version = "combat_v2",
                            obs_schema_hash = "0xa80246017155474f", engine_fingerprint = "0xefc7d59bdea84cfa",
                        },
                    }
                end,
            }
            return nil
        elseif path:find("combat_surface_weights") then
            -- Both shard weight files set the SAME global DST_MCP_CombatLuaWeights (matching real export_lua.py)!
            modenv.DST_MCP_CombatLuaWeights = {obs_schema_version = "combat_v2", weights_sha256 = string.rep("a", 64), policy_hz = 15}
            return nil
        elseif path:find("combat_caves_weights") then
            modenv.DST_MCP_CombatLuaWeights = {obs_schema_version = "combat_v2", weights_sha256 = string.rep("c", 64), policy_hz = 15}
            return nil
        end
        local src = path:find("control") and CONTROL_SOURCE or path:find("catalog_data") and CATALOG_DATA_SOURCE or path:find("ruins_actions") and RUINS_ACTIONS_SOURCE or path:find("ag_host") and AG_HOST_SOURCE or path:find("combat_host") and COMBAT_HOST_SOURCE or COOKING_SOURCE
        assert(load(src, "@" .. path, "t", modenv))()
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

-- 1) Dual-shard loader: Surface -> Caves eager unload -> OnNetworkDisconnect unload!
exchange_tick()
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}, combat_mode = {active = false, backend = "lua"}}), true, 200)
exchange_tick()
local surf_lua = last_exchange_obs.observation.combat_rl.lua
local global_cleared_after_surf = (modenv.DST_MCP_CombatLuaWeights == nil)

is_cave_shard = true
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}, combat_mode = {active = false, backend = "lua"}}), true, 200)
exchange_tick()
local caves_lua = last_exchange_obs.observation.combat_rl.lua
local global_cleared_after_caves = (modenv.DST_MCP_CombatLuaWeights == nil)

-- Switch to RL backend for deterministic verb tests on Marotter, orangestaff, yellowamulet, eyebrellahat, #558 lantern guard!
is_cave_shard = false
exchange_cb(jsonenv.encode_compliant({
    ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"},
    combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"7001"}, url = "http://127.0.0.1:8769/act", hz = 10, activation_id = "rev14-act"},
}), true, 200)

-- Step A: Eyebrella + Armorwood + stowed orangestaff + Marotter (bite):
-- verb 3 (EQUIP_BEST_HEAD_ARMOR) MUST be blocked to protect eyebrellahat while armorwood is intact!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 3}
clock = clock + 1.5; crl_task()
local frame_eyebrella = sent_frames[#sent_frames]
local rpcs_after_v3_protected = #sent_rpcs

-- Step B: verb 2 (EQUIP_SPEED_ITEM) equips orangestaff via UseItemFromInvTile(EQUIP) ONLY (never RightClick)!
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 2}
clock = clock + 1.5; crl_task()
local rpc_orangestaff = sent_rpcs[#sent_rpcs]

-- Step C: Swap to yellowamulet + footballhat + Marotter anim=eat_pst -> move_speed_mult=1.20x, body_pct=0, verb 4 blocked!
eq_head = it_hat
eq_body = it_yellowamulet
otter_anim = "eat_pst"
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 4}
clock = clock + 1.5; crl_task()
local frame_magi = sent_frames[#sent_frames]
local rpcs_after_v4_protected = #sent_rpcs

-- Step D: Attack Marotter (otter) -> controlmods == 2 (combat_neutral_force)!
otter_anim = "pickup"
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 20, target_id = "7001"}
clock = clock + 1.5; crl_task()
local frame_pickup = sent_frames[#sent_frames]
local rpc_attack_otter = sent_rpcs[#sent_rpcs]

-- Step E: #558 Lantern Guard:
--   E1) With Marotter visible, verb 8 (DROP_LANTERN) succeeds -> sets last_lantern_drop_t!
--   E2) +0.4s later (<1.0s), verb 9 (PICKUP_LANTERN) MUST be blocked!
--   E3) +1.1s after drop (>=1.0s), verb 9 (PICKUP_LANTERN) succeeds!
--   E4) +0.4s after pickup (<1.0s), verb 8 (DROP_LANTERN) MUST be blocked!
--   E5) Hide Marotter (0 visible mobs) & advance +1.5s (>=1.0s): verb 8 (DROP_LANTERN) MUST STILL be blocked when 0 mobs are visible!
--   E6) With 0 mobs visible & >=1.0s past drop, verb 9 (PICKUP_LANTERN) MUST STILL work for post-fight recovery!
local function has_rpc_since(start_idx, rpc_name, action_name)
    for i = start_idx + 1, #sent_rpcs do
        local r = sent_rpcs[i]
        if r.rpc == rpc_name and (action_name == nil or r.action == action_name) then return true end
    end
    return false
end

local rpcs_before_drop1 = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 8}
clock = clock + 1.5; crl_task()
local drop1_rpc = has_rpc_since(rpcs_before_drop1, "DropItemFromInvTile") and "DropItemFromInvTile" or nil

local rpcs_before_fast_pickup = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 9}
clock = clock + 0.4; crl_task()
local fast_pickup_sent = has_rpc_since(rpcs_before_fast_pickup, "LeftClick", "PICKUP")

local rpcs_before_ok_pickup = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 9}
clock = clock + 0.8; crl_task()
local ok_pickup_rpc = has_rpc_since(rpcs_before_ok_pickup, "LeftClick", "PICKUP") and "PICKUP" or nil

local rpcs_before_fast_drop = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 8}
clock = clock + 0.4; crl_task()
local fast_drop_sent = has_rpc_since(rpcs_before_fast_drop, "DropItemFromInvTile")

otter_valid = false
local rpcs_before_empty_drop = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 8}
clock = clock + 0.8; crl_task()
local empty_drop_sent = has_rpc_since(rpcs_before_empty_drop, "DropItemFromInvTile")

-- E6: Post-fight lantern pickup with 0 mobs visible still works!
local rpcs_before_empty_pickup = #sent_rpcs
next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 9}
clock = clock + 0.2; crl_task()
local empty_pickup_rpc = has_rpc_since(rpcs_before_empty_pickup, "LeftClick", "PICKUP") and "PICKUP" or nil

-- Finally switch back to backend="lua", verify loaded, then trigger OnNetworkDisconnect -> must eagerly unload active Lua engine!
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}, combat_mode = {active = false, backend = "lua"}}), true, 200)
exchange_tick()
local pre_disc_ready = last_exchange_obs.observation.combat_rl.lua.ready
exchange_cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq, control = {bridge_id = "b1", intent = "release"}}), true, 200)
G.OnNetworkDisconnect()
exchange_tick()
local post_disc_lua = last_exchange_obs.observation.combat_rl.lua

TEST_RESULT = jsonenv.encode_compliant({
    surf_lua = surf_lua,
    caves_lua = caves_lua,
    global_cleared_after_surf = global_cleared_after_surf,
    global_cleared_after_caves = global_cleared_after_caves,
    pre_disc_ready = pre_disc_ready,
    post_disc_ready = post_disc_lua and post_disc_lua.ready,
    frame_eyebrella = frame_eyebrella,
    rpcs_after_v3_protected = rpcs_after_v3_protected,
    rpc_orangestaff = rpc_orangestaff,
    frame_magi = frame_magi,
    rpcs_after_v4_protected = rpcs_after_v4_protected,
    frame_pickup = frame_pickup,
    rpc_attack_otter = rpc_attack_otter,
    drop1_rpc = drop1_rpc,
    fast_pickup_sent = fast_pickup_sent,
    ok_pickup_rpc = ok_pickup_rpc,
    fast_drop_sent = fast_drop_sent,
    empty_drop_sent = empty_drop_sent,
    empty_pickup_rpc = empty_pickup_rpc,
})
`);

  assert.equal(out.surf_lua.ready, true);
  assert.equal(out.surf_lua.shard, 'surface');
  assert.equal(out.surf_lua.weights_sha256, 'a'.repeat(64));
  assert.equal(out.global_cleared_after_surf, true, 'must clear DST_MCP_CombatLuaWeights after loading surface weights');
  assert.equal(out.caves_lua.ready, true);
  assert.equal(out.caves_lua.shard, 'caves');
  assert.equal(out.caves_lua.weights_sha256, 'c'.repeat(64), 'shard switch must eagerly unload surface and load caves weights with zero global collision');
  assert.equal(out.global_cleared_after_caves, true, 'must clear DST_MCP_CombatLuaWeights after loading caves weights');
  assert.equal(out.pre_disc_ready, true, 'Lua engine must be loaded before OnNetworkDisconnect');
  assert.equal(out.post_disc_ready, false, 'OnNetworkDisconnect must eagerly unload active combat_rl Lua engine');

  assert.equal(out.frame_eyebrella.p.is_insulated, true);
  assert.equal(out.frame_eyebrella.p.head_insulated, true);
  assert.equal(out.frame_eyebrella.p.head_pct, 0);
  assert.equal(out.frame_eyebrella.p.has_speed_item, true, 'stowed orangestaff must register as speed item');
  assert.equal(out.frame_eyebrella.p.speed_item_bonus, 0.25);
  assert.equal(out.frame_eyebrella.mobs[0].prefab, 'otter');
  assert.equal(out.frame_eyebrella.mobs[0].anim, 'bite');
  assert.equal(out.rpcs_after_v3_protected, 0, 'verb 3 must NOT overwrite eyebrellahat while armorwood is intact');
  assert.deepEqual(out.rpc_orangestaff, { rpc: 'UseItemFromInvTile', action: 'EQUIP', item: 'orangestaff' });

  assert.equal(out.frame_magi.p.wearing_yellowamulet, true);
  assert.equal(out.frame_magi.p.body_pct, 0);
  assert.equal(out.frame_magi.p.move_speed_mult, 1.2);
  assert.equal(out.frame_magi.mobs[0].anim, 'eat_pst');
  assert.equal(out.rpcs_after_v4_protected, 1, 'verb 4 must NOT overwrite yellowamulet while footballhat is intact');

  assert.equal(out.frame_pickup.mobs[0].anim, 'pickup');
  assert.equal(out.rpc_attack_otter.rpc, 'LeftClick');
  assert.equal(out.rpc_attack_otter.action, 'ATTACK');
  assert.equal(out.rpc_attack_otter.target, 'otter');
  assert.equal(out.rpc_attack_otter.controlmods, 2, 'Marotter (otter) must use neutral force-attack controlmods=2');

  assert.equal(out.drop1_rpc, 'DropItemFromInvTile', '#558: DROP_LANTERN allowed when >=1 mob visible');
  assert.equal(out.fast_pickup_sent, false, '#558: PICKUP_LANTERN blocked within <1.0s of drop');
  assert.equal(out.ok_pickup_rpc, 'PICKUP', '#558: PICKUP_LANTERN allowed once >=1.0s after drop');
  assert.equal(out.fast_drop_sent, false, '#558: DROP_LANTERN blocked within <1.0s of pickup');
  assert.equal(out.empty_drop_sent, false, '#558: DROP_LANTERN blocked when 0 mobs are visible');
  assert.equal(out.empty_pickup_rpc, 'PICKUP', '#558: post-fight PICKUP_LANTERN still allowed when 0 mobs are visible');
});

test('Adapter 0.28.1 (rev 15): EXPECTED_ENGINE_FINGERPRINT=0xefc7d59bdea84cfa, V_PICKUP_LANTERN inv_free_slots>0 gate, and ground_lantern_id post-clear loot_hold', t => {
  const jsonSource = loadInstalledJson(t);
  if (!jsonSource) return;

  const rtSource = readFileSync(join(project, 'mod/scripts/dst_mcp/combat_lua_runtime.lua'), 'utf8');
  const out = runLuaSandbox(jsonSource, `
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()

-- Part 1: Direct combat_lua_runtime.lua rev 15 fingerprint + V_PICKUP_LANTERN inv_free_slots > 0 mask gate
local rt_env = setmetatable({GLOBAL = _G}, {__index = _G})
local rt = assert(load(${JSON.stringify(rtSource)}, "@combat_lua_runtime.lua", "t", rt_env))()
local enc = rt.create_encoder(_G)
local function mk_lan_frame(free_slots)
    return {
        sim_t = 10.0, lc = "in_game",
        world = {shard = "surface", phase = "night"},
        goal = {mode = "engage_target"},
        p = {x = 0, z = 0, hp = 150, hun = 150, san = 150, hands = "hambat", hands_pct = 1.0, inv = {free_slots = free_slots}},
        mobs = {},
        hazards = {{id = "5001", prefab = "lantern", x = 1.5, z = 0.0, r = 4.5, is_light_source = true, is_active_or_landed = true, can_see = true}},
        loot = {},
    }
end
local vmask_free = enc.extract_frame(mk_lan_frame(1)).verb_mask[10]
local vmask_full = enc.extract_frame(mk_lan_frame(0)).verb_mask[10]

-- Part 2: modmain.lua ground_lantern_id post-clear loot_hold (holds when recoverable, releases on pickup / full inv / fire / >24u)
local clock, real_clock = 50.0, 200.0
local postinit, exchange_tick, crl_task = nil, nil, nil
local exchange_cb, last_exchange_obs = nil, nil
local next_resp_queue = {}
local function noop() end

local function make_item(guid, prefab, pct)
    return {
        GUID = guid, prefab = prefab,
        IsValid = function() return true end,
        HasTag = function() return false end,
        GetDisplayName = function() return prefab end,
        replica = {
            inventoryitem = {classified = {percentused = {value = function() return math.floor((pct or 1) * 100 + 0.5) end}}},
        },
    }
end

local it_hambat = make_item(301, "hambat", 1.0)
local it_suit = make_item(302, "armorwood", 1.0)
local it_lantern = make_item(308, "lantern", 0.80)
local inv_slots = 15
local inv_items = {it_lantern}

local player_ent = {
    GUID = 1001, prefab = "wilson",
    IsValid = function() return true end, HasTag = function() return false end,
    entity = {IsVisible = function() return true end, CanPredictMovement = function() return false end},
    GetDistanceSqToInst = function(_, o) local ox, _, oz = o.Transform:GetWorldPosition(); return ox * ox + oz * oz end,
    GetPhysicsRadius = function() return 0.5 end,
    GetMoisture = function() return 0 end, GetMaxMoisture = function() return 100 end,
    IsInLight = function() return true end, LightWatcher = {GetLightValue = function() return 0.9 end},
    Transform = {GetWorldPosition = function() return 0, 0, 0 end, GetRotation = function() return 0 end},
    AnimState = {IsCurrentAnimation = function() return false end, GetCurrentAnimationFrame = function() return 0 end},
    GetDisplayName = function() return "Wilson" end,
    components = {
        playercontroller = {
            IsBusy = function() return false end, IsEnabled = function() return true end,
            ismastersim = false, ClearActionHold = noop, RemoteStopAllControls = noop, RemoteStopWalking = noop,
            GetPlatformRelativePosition = function(_, x, z) return nil, x, z end,
        },
    },
    replica = {
        health = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        hunger = {GetCurrent = function() return 150 end, Max = function() return 150 end, GetPercent = function() return 1.0 end},
        sanity = {GetCurrent = function() return 200 end, Max = function() return 200 end, GetPercent = function() return 1.0 end},
        combat = {CanTarget = function() return true end},
        builder = {KnowsRecipe = function() return false end, CanBuild = function() return false end, CanLearn = function() return false end, IsBuildBuffered = function() return false end, HasIngredients = function() return false end, GetTechTrees = function() return {} end, IngredientMod = function() return 1 end, IsBusy = function() return false end},
        inventory = {
            GetNumSlots = function() return inv_slots end, IsFull = function() return #inv_items >= inv_slots end, GetActiveItem = function() return nil end,
            GetEquips = function() return {hands = it_hambat, body = it_suit} end,
            GetEquippedItem = function(_, s) if s == "hands" then return it_hambat elseif s == "body" then return it_suit end return nil end,
            GetItems = function() return inv_items end,
        },
    },
}

local mob_alive = true
local mob_ent = {
    GUID = 7101, prefab = "tallbird",
    IsValid = function() return true end, GetDisplayName = function() return "Tallbird" end,
    entity = {IsVisible = function() return true end},
    HasTag = function(_, tg) if not mob_alive then return tg == "isdead" end return tg == "hostile" end,
    Transform = {GetWorldPosition = function() return 4.0, 0, 0.0 end, GetRotation = function() return 180 end},
    AnimState = {IsCurrentAnimation = function(_, n) return (not mob_alive and n == "death") or (mob_alive and n == "idle") end, GetCurrentAnimationFrame = function() return 1 end},
    GetPhysicsRadius = function() return 0.5 end,
    replica = {combat = {GetTarget = function() return mob_alive and player_ent or nil end}},
}

local pickups = 0
local gl_on_ground, gl_x, gl_z = false, 2.0, 0.0
local gl_ent = {
    GUID = 308, prefab = "lantern",
    IsValid = function() return gl_on_ground end,
    HasTag = function(_, tg) return (not gl_on_ground) and tg == "INLIMBO" end,
    entity = {IsVisible = function() return gl_on_ground end},
    Light = {IsEnabled = function() return gl_on_ground end, GetCalculatedRadius = function() return 4.5 end},
    Transform = {GetWorldPosition = function() return gl_x, 0, gl_z end, GetRotation = function() return 0 end},
}

local fire_on_ground, fire_x, fire_z = false, 2.5, 0.0
local fire_ent = {
    GUID = 7201, prefab = "houndfire",
    IsValid = function() return fire_on_ground end,
    HasTag = function(_, tg) return tg == "FX" or tg == "fire" end,
    entity = {IsVisible = function() return fire_on_ground end, GetParent = function() return nil end},
    Transform = {GetWorldPosition = function() return fire_x, 0, fire_z end, GetRotation = function() return 0 end},
}

local G = {
    json = jsonenv,
    pairs = pairs, ipairs = ipairs, next = next, type = type, tonumber = tonumber, tostring = tostring,
    pcall = pcall, error = error, assert = assert, rawget = rawget, rawset = rawset, print = noop,
    math = math, string = string, table = table, collectgarbage = collectgarbage,
    load = load, loadstring = load, package = {loaded = {}},
    GetStaticTime = function() return clock end,
    GetTime = function() return clock end,
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    require = function(n)
        if n == "screens/redux/scrapbookdata" then return {} end
        return function() return {SetHAnchor=noop,SetVAnchor=noop,SetScaleMode=noop,SetPosition=noop,SetClickable=noop,SetString=noop,SetColour=noop} end
    end,
    Vector3 = function(x, y, z) return {x = x, y = y, z = z} end,
    BufferedAction = function(d, t, a, i, p) return {doer = d, target = t, action = a, invobject = i, pos = p} end,
    FRAMES = 1 / 30,
    EQUIPSLOTS = {HANDS = "hands", BODY = "body", HEAD = "head"}, CONTROL_ATTACK = 100,
    RPC = {DirectWalking = 1, StopWalking = 2, LeftClick = 3, RightClick = 4, AttackButton = 5, UseItemFromInvTile = 6, DropItemFromInvTile = 7, MakeRecipeFromMenu = 8, StopControl = 9},
    ACTIONS = {WALKTO = {code = 1}, ATTACK = {code = 2}, EQUIP = {code = 3}, UNEQUIP = {code = 4}, PICKUP = {code = 5}},
    AllRecipes = {}, CanPrototypeRecipe = function() return false end, RoundBiasedUp = math.ceil,
    SendRPCToServer = function(code, action, x, z, target)
        if code == 3 and action == 5 and target == gl_ent then pickups = pickups + 1 end
    end,
    TheNet = {GetIsClient = function() return true end, GetIsServer = function() return false end, GetServerName = function() return "Test" end, GetSessionIdentifier = function() return "s-r15" end, GetClientTable = function() return {} end, IsDedicated = function() return false end},
    TheFrontEnd = {GetActiveScreen = function() return {name = "HUD"} end},
    TheInput = {AddKeyDownHandler = noop, AddMouseButtonHandler = noop, AddControlHandler = noop, IsKeyDown = function() return false end, IsControlPressed = function() return false end},
    ThePlayer = player_ent,
    TheWorld = {
        HasTag = function() return false end,
        state = {phase = "night", season = "autumn", cycles = 1, time = 0.9, isfullmoon = false, timeuntilphase = function() return 60 end},
        Map = {IsPassableAtPoint = function() return true end, GetTileAtPoint = function() return 4 end, GetTileCoordsAtPoint = function() return 0, 0 end, GetTileCenterPoint = function() return 0, 0, 0 end},
        GroundCreep = {OnCreep = function() return false end},
    },
    TheSim = {
        GetLightAtPoint = function() return 1.0 end,
        QueryServer = function(_, url, cb, _, body)
            if url:find("/exchange", 1, true) then
                last_exchange_obs = jsonenv.decode(body); exchange_cb = cb
            elseif url:find("/act", 1, true) then
                local resp = table.remove(next_resp_queue, 1) or {ok = true, active = true, move = 0, move_dx = 0, move_dz = 0, verb = 0}
                cb(jsonenv.encode_compliant(resp), true, 200)
            end
        end,
        FindEntities = function()
            local res = {}
            if mob_ent then res[#res + 1] = mob_ent end
            if gl_on_ground then res[#res + 1] = gl_ent end
            if fire_on_ground then res[#res + 1] = fire_ent end
            return res
        end,
        GetTick = function() return math.floor(clock * 30) end,
    },
    CanEntitySeeTarget = function() return true end,
    Ents = {[1001] = player_ent, [7101] = mob_ent, [308] = gl_ent, [7201] = fire_ent},
    OnNetworkDisconnect = noop,
    TheGlobalInstance = {
        components = {updatelooper = {AddOnUpdateFn = noop, RemoveOnUpdateFn = noop}},
        DoStaticPeriodicTask = function(_, period, fn)
            if math.abs(period - 0.25) < 0.01 then exchange_tick = fn
            elseif period < 0.105 and last_exchange_obs ~= nil then crl_task = fn end
            return {Cancel = noop}
        end,
        DoStaticTaskInTime = noop,
    },
}
G.GLOBAL = G
local modenv
modenv = {
    GLOBAL = G,
    AddGamePostInit = function(fn) postinit = fn end,
    modimport = function(p)
        if p:find("control", 1, true) then assert(load(CONTROL_SOURCE, "@" .. p, "t", modenv))()
        elseif p:find("catalog_data", 1, true) then assert(load(CATALOG_DATA_SOURCE, "@" .. p, "t", modenv))()
        elseif p:find("ruins_actions", 1, true) then assert(load(RUINS_ACTIONS_SOURCE, "@" .. p, "t", modenv))()
        elseif p:find("ag_host", 1, true) then assert(load(AG_HOST_SOURCE, "@" .. p, "t", modenv))()
        elseif p:find("combat_host", 1, true) then assert(load(COMBAT_HOST_SOURCE, "@" .. p, "t", modenv))()
        elseif p:find("cooking", 1, true) then assert(load(COOKING_SOURCE, "@" .. p, "t", modenv))() end
    end,
}
assert(load(MODMAIN_SOURCE, "@mod/modmain.lua", "t", modenv))()
postinit()

local function arm_case(act_id)
    mob_alive = true
    gl_on_ground = false
    gl_x, gl_z = 2.0, 0.0
    fire_on_ground = false
    inv_slots = 15
    inv_items = {it_lantern}
    exchange_tick()
    exchange_cb(jsonenv.encode_compliant({
        ack_seq = last_exchange_obs.seq,
        control = {bridge_id = "b1", intent = "adopt"},
        combat_mode = {active = true, backend = "rl", mode = "engage_target", target_ids = {"7101"}, activation_id = act_id, url = "http://127.0.0.1:8769/act", hz = 10},
    }), true, 200)
    -- Step 1: drop lantern while mob is alive
    next_resp_queue[#next_resp_queue + 1] = {ok = true, active = true, move = 0, verb = 8}
    clock = clock + 1.2; crl_task()
    gl_on_ground = true
    inv_items = {}
    -- Step 2: kill mob
    mob_alive = false
    clock = clock + 0.2; crl_task()
end

local function poll_obs()
    exchange_tick()
    if exchange_cb then
        local cb = exchange_cb; exchange_cb = nil
        cb(jsonenv.encode_compliant({ack_seq = last_exchange_obs.seq}), true, 200)
    end
    return last_exchange_obs.observation
end

-- Case A: Recoverable dropped lantern (d=13.37u, free_s>0, !fire) MUST hold handoff past 0.4s clear_debounce,
-- then release immediately once lantern is picked up!
arm_case("r15-hold-pickup")
gl_x = 13.37
clock = clock + 0.6; crl_task()
clock = clock + 0.6; crl_task()
local held_while_on_ground = poll_obs().combat_rl.active
assert(pickups == 1, "expected a targeted native lantern pickup, got " .. tostring(pickups))
gl_on_ground = false
inv_items = {it_lantern}
clock = clock + 0.2; crl_task()
clock = clock + 0.5; crl_task()
local released_after_pickup = not poll_obs().combat_rl.active

-- Case B: Full inventory (free_s == 0) MUST NOT hold handoff for uncollectible lantern!
arm_case("r15-full-inv")
inv_slots = 1; inv_items = {make_item(999, "twigs", 1.0)}
clock = clock + 0.6; crl_task()
clock = clock + 0.6; crl_task()
local released_when_full = not poll_obs().combat_rl.active

-- Case C: Lantern in houndfire danger (<=3.5u from fire, safely away from Wilson) MUST NOT hold handoff!
arm_case("r15-fire")
gl_x = 8.0; gl_z = 0.0
fire_on_ground = true; fire_x = 8.5; fire_z = 0.0
clock = clock + 0.6; crl_task()
clock = clock + 0.6; crl_task()
local released_in_fire = not poll_obs().combat_rl.active

arm_case("r15-boundary")
gl_x = 24.0
clock = clock + 0.6; crl_task()
clock = clock + 0.6; crl_task()
assert(poll_obs().combat_rl.active, "24u must hold")
clock = clock + 6.1; crl_task()
clock = clock + 0.6; crl_task()
assert(not poll_obs().combat_rl.active, "bounded hold must expire")

-- Case D: Lantern >24u away MUST NOT hold handoff!
arm_case("r15-far")
gl_x = 24.01; gl_z = 0.0
clock = clock + 0.6; crl_task()
clock = clock + 0.6; crl_task()
local released_when_far = not poll_obs().combat_rl.active

TEST_RESULT = jsonenv.encode_compliant({
    fp = rt.EXPECTED_ENGINE_FINGERPRINT,
    obs_hash = rt.EXPECTED_OBS_SCHEMA_HASH,
    vmask_free = vmask_free,
    vmask_full = vmask_full,
    held_while_on_ground = held_while_on_ground,
    released_after_pickup = released_after_pickup,
    released_when_full = released_when_full,
    released_in_fire = released_in_fire,
    released_when_far = released_when_far,
})
`);

  assert.equal(out.fp, '0xefc7d59bdea84cfa');
  assert.equal(out.obs_hash, '0xa80246017155474f');
  assert.equal(out.vmask_free, 1, 'rev 15: V_PICKUP_LANTERN allowed when inv_free_slots > 0');
  assert.equal(out.vmask_full, 0, 'rev 15: V_PICKUP_LANTERN masked off when inv_free_slots == 0');
  assert.equal(out.held_while_on_ground, true, 'rev 15: loot_hold must hold handoff while recoverable dropped lantern is on the ground');
  assert.equal(out.released_after_pickup, true, 'rev 15: handoff must release promptly once dropped lantern is recovered');
  assert.equal(out.released_when_full, true, 'rev 15: loot_hold must not stall when inventory is full (free_slots == 0)');
  assert.equal(out.released_in_fire, true, 'rev 15: loot_hold must not stall when dropped lantern is inside fire danger');
  assert.equal(out.released_when_far, true, 'rev 15: loot_hold must not stall when dropped lantern is >24u away');
});
