-- Zero-Cheat DST Native RL v1.2 Live Client Host (`DST_MCP_NativeRlHost`):
--   1. Runs on a fixed periodic cadence (default 0.1s stride, configurable 5..20 ticks/s).
--   2. Collects ONLY strictly client-visible state (replicas, tags, FindEntities<=34u,
--      CanEntitySeePoint, Map:IsPassableAtPoint, GetLightAtPoint, GroundCreep:OnCreep,
--      RoadManager:IsOnRoad, playeractionpicker) — ZERO hidden server internals.
--   3. Supports dual backends through one unified snapshot + GUID-addressed 9-verb dispatcher:
--      - `lua`: zero-HTTP pure-Lua 5.1.4 distilled `int8 RK` engine (`DST_MCP_NativeRlLua`)
--        routing Overworld / Caves / Miniboss specialists locally with 0 KB/step GC.
--      - `http` / `cuda`: optional local full-size CUDA policy server via `ctx.http_post_act`
--        (excluded automatically in standalone Workshop builds).
--   4. Exposes Risk Advisor outputs (`p_win`, `p_death_5s`, `expected_dmg_5s`) and
--      `native_rl.last_telemetry` for live planners, HUD, and `dst-viewer convert`.

local M = {}

local DIAG = 0.7071067811865476
local MAX_CLICK_RANGE = 64.0
local RAY_RANGE = 20.0
local ENTITY_OBS_RANGE = 34.0
local RAY_DIRS = {
    {1.0, 0.0},
    {DIAG, DIAG},
    {0.0, 1.0},
    {-DIAG, DIAG},
    {-1.0, 0.0},
    {-DIAG, -DIAG},
    {0.0, -1.0},
    {DIAG, -DIAG},
}
local SEASON_INDEX = {autumn = 0, winter = 1, spring = 2, summer = 3}
local FUEL_TAGS = {"BURNABLE", "CHEMICAL", "CAVE", "NIGHTMARE", "WORMLIGHT", "MAGIC", "USAGE"}
local REPAIR_MODES = {"work", "health", "freshen", "finiteuses"}
local REPAIR_MATS = {
    "wood", "stone", "hay", "thulecite", "gem", "gears", "moonrock", "ice", "carrot",
    "sculpture", "fossil", "moon_altar", "kelp", "shell", "nightmare", "dreadstone", "salt", "vitae",
}
local ANIM_PROBES = {
    "atk_pre", "atk", "atk_pst", "atk_walk_pre", "atk_skid", "atk_collide", "attack",
    "warrior_atk", "spit", "bite", "hit", "stun_pre", "stun_loop", "stun_pst",
    "taunt", "sleep_loop", "run_loop", "walk_loop", "idle_loop", "idle", "death",
}
local WEB_RADIUS_BY_PREFAB = {
    spiderden = 5.0,
    spiderden_2 = 9.0,
    spiderden_3 = 9.0,
    spiderhole = 5.0,
    dropperweb = 5.0,
    sporecloud = 3.5,
    spore_moon = 3.0,
}

function M.bind(ctx)
    local G = ctx.G
    local pcall, pairs, ipairs, type, error = G.pcall, G.pairs, G.ipairs, G.type, G.error
    local tostring, tonumber, math, table, json = G.tostring, G.tonumber, G.math, G.table, G.json
    local session = ctx.session
    local now = ctx.now
    local lifecycle = ctx.lifecycle
    local report_error = ctx.report_error
    local stop_player = ctx.stop_player
    local finish = ctx.finish
    local get_active = ctx.get_active
    local get_mob_policy = ctx.get_mob_policy
    local native_rl = ctx.native_rl
    local catalog = ctx.catalog
    local http_post_act = ctx.http_post_act
    local http_url_valid = ctx.http_url_valid
    local native_rl_default_url = ctx.native_rl_default_url
    local load_native_rl_lua_engine = ctx.load_native_rl_lua_engine

    local function safe_call(fn, ...)
        if type(fn) ~= "function" then return nil end
        local ok, a, b, c = pcall(fn, ...)
        if ok then return a, b, c end
        return nil
    end

    local PORTABLE_LIGHT_PREFABS = {
        torch = true, lantern = true, minerhat = true,
        yellowstaff = true, opalstaff = true, pumpkin_lantern = true,
    }

    local function is_designated_guid(guid)
        if not guid then return false end
        local key = tostring(guid)
        for _, tid in ipairs(native_rl.target_ids or {}) do
            if tostring(tid) == key then return true end
        end
        return false
    end

    local function mob_disposition(ent)
        if type(get_mob_policy) ~= "function" or not ent then return nil end
        local ok_p, pol = pcall(get_mob_policy)
        if not ok_p or type(pol) ~= "table" then return nil end
        local tid = ent.GUID ~= nil and tostring(ent.GUID) or nil
        if tid and type(pol.targets) == "table" and pol.targets[tid] ~= nil then
            return pol.targets[tid]
        end
        if type(ent.prefab) == "string" and type(pol.prefabs) == "table" and pol.prefabs[ent.prefab] ~= nil then
            return pol.prefabs[ent.prefab]
        end
        return nil
    end

    local function is_policy_protected(ent)
        if not ent or is_designated_guid(ent.GUID) then return false end
        local disp = mob_disposition(ent)
        return disp == "safe" or disp == "ignore"
    end

    local function copy_shallow_list(arr)
        if type(arr) ~= "table" then return nil end
        local out = {}
        for i = 1, #arr do out[i] = arr[i] end
        return out
    end

    local function snapshot_rl_policy(pol)
        if type(pol) ~= "table" then return nil end
        local out = {}
        for k, v in pairs(pol) do
            if type(v) ~= "table" then out[k] = v end
        end
        return out
    end

    local function snapshot_telemetry(tel, fallback_action, pol_copy, step, tick_n)
        if type(tel) ~= "table" then return nil end
        local act_src = type(tel.action) == "table" and tel.action or fallback_action
        local act_copy = nil
        if type(act_src) == "table" then
            act_copy = {}
            for k, v in pairs(act_src) do
                if type(v) ~= "table" then act_copy[k] = v end
            end
        end
        local tp_copy = nil
        if type(tel.policy) == "table" then
            tp_copy = {}
            for k, v in pairs(tel.policy) do
                if type(v) == "table" then tp_copy[k] = copy_shallow_list(v)
                else tp_copy[k] = v end
            end
        end
        return {
            action = act_copy,
            policy = tp_copy,
            rays = tel.rays,
            vision = tel.vision,
            task = tel.task,
            masks = tel.masks,
            recipes = tel.recipes,
            entities_obs = tel.entities_obs,
            rl_policy = pol_copy,
            step = step,
            tick = tick_n,
        }
    end

    local function normalize_specialist(val)
        if type(val) ~= "string" then return nil end
        local s = val:lower()
        if s == "" or s == "auto" then return nil end
        return s
    end

    local function track_dropped_light(item, x, z)
        if not (item and item.GUID and type(item.prefab) == "string" and PORTABLE_LIGHT_PREFABS[item.prefab]) then
            return
        end
        local drops = native_rl.dropped_lights or {}
        native_rl.dropped_lights = drops
        drops[tostring(item.GUID)] = {
            target_id = tostring(item.GUID),
            prefab = item.prefab,
            x = type(x) == "number" and x or nil,
            z = type(z) == "number" and z or nil,
        }
    end

    local function collect_carried_guids(player)
        local carried = {}
        local inv = player and player.replica and player.replica.inventory
        if not inv then return carried end
        if inv.GetEquips then
            local eq = safe_call(inv.GetEquips, inv)
            if type(eq) == "table" then
                for _, it in pairs(eq) do if it and it.GUID then carried[tostring(it.GUID)] = true end end
            end
        end
        if inv.GetItems then
            local items = safe_call(inv.GetItems, inv)
            if type(items) == "table" then
                for _, it in pairs(items) do if it and it.GUID then carried[tostring(it.GUID)] = true end end
            end
        end
        if inv.GetOverflowContainer then
            local bp = safe_call(inv.GetOverflowContainer, inv)
            if bp and bp.GetItems then
                local bp_items = safe_call(bp.GetItems, bp)
                if type(bp_items) == "table" then
                    for _, it in pairs(bp_items) do if it and it.GUID then carried[tostring(it.GUID)] = true end end
                end
            end
        end
        return carried
    end

    local function reconcile_dropped_lights(player)
        local drops = native_rl.dropped_lights
        if type(drops) ~= "table" then return {} end
        local carried = collect_carried_guids(player)
        local ents = G.Ents or {}
        local out = {}
        for tid, rec in pairs(drops) do
            if carried[tid] then
                drops[tid] = nil
            else
                local ent = ents[tonumber(tid)]
                if ent and ent:IsValid() and ent.Transform then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    if type(ex) == "number" and type(ez) == "number" then
                        rec.x = ex
                        rec.z = ez
                    end
                end
                out[#out + 1] = { target_id = rec.target_id, prefab = rec.prefab, x = rec.x, z = rec.z }
            end
        end
        table.sort(out, function(a, b) return tostring(a.target_id) < tostring(b.target_id) end)
        return out
    end

    -- Optional read-only preparedfoods table from DST client scripts (zero-cheat static recipe stats).
    local PREPARED_FOODS = nil
    if type(G.require) == "function" then
        local ok_pf, pf = pcall(G.require, "preparedfoods")
        if ok_pf and type(pf) == "table" then PREPARED_FOODS = pf end
    end

    -- Static zero-cheat DST Build 768999 item stats (fallback when G.TUNING/G.VEGGIES is unavailable).
    -- Values match scripts/tuning.lua, scripts/prefabs/*, and sim_bridge.rs 1:1.
    local WEAPON_FALLBACK = {
        spear = {34.0, 0.0, "SPEAR_DAMAGE"},
        spear_wathgrithr = {42.5, 0.0, "WATHGRITHR_SPEAR_DAMAGE"},
        tentaclespike = {51.0, 0.0, "SPIKE_DAMAGE"},
        nightsword = {68.0, 0.0, "NIGHTSWORD_DAMAGE"},
        batbat = {42.5, 0.0, "BATBAT_DAMAGE"},
        ruins_bat = {59.5, 0.0, "RUINS_BAT_DAMAGE"},
        sword_lunarplant = {38.0, 0.0, "SWORD_LUNARPLANT_DAMAGE"},
        multitool_axe_pickaxe = {42.5, 0.0, "MULTITOOL_DAMAGE"},
        axe = {27.2, 0.0, "AXE_DAMAGE"},
        goldenaxe = {27.2, 0.0, "AXE_DAMAGE"},
        pickaxe = {27.2, 0.0, "PICK_DAMAGE"},
        goldenpickaxe = {27.2, 0.0, "PICK_DAMAGE"},
        pickaxe_lunarplant = {32.5, 0.0, "PICKAXE_LUNARPLANT_DAMAGE"},
        shovel = {17.0, 0.0, "SHOVEL_DAMAGE"},
        goldenshovel = {17.0, 0.0, "SHOVEL_DAMAGE"},
        shovel_lunarplant = {17.2, 0.0, "SHOVEL_LUNARPLANT_DAMAGE"},
        hammer = {17.0, 0.0, "HAMMER_DAMAGE"},
        pitchfork = {17.0, 0.0, "PITCHFORK_DAMAGE"},
        goldenpitchfork = {17.0, 0.0, "PITCHFORK_DAMAGE"},
        farm_hoe = {17.0, 0.0, "FARM_HOE_DAMAGE"},
        golden_farm_hoe = {17.0, 0.0, "FARM_HOE_DAMAGE"},
        torch = {17.0, 0.0, "TORCH_DAMAGE"},
        lighter = {17.0, 0.0, "LIGHTER_DAMAGE"},
        cane = {17.0, 0.0, "CANE_DAMAGE"},
        orangestaff = {17.0, 0.0, "CANE_DAMAGE"},
        umbrella = {17.0, 0.0, "UMBRELLA_DAMAGE"},
        grass_umbrella = {17.0, 0.0, "UMBRELLA_DAMAGE"},
        oar = {17.0, 0.0, "OAR_DAMAGE"},
        oar_driftwood = {17.0, 0.0, "OAR_DAMAGE"},
        whip = {27.2, 2.0, "WHIP_DAMAGE", "WHIP_RANGE"},
        bullkelp_root = {27.2, 2.0, "BULLKELP_ROOT_DAMAGE", "WHIP_RANGE"},
        boomerang = {27.2, 10.0, "BOOMERANG_DAMAGE"},
        bugnet = {4.25, 0.0, "BUGNET_DAMAGE"},
        thulecitebugnet = {4.25, 0.0, "THULECITEBUGNET_DAMAGE"},
        fishingrod = {4.25, 0.0, "FISHINGROD_DAMAGE"},
        oceanfishingrod = {4.25, 0.0, "FISHINGROD_DAMAGE"},
        blowdart_pipe = {100.0, 10.0, "PIPE_DART_DAMAGE"},
        blowdart_yellow = {60.0, 10.0, "YELLOW_DART_DAMAGE"},
        blowdart_fire = {0.0, 10.0},
        blowdart_sleep = {0.0, 10.0},
        icestaff = {0.0, 10.0},
        firestaff = {0.0, 10.0},
    }

    local ARMOR_FALLBACK = {
        footballhat = {0.8, "ARMOR_FOOTBALLHAT_ABSORPTION"},
        armorwood = {0.8, "ARMORWOOD_ABSORPTION"},
        armorgrass = {0.6, "ARMORGRASS_ABSORPTION"},
        armormarble = {0.95, "ARMORMARBLE_ABSORPTION"},
        armorruins = {0.9, "ARMORRUINS_ABSORPTION"},
        ruinshat = {0.9, "ARMOR_RUINSHAT_ABSORPTION"},
        wathgrithrhat = {0.8, "ARMOR_WATHGRITHRHAT_ABSORPTION"},
        beehat = {0.8, "ARMOR_BEEHAT_ABSORPTION"},
        slurtlehat = {0.9, "ARMOR_SLURTLEHAT_ABSORPTION"},
        armorsnurtleshell = {0.6, "ARMORSNURTLESHELL_ABSORPTION"},
        armordragonfly = {0.7, "ARMORDRAGONFLY_ABSORPTION"},
        hivehat = {0.7, "ARMOR_HIVEHAT_ABSORPTION"},
        armor_sanity = {0.95, "ARMOR_SANITY_ABSORPTION"},
        armorskeleton = {1.0, nil},
        skeletonhat = {0.7, "ARMOR_SKELETONHAT_ABSORPTION"},
        armor_bramble = {0.8, "ARMORBRAMBLE_ABSORPTION"},
        armordreadstone = {0.9, "ARMORDREADSTONE_ABSORPTION"},
        dreadstonehat = {0.9, "ARMOR_DREADSTONEHAT_ABSORPTION"},
        armor_lunarplant = {0.8, "ARMOR_LUNARPLANT_ABSORPTION"},
        lunarplanthat = {0.8, "ARMOR_LUNARPLANT_HAT_ABSORPTION"},
        armor_voidcloth = {0.8, "ARMOR_VOIDCLOTH_ABSORPTION"},
        voidclothhat = {0.8, "ARMOR_VOIDCLOTH_HAT_ABSORPTION"},
        cookiecutterhat = {0.7, "ARMOR_COOKIECUTTERHAT_ABSORPTION"},
        woodcarvedhat = {0.7, "ARMOR_WOODCARVED_HAT_ABSORPTION"},
        scraphat = {0.85, "ARMOR_SCRAP_HAT_ABSORPTION"},
        armorslurper = {0.6, "ARMORSLURPER_ABSORPTION"},
    }

    local SPEED_FALLBACK = {
        cane = {1.25, "CANE_SPEED_MULT"},
        orangestaff = {1.25, "CANE_SPEED_MULT"},
        walking_stick = {1.15, "WALKING_STICK_SPEED_MULT"},
        yellowamulet = {1.2, nil},
        ruins_bat = {1.1, "RUINS_BAT_SPEED_MULT"},
        armormarble = {0.7, "ARMORMARBLE_SLOW"},
        piggyback = {0.9, "PIGGYBACK_SPEED_MULT"},
        icehat = {0.9, "ICEHAT_SPEED_MULT"},
    }

    -- Base {health, hunger, sanity} before perish staleness adjustments.
    local FOOD_FALLBACK = {
        blue_cap = {20.0, 12.5, -15.0},
        blue_cap_cooked = {-3.0, 0.0, 10.0},
        green_cap = {0.0, 12.5, -50.0},
        green_cap_cooked = {-1.0, 0.0, 15.0},
        red_cap = {-20.0, 12.5, 0.0},
        red_cap_cooked = {1.0, 0.0, -10.0},
        meat = {1.0, 25.0, -10.0},
        cookedmeat = {3.0, 25.0, 0.0},
        meat_dried = {20.0, 25.0, 15.0},
        smallmeat = {0.0, 12.5, -10.0},
        cookedsmallmeat = {1.0, 12.5, 0.0},
        smallmeat_dried = {8.0, 12.5, 10.0},
        monstermeat = {-20.0, 18.75, -20.0},
        cookedmonstermeat = {-3.0, 18.75, -10.0},
        monstermeat_dried = {-3.0, 18.75, -5.0},
        drumstick = {0.0, 12.5, -10.0},
        drumstick_cooked = {1.0, 12.5, 0.0},
        froglegs = {0.0, 12.5, -10.0},
        froglegs_cooked = {1.0, 12.5, 0.0},
        batwing = {3.0, 12.5, -10.0},
        batwing_cooked = {8.0, 18.75, 0.0},
        plantmeat = {0.0, 12.5, -10.0},
        plantmeat_cooked = {1.0, 18.75, 0.0},
        fishmeat_small = {1.0, 12.5, 0.0},
        fishmeat_small_cooked = {1.0, 12.5, 0.0},
        fishmeat = {1.0, 25.0, 0.0},
        fishmeat_cooked = {8.0, 25.0, 0.0},
        bird_egg = {0.0, 9.375, 0.0},
        bird_egg_cooked = {0.0, 12.5, 0.0},
        tallbirdegg = {3.0, 25.0, 0.0},
        tallbirdegg_cooked = {0.0, 37.5, 0.0},
        carrot = {1.0, 12.5, 0.0},
        carrot_cooked = {3.0, 12.5, 0.0},
        berries = {0.0, 9.375, 0.0},
        berries_cooked = {1.0, 12.5, 0.0},
        berries_juicy = {1.0, 12.5, 0.0},
        berries_juicy_cooked = {3.0, 18.75, 0.0},
        cave_banana = {1.0, 12.5, 0.0},
        cave_banana_cooked = {3.0, 12.5, 0.0},
        cutlichen = {3.0, 12.5, -5.0},
        wormlight = {11.0, 25.0, 0.0},
        wormlight_lesser = {3.0, 12.5, -10.0},
        lightbulb = {1.0, 0.0, 0.0},
        seeds = {0.0, 4.6875, 0.0},
        seeds_cooked = {1.0, 4.6875, 0.0},
        butterflywings = {8.0, 9.375, 0.0},
        butter = {40.0, 25.0, 0.0},
        honey = {3.0, 9.375, 0.0},
        petals = {1.0, 0.0, 0.0},
        petals_evil = {0.0, 0.0, -5.0},
        cactus_meat = {-3.0, 12.5, -5.0},
        cactus_meat_cooked = {1.0, 12.5, 15.0},
        cactus_flower = {8.0, 12.5, 5.0},
        kelp = {-1.0, 9.375, -10.0},
        kelp_cooked = {0.0, 9.375, -5.0},
        kelp_dried = {1.0, 9.375, 10.0},
        ice = {0.5, 2.34375, 0.0},
        pumpkin = {3.0, 37.5, 0.0},
        pumpkin_cooked = {8.0, 37.5, 0.0},
        corn = {3.0, 25.0, 0.0},
        corn_cooked = {3.0, 12.5, 0.0},
        eggplant = {8.0, 25.0, 0.0},
        eggplant_cooked = {20.0, 25.0, 0.0},
        watermelon = {3.0, 12.5, 5.0},
        watermelon_cooked = {1.0, 12.5, 7.5},
        acorn_cooked = {1.0, 9.375, 0.0},
        meatballs = {3.0, 62.5, 5.0},
        perogies = {40.0, 37.5, 5.0},
        honeyham = {30.0, 75.0, 5.0},
        honeynuggets = {20.0, 37.5, 5.0},
        baconeggs = {20.0, 75.0, 5.0},
        bonestew = {12.0, 150.0, 5.0},
        dragonpie = {40.0, 75.0, 5.0},
        trailmix = {30.0, 12.5, 5.0},
        taffy = {-3.0, 25.0, 15.0},
        fishsticks = {40.0, 37.5, 5.0},
        butterflymuffin = {20.0, 37.5, 5.0},
        frogglebunwich = {20.0, 37.5, 5.0},
        turkeydinner = {20.0, 75.0, 5.0},
        kabobs = {3.0, 37.5, 5.0},
        flowersalad = {40.0, 12.5, 5.0},
        waffles = {60.0, 37.5, 5.0},
        bananapop = {20.0, 12.5, 33.0},
        icecream = {0.0, 25.0, 50.0},
        watermelonicle = {3.0, 12.5, 20.0},
        pumpkincookie = {0.0, 37.5, 15.0},
        surfnturf = {60.0, 37.5, 33.0},
        monsterlasagna = {-20.0, 37.5, -20.0},
        ratatouille = {3.0, 25.0, 5.0},
        jammypreserves = {3.0, 37.5, 5.0},
        fruitmedley = {20.0, 25.0, 5.0},
        fishtacos = {20.0, 37.5, 5.0},
        guacamole = {20.0, 37.5, 5.0},
        hotchili = {20.0, 37.5, 0.0},
        unagi = {20.0, 37.5, 5.0},
        mandrakesoup = {100.0, 150.0, 5.0},
    }

    local HEALER_FALLBACK = {
        bandage = {30.0, "HEALING_MEDLARGE"},
        healingsalve = {20.0, "HEALING_MED"},
        spidergland = {8.0, "HEALING_MEDSMALL"},
        mosquitosack = {8.0, "HEALING_MEDSMALL"},
        tillweedsalve = {8.0, "HEALING_MEDSMALL"},
    }

    local function has_tag(ent, tag)
        if not (ent and ent.HasTag) then return false end
        local ok, v = pcall(ent.HasTag, ent, tag)
        return ok and v == true
    end

    local function r3(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return 0 end
        return math.floor(v * 1000 + 0.5) / 1000
    end

    local function clamp(v, lo, hi)
        if v < lo then return lo end
        if v > hi then return hi end
        return v
    end

    local function is_lag_comp_confirmed_off(player)
        if not (player and player:IsValid()) then return false end
        local ctrl = player.components and player.components.playercontroller
        if ctrl == nil then return false end
        if ctrl.locomotor ~= nil then return false end
        if G.Profile and type(G.Profile.GetMovementPredictionEnabled) == "function" then
            local pred = safe_call(G.Profile.GetMovementPredictionEnabled, G.Profile)
            if pred == true then return false end
        end
        return true
    end

    local function can_client_see_point(player, ex, ey, ez)
        if player and type(player.CanEntitySeePoint) == "function" then
            return safe_call(player.CanEntitySeePoint, player, ex, ey, ez) == true
        end
        if type(G.CanEntitySeePoint) == "function" then
            return safe_call(G.CanEntitySeePoint, player, ex, ey, ez) == true
        end
        -- Fail closed when no client visibility predicate is available.
        return false
    end

    local EXCLUDED_PREFABS = {
        [""] = true,
        world = true,
        forest = true,
        cave = true,
        forest_network = true,
        cave_network = true,
        shard_network = true,
    }

    local function read_world_id()
        if G.TheWorld and type(G.TheWorld.meta) == "table"
            and type(G.TheWorld.meta.session_identifier) == "string"
            and #G.TheWorld.meta.session_identifier > 0 then
            return G.TheWorld.meta.session_identifier
        end
        if G.TheNet and type(G.TheNet.GetSessionIdentifier) == "function" then
            local sid = safe_call(G.TheNet.GetSessionIdentifier, G.TheNet)
            if type(sid) == "string" and #sid > 0 then return sid end
        end
        return nil
    end

    local function read_shard()
        if not G.TheWorld then return nil end
        return has_tag(G.TheWorld, "cave") and "caves" or "surface"
    end

    local function verify_bound_context(player)
        if not (player and player:IsValid()) then return false end
        if native_rl.bound_player == nil or player ~= native_rl.bound_player then return false end
        if G.TheWorld == nil then return false end
        local cur_world = read_world_id()
        if cur_world == nil or native_rl.bound_world == nil or cur_world ~= native_rl.bound_world then
            return false
        end
        local cur_shard = read_shard()
        if cur_shard == nil or native_rl.bound_shard == nil or cur_shard ~= native_rl.bound_shard then
            return false
        end
        return true
    end

    local function is_client_visible_entity(player, ent)
        -- Mirrors sim_bridge.rs:1717-1850 exclusion rules 1:1 BEFORE entities or rays.
        if not (ent and ent ~= player and ent ~= G.TheWorld and ent:IsValid() and ent.Transform) then
            return false
        end
        if EXCLUDED_PREFABS[tostring(ent.prefab or "")] then return false end
        if ent.parent ~= nil then return false end
        if not (ent.entity and type(ent.entity.IsVisible) == "function"
            and safe_call(ent.entity.IsVisible, ent.entity) == true) then
            return false
        end
        if ent.entity.GetParent and safe_call(ent.entity.GetParent, ent.entity) ~= nil then
            return false
        end
        local guid = tonumber(ent.GUID) or 0
        if guid <= 0 then return false end
        -- Require networked entity whenever TheNet is present (fail closed; never fail open on nil GetIsClient).
        if G.TheNet ~= nil and ent.Network == nil then
            return false
        end
        if has_tag(ent, "INLIMBO") or has_tag(ent, "FX") or has_tag(ent, "DECOR")
            or has_tag(ent, "CLASSIFIED") or has_tag(ent, "NOCLICK") then
            return false
        end
        local ex, ey, ez = ent.Transform:GetWorldPosition()
        ey = tonumber(ey) or 0.0
        return can_client_see_point(player, ex, ey, ez)
    end

    local function detect_entity_anim(ent)
        local anim_state = ent and ent.AnimState
        if not anim_state then return "", 0 end
        local frame = 0
        if anim_state.GetCurrentAnimationFrame then
            local f = safe_call(anim_state.GetCurrentAnimationFrame, anim_state)
            if type(f) == "number" and f >= 0 then frame = math.floor(f) end
        end
        if anim_state.IsCurrentAnimation then
            for _, name in ipairs(ANIM_PROBES) do
                if safe_call(anim_state.IsCurrentAnimation, anim_state, name) == true then
                    return name, frame
                end
            end
        end
        return "", frame
    end

    local function read_item_pct(item)
        if not (item and item:IsValid()) then return 1.0, false end
        local cls = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
        if cls then
            if cls.percentused and cls.percentused.value then
                local pu = safe_call(cls.percentused.value, cls.percentused)
                if type(pu) == "number" and pu <= 100 then
                    return clamp(pu / 100.0, 0.0, 1.0), false
                end
            end
            if cls.perish and cls.perish.value then
                local pe = safe_call(cls.perish.value, cls.perish)
                if type(pe) == "number" and pe <= 62 then
                    return clamp(pe / 62.0, 0.0, 1.0), true
                end
            end
        end
        return 1.0, false
    end

    local function lookup_weapon_stats(prefab, pct)
        local tuning = G.TUNING
        if prefab == "hambat" then
            local max_dmg = (tuning and tonumber(tuning.HAMBAT_DAMAGE)) or 59.5
            local min_mod = (tuning and tonumber(tuning.HAMBAT_MIN_DAMAGE_MODIFIER)) or 0.5
            return max_dmg * (min_mod + (1.0 - min_mod) * clamp(pct, 0.0, 1.0)), 0.0
        end
        if prefab == "glasscutter" then
            local dmg = (tuning and type(tuning.GLASSCUTTER) == "table" and tonumber(tuning.GLASSCUTTER.DAMAGE)) or 68.0
            return dmg, 0.0
        end
        if prefab == "moonglassaxe" then
            local dmg = (tuning and type(tuning.MOONGLASSAXE) == "table" and tonumber(tuning.MOONGLASSAXE.DAMAGE)) or 34.0
            return dmg, 0.0
        end
        local entry = WEAPON_FALLBACK[prefab]
        if entry then
            local dmg = (entry[3] and tuning and tonumber(tuning[entry[3]])) or entry[1]
            local rng = (entry[4] and tuning and tonumber(tuning[entry[4]])) or entry[2]
            return dmg, rng
        end
        if catalog and type(catalog.weapon_damage) == "function" then
            local cdmg = safe_call(catalog.weapon_damage, G, prefab, pct)
            if type(cdmg) == "number" then return cdmg, 0.0 end
        end
        return 0.0, 0.0
    end

    local function lookup_armor_absorb(prefab)
        local entry = ARMOR_FALLBACK[prefab]
        if not entry then return 0.0 end
        local tuning = G.TUNING
        return (entry[2] and tuning and tonumber(tuning[entry[2]])) or entry[1]
    end

    local function lookup_speed_mult(prefab)
        local entry = SPEED_FALLBACK[prefab]
        if not entry then return 1.0 end
        local tuning = G.TUNING
        return (entry[2] and tuning and tonumber(tuning[entry[2]])) or entry[1]
    end

    local function lookup_base_food_stats(prefab)
        if PREPARED_FOODS and type(PREPARED_FOODS[prefab]) == "table" then
            local pf = PREPARED_FOODS[prefab]
            return tonumber(pf.health) or 0.0, tonumber(pf.hunger) or 0.0, tonumber(pf.sanity) or 0.0
        end
        if type(G.VEGGIES) == "table" then
            local def = G.VEGGIES[prefab]
            if type(def) == "table" then
                return tonumber(def.health) or 0.0, tonumber(def.hunger) or 0.0, tonumber(def.sanity) or 0.0
            end
            local raw = prefab:match("^(.*)_cooked$")
            def = raw and G.VEGGIES[raw] or nil
            if type(def) == "table" then
                return tonumber(def.cooked_health) or 0.0, tonumber(def.cooked_hunger) or 0.0, tonumber(def.cooked_sanity) or 0.0
            end
        end
        if catalog and type(catalog.food_values) == "function" then
            local hunger, health, sanity = safe_call(catalog.food_values, G, prefab)
            if type(hunger) == "number" or type(health) == "number" or type(sanity) == "number" then
                return tonumber(health) or 0.0, tonumber(hunger) or 0.0, tonumber(sanity) or 0.0
            end
        end
        local fb = FOOD_FALLBACK[prefab]
        if fb then
            return fb[1], fb[2], fb[3]
        end
        return 0.0, 0.0, 0.0
    end

    local function lookup_food_stats(item, prefab, pct, has_perish_pct)
        local base_hp, base_hunger, base_sanity = lookup_base_food_stats(prefab)
        if base_hp == 0.0 and base_hunger == 0.0 and base_sanity == 0.0 then
            return 0.0, 0.0, 0.0
        end
        local tuning = G.TUNING
        local perish_fresh = (tuning and tonumber(tuning.PERISH_FRESH)) or 0.5
        local perish_stale = (tuning and tonumber(tuning.PERISH_STALE)) or 0.2
        local state = "fresh"
        if has_tag(item, "spoiled") then
            state = "spoiled"
        elseif has_tag(item, "stale") then
            state = "stale"
        elseif has_tag(item, "fresh") then
            state = "fresh"
        elseif has_perish_pct then
            if pct <= perish_stale then
                state = "spoiled"
            elseif pct < perish_fresh then
                state = "stale"
            end
        end

        local stale_hp = (tuning and tonumber(tuning.STALE_FOOD_HEALTH)) or (1.0 / 3.0)
        local stale_hunger = (tuning and tonumber(tuning.STALE_FOOD_HUNGER)) or (2.0 / 3.0)
        local spoiled_hp = (tuning and tonumber(tuning.SPOILED_FOOD_HEALTH)) or 0.0
        local spoiled_hunger = (tuning and tonumber(tuning.SPOILED_FOOD_HUNGER)) or 0.5
        local spoiled_sanity = -((tuning and tonumber(tuning.SANITY_SMALL)) or 10.0)

        -- Matches DST components/edible.lua:72-143 spoilage rules 1:1.
        local eat_hp = base_hp
        if base_hp > 0.0 then
            if state == "stale" then eat_hp = base_hp * stale_hp
            elseif state == "spoiled" then eat_hp = base_hp * spoiled_hp end
        end

        local eat_hunger = base_hunger
        if base_hunger > 0.0 then
            if state == "stale" then eat_hunger = base_hunger * stale_hunger
            elseif state == "spoiled" then eat_hunger = base_hunger * spoiled_hunger end
        end

        local eat_sanity = base_sanity
        if base_sanity >= 0.0 then
            if state == "stale" then
                if base_sanity > 0.0 then eat_sanity = 0.0 end
            elseif state == "spoiled" then
                eat_sanity = spoiled_sanity
            end
        end

        return eat_hp, eat_hunger, eat_sanity
    end

    local function lookup_healer_hp(prefab)
        local entry = HEALER_FALLBACK[prefab]
        if entry then
            local tuning = G.TUNING
            return (entry[2] and tuning and tonumber(tuning[entry[2]])) or entry[1]
        end
        return 20.0
    end

    local function collect_fuel_tags(ent)
        local fuel_tag = nil
        local accepts = {}
        for _, ft in ipairs(FUEL_TAGS) do
            if not fuel_tag and has_tag(ent, ft .. "_fuel") then
                fuel_tag = ft
            end
            if has_tag(ent, ft .. "_fueled") then
                accepts[#accepts + 1] = ft
            end
        end
        return fuel_tag, accepts
    end

    local function collect_repair_tags(ent)
        local src, dst = {}, {}
        for _, mat in ipairs(REPAIR_MATS) do
            local rep_mat = has_tag(ent, "repairable_" .. mat)
            for _, mode in ipairs(REPAIR_MODES) do
                local key = mode .. "_" .. mat
                if has_tag(ent, key) then
                    src[#src + 1] = key
                end
                if rep_mat and has_tag(ent, mode .. "_repairable") then
                    dst[#dst + 1] = key
                end
            end
        end
        return src, dst
    end

    local function build_inv_entry(player, item, slot_idx, has_torch_toss, has_active_item)
        if not (item and item:IsValid()) then return nil end
        local prefab = tostring(item.prefab or "")
        local stk = item.replica and item.replica.stackable
        local count = (stk and safe_call(stk.StackSize, stk)) or 1
        local max_stack = (stk and safe_call(stk.MaxSize, stk)) or 1
        local pct, has_perish_pct = read_item_pct(item)

        local eq = item.replica and item.replica.equippable
        local is_equippable = eq ~= nil or has_tag(item, "_equippable")
        local equip_slot_str = nil
        if eq and eq.EquipSlot then
            local es = safe_call(eq.EquipSlot, eq)
            if type(es) == "string" then equip_slot_str = es end
        end
        if not equip_slot_str then
            if slot_idx == 0 then equip_slot_str = "hands"
            elseif slot_idx == 1 then equip_slot_str = "head"
            elseif slot_idx == 2 then equip_slot_str = "body" end
        end
        local prevent_unequipping = eq and eq.ShouldPreventUnequipping
            and (safe_call(eq.ShouldPreventUnequipping, eq) == true) or false
        local equip_restricted = eq and eq.IsRestricted
            and (safe_call(eq.IsRestricted, eq, player) == true) or false

        local is_edible = has_tag(item, "edible_VEGGIE") or has_tag(item, "edible_MEAT")
            or has_tag(item, "edible_GOODIES") or has_tag(item, "edible_SEEDS")
            or has_tag(item, "edible_HORRIBLE") or has_tag(item, "edible_GENERIC")
        local food_type = nil
        if has_tag(item, "edible_MEAT") or has_tag(item, "edible_HORRIBLE") then
            food_type = "MEAT"
        elseif has_tag(item, "edible_VEGGIE") or has_tag(item, "edible_SEEDS") then
            food_type = "VEGGIE"
        elseif has_tag(item, "edible_GOODIES") then
            food_type = "GOODIES"
        elseif is_edible then
            food_type = "OTHER"
        end

        local tool_mask = 0
        if has_tag(item, "CHOP_tool") then tool_mask = tool_mask + 1 end
        if has_tag(item, "MINE_tool") then tool_mask = tool_mask + 2 end
        if has_tag(item, "DIG_tool") then tool_mask = tool_mask + 4 end
        if has_tag(item, "HAMMER_tool") then tool_mask = tool_mask + 8 end
        if has_tag(item, "NET_tool") then tool_mask = tool_mask + 16 end

        local light_active, light_radius = false, 0.0
        if item.Light and safe_call(item.Light.IsEnabled, item.Light) == true then
            local lr = safe_call(item.Light.GetCalculatedRadius, item.Light)
            if type(lr) == "number" and lr > 0 then
                light_active = true
                light_radius = lr
            end
        end

        local fuel_tag, accepts_fuel_tags = collect_fuel_tags(item)
        local repair_src, repair_dst = collect_repair_tags(item)
        local is_wet_fuel = has_tag(item, "wet") or (item.GetIsWet and safe_call(item.GetIsWet, item) == true) or false
        local can_toss_torch = has_tag(item, "torch") and has_tag(item, "special_action_toss")
            and not has_tag(item, "fueldepleted")
        local toss_target = nil

        local equip_action = nil
        if slot_idx < 3 then
            if not prevent_unequipping then equip_action = "UNEQUIP" end
        elseif is_equippable and not equip_restricted then
            equip_action = "EQUIP"
        end

        local use_action = nil
        local healer_hp = 0.0
        if has_tag(item, "healer") or HEALER_FALLBACK[prefab] ~= nil then
            healer_hp = lookup_healer_hp(prefab)
            use_action = "HEAL"
        elseif is_edible then
            use_action = "EAT"
        elseif has_tag(item, "flute") or prefab == "panflute" then
            use_action = "PLAY"
        elseif has_tag(item, "castfrominventory") and not has_tag(item, "nomagiccast") then
            use_action = "CASTSPELL"
        elseif slot_idx == 0 and not has_active_item and has_tag(item, "castonpoint")
            and not has_tag(item, "nomagiccast") and pct > 0 then
            local px, _, pz = player.Transform:GetWorldPosition()
            local rot_rad = math.rad((safe_call(player.Transform.GetRotation, player.Transform) or 0))
            local tx = px + math.cos(rot_rad) * 1.5
            local tz = pz - math.sin(rot_rad) * 1.5
            local wmap = G.TheWorld and G.TheWorld.Map
            if not (wmap and wmap.IsPassableAtPoint) or safe_call(wmap.IsPassableAtPoint, wmap, tx, 0, tz) == true then
                use_action = "CASTSPELL"
                toss_target = {r3(tx), r3(tz)}
            elseif safe_call(wmap.IsPassableAtPoint, wmap, px, 0, pz) == true then
                use_action = "CASTSPELL"
                toss_target = {r3(px), r3(pz)}
            end
        elseif slot_idx == 0 and has_torch_toss and not has_active_item and can_toss_torch and pct > 0 then
            local px, _, pz = player.Transform:GetWorldPosition()
            local rot_rad = math.rad((safe_call(player.Transform.GetRotation, player.Transform) or 0))
            local tx = px + math.cos(rot_rad) * 3.0
            local tz = pz - math.sin(rot_rad) * 3.0
            local wmap = G.TheWorld and G.TheWorld.Map
            if not (wmap and wmap.IsPassableAtPoint) or safe_call(wmap.IsPassableAtPoint, wmap, tx, 0, tz) == true then
                use_action = "TOSS"
                toss_target = {r3(tx), r3(tz)}
            end
        elseif slot_idx < 3 and has_tag(item, "turnedon") then
            use_action = "TURNOFF"
        elseif slot_idx < 3 and has_tag(item, "turnedoff") then
            use_action = "TURNON"
        end

        local eat_hp, eat_hunger, eat_sanity = 0.0, 0.0, 0.0
        if is_edible then
            eat_hp, eat_hunger, eat_sanity = lookup_food_stats(item, prefab, pct, has_perish_pct)
        end
        local weapon_dmg, weapon_range = lookup_weapon_stats(prefab, pct)
        local armor_absorb = lookup_armor_absorb(prefab)
        local speed_mult = lookup_speed_mult(prefab)

        return {
            slot = slot_idx,
            guid = tonumber(item.GUID) or 0,
            prefab = prefab,
            count = math.max(1, math.floor(tonumber(count) or 1)),
            max_stack = math.max(1, math.floor(tonumber(max_stack) or 1)),
            pct = r3(pct),
            is_edible = is_edible,
            food_type = food_type,
            is_meat_aggro = (food_type == "MEAT"),
            is_fast_eat = has_tag(item, "quickeat"),
            eat_hp = r3(eat_hp),
            eat_hunger = r3(eat_hunger),
            eat_sanity = r3(eat_sanity),
            healer_hp = r3(healer_hp),
            is_equippable = is_equippable,
            equip_slot = equip_slot_str,
            weapon_dmg = r3(weapon_dmg),
            weapon_range = r3(weapon_range),
            armor_absorb = r3(armor_absorb),
            speed_mult = r3(speed_mult),
            tool_mask = tool_mask,
            light_active = light_active,
            light_radius = r3(light_radius),
            fuel_tag = fuel_tag,
            fuel_value = fuel_tag and 45.0 or 0.0,
            accepts_fuel_tags = accepts_fuel_tags,
            is_wet_fuel = is_wet_fuel,
            cannot_drop = has_tag(item, "cannotdrop"),
            prevent_unequipping = prevent_unequipping,
            equip_restricted = equip_restricted,
            has_nightvision = has_tag(item, "nightvision"),
            can_repair = #repair_src > 0,
            repair_source_tags = repair_src,
            is_repairable = #repair_dst > 0,
            repair_target_tags = repair_dst,
            can_sew = has_tag(item, "sewing"),
            is_sewable = has_tag(item, "needssewing"),
            can_cook_item = has_tag(item, "cookable"),
            can_deploy = has_tag(item, "deployable"),
            can_toss_torch = can_toss_torch,
            toss_target = toss_target,
            equip_action = equip_action,
            use_action = use_action,
        }
    end

    local function compute_rays(px, pz, obstacles, hazards, has_nv, inked)
        local wmap = G.TheWorld and G.TheWorld.Map
        local creep = G.TheWorld and G.TheWorld.GroundCreep
        local sim = G.TheSim
        local clr8, light8, web8 = {}, {}, {}

        local function point_in_web(sx, sz)
            if creep and creep.OnCreep and safe_call(creep.OnCreep, creep, sx, 0, sz) == true then
                return true
            end
            for i = 1, #hazards do
                local h = hazards[i]
                local dx, dz = sx - h[1], sz - h[2]
                if dx * dx + dz * dz <= h[3] * h[3] then return true end
            end
            return false
        end

        local standing_on_web = point_in_web(px, pz)
        for k = 1, 8 do
            local ux, uz = RAY_DIRS[k][1], RAY_DIRS[k][2]
            -- clr8: 40 half-unit samples (0.5..20u) matching zero_cheat.rs::compute_clr8
            local c_dist = RAY_RANGE
            for s = 1, 40 do
                local d = s * 0.5
                local sx, sz = px + ux * d, pz + uz * d
                if wmap and wmap.IsPassableAtPoint and safe_call(wmap.IsPassableAtPoint, wmap, sx, 0, sz) == false then
                    c_dist = math.max(0.0, d - 0.5)
                    break
                end
                local hit = false
                for j = 1, #obstacles do
                    local o = obstacles[j]
                    local r = math.max(o[3], 0.5)
                    local dx, dz = sx - o[1], sz - o[2]
                    if dx * dx + dz * dz < r * r then hit = true; break end
                end
                if hit then
                    c_dist = math.max(0.0, d - 0.5)
                    break
                end
            end
            clr8[k] = r3(c_dist)

            -- light8: 20 one-unit samples (1..20u) matching zero_cheat.rs::compute_light8_with_vision
            if inked then
                light8[k] = 0.0
            elseif has_nv then
                light8[k] = 1.0
            else
                local lit_w, tot_w = 0.0, 0.0
                for s = 1, 20 do
                    local w = 1.0 / (1.0 + 0.1 * s)
                    tot_w = tot_w + w
                    local lv = sim and sim.GetLightAtPoint
                        and safe_call(sim.GetLightAtPoint, sim, px + ux * s, 0, pz + uz * s)
                    if type(lv) == "number" and lv > 0.0 then
                        lit_w = lit_w + w
                    end
                end
                light8[k] = tot_w > 0 and r3(clamp(lit_w / tot_w, 0.0, 1.0)) or 0.0
            end

            -- web8: 40 half-unit samples matching zero_cheat.rs::compute_web8
            if standing_on_web then
                web8[k] = 0.0
            else
                local w_dist = RAY_RANGE
                for s = 1, 40 do
                    local d = s * 0.5
                    if point_in_web(px + ux * d, pz + uz * d) then
                        w_dist = math.max(0.0, d - 0.5)
                        break
                    end
                end
                web8[k] = r3(clamp(w_dist / RAY_RANGE, 0.0, 1.0))
            end
        end
        return clr8, light8, web8
    end

    local function build_client_snapshot(req_seq)
        local player = G.ThePlayer
        if not (player and player:IsValid() and player.Transform) then return nil end
        local px, py, pz = player.Transform:GetWorldPosition()
        py = tonumber(py) or 0.0
        local t = now()
        local vx, vz = 0.0, 0.0
        if native_rl.prev_pos and native_rl.prev_pos_t and t > native_rl.prev_pos_t then
            local dt = t - native_rl.prev_pos_t
            if dt > 0.005 and dt < 1.0 then
                vx = (px - native_rl.prev_pos[1]) / dt
                vz = (pz - native_rl.prev_pos[2]) / dt
            end
        end
        native_rl.prev_pos = {px, pz}
        native_rl.prev_pos_t = t

        local rot_deg = safe_call(player.Transform.GetRotation, player.Transform) or 0.0
        local hr = player.replica and player.replica.health
        local hp = (hr and safe_call(hr.GetCurrent, hr)) or 150.0
        local hp_max = (hr and safe_call(hr.Max, hr)) or 150.0
        local hu = player.replica and player.replica.hunger
        local hunger = (hu and safe_call(hu.GetCurrent, hu)) or 150.0
        local hunger_max = (hu and safe_call(hu.Max, hu)) or 150.0
        local sa = player.replica and player.replica.sanity
        local sanity = (sa and safe_call(sa.GetCurrent, sa)) or 200.0
        local sanity_max = (sa and safe_call(sa.Max, sa)) or 200.0
        local mr = player.replica and player.replica.moisture
        local wet_pct = (mr and safe_call(mr.GetMoisturePercent, mr)) or 0.0
        local temp = (player.GetTemperature and safe_call(player.GetTemperature, player)) or 25.0

        local is_ghost = has_tag(player, "playerghost")
        local alive = (not is_ghost) and (hp > 0)
        local in_light = true
        local light_val = 1.0
        if player.LightWatcher then
            local il = safe_call(player.LightWatcher.IsInLight, player.LightWatcher)
            if type(il) == "boolean" then in_light = il end
            local lv = safe_call(player.LightWatcher.GetLightValue, player.LightWatcher)
            if type(lv) == "number" then light_val = lv end
        end
        if in_light then
            native_rl.darkness_ticks = 0
        else
            native_rl.darkness_ticks = (native_rl.darkness_ticks or 0) + 3
        end
        local pv = player.components and player.components.playervision
        local has_nv = (pv and pv.HasNightVision and safe_call(pv.HasNightVision, pv) == true) or false
        local inked = has_tag(player, "inked")
        local in_storm_without_vision = false
        if player.GetStormLevel then
            local sl = safe_call(player.GetStormLevel, player)
            if type(sl) == "number" and sl >= 0.5 and not (pv and pv.HasGoggleVision and safe_call(pv.HasGoggleVision, pv) == true) then
                in_storm_without_vision = true
            end
        end
        local rider = player.replica and player.replica.rider
        local is_riding = (rider and rider.IsRiding and safe_call(rider.IsRiding, rider) == true) or false
        local inv_rep = player.replica and player.replica.inventory
        local is_heavy_lifting = (inv_rep and inv_rep.IsHeavyLifting and safe_call(inv_rep.IsHeavyLifting, inv_rep) == true) or false
        local has_active_item = (inv_rep and inv_rep.GetActiveItem and safe_call(inv_rep.GetActiveItem, inv_rep) ~= nil) or false
        local stu = player.components and player.components.skilltreeupdater
        local has_torch_toss = (stu and stu.IsActivated and safe_call(stu.IsActivated, stu, "wilson_torch_7") == true) or false
        local builder = player.replica and player.replica.builder
        local builder_busy = (builder and builder.IsBusy and safe_call(builder.IsBusy, builder) == true) or false

        -- Track client-visible HP damage honestly. Do NOT infer Charlie hits from generic
        -- HP drops in darkness (enemy attacks in dark areas are not Charlie strikes).
        if native_rl.last_hp ~= nil and hp < native_rl.last_hp - 0.01 then
            local dmg = native_rl.last_hp - hp
            native_rl.damage_taken = (native_rl.damage_taken or 0) + dmg
            native_rl.hits_taken = (native_rl.hits_taken or 0) + 1
        end
        native_rl.last_hp = hp

        -- Inventory: fixed 32 slots (0=hands, 1=head, 2=body, 3..17=main, 18..31=overflow)
        local inv_list = {}
        local equipped_tool_mask = 0
        local free_main, free_overflow, has_overflow = 0, 0, false
        if inv_rep then
            local eq_map = {
                {G.EQUIPSLOTS and G.EQUIPSLOTS.HANDS or "hands", 0},
                {G.EQUIPSLOTS and G.EQUIPSLOTS.HEAD or "head", 1},
                {G.EQUIPSLOTS and G.EQUIPSLOTS.BODY or "body", 2},
            }
            local body_item = nil
            for _, pair in ipairs(eq_map) do
                local it = inv_rep.GetEquippedItem and safe_call(inv_rep.GetEquippedItem, inv_rep, pair[1])
                if it and it:IsValid() then
                    if pair[2] == 2 then body_item = it end
                    local row = build_inv_entry(player, it, pair[2], has_torch_toss, has_active_item)
                    if row then
                        inv_list[#inv_list + 1] = row
                        if pair[2] == 0 then equipped_tool_mask = row.tool_mask end
                    end
                end
            end
            local main_items = (inv_rep.GetItems and safe_call(inv_rep.GetItems, inv_rep)) or {}
            local num_main = (inv_rep.GetNumSlots and safe_call(inv_rep.GetNumSlots, inv_rep)) or 15
            for s = 1, math.min(15, num_main) do
                local it = main_items[s]
                if it and it:IsValid() then
                    local row = build_inv_entry(player, it, 2 + s, has_torch_toss, has_active_item)
                    if row then inv_list[#inv_list + 1] = row end
                else
                    free_main = free_main + 1
                end
            end
            local ov_cont = (inv_rep.GetOverflowContainer and safe_call(inv_rep.GetOverflowContainer, inv_rep))
                or (body_item and body_item.replica and body_item.replica.container)
            if ov_cont and ov_cont.GetItems then
                has_overflow = true
                local ov_items = safe_call(ov_cont.GetItems, ov_cont) or {}
                local num_ov = (ov_cont.GetNumSlots and safe_call(ov_cont.GetNumSlots, ov_cont)) or 0
                for s = 1, math.min(14, num_ov) do
                    local it = ov_items[s]
                    if it and it:IsValid() then
                        local row = build_inv_entry(player, it, 17 + s, has_torch_toss, has_active_item)
                        if row then inv_list[#inv_list + 1] = row end
                    else
                        free_overflow = free_overflow + 1
                    end
                end
            end
        end

        -- Entities within 34.0u 3D sphere passing CanEntitySeePoint
        local entities_list = {}
        local obstacles = {}
        local hazards = {}
        local raw_ents = (G.TheSim and G.TheSim.FindEntities and safe_call(
            G.TheSim.FindEntities, G.TheSim, px, py, pz, ENTITY_OBS_RANGE, nil,
            {"FX", "DECOR", "INLIMBO", "NOCLICK", "CLASSIFIED"}
        )) or {}
        local picker = player.components and player.components.playeractionpicker
        local vel_cache = native_rl.vel_cache or {}
        local next_vel = {}

        for _, ent in ipairs(raw_ents) do
            if is_client_visible_entity(player, ent) then
                local ex, ey, ez = ent.Transform:GetWorldPosition()
                ey = tonumber(ey) or 0.0
                do
                    local guid = tonumber(ent.GUID) or 0
                    local evx, evz = 0.0, 0.0
                    local prev = vel_cache[guid]
                    if prev and t > prev[3] then
                        local dt = t - prev[3]
                        if dt > 0.005 and dt < 1.0 then
                            evx = (ex - prev[1]) / dt
                            evz = (ez - prev[2]) / dt
                        end
                    end
                    next_vel[guid] = {ex, ez, t}

                    local phys_radius = 0.5
                    if ent.Physics and ent.Physics.GetRadius then
                        local pr = safe_call(ent.Physics.GetRadius, ent.Physics)
                        if type(pr) == "number" and pr > 0 then phys_radius = pr end
                    end
                    local is_obstacle = has_tag(ent, "wall") or has_tag(ent, "blocker")
                        or has_tag(ent, "charge_barrier") or has_tag(ent, "tree") or has_tag(ent, "boulder")
                    if is_obstacle and phys_radius > 0 then
                        obstacles[#obstacles + 1] = {ex, ez, math.max(phys_radius, 0.5)}
                    end

                    local anim, anim_frame = detect_entity_anim(ent)
                    local is_monster = has_tag(ent, "monster")
                    local is_epic = has_tag(ent, "epic")
                    local is_hostile = has_tag(ent, "hostile") or is_monster or is_epic
                    local has_combat = has_tag(ent, "_combat")
                    local crep = ent.replica and ent.replica.combat
                    local is_aggroed = has_combat and crep and crep.GetTarget
                        and (safe_call(crep.GetTarget, crep) == player) or false
                    local is_dead = has_tag(ent, "isdead") or has_tag(ent, "corpse") or anim == "death"
                    local has_inv_tag = has_tag(ent, "_inventoryitem")
                    local inv_item_rep = ent.replica and ent.replica.inventoryitem
                    local is_inventoryitem = has_inv_tag
                        and (not (inv_item_rep and inv_item_rep.CanBePickedUp)
                             or safe_call(inv_item_rep.CanBePickedUp, inv_item_rep, player) == true)
                    local is_pickable = has_tag(ent, "pickable")
                    local can_chop = has_tag(ent, "CHOP_workable")
                    local can_mine = has_tag(ent, "MINE_workable")
                    local can_dig = has_tag(ent, "DIG_workable")
                    local can_hammer = has_tag(ent, "HAMMER_workable")
                    local is_workable = can_chop or can_mine or can_dig or can_hammer
                    local is_structure = has_tag(ent, "structure")
                    local is_container = has_tag(ent, "_container") or has_tag(ent, "chest")
                    local is_cooker = has_tag(ent, "cooker") or has_tag(ent, "campfire")
                    local is_fire = has_tag(ent, "fire")
                    local is_cooker_or_fire = is_cooker or is_fire
                    local is_hazard = has_tag(ent, "web") or has_tag(ent, "hazard")
                        or ent.prefab == "dropperweb" or ent.prefab == "sporecloud"
                        or ent.prefab == "spore_moon" or (is_fire and not is_cooker)

                    local light_radius = 0.0
                    if ent.Light and safe_call(ent.Light.IsEnabled, ent.Light) == true then
                        local lr = safe_call(ent.Light.GetCalculatedRadius, ent.Light)
                        if type(lr) == "number" and lr > 0 then light_radius = lr end
                    end
                    local effect_radius = WEB_RADIUS_BY_PREFAB[ent.prefab] or phys_radius
                    if is_hazard and effect_radius > 0 then
                        hazards[#hazards + 1] = {ex, ez, effect_radius}
                    end

                    local _, ent_accepts_fuel = collect_fuel_tags(ent)
                    local _, ent_repair_dst = collect_repair_tags(ent)

                    local designated = is_designated_guid(guid)
                    local protected = is_policy_protected(ent)
                    local policy_hostile = (not protected) and (mob_disposition(ent) == "hostile")
                    if protected then
                        is_hostile = false
                        is_aggroed = false
                    elseif policy_hostile then
                        is_hostile = true
                    end
                    local allow_attack = not protected and (designated or is_hostile or is_aggroed)
                    local primary_action, secondary_action = nil, nil
                    local pos_v = type(G.Vector3) == "function" and G.Vector3(ex, ey, ez) or {x = ex, y = ey, z = ez}
                    if picker and picker.GetLeftClickActions then
                        local lacts = safe_call(picker.GetLeftClickActions, picker, pos_v, ent)
                        if type(lacts) == "table" and lacts[1] and lacts[1].action and lacts[1].action.id then
                            local aid = lacts[1].action.id
                            if aid ~= "WALKTO" and aid ~= "LOOKAT" and not (aid == "ATTACK" and not allow_attack) then primary_action = aid end
                        end
                    end
                    if picker and picker.GetRightClickActions then
                        local racts = safe_call(picker.GetRightClickActions, picker, pos_v, ent)
                        if type(racts) == "table" and racts[1] and racts[1].action and racts[1].action.id then
                            local aid = racts[1].action.id
                            if aid ~= "WALKTO" and aid ~= "LOOKAT" and aid ~= primary_action and not (aid == "ATTACK" and not allow_attack) then
                                secondary_action = aid
                            end
                        end
                    end
                    if not primary_action then
                        local attackable = has_combat and not is_dead and not protected and not has_tag(ent, "noattack")
                            and not has_tag(ent, "notarget") and not has_tag(ent, "invisible")
                        if attackable and allow_attack then
                            primary_action = "ATTACK"
                        elseif is_inventoryitem and not is_structure then
                            primary_action = "PICKUP"
                        elseif is_pickable then
                            primary_action = "PICK"
                        elseif can_chop and (equipped_tool_mask % 2 >= 1) then
                            primary_action = "CHOP"
                        elseif can_mine and (math.floor(equipped_tool_mask / 2) % 2 >= 1) then
                            primary_action = "MINE"
                        elseif can_dig and (math.floor(equipped_tool_mask / 4) % 2 >= 1) then
                            primary_action = "DIG"
                        elseif can_hammer and (math.floor(equipped_tool_mask / 8) % 2 >= 1) then
                            primary_action = "HAMMER"
                        elseif is_container then
                            primary_action = "RUMMAGE"
                        end
                    end

                    entities_list[#entities_list + 1] = {
                        guid = guid,
                        prefab = tostring(ent.prefab or ""),
                        anim = anim,
                        anim_frame = anim_frame,
                        x = r3(ex),
                        y = r3(ey),
                        z = r3(ez),
                        vx = r3(evx),
                        vz = r3(evz),
                        rot_deg = r3(safe_call(ent.Transform.GetRotation, ent.Transform) or 0.0),
                        phys_radius = r3(phys_radius),
                        moving = (evx * evx + evz * evz) > 0.04,
                        attacking = has_tag(ent, "attack") or anim == "atk" or anim == "atk_pre" or anim == "attack",
                        is_dead_or_corpse = is_dead,
                        is_hostile = is_hostile,
                        is_aggroed = is_aggroed,
                        has_combat = has_combat,
                        is_monster = is_monster,
                        is_epic = is_epic,
                        is_character_or_player = has_tag(ent, "character") or has_tag(ent, "player"),
                        is_inventoryitem = is_inventoryitem,
                        is_pickable = is_pickable,
                        is_workable = is_workable,
                        is_structure = is_structure,
                        is_container = is_container,
                        is_cooker_or_fire = is_cooker_or_fire,
                        accepts_fuel_tags = ent_accepts_fuel,
                        repair_target_tags = ent_repair_dst,
                        is_sewable = has_tag(ent, "needssewing"),
                        light_radius = r3(light_radius),
                        effect_radius = r3(effect_radius),
                        is_obstacle = is_obstacle,
                        is_hazard_or_web = is_hazard,
                        primary_action = primary_action,
                        secondary_action = secondary_action,
                        is_charge_barrier = has_tag(ent, "charge_barrier"),
                        has_inventoryitem_tag = has_inv_tag,
                        is_trader = has_tag(ent, "trader"),
                    }
                    if #entities_list >= 256 then break end
                end
            end
        end
        native_rl.vel_cache = next_vel

        -- Recipes: strictly menu-craftable (placer == nil) known or buildable recipes
        local recipes_list = {}
        if builder and type(G.AllRecipes) == "table" then
            for rname, rec in pairs(G.AllRecipes) do
                if type(rec) == "table" and rec.placer == nil and type(rname) == "string" and #rname > 0 then
                    local knows = builder.KnowsRecipe and (safe_call(builder.KnowsRecipe, builder, rname) == true) or false
                    local can_build = (not builder_busy) and builder.CanBuild
                        and (safe_call(builder.CanBuild, builder, rname) == true) or false
                    if knows or can_build then
                        recipes_list[#recipes_list + 1] = {
                            name = rname,
                            can_build = can_build,
                            knows_recipe = knows,
                            sortkey = tonumber(rec.sortkey) or 0,
                            num_ingredients = type(rec.ingredients) == "table" and #rec.ingredients or 0,
                            is_light_or_fire = (rname == "torch" or rname == "campfire" or rname == "firepit" or rname == "lantern"),
                            is_tool_or_weapon = (rname == "axe" or rname == "pickaxe" or rname == "spear" or rname == "hambat" or rname == "hammer"),
                            is_armor = (rname == "armorwood" or rname == "footballhat" or rname == "armorgrass"),
                            is_structure_or_survival = (rname == "rope" or rname == "boards" or rname == "healingsalve" or rname == "bandage"),
                        }
                    end
                end
            end
        end

        local clr8, light8, web8 = compute_rays(px, pz, obstacles, hazards, has_nv, inked)
        local wst = G.TheWorld and G.TheWorld.state or {}
        local on_web = (G.TheWorld and G.TheWorld.GroundCreep and G.TheWorld.GroundCreep.OnCreep
            and safe_call(G.TheWorld.GroundCreep.OnCreep, G.TheWorld.GroundCreep, px, 0, pz) == true) or false
        local on_road = (G.RoadManager and G.RoadManager.IsOnRoad
            and safe_call(G.RoadManager.IsOnRoad, G.RoadManager, px, 0, pz) == true) or false

        local designated = {}
        for _, tid in ipairs(native_rl.target_ids or {}) do
            local n = tonumber(tid)
            if n and n > 0 then designated[#designated + 1] = math.floor(n) end
        end

        local seq_num = tonumber(req_seq)
        if seq_num == nil then seq_num = native_rl.req_seq or 0 end

        return {
            session = session,
            activation_id = native_rl.activation_id or "default",
            step = seq_num,
            tick = seq_num * 3,
            sim_t = r3(t),
            reset_hidden = (seq_num == 0),
            task = {
                mode = tonumber(native_rl.task_mode) or 3,
                waypoint = native_rl.waypoint,
                designated_guids = designated,
            },
            player = {
                guid = tonumber(player.GUID) or 0,
                x = r3(px),
                y = r3(py),
                z = r3(pz),
                vx = r3(vx),
                vz = r3(vz),
                rot_deg = r3(rot_deg),
                hp = r3(hp),
                hp_max = r3(hp_max),
                hunger = r3(hunger),
                hunger_max = r3(hunger_max),
                sanity = r3(sanity),
                sanity_max = r3(sanity_max),
                wet_pct = r3(clamp(wet_pct, 0.0, 1.0)),
                temperature = r3(temp),
                alive = alive,
                is_ghost = is_ghost,
                moving = has_tag(player, "moving"),
                busy = has_tag(player, "busy"),
                attacking = has_tag(player, "attack"),
                electrocuted = has_tag(player, "electrocute"),
                frozen = has_tag(player, "frozen"),
                on_web = on_web,
                on_road = on_road,
                fire_dmg = has_tag(player, "fire"),
                has_active_item = has_active_item,
                free_main_slots = free_main,
                free_overflow_slots = free_overflow,
                has_overflow_container = has_overflow,
                in_light = in_light,
                light_val = r3(light_val),
                darkness_ticks = native_rl.darkness_ticks or 0,
                has_nightvision = has_nv,
                inked = inked,
                in_storm_without_vision = in_storm_without_vision,
                is_riding = is_riding,
                is_heavy_lifting = is_heavy_lifting,
                has_torch_toss = has_torch_toss,
                builder_busy = builder_busy,
                has_pending_inv_rpc = false,
            },
            world = {
                is_day = wst.isday == true,
                is_dusk = wst.isdusk == true,
                is_night = wst.isnight == true,
                time_in_phase = r3(tonumber(wst.timeinphase) or 0.0),
                cycles = math.floor(tonumber(wst.cycles) or 0),
                is_caves = (G.TheWorld and has_tag(G.TheWorld, "cave")) or false,
                season_index = SEASON_INDEX[tostring(wst.season or "autumn")] or 0,
                is_raining = wst.israining == true,
                clr8 = clr8,
                light8 = light8,
                web8 = web8,
            },
            inv = inv_list,
            entities = entities_list,
            recipes = recipes_list,
        }
    end

    local function clamp_click(px, pz, tx, tz)
        local dx, dz = tx - px, tz - pz
        local d = math.sqrt(dx * dx + dz * dz)
        if d > MAX_CLICK_RANGE and d > 1e-6 then
            local s = (MAX_CLICK_RANGE - 0.1) / d
            return px + dx * s, pz + dz * s
        end
        return tx, tz
    end

    local function dispatch_action(resp)
        if not (G.SendRPCToServer and G.RPC and G.ACTIONS) then return end
        local player = G.ThePlayer
        if not (player and player:IsValid() and player.Transform) then return end
        local d = resp and resp.dispatch
        if type(d) ~= "table" then return end

        local px, _, pz = player.Transform:GetWorldPosition()
        local verb = tonumber(d.verb) or 0
        local move_active = d.move_active == true
        local move_dir = tonumber(d.move_dir) or 0
        local ents = G.Ents or {}
        local act_code = type(d.action_code) == "string" and d.action_code or nil
        local act_obj = act_code and G.ACTIONS[act_code] or nil

        local function is_attack_target_eligible(target)
            if is_policy_protected(target) then return false end
            if is_designated_guid(target.GUID) then return true end
            if mob_disposition(target) == "hostile" then return true end
            if has_tag(target, "hostile") or has_tag(target, "monster") or has_tag(target, "epic") then
                return true
            end
            if has_tag(target, "_combat") then
                local crep = target.replica and target.replica.combat
                if crep and crep.GetTarget and safe_call(crep.GetTarget, crep) == player then
                    return true
                end
            end
            return false
        end

        -- Validate attack eligibility BEFORE changing movement so a stale rejected attack
        -- response (e.g. target de-aggroed or lost designation) never stops Wilson's walk.
        local world_target = nil
        if verb == 1 or verb == 2 then
            world_target = d.target_guid and ents[tonumber(d.target_guid)] or nil
            if act_code == "ATTACK" then
                if not (world_target and world_target:IsValid() and world_target.Transform and act_obj)
                    or not is_attack_target_eligible(world_target) then
                    return
                end
            end
        end

        if move_active then
            if move_dir ~= 0 then
                local dx, dz = tonumber(d.move_dx) or 0.0, tonumber(d.move_dz) or 0.0
                if native_rl.last_move ~= move_dir or not has_tag(player, "moving") then
                    G.SendRPCToServer(G.RPC.DirectWalking, dx, dz)
                end
                native_rl.last_move = move_dir
            else
                if (native_rl.last_move or 0) ~= 0 or has_tag(player, "moving") then
                    G.SendRPCToServer(G.RPC.StopWalking)
                end
                native_rl.last_move = 0
            end
        else
            -- Buffered verbs (1,2,4,6,7,8): stop walking first so DirectWalking never cancels RPC.
            if (native_rl.last_move or 0) ~= 0 then
                G.SendRPCToServer(G.RPC.StopWalking)
                native_rl.last_move = 0
            end
        end

        if verb == 1 then -- WORLD_PRIMARY
            local target = world_target
            if target and target:IsValid() and target.Transform and act_obj then
                local tx, _, tz = target.Transform:GetWorldPosition()
                local cx, cz = clamp_click(px, pz, tx, tz)
                local mod = (act_code == "ATTACK") and 2 or 0
                if act_code == "ATTACK" then native_rl.pursuing_target = target end
                -- Lag Comp OFF (`playercontroller.lua:4926`): pass `noforce = act_obj.canforce`
                -- so server closes distance instead of forcing `ATTACK` in place (`lmb.forced = true`).
                G.SendRPCToServer(G.RPC.LeftClick, act_obj.code, cx, cz, target, true, mod, act_obj.canforce, act_obj.mod_name, nil, false)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 2 then -- WORLD_SECONDARY
            local target = world_target
            if target and target:IsValid() and target.Transform and act_obj then
                local tx, _, tz = target.Transform:GetWorldPosition()
                local cx, cz = clamp_click(px, pz, tx, tz)
                G.SendRPCToServer(G.RPC.RightClick, act_obj.code, cx, cz, target, nil, true, 0, act_obj.canforce, act_obj.mod_name, nil, false)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 3 then -- INV_EQUIP (instant)
            local item = d.src_guid and ents[tonumber(d.src_guid)] or nil
            if item and item:IsValid() and act_obj and G.RPC.UseItemFromInvTile then
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, act_obj.code, item)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 4 then -- INV_USE (buffered)
            if (act_code == "TOSS" or act_code == "CASTSPELL") and type(d.toss_target) == "table" and act_obj then
                local cx, cz = clamp_click(px, pz, tonumber(d.toss_target[1]) or px, tonumber(d.toss_target[2]) or pz)
                if act_code == "TOSS" then
                    local inv = player.replica and player.replica.inventory
                    local hands = inv and inv.GetEquippedItem and G.EQUIPSLOTS and safe_call(inv.GetEquippedItem, inv, G.EQUIPSLOTS.HANDS) or nil
                    track_dropped_light(hands, cx, cz)
                end
                G.SendRPCToServer(G.RPC.RightClick, act_obj.code, cx, cz, nil, nil, true, 0, act_obj.canforce, act_obj.mod_name, nil, false)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            else
                local item = d.src_guid and ents[tonumber(d.src_guid)] or nil
                if item and item:IsValid() and act_obj and G.RPC.UseItemFromInvTile then
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, act_obj.code, item)
                    native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
                end
            end
        elseif verb == 5 then -- INV_DROP (instant)
            local item = d.src_guid and ents[tonumber(d.src_guid)] or nil
            if item and item:IsValid() and G.RPC.DropItemFromInvTile then
                track_dropped_light(item, px, pz)
                G.SendRPCToServer(G.RPC.DropItemFromInvTile, item, false)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 6 then -- INV_APPLY_INV (buffered)
            local src_item = d.src_guid and ents[tonumber(d.src_guid)] or nil
            local dst_item = d.dst_guid and ents[tonumber(d.dst_guid)] or nil
            if src_item and src_item:IsValid() and dst_item and dst_item:IsValid()
                and act_obj and G.RPC.ControllerUseItemOnItemFromInvTile then
                G.SendRPCToServer(G.RPC.ControllerUseItemOnItemFromInvTile, act_obj.code, dst_item, src_item)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 7 then -- INV_APPLY_WORLD (buffered)
            local src_item = d.src_guid and ents[tonumber(d.src_guid)] or nil
            local target = d.target_guid and ents[tonumber(d.target_guid)] or nil
            if src_item and src_item:IsValid() and target and target:IsValid()
                and act_obj and G.RPC.ControllerUseItemOnSceneFromInvTile then
                G.SendRPCToServer(G.RPC.ControllerUseItemOnSceneFromInvTile, act_obj.code, src_item, target)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        elseif verb == 8 then -- CRAFT (buffered)
            local rec = type(d.recipe) == "string" and G.AllRecipes and G.AllRecipes[d.recipe] or nil
            if rec and rec.rpc_id and G.RPC.MakeRecipeFromMenu then
                G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, rec.rpc_id)
                native_rl.actions_dispatched = (native_rl.actions_dispatched or 0) + 1
            end
        end
    end

    local function update_target_status()
        local ids = native_rl.target_ids or {}
        local ents = G.Ents or {}
        local seen_dead = native_rl.seen_dead_targets or {}
        native_rl.seen_dead_targets = seen_dead
        local alive_n, dead_n = 0, 0
        local confirmed_dead = {}
        for _, tid in ipairs(ids) do
            local key = tostring(tid)
            local num_id = tonumber(tid)
            local ent = num_id and ents[num_id] or nil
            if ent and ent:IsValid() then
                if has_tag(ent, "isdead") or has_tag(ent, "corpse") then
                    seen_dead[key] = true
                    dead_n = dead_n + 1
                    confirmed_dead[#confirmed_dead + 1] = key
                else
                    alive_n = alive_n + 1
                end
            elseif seen_dead[key] then
                dead_n = dead_n + 1
                confirmed_dead[#confirmed_dead + 1] = key
            end
        end
        return #ids, alive_n, dead_n, confirmed_dead
    end

    local function build_receipt(reason, act_id_override)
        native_rl.receipt_seq = (native_rl.receipt_seq or 0) + 1
        local t_total, t_alive, t_dead, t_dead_ids = update_target_status()
        local dropped = reconcile_dropped_lights(G.ThePlayer)
        return {
            seq = native_rl.receipt_seq,
            activation_id = act_id_override or native_rl.activation_id,
            handoff_reason = reason or "stopped",
            steps = native_rl.step or 0,
            actions_dispatched = native_rl.actions_dispatched or 0,
            hits_taken = native_rl.hits_taken or 0,
            damage_taken = r3(native_rl.damage_taken or 0),
            charlie_hits = native_rl.charlie_hits,
            charlie_telemetry_available = native_rl.charlie_telemetry_available == true,
            targets_total = t_total,
            targets_alive = t_alive,
            targets_defeated = t_dead,
            targets_confirmed_dead = t_dead_ids,
            dropped_lights = dropped,
            duration_s = native_rl.started_at and r3(now() - native_rl.started_at) or 0,
            rtt_last_ms = native_rl.rtt_last_ms,
            rtt_max_ms = native_rl.rtt_max_ms,
            backend = native_rl.backend or "lua",
            specialist = native_rl.last_rl_policy and native_rl.last_rl_policy.specialist or native_rl.specialist,
            last_error = native_rl.last_error,
            last_rl_policy = snapshot_rl_policy(native_rl.last_rl_policy),
        }
    end

    local function remember_completed_bridge_activation(act_id, receipt)
        if type(act_id) ~= "string" or #act_id == 0 then return end
        native_rl.completed_bridge_receipt = receipt
        native_rl.completed_bridge_ids = native_rl.completed_bridge_ids or {}
        native_rl.completed_bridge_order = native_rl.completed_bridge_order or {}
        if not native_rl.completed_bridge_ids[act_id] then
            native_rl.completed_bridge_ids[act_id] = true
            native_rl.completed_bridge_order[#native_rl.completed_bridge_order + 1] = act_id
            while #native_rl.completed_bridge_order > 16 do
                local oldest = table.remove(native_rl.completed_bridge_order, 1)
                if oldest then native_rl.completed_bridge_ids[oldest] = nil end
            end
        end
    end

    local function stop_native_rl(reason)
        local was_active = native_rl.active == true
        local prev_origin = native_rl.origin
        local had_motion = (tonumber(native_rl.last_move) or 0) ~= 0
        local job_id = native_rl.job_id
        local lc = lifecycle()
        local hp = nil
        if G.ThePlayer and G.ThePlayer:IsValid() and G.ThePlayer.replica and G.ThePlayer.replica.health and G.ThePlayer.replica.health.GetCurrent then
            hp = safe_call(G.ThePlayer.replica.health.GetCurrent, G.ThePlayer.replica.health)
        end
        if lc == "ghost" or (type(hp) == "number" and hp <= 0) or reason == "Player has no health" then
            reason = "player_dead"
        elseif lc ~= "in_game" and reason ~= "revoked" and reason ~= "init_failed" then
            reason = "lifecycle_" .. tostring(lc)
        end
        native_rl.active = false
        native_rl.origin = nil
        native_rl.job_id = nil
        native_rl.ambush_triggered = false
        native_rl.auto_disengage_when_clear = false
        native_rl.clear_since = nil
        native_rl.pursuing_target = nil
        native_rl.gen = (native_rl.gen or 0) + 1
        native_rl.in_flight_seq = nil
        native_rl.inflight_count = 0
        native_rl.last_move = 0
        if native_rl.task then
            pcall(native_rl.task.Cancel, native_rl.task)
            native_rl.task = nil
        end
        if had_motion and lifecycle() == "in_game" and G.SendRPCToServer and G.RPC then
            pcall(G.SendRPCToServer, G.RPC.StopWalking)
        end
        if was_active then
            local receipt = build_receipt(reason)
            native_rl.last_receipt = receipt
            if prev_origin == "bridge" then
                remember_completed_bridge_activation(receipt.activation_id, receipt)
            end
            if job_id and type(finish) == "function" then
                local cur_act = type(get_active) == "function" and get_active() or nil
                if cur_act and cur_act.id == job_id then
                    local ok_r = (reason == "threats_cleared" or reason == "targets_defeated")
                    local st = ok_r and "succeeded" or (reason == "revoked" or reason == "stopped_by_agent" or reason == "stopped_by_hud" or reason == "interrupted_by_planner" or reason == "cancelled") and "cancelled" or "failed"
                    pcall(finish, job_id, st, receipt, ok_r and nil or tostring(reason))
                end
            end
        end
    end

    function native_rl.disarm_guard(reason)
        native_rl.ambush_armed = false
        native_rl.guard_stop_seq = (native_rl.guard_stop_seq or 0) + 1
        native_rl.guard_stop_reason = reason or "stopped_by_hud"
        native_rl.guard_suppressed_seq = native_rl.guard_stop_seq
    end

    function native_rl.stop(reason)
        stop_native_rl(reason or "stopped")
    end

    function native_rl.revoke(reason)
        local msg = reason or "Manual gameplay input took control"
        if native_rl.activation_id then
            native_rl.revoked_activation_id = native_rl.activation_id
            native_rl.revoked_status = "cancelled"
            native_rl.revoked_reason = msg
        end
        native_rl.disarm_guard("revoked")
        stop_native_rl("revoked")
    end

    -- Zero-cheat Passive Guard detector: scans visible client-replicated mobs targeting
    -- Wilson within 16u (or sudden HP loss while armed) and starts local `native_rl` defense.
    local function has_visible_aggro_threat(player, radius)
        if not (player and player:IsValid() and player.Transform and G.TheSim and G.TheSim.FindEntities) then
            return false, nil
        end
        local px, _, pz = player.Transform:GetWorldPosition()
        local ents = safe_call(G.TheSim.FindEntities, G.TheSim, px, 0, pz, radius or 16.0) or {}
        for _, ent in ipairs(ents) do
            if is_client_visible_entity(player, ent) and not has_tag(ent, "isdead") and not has_tag(ent, "corpse")
                and not has_tag(ent, "player") and not has_tag(ent, "companion") and not has_tag(ent, "ally")
                and not is_policy_protected(ent) then
                local mc = ent.replica and ent.replica.combat
                if mc and mc.GetTarget and safe_call(mc.GetTarget, mc) == player then
                    return true, ent
                end
            end
        end
        return false, nil
    end

    function native_rl.check_ambush()
        if not native_rl.ambush_armed or native_rl.active then return false end
        if lifecycle() ~= "in_game" then return false end
        local player = G.ThePlayer
        if not (player and player:IsValid() and is_lag_comp_confirmed_off(player)) then return false end
        local t = now()
        if native_rl._ambush_next_check and t < native_rl._ambush_next_check then return false end
        native_rl._ambush_next_check = t + 0.15
        local threatened, threat_ent = has_visible_aggro_threat(player, 16.0)
        if not threatened then return false end
        local is_boss = threat_ent and threat_ent.prefab == "minotaur"
        native_rl.sync({
            active = true,
            origin = "ambush",
            backend = native_rl.guard_backend or native_rl.backend or "lua",
            url = native_rl.guard_url,
            specialist = is_boss and "ag" or native_rl.guard_specialist,
            task_mode = is_boss and 4 or 0,
            target_ids = is_boss and threat_ent.GUID and { tostring(threat_ent.GUID) } or {},
            hz = native_rl.guard_hz or native_rl.hz or 10,
            auto_disengage_when_clear = true,
            activation_id = "nrl-guard-" .. tostring(math.floor(t * 1000)),
        })
        if native_rl.active then
            native_rl.ambush_triggered = true
            return true
        end
        return false
    end

    function native_rl.snapshot()
        local t_total, t_alive, t_dead, t_dead_ids = update_target_status()
        return {
            active = native_rl.active == true,
            origin = native_rl.origin,
            ambush_armed = native_rl.ambush_armed == true,
            guard_stop_seq = native_rl.guard_stop_seq or 0,
            guard_stop_reason = native_rl.guard_stop_reason,
            backend = native_rl.backend or "lua",
            specialist = native_rl.last_rl_policy and native_rl.last_rl_policy.specialist or native_rl.specialist,
            url = native_rl.url,
            hz = native_rl.hz,
            task_mode = native_rl.task_mode,
            waypoint = native_rl.waypoint,
            activation_id = native_rl.activation_id,
            revoked_activation_id = native_rl.revoked_activation_id,
            revoked_status = native_rl.revoked_status,
            revoked_reason = native_rl.revoked_reason,
            step = native_rl.step or 0,
            req_seq = native_rl.req_seq or 0,
            actions_dispatched = native_rl.actions_dispatched or 0,
            hits_taken = native_rl.hits_taken or 0,
            damage_taken = r3(native_rl.damage_taken or 0),
            charlie_hits = native_rl.charlie_hits,
            charlie_telemetry_available = native_rl.charlie_telemetry_available == true,
            targets_total = t_total,
            targets_alive = t_alive,
            targets_defeated = t_dead,
            targets_confirmed_dead = t_dead_ids,
            rtt_last_ms = native_rl.rtt_last_ms,
            rtt_max_ms = native_rl.rtt_max_ms,
            last_error = native_rl.last_error,
            last_rl_policy = native_rl.last_rl_policy,
            last_receipt = native_rl.last_receipt,
            completed_bridge_receipt = native_rl.completed_bridge_receipt,
        }
    end

    local function ensure_lua_engine()
        if native_rl.lua_engine ~= nil then return native_rl.lua_engine, nil end
        if type(load_native_rl_lua_engine) == "function" then
            local ok, eng, err = pcall(load_native_rl_lua_engine)
            if ok and type(eng) == "table" and type(eng.step_snapshot) == "function" then
                native_rl.lua_engine = eng
                return eng, nil
            end
            return nil, tostring(err or eng or "lua engine load failed")
        end
        local rt = G.DST_MCP_NativeRlLua or DST_MCP_NativeRlLua
        if type(rt) ~= "table" or type(rt.create_engine) ~= "function" then
            return nil, "native_rl_lua_runtime unavailable"
        end
        local specs = {}
        local w_ow = G.DST_MCP_NativeRlOverworldWeights or DST_MCP_NativeRlOverworldWeights
        local w_cv = G.DST_MCP_NativeRlCavesWeights or DST_MCP_NativeRlCavesWeights
        local w_ag = G.DST_MCP_NativeRlAgWeights or DST_MCP_NativeRlAgWeights
        if type(w_ow) == "table" then specs.overworld = w_ow end
        if type(w_cv) == "table" then specs.caves = w_cv end
        if type(w_ag) == "table" then specs.ag = w_ag end
        local ok, eng = pcall(rt.create_engine, specs, G)
        if not ok or type(eng) ~= "table" then
            return nil, "create_engine failed: " .. tostring(eng)
        end
        native_rl.lua_engine = eng
        return eng, nil
    end

    local function apply_policy_response(resp, latency_ms)
        native_rl.fail_streak = 0
        native_rl.last_ok_at = now()
        native_rl.last_error = nil
        native_rl.step = (native_rl.step or 0) + 1
        native_rl.rtt_last_ms = r3(latency_ms or 0.0)
        native_rl.rtt_max_ms = math.max(native_rl.rtt_max_ms or 0, native_rl.rtt_last_ms)
        local pol_copy = snapshot_rl_policy(resp.rl_policy)
        native_rl.last_rl_policy = pol_copy
        if type(resp.telemetry) == "table" then
            native_rl.last_telemetry = snapshot_telemetry(resp.telemetry, resp.action, pol_copy, resp.step, resp.tick)
        end
        local ok_disp, err_disp = pcall(dispatch_action, resp)
        if not ok_disp then
            native_rl.last_error = "dispatch failed: " .. tostring(err_disp)
            report_error("native_rl dispatch failed: " .. tostring(err_disp))
        end
    end

    local function is_ui_paused()
        if type(G.IsPaused) == "function" then
            local ok_p, p = pcall(G.IsPaused)
            if ok_p and p == true then return true end
        end
        local fe = G.TheFrontEnd
        if fe and type(fe.GetActiveScreen) == "function" then
            local ok_s, scr = pcall(fe.GetActiveScreen, fe)
            local sname = ok_s and type(scr) == "table" and scr.name or nil
            if type(sname) == "string" and (sname == "PauseScreen" or sname == "ServerPauseScreen" or sname == "PlayerStatusScreen" or sname == "OptionsScreen") then
                return true
            end
        end
        return false
    end

    local function tick()
        if not native_rl.active then return end
        if is_ui_paused() then return end
        local lc = lifecycle()
        if lc ~= "in_game" then
            stop_native_rl(lc == "ghost" and "player_dead" or ("lifecycle_" .. tostring(lc)))
            return
        end
        if not is_lag_comp_confirmed_off(G.ThePlayer) then
            native_rl.last_error = "Lag Compensation not confirmed OFF; disarming native_rl"
            stop_native_rl("lag_compensation_not_confirmed_off")
            return
        end
        if not verify_bound_context(G.ThePlayer) then
            native_rl.last_error = "Bound player/world/shard changed or unverified; disarming native_rl"
            stop_native_rl("world_or_shard_changed")
            return
        end
        if native_rl.timeout_seconds and native_rl.started_at
            and (now() - native_rl.started_at) >= native_rl.timeout_seconds then
            stop_native_rl("timeout")
            return
        end

        local t = now()
        reconcile_dropped_lights(G.ThePlayer)
        if native_rl.auto_disengage_when_clear == true then
            local threatened = has_visible_aggro_threat(G.ThePlayer, 18.0)
            local t_total, t_alive, t_dead = update_target_status()
            if native_rl.job_id ~= nil and t_total > 0 then
                if t_dead >= t_total and not threatened then
                    native_rl.clear_since = native_rl.clear_since or t
                    if (t - native_rl.clear_since) >= 1.0 then
                        stop_native_rl("targets_defeated")
                        return
                    end
                elseif t_alive == 0 and t_dead < t_total and not threatened then
                    native_rl.clear_since = native_rl.clear_since or t
                    if (t - native_rl.clear_since) >= 2.5 then
                        stop_native_rl("target_lost")
                        return
                    end
                else
                    native_rl.clear_since = nil
                end
            elseif not threatened and (t_total == 0 or t_alive == 0) then
                native_rl.clear_since = native_rl.clear_since or t
                if (t - native_rl.clear_since) >= 2.5 then
                    stop_native_rl((t_total > 0 and t_dead >= t_total) and "targets_defeated" or "threats_cleared")
                    return
                end
            else
                native_rl.clear_since = nil
            end
        end
        local req_seq = native_rl.req_seq or 0

        -- Pure-Lua synchronous zero-HTTP inference backend (standalone Workshop & local Lua fallback).
        if native_rl.backend == "lua" then
            local eng, eng_err = ensure_lua_engine()
            if not eng then
                native_rl.last_error = eng_err or "lua backend unavailable"
                stop_native_rl("lua_engine_unavailable")
                return
            end
            local snap = build_client_snapshot(req_seq)
            if not snap then return end
            native_rl.req_seq = req_seq + 1
            local sent_at = G.walltime and G.walltime() or t
            local ok_step, resp = pcall(eng.step_snapshot, snap, native_rl.specialist)
            if not ok_step or type(resp) ~= "table" or resp.ok ~= true then
                native_rl.fail_streak = (native_rl.fail_streak or 0) + 1
                native_rl.last_error = "lua policy error: " .. tostring(resp)
                if native_rl.fail_streak >= 3 then stop_native_rl("lua_step_error") end
                return
            end
            local dt_ms = G.walltime and ((G.walltime() - sent_at) * 1000.0) or (resp.latency_ms or 0.0)
            native_rl.last_applied = req_seq + 1
            apply_policy_response(resp, dt_ms)
            return
        end

        -- Loopback HTTP / CUDA full-size policy server backend.
        -- Strictly at most ONE in-flight decision request per activation to preserve GRU order.
        -- On timeout, fail closed by disarming the activation so an abandoned in-flight request
        -- can never advance server GRU state behind a skipped client decision.
        if native_rl.in_flight_seq ~= nil then
            if native_rl.last_send_at and (t - native_rl.last_send_at) < 1.5 then
                return
            end
            native_rl.cuda_server_ready = false
            native_rl.last_error = "policy HTTP request timed out; disarming activation"
            stop_native_rl("http_timeout")
            return
        end
        if (native_rl.fail_streak or 0) >= 2 or (native_rl.last_ok_at and native_rl.last_ok_at > 0 and (t - native_rl.last_ok_at) >= 0.75) then
            if native_rl.last_move ~= 0 and G.SendRPCToServer and G.RPC then
                pcall(G.SendRPCToServer, G.RPC.StopWalking)
                native_rl.last_move = 0
            end
        end

        local snap = build_client_snapshot(req_seq)
        if not snap then return end
        local req_spec = normalize_specialist(native_rl.specialist)
        if req_spec ~= nil then
            snap.specialist = req_spec
        end
        local ok_enc, payload = pcall(json.encode_compliant, snap)
        if not ok_enc or not payload then
            native_rl.last_error = "snapshot encode failed: " .. tostring(payload)
            return
        end
        if type(http_post_act) ~= "function" then
            native_rl.last_error = "http_post_act unavailable"
            stop_native_rl("http_unavailable")
            return
        end

        native_rl.req_seq = req_seq + 1
        native_rl.in_flight_seq = req_seq
        native_rl.inflight_count = 1
        native_rl.last_send_at = t
        local gen = native_rl.gen
        local sent_at = G.walltime and G.walltime() or t

        http_post_act(native_rl.url, payload, function(body, success, code)
            if gen ~= native_rl.gen or native_rl.in_flight_seq ~= req_seq then return end
            native_rl.in_flight_seq = nil
            native_rl.inflight_count = 0
            if not native_rl.active then return end
            -- Re-verify Lag Compensation OFF AND bound player/world/shard immediately before dispatching ANY reply.
            if lifecycle() ~= "in_game" or not is_lag_comp_confirmed_off(G.ThePlayer) then
                native_rl.last_error = "Lag Compensation not confirmed OFF on reply; skipping dispatch"
                stop_native_rl("lag_compensation_not_confirmed_off")
                return
            end
            if not verify_bound_context(G.ThePlayer) then
                native_rl.last_error = "Bound player/world/shard changed on reply; skipping dispatch"
                stop_native_rl("world_or_shard_changed")
                return
            end
            if not success or code ~= 200 or type(body) ~= "string" then
                native_rl.fail_streak = (native_rl.fail_streak or 0) + 1
                native_rl.cuda_server_ready = false
                native_rl.last_error = "policy HTTP " .. tostring(code)
                return
            end
            local ok_dec, resp = pcall(json.decode, body)
            if not ok_dec or type(resp) ~= "table" or resp.ok ~= true then
                native_rl.fail_streak = (native_rl.fail_streak or 0) + 1
                native_rl.last_error = (type(resp) == "table" and resp.error) or "invalid policy response"
                return
            end
            native_rl.last_applied = req_seq + 1
            local rtt_ms = G.walltime and ((G.walltime() - sent_at) * 1000.0) or 0.0
            apply_policy_response(resp, rtt_ms)
        end)
    end

    local function fail_activation_init(act_id, reason, origin, req_backend, req_specialist, handoff_reason)
        native_rl.last_error = reason
        if act_id then
            native_rl.revoked_activation_id = act_id
            native_rl.revoked_status = "failed"
            native_rl.revoked_reason = reason
            native_rl.receipt_seq = (native_rl.receipt_seq or 0) + 1
            local receipt = {
                seq = native_rl.receipt_seq,
                activation_id = act_id,
                handoff_reason = handoff_reason or "init_failed",
                steps = 0,
                actions_dispatched = 0,
                hits_taken = 0,
                damage_taken = 0,
                charlie_hits = nil,
                charlie_telemetry_available = false,
                targets_total = 0,
                targets_alive = 0,
                targets_defeated = 0,
                targets_confirmed_dead = {},
                dropped_lights = {},
                duration_s = 0,
                rtt_last_ms = nil,
                rtt_max_ms = nil,
                backend = req_backend or native_rl.backend or "lua",
                specialist = req_specialist,
                last_error = reason,
                last_rl_policy = nil,
            }
            native_rl.last_receipt = receipt
            if origin == nil or origin == "bridge" then
                remember_completed_bridge_activation(act_id, receipt)
            end
        end
    end

    function native_rl.sync(cfg)
        if type(cfg) ~= "table" then return end
        local want_active = cfg.active == true
        local act_id = type(cfg.activation_id) == "string" and cfg.activation_id or nil
        local is_bridge_origin = (cfg.origin == nil or cfg.origin == "bridge")
        -- Reject stale active messages BEFORE mutating ambush_armed or guard config so
        -- delayed heartbeats for completed/revoked activations cannot undo manual takeover,
        -- never let an in-flight bridge grant clobber an active HUD-owned encounter, and
        -- honor idle-only grants (`require_idle = true`) against newly started ambushes.
        if want_active and is_bridge_origin and native_rl.active
            and (act_id == nil or act_id ~= native_rl.activation_id) then
            if native_rl.origin == "hud" or cfg.require_idle == true then
                return
            end
        end
        if want_active and act_id then
            if native_rl.revoked_activation_id == act_id then
                return
            end
            if native_rl.completed_bridge_ids and native_rl.completed_bridge_ids[act_id] then
                return
            end
            if type(native_rl.last_receipt) == "table" and native_rl.last_receipt.activation_id == act_id then
                return
            end
        end
        local ack_gs = tonumber(cfg.ack_guard_stop_seq) or 0
        if native_rl.guard_suppressed_seq and ack_gs >= native_rl.guard_suppressed_seq then
            native_rl.guard_suppressed_seq = nil
        end
        if cfg.ambush_armed ~= nil then
            if cfg.ambush_armed == false then
                native_rl.ambush_armed = false
            elseif cfg.origin == "hud" or native_rl.guard_suppressed_seq == nil then
                native_rl.ambush_armed = true
            end
        end
        local req_backend = type(cfg.backend) == "string" and cfg.backend:lower() or nil
        if is_bridge_origin then
            if req_backend == "lua" then
                native_rl.guard_backend = "lua"
            elseif req_backend == "http" or req_backend == "cuda" or req_backend == "rl" then
                native_rl.guard_backend = "http"
            end
            if cfg.hz ~= nil then
                native_rl.guard_hz = clamp(tonumber(cfg.hz) or 10, 5, 20)
            end
            if type(cfg.url) == "string" and http_url_valid and http_url_valid(cfg.url) then
                native_rl.guard_url = cfg.url
            end
            native_rl.guard_specialist = normalize_specialist(cfg.specialist)
        end
        if not want_active then
            if native_rl.active and (native_rl.origin == "bridge" or cfg.force_stop == true) then
                local reason = (lifecycle() == "in_game" and not is_lag_comp_confirmed_off(G.ThePlayer))
                    and "lag_compensation_not_confirmed_off"
                    or "disarmed_by_bridge"
                stop_native_rl(reason)
            end
            return
        end
        -- Reject stale/unacknowledged bridge-origin activations after an explicit HUD Stop
        -- until the bridge echoes ack_guard_stop_seq >= guard_suppressed_seq.
        if is_bridge_origin and native_rl.guard_suppressed_seq ~= nil then
            return
        end
        if native_rl.active and act_id and native_rl.activation_id == act_id then
            -- Live parameter update (e.g., waypoint, task_mode, target_ids, specialist) without resetting session.
            if cfg.task_mode ~= nil then native_rl.task_mode = tonumber(cfg.task_mode) or 3 end
            if cfg.waypoint ~= nil then
                native_rl.waypoint = (type(cfg.waypoint) == "table" and #cfg.waypoint == 2) and cfg.waypoint or nil
            end
            if type(cfg.target_ids) == "table" then native_rl.target_ids = cfg.target_ids end
            native_rl.specialist = normalize_specialist(cfg.specialist)
            return
        end
        local req_spec = normalize_specialist(cfg.specialist)
        if lifecycle() ~= "in_game" then
            fail_activation_init(act_id, "native_rl requires in_game lifecycle", cfg.origin, req_backend, req_spec)
            return
        end
        if not is_lag_comp_confirmed_off(G.ThePlayer) then
            fail_activation_init(
                act_id,
                "native_rl requires confirmed Lag Compensation OFF",
                cfg.origin,
                req_backend,
                req_spec,
                "lag_compensation_not_confirmed_off"
            )
            return
        end
        local bound_player = G.ThePlayer
        local bound_world = read_world_id()
        local bound_shard = read_shard()
        if not (bound_player and bound_player:IsValid() and bound_world ~= nil and bound_shard ~= nil) then
            fail_activation_init(act_id, "native_rl requires verified player, world, and shard identity", cfg.origin, req_backend, req_spec)
            return
        end

        -- Resolve backend: `"lua"` (zero-HTTP pure-Lua) vs `"http"` (`"cuda"`/`"rl"` local full-size server).
        local backend
        if req_backend == "lua" then
            backend = "lua"
        elseif req_backend == "http" or req_backend == "cuda" or req_backend == "rl" then
            backend = "http"
        elseif type(http_post_act) ~= "function" then
            backend = "lua"
        elseif type(cfg.url) == "string" and #cfg.url > 0 then
            backend = "http"
        else
            backend = "http"
        end

        local url = nil
        if backend == "lua" then
            local eng, eng_err = ensure_lua_engine()
            if not eng then
                fail_activation_init(act_id, eng_err or "lua backend unavailable", cfg.origin, backend, req_spec)
                return
            end
            pcall(eng.reset)
        else
            url = (type(cfg.url) == "string" and http_url_valid and http_url_valid(cfg.url))
                and cfg.url or (type(native_rl_default_url) == "function" and native_rl_default_url() or nil)
            if not url then
                fail_activation_init(act_id, "invalid native_rl loopback URL", cfg.origin, backend, req_spec)
                return
            end
        end

        if stop_player then pcall(stop_player) end

        stop_native_rl("rearmed")
        native_rl.active = true
        native_rl.origin = type(cfg.origin) == "string" and cfg.origin or (cfg.job_id and "job" or "bridge")
        native_rl.job_id = type(cfg.job_id) == "string" and cfg.job_id or nil
        native_rl.backend = backend
        native_rl.specialist = normalize_specialist(cfg.specialist)
        native_rl.auto_disengage_when_clear = cfg.auto_disengage_when_clear == true
        native_rl.clear_since = nil
        native_rl.pursuing_target = nil
        native_rl.url = url
        native_rl.hz = clamp(tonumber(cfg.hz) or 10, 5, 20)
        native_rl.task_mode = tonumber(cfg.task_mode) or 3
        native_rl.waypoint = (type(cfg.waypoint) == "table" and #cfg.waypoint == 2) and cfg.waypoint or nil
        native_rl.target_ids = type(cfg.target_ids) == "table" and cfg.target_ids or {}
        native_rl.seen_dead_targets = {}
        native_rl.dropped_lights = {}
        native_rl.timeout_seconds = tonumber(cfg.timeout_seconds) or 180
        native_rl.activation_id = act_id or ("nrl-" .. tostring(now()))
        native_rl.revoked_activation_id = nil
        native_rl.revoked_status = nil
        native_rl.revoked_reason = nil
        native_rl.started_at = now()
        native_rl.last_ok_at = now()
        native_rl.fail_streak = 0
        native_rl.step = 0
        native_rl.req_seq = 0
        native_rl.in_flight_seq = nil
        native_rl.inflight_count = 0
        native_rl.actions_dispatched = 0
        native_rl.hits_taken = 0
        native_rl.damage_taken = 0
        native_rl.charlie_hits = nil
        native_rl.charlie_telemetry_available = false
        native_rl.last_hp = nil
        native_rl.darkness_ticks = 0
        native_rl.prev_pos = nil
        native_rl.prev_pos_t = nil
        native_rl.vel_cache = {}
        native_rl.last_telemetry = nil
        native_rl.last_rl_policy = nil
        native_rl.last_error = nil
        native_rl.rtt_last_ms = nil
        native_rl.rtt_max_ms = nil
        native_rl.bound_player = bound_player
        native_rl.bound_world = bound_world
        native_rl.bound_shard = bound_shard

        if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
            native_rl.task = G.TheGlobalInstance:DoStaticPeriodicTask(1.0 / native_rl.hz, function()
                local ok_t, err_t = pcall(tick)
                if not ok_t then
                    native_rl.last_error = tostring(err_t)
                    report_error("native_rl tick failed: " .. tostring(err_t))
                end
            end)
        end
    end

    function native_rl.start_for_job(job, target, args)
        local is_ag = target and target.prefab == "minotaur"
        local req_backend = (args and (args.backend == "http" or args.backend == "cuda")) and "http"
            or (args and args.backend == "lua" and "lua")
            or native_rl.backend or "lua"
        local port = args and tonumber(args.port) or nil
        local url = nil
        if req_backend == "http" then
            url = (args and type(args.url) == "string" and http_url_valid and http_url_valid(args.url)) and args.url
                or (type(native_rl_default_url) == "function" and native_rl_default_url(port) or nil)
        end
        native_rl.sync({
            active = true,
            origin = "job",
            job_id = job.id,
            backend = req_backend,
            url = url,
            specialist = (args and normalize_specialist(args.specialist)) or (is_ag and "ag" or nil),
            task_mode = 4,
            target_ids = target and target.GUID and { tostring(target.GUID) } or {},
            hz = args and tonumber(args.hz) or 10,
            timeout_seconds = is_ag and 960 or 180,
            auto_disengage_when_clear = true,
            activation_id = "job-" .. tostring(job.id),
        })
        if not native_rl.active then
            error(native_rl.last_error or "native_rl failed to start for attack job")
        end
    end

    function native_rl.unload_lua_engine()
        native_rl.lua_engine = nil
    end

    native_rl.build_client_snapshot = build_client_snapshot
    native_rl.dispatch_action = dispatch_action
    native_rl.tick = tick
    native_rl.is_lag_comp_confirmed_off = is_lag_comp_confirmed_off
    native_rl.is_client_visible_entity = is_client_visible_entity
    native_rl.verify_bound_context = verify_bound_context
end

DST_MCP_NativeRlHost = M
return M
