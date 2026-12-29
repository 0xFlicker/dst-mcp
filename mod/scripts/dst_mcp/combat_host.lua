-- General DST Neural Combat Host (`DST_MCP_CombatHost`):
--   1. `combat_v2` 15 Hz frame builder, 16-ray clearance sensor, and 44-verb native RPC executor.
--   2. Pan Flute 15 Hz cast-lock, confirmed-vs-interrupted telemetry, and last-charge reserve.
--   3. Fresh-weapon floor fix for `live_craft_guard` (stale Ham Bat < 50% / < 44 dmg no longer
--      blocks `CRAFT_WEAPON`, both in verb 19 executor and in the Lua neural encoder verb_mask).
--   4. Guard against clobbering an active AG `rl_policy`, plus direct overlap handoff entrypoint.
-- 100% DST Client Mod Sandbox & `strict.lua` legal (zero HTTP/port references).

local M = {}

local COMBAT_PLAYER_ANIMS = {
    "run_loop", "run_pre", "run_pst", "idle_loop", "atk", "atk_pre", "punch", "hit", "hit_darkness",
    "shock", "shock_pst", "electrocute", "frozen", "frozen_loop_pst",
    "quick_eat", "eat", "pickup", "doshortaction", "build_pre", "build_loop", "build_pst",
    "flute", "throw", "death", "ghost_idle",
}
local COMBAT_MOB_ANIMS = {
    "atk_walk_pre", "atk_pre", "were_atk_pre", "atk2_pre", "atk2_loop", "paw_loop",
    "warrior_atk", "were_atk", "headslurp", "spit", "throw", "bite", "attack", "atk",
    "were_atk_pst", "halloween_atk_pst", "atk_pst", "atk2_pst", "atk_collide", "atk_skid",
    "headslurpmiss", "taunt", "taunt_pre", "taunt_pst", "trans", "howl", "burp",
    "eat_pre", "eat_pst", "eat", "unhide", "emerge", "enter",
    "transform_pig_were", "transform_were_pig", "mating_taunt1", "mating_taunt2", "bellow",
    "hide_loop", "hit_shield", "hide",
    "hit_out", "stun_pre", "stun_loop", "stun_hit", "stun_pst", "shock_to_stun", "shock", "shock_pst",
    "stunned_pre", "stunned_loop", "stunned_pst", "hit",
    "sleep_pre", "sleep_loop", "sleep_pst",
    "mound_out", "mound_idle", "mound", "lure_enter", "lure_exit", "idle_under", "disappear", "appear", "exit",
    "run_pre", "run_loop", "run_pst", "run2_pst", "walk_pre", "walk_loop", "walk_pst", "walk",
    "were_run_pre", "were_run_loop", "were_run_pst", "were_walk_pre", "were_walk_loop", "were_walk_pst",
    "halloween_run_pre", "halloween_walk_pre", "halloween_walk_loop", "halloween_walk_pst",
    "jump_pre", "jump_loop", "jump", "jump_pst", "fly_loop", "flight_cycle", "roll_pre", "roll_loop", "roll_pst",
    "idle_angry", "were_idle_loop", "halloween_idle_loop", "idle_flight_loop", "idle_blink", "hungry", "idle_loop", "idle", "bleet",
    "pollinate", "land", "take_off", "death", "death_2", "action", "peek", "make_molehill", "ruinsrespawn",
    "pickup", "drop", "eat_none",
}
local COMBAT_QUICK_HEALS = {trailmix = 4, butterflymuffin = 3, blue_cap = 2, butterflywings = 1}
local COMBAT_MEAT_HEALS = {perogies = 3, meat_dried = 2, smallmeat_dried = 1}
local COMBAT_GLOW_FOODS = {wormlight_lesser = 2, wormlight = 1}
local COMBAT_WORMLIGHT_FX = {
    wormlight_light_lesser = {dur = 60.0, max_r = 3.0},
    wormlight_light = {dur = 240.0, max_r = 3.0},
    wormlight_light_greater = {dur = 480.0, max_r = 4.5},
}
local COMBAT_MEAT_PREFABS = {
    meat = true, cookedmeat = true, meat_dried = true,
    smallmeat = true, cookedsmallmeat = true, smallmeat_dried = true,
    monstermeat = true, cookedmonstermeat = true, monstermeat_dried = true,
    perogies = true, meatballs = true, bonestew = true, baconeggs = true,
    honeynuggets = true, honeyham = true, turkeydinner = true, frogglebunwich = true,
    kabobs = true, surfnturf = true,
    drumstick = true, drumstick_cooked = true, batwing = true, batwing_cooked = true,
    froglegs = true, froglegs_cooked = true,
    bird_egg = true, bird_egg_cooked = true, egg = true, egg_cooked = true,
    tallbirdegg = true, tallbirdegg_cooked = true, tallbirdegg_cracked = true,
    fish = true, fish_cooked = true, pondfish = true, pondeel = true, eel = true, eel_cooked = true,
    fishmeat = true, fishmeat_cooked = true, fishmeat_small = true, fishmeat_small_cooked = true,
    barnacle = true, barnacle_cooked = true, trunk_summer = true, trunk_winter = true, trunk_cooked = true,
    plantmeat = true, plantmeat_cooked = true, humanmeat = true, humanmeat_cooked = true, humanmeat_dried = true,
}
local COMBAT_FX_HAZARDS = {
    bishop_targeting_fx = {tier = 0, r = 2.5, damaging = true, active = false},
    bishop_charge2_fx = {tier = 0, r = 2.5, damaging = true, light = true, active = true},
    ruinsnightmare_horn_attack = {tier = 0, r = 1.75, damaging = true, active = true},
    spider_web_spit = {tier = 0, r = 1.5, damaging = true, active = true},
    spider_web_spit_acidinfused = {tier = 0, r = 1.5, damaging = true, active = true},
    spitter_spit = {tier = 0, r = 1.5, damaging = true, active = true},
    spider_spitter_projectile = {tier = 0, r = 1.5, damaging = true, active = true},
    monkeyprojectile = {tier = 0, r = 2.0, damaging = true, active = true},
    warningshadow = {tier = 0, r = 2.0, damaging = true, active = false},
    cavein_debris = {tier = 0, r = 2.0, damaging = true, active = true},
    cavein_boulder = {tier = 0, r = 2.0, damaging = true, active = true},
    houndfire = {tier = 1, r = 3.0, damaging = true, light = true, active = true},
    fire = {tier = 1, r = 3.0, damaging = true, light = true, active = true},
}
local COMBAT_FISSURES = {fissure = true, fissure_lower = true, nightmarefissure = true, nightmarelight = true}
local COMBAT_WEB_ZONES = {spiderden = 5.0, spiderden_2 = 9.0, spiderden_3 = 9.0, spiderhole = 5.0, dropperweb = 2.5}
local COMBAT_AMBIENT_LIGHTS = {
    campfire = true, firepit = true, pigtorch = true,
    flower_cave = true, flower_cave_double = true, flower_cave_triple = true,
    mushtree_tall = true, mushtree_medium = true, mushtree_small = true,
    wormlight_plant = true, cavelight = true, cavelight_small = true, cavelight_tiny = true,
    lava_pond = true,
}
local COMBAT_GEAR_PREFABS = {
    footballhat = true, ruinshat = true, slurtlehat = true, wathgrithrhat = true, beehat = true,
    dreadstonehat = true, voidclothhat = true, lunarplanthat = true, hivehat = true,
    eyemaskhat = true, cookiecutterhat = true, wathgrithr_improvedhat = true, skeletonhat = true,
    eyebrellahat = true, raincoat = true, yellowamulet = true,
    armorwood = true, armorgrass = true, armormarble = true, armorruins = true, armorsnurtleshell = true,
    armordreadstone = true, armor_voidcloth = true, armor_lunarplant = true,
    armordragonfly = true, armor_bramble = true, armorskeleton = true, armor_sanity = true,
    backpack = true, piggyback = true, krampus_sack = true, icepack = true, seedpouch = true, spicepack = true,
    nightsword = true, ruins_bat = true, hambat = true, tentaclespike = true, batbat = true,
    glasscutter = true, sword_lunarplant = true, spear_wathgrithr_lightning = true,
    spear_wathgrithr_lightning_charged = true, trident = true, whip = true,
    shieldofterror = true, pocketwatch_weapon = true,
    spear = true, axe = true, goldenaxe = true, pickaxe = true, goldenpickaxe = true,
    hammer = true, shovel = true, goldenshovel = true, cane = true, orangestaff = true, panflute = true,
}
local COMBAT_WEAPON_STATS = {
    pocketwatch_weapon = {dmg = 81.6, hits_max = 200, range = 4.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    nightsword = {dmg = 68.0, hits_max = 100, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 20.0},
    glasscutter = {dmg = 68.0, hits_max = 75, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    sword_lunarplant = {dmg = 68.0, hits_max = 200, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    ruins_bat = {dmg = 59.5, hits_max = 200, range = 2.0, speed_mult = 1.10, ignites = false, san_drain = 0},
    spear_wathgrithr_lightning_charged = {dmg = 59.5, hits_max = 200, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    hambat = {dmg = 59.5, min_dmg = 29.75, perishable_dmg = true, hits_max = 999, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    tentaclespike = {dmg = 51.0, hits_max = 100, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    spear_wathgrithr_lightning = {dmg = 51.0, hits_max = 150, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    trident = {dmg = 51.0, hits_max = 150, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    shieldofterror = {dmg = 51.0, hits_max = 200, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    multitool_axe_pickaxe = {dmg = 42.5, hits_max = 400, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    batbat = {dmg = 42.5, hits_max = 75, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    spear = {dmg = 34.0, hits_max = 150, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    moonglassaxe = {dmg = 34.0, hits_max = 100, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    whip = {dmg = 27.2, hits_max = 175, range = 4.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    goldenaxe = {dmg = 27.2, hits_max = 400, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    axe = {dmg = 27.2, hits_max = 100, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    goldenpickaxe = {dmg = 27.2, hits_max = 132, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    pickaxe = {dmg = 27.2, hits_max = 33, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    hammer = {dmg = 17.0, hits_max = 75, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    goldenshovel = {dmg = 17.0, hits_max = 100, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    shovel = {dmg = 17.0, hits_max = 25, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0},
    cane = {dmg = 17.0, hits_max = 999, range = 2.0, speed_mult = 1.25, ignites = false, san_drain = 0, is_speed_tool = true},
    orangestaff = {dmg = 17.0, hits_max = 999, range = 2.0, speed_mult = 1.25, ignites = false, san_drain = 0, is_speed_tool = true},
    torch = {dmg = 17.0, hits_max = 999, range = 2.0, speed_mult = 1.0, ignites = true, san_drain = 0, is_light = true},
    lantern = {dmg = 10.0, hits_max = 999, range = 2.0, speed_mult = 1.0, ignites = false, san_drain = 0, is_light = true},
}
local COMBAT_ARMOR_STATS = {
    ruinshat = {slot = "head", absorb = 0.90, max_hp = 840, speed_mult = 1.0},
    dreadstonehat = {slot = "head", absorb = 0.90, max_hp = 840, speed_mult = 1.0},
    slurtlehat = {slot = "head", absorb = 0.90, max_hp = 525, speed_mult = 1.0},
    wathgrithr_improvedhat = {slot = "head", absorb = 0.85, max_hp = 787.5, speed_mult = 1.0},
    footballhat = {slot = "head", absorb = 0.80, max_hp = 315, speed_mult = 1.0},
    wathgrithrhat = {slot = "head", absorb = 0.80, max_hp = 525, speed_mult = 1.0},
    beehat = {slot = "head", absorb = 0.80, max_hp = 1050, speed_mult = 1.0},
    voidclothhat = {slot = "head", absorb = 0.80, max_hp = 830, speed_mult = 1.0},
    lunarplanthat = {slot = "head", absorb = 0.80, max_hp = 830, speed_mult = 1.0},
    eyemaskhat = {slot = "head", absorb = 0.80, max_hp = 315, speed_mult = 1.0},
    hivehat = {slot = "head", absorb = 0.70, max_hp = 945, speed_mult = 1.0},
    cookiecutterhat = {slot = "head", absorb = 0.70, max_hp = 525, speed_mult = 1.0},
    skeletonhat = {slot = "head", absorb = 0.70, max_hp = 945, speed_mult = 1.0},
    armorskeleton = {slot = "body", absorb = 1.00, max_hp = 945, speed_mult = 1.0},
    armormarble = {slot = "body", absorb = 0.95, max_hp = 735, speed_mult = 0.70},
    armor_sanity = {slot = "body", absorb = 0.95, max_hp = 525, speed_mult = 1.0},
    armorruins = {slot = "body", absorb = 0.90, max_hp = 1260, speed_mult = 1.0},
    armordreadstone = {slot = "body", absorb = 0.90, max_hp = 840, speed_mult = 1.0},
    armorwood = {slot = "body", absorb = 0.80, max_hp = 315, speed_mult = 1.0},
    armor_voidcloth = {slot = "body", absorb = 0.80, max_hp = 830, speed_mult = 1.0},
    armor_lunarplant = {slot = "body", absorb = 0.80, max_hp = 830, speed_mult = 1.0},
    armor_bramble = {slot = "body", absorb = 0.80, max_hp = 525, speed_mult = 1.0},
    armordragonfly = {slot = "body", absorb = 0.70, max_hp = 945, speed_mult = 1.0},
    armorgrass = {slot = "body", absorb = 0.60, max_hp = 157.5, speed_mult = 1.0},
    armorsnurtleshell = {slot = "body", absorb = 0.60, max_hp = 735, speed_mult = 1.0},
}
local COMBAT_SUPPLY_PREFABS = {
    twigs = true, cutgrass = true, flint = true, log = true, rocks = true, nitre = true, goldnugget = true,
    silk = true, spidergland = true, monstermeat = true, smallmeat = true, meat = true, pigskin = true,
    gears = true, nightmarefuel = true, houndstooth = true, stinger = true, honey = true,
    beefalowool = true, horn = true, batwing = true, froglegs = true, slurtleslime = true, snurtleshell = true,
    redgem = true, bluegem = true, purplegem = true, yellowgem = true, orangegem = true, greengem = true,
    boards = true, cutstone = true, rope = true, lightbulb = true, wormlight_lesser = true, wormlight = true,
    carrot = true, berries = true, berries_juicy = true, blue_cap = true, green_cap = true, petals = true,
    charcoal = true, marble = true, livinglog = true, transistor = true,
}
local COMBAT_PERMANENT_BARRIERS = {
    pillar_ruins = true, pillar_cave = true, pillar_cave_rock = true, pillar_cave_flintless = true,
    pillar_atrium = true, tentacle_pillar = true, tentacle_pillar_hole = true,
    pigking = true, ancient_altar = true, ancient_altar_broken = true, sacred_chest = true,
}
local COMBAT_WATER_PONDS = {
    pond = true, pond_mos = true, pond_cave = true, lava_pond = true, oasislake = true,
    grotto_pool_big = true, grotto_pool_small = true,
}
local COMBAT_AGGRESSIVE_PREFABS = {
    spider = true, spider_warrior = true, spider_hider = true, spider_spitter = true, spider_dropper = true,
    tallbird = true, hound = true, firehound = true, icehound = true,
    merm = true, mermguard = true, killerbee = true, worm = true, bat = true, slurper = true,
    knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
    crawlingnightmare = true, nightmarebeak = true, ruinsnightmare = true,
}
local COMBAT_NEUTRAL_FORCE = {
    beefalo = true, bunnyman = true, butterfly = true, mole = true, frog = true,
    snurtle = true, slurtle = true, catcoon = true, bee = true, lightninggoat = true, otter = true,
}
local COMBAT_WEAPON_RESTORE = {
    pocketwatch_weapon = true, nightsword = true, glasscutter = true, sword_lunarplant = true,
    ruins_bat = true, spear_wathgrithr_lightning_charged = true, hambat = true,
    tentaclespike = true, spear_wathgrithr_lightning = true, trident = true, shieldofterror = true,
    batbat = true, spear = true, whip = true, axe = true, goldenaxe = true, moonglassaxe = true,
    multitool_axe_pickaxe = true, pickaxe = true, goldenpickaxe = true,
    hammer = true, shovel = true, goldenshovel = true, cane = true, orangestaff = true, lantern = true,
}
local COMBAT_BACKPACK_PREFABS = {
    backpack = true, piggyback = true, krampus_sack = true, icepack = true, seedpouch = true, spicepack = true,
}
local COMBAT_MOB_EDIBLE_EXTRA = {
    carrot = true, cave_banana = true, honey = true, berries = true, berries_juicy = true,
    red_cap = true, green_cap = true, blue_cap = true, trailmix = true,
}

function M.bind(ctx)
    local G = ctx.G
    local pcall, error, type, tostring, tonumber = G.pcall, G.error, G.type, G.tostring, G.tonumber
    local pairs, ipairs, math, table, json = G.pairs, G.ipairs, G.math, G.table, G.json
    local modimport = ctx.modimport
    local session = ctx.session
    local now = ctx.now
    local lifecycle = ctx.lifecycle
    local world_state = ctx.world_state
    local inventory = ctx.inventory
    local report_error = ctx.report_error
    local finish = ctx.finish
    local stop_player = ctx.stop_player
    local sync_combat_loop = ctx.sync_combat_loop
    local is_mcp = ctx.is_mcp_bridge == true
    local demo_rec = ctx.demo_rec
    local rl_policy = ctx.rl_policy
    local combat_rl = ctx.combat_rl
    local cm = ctx.cm
    local control_mod = ctx.control_mod
    local catalog = ctx.catalog
    local ruins = ctx.ruins
    local ag = ctx.ag_helpers

    local r2 = ag.r2
    local detect_anim = ag.detect_anim
    local install_rpc_hook = ag.install_rpc_hook
    local is_closer_ent = ag.is_closer_ent
    local read_light_radius = ag.read_light_radius
    local lantern_light_radius = ag.lantern_light_radius
    local rl_find_inv_item = ag.find_inv_item
    local rl_find_nearest = ag.find_nearest
    local combat_rl_species = catalog.combat_rl_species
    local is_sanity_shadow = catalog.is_sanity_shadow
    local function is_ruins_shadow(pr)
        return pr == "crawlingnightmare" or pr == "nightmarebeak" or pr == "ruinsnightmare"
    end
    local function is_shadow_prefab(pr)
        return is_sanity_shadow(pr) or is_ruins_shadow(pr)
    end
    local function is_hostile_shadow(ent, player)
        if not ent or not ent.prefab then return false end
        if is_sanity_shadow(ent.prefab) then
            return (ent.HostileToPlayerTest and ent:HostileToPlayerTest(player) == true) == true
        end
        if is_ruins_shadow(ent.prefab) then
            return ent:HasTag("hostile") == true
        end
        return false
    end

    local function r3(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return nil end
        return math.floor(v * 1000 + 0.5) / 1000
    end

    local function detect_player_glow_rem(player, px, pz, nearby_ents)
        local best_rem = 0.0
        local function check_ent(e)
            if not (e and e:IsValid() and e.prefab) then return end
            local info = COMBAT_WORMLIGHT_FX[e.prefab]
            if not info then return end
            local par = e.entity and e.entity.GetParent and e.entity:GetParent() or nil
            if par ~= nil and par ~= player then return end
            if par == nil and e.Transform then
                local ex, _, ez = e.Transform:GetWorldPosition()
                if ((ex - px)^2 + (ez - pz)^2) > 4.0 then return end
            end
            local lr = read_light_radius(e.Light)
            if lr > 0.05 then
                local rem = info.dur * math.min(1.0, lr / info.max_r)
                if rem > best_rem then best_rem = rem end
            end
        end
        if player.wormlight then check_ent(player.wormlight) end
        if player.children then for ch in pairs(player.children) do check_ent(ch) end end
        if nearby_ents then for _, e in ipairs(nearby_ents) do check_ent(e) end end
        return best_rem
    end

    local function combat_weapon_eval(prefab, pct)
        local st = prefab and COMBAT_WEAPON_STATS[prefab] or nil
        if not st then return 10.0, 50, nil end
        local p = math.max(0, math.min(1, tonumber(pct) or 1.0))
        if st.perishable_dmg then
            return st.min_dmg + (st.dmg - st.min_dmg) * p, 50, st
        end
        local hits = (st.hits_max >= 999) and 50 or math.max(0, math.floor(p * st.hits_max + 0.5))
        return st.dmg, hits, st
    end

    local function frame_has_good_weapon_for_craft_guard(frame)
        local p = frame and frame.p
        if not p then return false end
        local inv = p.inv
        if inv and inv.has_fresh_weapon ~= nil then
            return inv.has_fresh_weapon == true
        end
        if p.hands and p.hands_role == 1 then
            local hst = COMBAT_WEAPON_STATS[p.hands]
            if hst and ruins.is_weapon_good_for_craft_guard(
                p.hands, p.hands_pct, p.eq_dmg, p.eq_hits_rem, hst.is_light, hst.is_speed_tool
            ) then
                return true
            end
        end
        for _, it in ipairs((inv and inv.items) or {}) do
            local wst = it and it.prefab and COMBAT_WEAPON_STATS[it.prefab] or nil
            if wst then
                local wd, wh = combat_weapon_eval(it.prefab, it.pct)
                if ruins.is_weapon_good_for_craft_guard(it.prefab, it.pct, wd, wh, wst.is_light, wst.is_speed_tool) then
                    return true
                end
            end
        end
        return false
    end

    local function crl_mob_stance(id_str, prefab)
        local mp = combat_rl.mob_policy
        if type(mp) ~= "table" then return nil end
        local t_ov = type(mp.targets) == "table" and mp.targets[id_str] or nil
        if t_ov == "ignore" or t_ov == "safe" or t_ov == "hostile" then return t_ov end
        local p_ov = type(mp.prefabs) == "table" and mp.prefabs[prefab] or nil
        if p_ov == "ignore" or p_ov == "safe" or p_ov == "hostile" then return p_ov end
        return nil
    end

    local function crl_set_loot_cfg(cfg)
        if type(cfg) ~= "table" then return end
        if cfg.loot_mode == "none" or cfg.loot_mode == "urgent_only" or cfg.loot_mode == "wanted" or cfg.loot_mode == "all_drops" then
            combat_rl.loot_mode = cfg.loot_mode
        end
        if type(cfg.want_loot_urgent) == "table" then
            local arr, set = {}, {}
            for _, pr in ipairs(cfg.want_loot_urgent) do
                if type(pr) == "string" and #pr > 0 and not set[pr] then
                    arr[#arr + 1] = pr; set[pr] = true
                end
            end
            combat_rl.want_loot_urgent, combat_rl.want_loot_urgent_set = arr, set
        end
        if type(cfg.want_loot_optional) == "table" then
            local arr, set = {}, {}
            for _, pr in ipairs(cfg.want_loot_optional) do
                if type(pr) == "string" and #pr > 0 and not set[pr] then
                    arr[#arr + 1] = pr; set[pr] = true
                end
            end
            combat_rl.want_loot_optional, combat_rl.want_loot_optional_set = arr, set
        end
        if cfg.max_hits_abort ~= nil then
            local m = tonumber(cfg.max_hits_abort)
            combat_rl.max_hits_abort = (m and m >= 1) and math.floor(m) or nil
        end
    end

    local function combat_item_pct(item)
        if not item or not item:IsValid() then return 1.0 end
        local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
        if not cl then return 1.0 end
        if cl.perish and cl.perish.value then
            local v = cl.perish:value()
            if v and v ~= 63 then return v / 62 end
        end
        if cl.percentused and cl.percentused.value then
            local v = cl.percentused:value()
            if v and v ~= 255 then return v / 100 end
        end
        return 1.0
    end

    local function combat_item_stack(item)
        local st = item and item.replica and item.replica.stackable
        return (st and st.StackSize and st:StackSize()) or 1
    end

    local function combat_find_inv_best(player, prefabs_rank, allow_equipped, need_pct_min)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_rank, best_pct = nil, -1, -1
        local min_p = need_pct_min or 0
        local function consider(item)
            if not item or not item:IsValid() then return end
            local rk = prefabs_rank[item.prefab]
            if not rk then return end
            local pct = combat_item_pct(item)
            if min_p > 0 and pct < min_p then return end
            if rk > best_rank or (rk == best_rank and pct > best_pct) then
                best, best_rank, best_pct = item, rk, pct
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        if allow_equipped and inv.GetEquips then for _, it in pairs(inv:GetEquips() or {}) do consider(it) end end
        return best
    end

    local function combat_find_best_weapon(player)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil, 0, 0, 0 end
        local best, best_dmg, best_hits, best_pct = nil, -1, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local st = COMBAT_WEAPON_STATS[item.prefab]
            if not st or st.is_light or st.is_speed_tool then return end
            local pct = combat_item_pct(item)
            if not st.perishable_dmg and pct <= 0.001 then return end
            local dmg, hits = combat_weapon_eval(item.prefab, pct)
            if dmg > best_dmg + 1e-6 or (math.abs(dmg - best_dmg) <= 1e-6 and (hits > best_hits or (hits == best_hits and pct > best_pct))) then
                best, best_dmg, best_hits, best_pct = item, dmg, hits, pct
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best, best_dmg, best_hits, best_pct
    end

    local function combat_find_speed_item(player)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil, 1.0 end
        local best, best_mult, best_pct = nil, 1.0, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local st = COMBAT_WEAPON_STATS[item.prefab]
            if not st or (st.speed_mult or 1.0) <= 1.0 then return end
            local pct = combat_item_pct(item)
            if st.hits_max < 999 and pct <= 0.001 then return end
            if st.speed_mult > best_mult + 1e-6 or (math.abs(st.speed_mult - best_mult) <= 1e-6 and pct > best_pct) then
                best, best_mult, best_pct = item, st.speed_mult, pct
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best, best_mult
    end

    local function combat_find_best_armor(player, slot)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil, 0, 0 end
        local best, best_abs, best_pct = nil, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local as = COMBAT_ARMOR_STATS[item.prefab]
            if not as or as.slot ~= slot then return end
            local pct = combat_item_pct(item)
            if pct <= 0.001 then return end
            if as.absorb > best_abs + 1e-6 or (math.abs(as.absorb - best_abs) <= 1e-6 and pct > best_pct) then
                best, best_abs, best_pct = item, as.absorb, pct
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best, best_abs, best_pct
    end

    local function combat_is_inv_item(e)
        if not e then return false end
        if e.replica and e.replica.inventoryitem ~= nil then return true end
        return e.HasTag and (e:HasTag("_inventoryitem") or e:HasTag("inventoryitem")) == true or false
    end

    local function combat_is_meat_item(item)
        if not item or not item:IsValid() then return false end
        if item.prefab == "hambat" then return false end
        if item.HasTag and (item:HasTag("smallcreature") or item:HasTag("hidesmeats")) then return false end
        if COMBAT_MEAT_PREFABS[item.prefab] then return true end
        return item.HasTag and (item:HasTag("edible_MEAT") == true or item:HasTag("meat") == true) or false
    end

    local function combat_is_mob_edible(item)
        if not item or not item:IsValid() then return false end
        if COMBAT_MOB_EDIBLE_EXTRA[item.prefab] then return true end
        return combat_is_meat_item(item)
    end

    local function combat_can_craft_recipe(builder, name, counts, need_rope_total, other_prefab, other_need)
        if not G.AllRecipes or not G.AllRecipes[name] then return false end
        if other_prefab and (counts[other_prefab] or 0) < (other_need or 0) then return false end
        local rope_have = counts.rope or 0
        local grass_have = counts.cutgrass or 0
        if need_rope_total > 0 then
            local deficit = need_rope_total - rope_have
            if deficit > 0 then
                if grass_have < deficit * 3 then return false end
                if builder and builder.KnowsRecipe and not builder:KnowsRecipe("rope") then return false end
            end
        end
        if builder and builder.KnowsRecipe then return builder:KnowsRecipe(name) == true end
        return true
    end

    local function compute_rays16(player, px, pz, solid_obs, needs_light_flag, holding_lit_hand_light)
        local world = G.TheWorld
        local map = world and world.Map
        local can_map = map and map.IsPassableAtPoint
        local creep = world and world.GroundCreep
        local can_creep = creep and creep.OnCreep
        local road_mgr = G.RoadManager
        local can_road = road_mgr and road_mgr.IsOnRoad
        local can_light = G.TheSim and G.TheSim.GetLightAtPoint
        local on_web_now = can_creep and creep:OnCreep(px, 0, pz) == true or false
        local out = {}
        local pi8 = math.pi * 0.125
        for i = 0, 15 do
            local ang = i * pi8
            local ux, uz = math.cos(ang), math.sin(ang)
            local best = 20.0
            if can_map then
                for step = 1, 40 do
                    local d = step * 0.5
                    local passable = map:IsPassableAtPoint(px + ux * d, 0, pz + uz * d, false, true)
                    if not passable then
                        local lo, hi = d - 0.5, d
                        for _ = 1, 2 do
                            local mid = (lo + hi) * 0.5
                            if map:IsPassableAtPoint(px + ux * mid, 0, pz + uz * mid, false, true) then lo = mid else hi = mid end
                        end
                        best = lo
                        break
                    end
                end
            end
            for _, ob in ipairs(solid_obs) do
                local rx, rz, r = ob[1] - px, ob[2] - pz, ob[3]
                local proj = rx * ux + rz * uz
                if proj > 1e-6 and proj - r < best then
                    local perp2 = (rx * rx + rz * rz) - proj * proj
                    if perp2 < r * r then
                        local half = math.sqrt(r * r - perp2)
                        local hit = proj - half
                        if hit < 0 then hit = 0 end
                        if hit < best then best = hit end
                    end
                end
            end
            if best < 0 then best = 0 elseif best > 20 then best = 20 end
            local web_clr = 20.0
            if on_web_now then web_clr = 0.0
            elseif can_creep then
                local wmax = math.floor(best)
                for step = 1, wmax do
                    if creep:OnCreep(px + ux * step, 0, pz + uz * step) then web_clr = step; break end
                end
            end
            local light_cov = 1.0
            if needs_light_flag and not holding_lit_hand_light and can_light then
                local lmax = math.min(8.0, best)
                if lmax <= 0.1 then
                    light_cov = (G.TheSim:GetLightAtPoint(px, 0, pz) or 0) > 0 and 1.0 or 0.0
                else
                    local lit_n = 0
                    for k = 1, 8 do
                        local d = lmax * (k / 8.0)
                        if (G.TheSim:GetLightAtPoint(px + ux * d, 0, pz + uz * d) or 0) > 0 then lit_n = lit_n + 1 end
                    end
                    light_cov = lit_n / 8.0
                end
            end
            local road_ahead = 0
            if can_road and best >= 1.0 then
                local rmax = math.min(6, math.floor(best))
                for step = 1, rmax do
                    if road_mgr:IsOnRoad(px + ux * step, 0, pz + uz * step) then road_ahead = 1; break end
                end
            end
            out[i + 1] = {r3(best / 20.0), r3(web_clr / 20.0), r3(light_cov), road_ahead}
        end
        return out
    end

    local function update_ent_vel(cache, key, x, z, t)
        local prev = cache[key]
        local vx, vz = 0, 0
        if prev and prev.t and t > prev.t then
            local dt = t - prev.t
            if dt >= 0.02 and dt <= 1.0 then
                vx = (x - prev.x) / dt
                vz = (z - prev.z) / dt
            end
        end
        cache[key] = {x = x, z = z, t = t, vx = vx, vz = vz}
        return vx, vz
    end

    local function build_combat_frame(lc, rpcs, frame_seq)
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return nil end
        local t = now()
        local px, _, pz = player.Transform:GetWorldPosition()
        local pvx, pvz = update_ent_vel(combat_rl.player_vel, "self", px, pz, t)

        local inv = player.replica and player.replica.inventory
        local inv_ok, inv_data = pcall(inventory)
        inv_data = (inv_ok and type(inv_data) == "table") and inv_data or {}
        local counts = inv_data.counts or {}
        local eq_tbl = inv_data.equipped or {}
        local hands = eq_tbl[G.EQUIPSLOTS.HANDS]
        local head = eq_tbl[G.EQUIPSLOTS.HEAD]
        local body = eq_tbl[G.EQUIPSLOTS.BODY]
        local hands_ent = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local head_ent = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local body_ent = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.BODY)

        local pf_min_pct = ruins.panflute_min_pct(combat_rl)
        local iv = {
            hambat_pct = nil, hambat_cnt = 0,
            spear_pct = nil, spear_cnt = 0,
            axe_cnt = 0, best_axe = nil,
            pickaxe_cnt = 0, best_pickaxe = nil,
            hammer_cnt = 0,
            spare_hats = 0, hat_cnt = 0,
            spare_armorwood = 0, armorwood_cnt = 0,
            lantern_pct = nil, carried_lantern_id = nil, has_lantern_carried = false,
            torch_cnt = 0, usable_torch_cnt = 0, glow_cnt = 0, bulb_cnt = 0,
            quick_heal_cnt = 0, meat_heal_cnt = 0, panflute_uses = 0,
            carrying_meat = false, has_fresh_weapon = false,
            best_inv_dmg = 0, best_inv_hits = 0, backup_melee_cnt = 0,
            has_speed_item = false, speed_item_bonus = 0,
            spare_head_cnt = 0, best_spare_head_abs = 0, best_spare_head_pct = 0,
            spare_body_cnt = 0, best_spare_body_abs = 0, best_spare_body_pct = 0,
            stackable_room = {},
            items = {},
        }

        local function scan_item(item, is_equipped)
            if not item or not item:IsValid() then return end
            local pr = item.prefab
            local pct = combat_item_pct(item)
            local st = combat_item_stack(item)
            if combat_is_meat_item(item) then iv.carrying_meat = true end
            local stk = item.replica and item.replica.stackable
            if not is_equipped and stk then
                if stk.IsFull then
                    if not stk:IsFull() then iv.stackable_room[pr] = true end
                elseif stk.MaxSize then
                    local mx = stk:MaxSize() or 1
                    if st < mx then iv.stackable_room[pr] = true end
                end
            end
            local wst = COMBAT_WEAPON_STATS[pr]
            local ast = COMBAT_ARMOR_STATS[pr]
            if not is_equipped and (wst or ast or pr == "lantern" or pr == "torch" or pr == "panflute" or COMBAT_QUICK_HEALS[pr] or COMBAT_MEAT_HEALS[pr] or COMBAT_GLOW_FOODS[pr]) then
                if #iv.items < 48 then
                    iv.items[#iv.items + 1] = {prefab = pr, pct = r2(pct), count = st}
                end
            end
            if wst then
                local dmg, hits = combat_weapon_eval(pr, pct)
                if ruins.is_weapon_good_for_craft_guard(pr, pct, dmg, hits, wst.is_light, wst.is_speed_tool) then
                    iv.has_fresh_weapon = true
                end
                if not is_equipped then
                    if (wst.speed_mult or 1.0) > 1.0 and (wst.hits_max >= 999 or pct > 0.001) then
                        iv.has_speed_item = true
                        local bonus = wst.speed_mult - 1.0
                        if bonus > iv.speed_item_bonus then iv.speed_item_bonus = bonus end
                    end
                    if not wst.is_light and not wst.is_speed_tool and (wst.perishable_dmg or pct > 0.001) then
                        iv.backup_melee_cnt = iv.backup_melee_cnt + st
                        if dmg > iv.best_inv_dmg + 1e-6 or (math.abs(dmg - iv.best_inv_dmg) <= 1e-6 and hits > iv.best_inv_hits) then
                            iv.best_inv_dmg, iv.best_inv_hits = dmg, hits
                        end
                    end
                elseif (wst.speed_mult or 1.0) > 1.0 then
                    iv.has_speed_item = true
                    local bonus = wst.speed_mult - 1.0
                    if bonus > iv.speed_item_bonus then iv.speed_item_bonus = bonus end
                end
            end
            if ast and not is_equipped and pct > 0.001 then
                if ast.slot == "head" then
                    iv.spare_head_cnt = iv.spare_head_cnt + st
                    if ast.absorb > iv.best_spare_head_abs + 1e-6 or (math.abs(ast.absorb - iv.best_spare_head_abs) <= 1e-6 and pct > iv.best_spare_head_pct) then
                        iv.best_spare_head_abs, iv.best_spare_head_pct = ast.absorb, pct
                    end
                elseif ast.slot == "body" then
                    iv.spare_body_cnt = iv.spare_body_cnt + st
                    if ast.absorb > iv.best_spare_body_abs + 1e-6 or (math.abs(ast.absorb - iv.best_spare_body_abs) <= 1e-6 and pct > iv.best_spare_body_pct) then
                        iv.best_spare_body_abs, iv.best_spare_body_pct = ast.absorb, pct
                    end
                end
            end
            if pr == "hambat" then
                iv.hambat_cnt = iv.hambat_cnt + st
                if not iv.hambat_pct or pct > iv.hambat_pct then iv.hambat_pct = pct end
            elseif pr == "spear" then
                iv.spear_cnt = iv.spear_cnt + st
                if not iv.spear_pct or pct > iv.spear_pct then iv.spear_pct = pct end
            elseif pr == "goldenaxe" or pr == "axe" then
                iv.axe_cnt = iv.axe_cnt + st
                if pr == "goldenaxe" or not iv.best_axe then iv.best_axe = pr end
            elseif pr == "goldenpickaxe" or pr == "pickaxe" then
                iv.pickaxe_cnt = iv.pickaxe_cnt + st
                if pr == "goldenpickaxe" or not iv.best_pickaxe then iv.best_pickaxe = pr end
            elseif pr == "hammer" then
                iv.hammer_cnt = iv.hammer_cnt + st
            elseif pr == "footballhat" then
                iv.hat_cnt = iv.hat_cnt + st
                if not is_equipped and pct > 0 then iv.spare_hats = iv.spare_hats + st end
            elseif pr == "armorwood" then
                iv.armorwood_cnt = iv.armorwood_cnt + st
                if not is_equipped and pct > 0 then iv.spare_armorwood = iv.spare_armorwood + st end
            elseif pr == "lantern" then
                iv.has_lantern_carried = true
                if not iv.lantern_pct or pct > iv.lantern_pct then
                    iv.lantern_pct = pct
                    iv.carried_lantern_id = tostring(item.GUID)
                end
            elseif pr == "torch" then
                if pct > 0 then iv.torch_cnt = iv.torch_cnt + st end
                if pct >= 0.15 then iv.usable_torch_cnt = iv.usable_torch_cnt + st end
            elseif COMBAT_GLOW_FOODS[pr] then
                if pct >= 0.20 then iv.glow_cnt = iv.glow_cnt + st end
            elseif pr == "lightbulb" then
                iv.bulb_cnt = iv.bulb_cnt + st
            elseif COMBAT_QUICK_HEALS[pr] then
                if pct >= 0.20 then iv.quick_heal_cnt = iv.quick_heal_cnt + st end
            elseif COMBAT_MEAT_HEALS[pr] then
                if pct >= 0.20 then iv.meat_heal_cnt = iv.meat_heal_cnt + st end
            elseif pr == "panflute" then
                if pct >= pf_min_pct then
                    iv.panflute_uses = iv.panflute_uses + math.floor(pct * 10 + 0.5)
                end
            end
        end

        local main_used, ov_free = 0, 0
        if inv then
            if inv.GetItems then
                for _, it in pairs(inv:GetItems() or {}) do
                    if it and it:IsValid() then main_used = main_used + 1 end
                    scan_item(it, false)
                end
            end
            local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
            if ov and ov.GetItems then
                local ov_used = 0
                local ov_hides = ov.inst and ov.inst.HasTag and ov.inst:HasTag("hidesmeats") == true
                for _, it in pairs(ov:GetItems() or {}) do
                    if it and it:IsValid() then ov_used = ov_used + 1 end
                    local prev_meat = iv.carrying_meat
                    scan_item(it, false)
                    if ov_hides then iv.carrying_meat = prev_meat end
                end
                local ov_slots = (ov.GetNumSlots and ov:GetNumSlots()) or 0
                if ov_slots > 0 then
                    ov_free = math.max(0, ov_slots - ov_used)
                    if ov.IsFull and ov:IsFull() then ov_free = 0 end
                end
            end
            if inv.GetEquips then
                for _, it in pairs(inv:GetEquips() or {}) do scan_item(it, true) end
            end
            local active_cur = inv.GetActiveItem and inv:GetActiveItem()
            if active_cur and active_cur:IsValid() and combat_is_meat_item(active_cur) then
                iv.carrying_meat = true
            end
        end
        if not inv or not inv.GetItems then
            for _, item in ipairs(inv_data.items or {}) do
                local pr = item.prefab
                local st = item.count or 1
                local pct = item.perish_percent or item.percent or 1.0
                if COMBAT_MEAT_PREFABS[pr] then iv.carrying_meat = true end
                local wst = COMBAT_WEAPON_STATS[pr]
                local ast = COMBAT_ARMOR_STATS[pr]
                if wst then
                    local dmg, hits = combat_weapon_eval(pr, pct)
                    if ruins.is_weapon_good_for_craft_guard(pr, pct, dmg, hits, wst.is_light, wst.is_speed_tool) then
                        iv.has_fresh_weapon = true
                    end
                    if (wst.speed_mult or 1.0) > 1.0 then
                        iv.has_speed_item = true
                        iv.speed_item_bonus = math.max(iv.speed_item_bonus, wst.speed_mult - 1.0)
                    end
                    if not wst.is_light and not wst.is_speed_tool and (wst.perishable_dmg or pct > 0.001) then
                        iv.backup_melee_cnt = iv.backup_melee_cnt + st
                        if dmg > iv.best_inv_dmg + 1e-6 or (math.abs(dmg - iv.best_inv_dmg) <= 1e-6 and hits > iv.best_inv_hits) then
                            iv.best_inv_dmg, iv.best_inv_hits = dmg, hits
                        end
                    end
                elseif ast and pct > 0.001 then
                    if ast.slot == "head" then
                        iv.spare_head_cnt = iv.spare_head_cnt + st
                        iv.best_spare_head_abs = math.max(iv.best_spare_head_abs, ast.absorb)
                    elseif ast.slot == "body" then
                        iv.spare_body_cnt = iv.spare_body_cnt + st
                        iv.best_spare_body_abs = math.max(iv.best_spare_body_abs, ast.absorb)
                    end
                end
                if pr == "hambat" then iv.hambat_cnt = iv.hambat_cnt + st; iv.hambat_pct = math.max(iv.hambat_pct or 0, pct)
                elseif pr == "spear" then iv.spear_cnt = iv.spear_cnt + st; iv.spear_pct = math.max(iv.spear_pct or 0, pct)
                elseif pr == "goldenaxe" or pr == "axe" then iv.axe_cnt = iv.axe_cnt + st; if pr == "goldenaxe" or not iv.best_axe then iv.best_axe = pr end
                elseif pr == "goldenpickaxe" or pr == "pickaxe" then iv.pickaxe_cnt = iv.pickaxe_cnt + st; if pr == "goldenpickaxe" or not iv.best_pickaxe then iv.best_pickaxe = pr end
                elseif pr == "footballhat" then iv.hat_cnt = iv.hat_cnt + st; iv.spare_hats = iv.spare_hats + st
                elseif pr == "armorwood" then iv.armorwood_cnt = iv.armorwood_cnt + st; iv.spare_armorwood = iv.spare_armorwood + st
                elseif pr == "lantern" then iv.has_lantern_carried = true; iv.lantern_pct = math.max(iv.lantern_pct or 0, pct); iv.carried_lantern_id = item.item_id
                elseif pr == "torch" then
                    if pct > 0 then iv.torch_cnt = iv.torch_cnt + st end
                    if pct >= 0.15 then iv.usable_torch_cnt = iv.usable_torch_cnt + st end
                elseif COMBAT_GLOW_FOODS[pr] and pct >= 0.20 then iv.glow_cnt = iv.glow_cnt + st
                elseif pr == "lightbulb" then iv.bulb_cnt = iv.bulb_cnt + st
                elseif COMBAT_QUICK_HEALS[pr] and pct >= 0.20 then iv.quick_heal_cnt = iv.quick_heal_cnt + st
                elseif COMBAT_MEAT_HEALS[pr] and pct >= 0.20 then iv.meat_heal_cnt = iv.meat_heal_cnt + st
                elseif pr == "panflute" and pct >= pf_min_pct then iv.panflute_uses = iv.panflute_uses + math.floor(pct * 10 + 0.5) end
            end
        end

        local num_slots = (inv and inv.GetNumSlots and inv:GetNumSlots()) or 15
        local main_free = math.max(0, num_slots - main_used)
        if inv and inv.IsFull and inv:IsFull() then main_free = 0 end
        local free_slots = main_free + ov_free

        local builder = player.replica and player.replica.builder
        local cr = {}
        cr.torch = combat_can_craft_recipe(builder, "torch", counts, 0, "twigs", 2) and (counts.cutgrass or 0) >= 2
        cr.hat = combat_can_craft_recipe(builder, "footballhat", counts, 1, "pigskin", 1)
        cr.armorwood = combat_can_craft_recipe(builder, "armorwood", counts, 2, "log", 8)
        cr.armorgrass = combat_can_craft_recipe(builder, "armorgrass", counts, 0, "cutgrass", 10) and (counts.twigs or 0) >= 2
        cr.head_armor = cr.hat
        cr.body_armor = cr.armorwood or cr.armorgrass
        cr.hambat = combat_can_craft_recipe(builder, "hambat", counts, 0, "pigskin", 1) and (counts.twigs or 0) >= 2 and (counts.meat or 0) >= 2
        cr.spear = combat_can_craft_recipe(builder, "spear", counts, 1, "twigs", 2) and (counts.flint or 0) >= 1
        cr.axe = combat_can_craft_recipe(builder, "axe", counts, 0, "twigs", 1) and (counts.flint or 0) >= 1
        cr.pickaxe = combat_can_craft_recipe(builder, "pickaxe", counts, 0, "twigs", 2) and (counts.flint or 0) >= 2
        cr.weapon = cr.hambat or cr.spear or cr.axe or cr.pickaxe
        cr.best_weapon_dmg = cr.hambat and 59.5 or (cr.spear and 34.0 or ((cr.axe or cr.pickaxe) and 27.2 or 0.0))
        local skills = player.components and player.components.skilltreeupdater
        local has_torch_toss = skills and skills.IsActivated and skills:IsActivated("wilson_torch_7") == true or false

        local health_rep = player.replica and player.replica.health
        local hunger_rep = player.replica and player.replica.hunger
        local sanity_rep = player.replica and player.replica.sanity
        local moisture_rep = player.replica and player.replica.moisture
        local hp_cur = health_rep and health_rep.GetCurrent and health_rep:GetCurrent() or nil
        local hp_max = (health_rep and health_rep.Max and health_rep:Max()) or 150
        local hun_cur = hunger_rep and hunger_rep.GetCurrent and hunger_rep:GetCurrent() or nil
        local san_cur = sanity_rep and sanity_rep.GetCurrent and sanity_rep:GetCurrent() or nil
        local san_pct = sanity_rep and sanity_rep.GetPercent and sanity_rep:GetPercent() or (san_cur and (san_cur / 200) or nil)
        local wet_pct = 0
        if player.GetMoisture and player.GetMaxMoisture then
            local mx = player:GetMaxMoisture() or 100
            wet_pct = mx > 0 and ((player:GetMoisture() or 0) / mx) or 0
        elseif moisture_rep then
            if moisture_rep.GetMoisturePercent then wet_pct = moisture_rep:GetMoisturePercent() or 0
            elseif moisture_rep.GetMoisture and moisture_rep.GetMaxMoisture then
                local mx = moisture_rep:GetMaxMoisture() or 100
                wet_pct = mx > 0 and ((moisture_rep:GetMoisture() or 0) / mx) or 0
            end
        end
        if wet_pct < 0 then wet_pct = 0 elseif wet_pct > 1 then wet_pct = 1 end

        local hit_this_frame = false
        if hp_cur ~= nil then
            if combat_rl.health_before == nil then combat_rl.health_before = hp_cur end
            if combat_rl.last_hp ~= nil and hp_cur < combat_rl.last_hp - 1e-4 then
                combat_rl.damage_taken = (combat_rl.damage_taken or 0) + (combat_rl.last_hp - hp_cur)
                hit_this_frame = true
            end
            combat_rl.last_hp = hp_cur
        end

        local panim, pframe = detect_anim(player, COMBAT_PLAYER_ANIMS)
        local ctrl = player.components and player.components.playercontroller
        local crafting_now = (panim == "build_pre" or panim == "build_loop")
        local ctrl_busy = (ctrl and ctrl.IsBusy and ctrl:IsBusy() == true) or false
        local is_busy = ctrl_busy or crafting_now
        local is_moving = player:HasTag("moving") == true
        local is_attacking = player:HasTag("attack") == true
        local is_electrocuted = (panim == "shock" or panim == "shock_pst" or panim == "electrocute" or player:HasTag("electrocute") == true)
        local is_frozen = (player:HasTag("frozen") == true or panim == "frozen" or panim == "frozen_loop_pst")
        local is_in_light = (not player.IsInLight) or player:IsInLight() == true
        local lval = player.LightWatcher and player.LightWatcher.GetLightValue and player.LightWatcher:GetLightValue() or (is_in_light and 1.0 or 0.0)
        local is_fire_dmg = (health_rep and health_rep.IsTakingFireDamage and health_rep:IsTakingFireDamage() == true) or false
        local world = G.TheWorld
        local creep = world and world.GroundCreep
        local is_on_web = (creep and creep.OnCreep and creep:OnCreep(px, 0, pz) == true) or false
        local is_on_road = (G.RoadManager and G.RoadManager.IsOnRoad and G.RoadManager:IsOnRoad(px, 0, pz) == true) or false

        local hands_prefab = (hands and hands.prefab) or (hands_ent and hands_ent.prefab) or nil
        local hands_pct = (hands and (hands.perish_percent or hands.percent)) or (hands_ent and combat_item_pct(hands_ent)) or nil
        local head_prefab = (head and head.prefab) or (head_ent and head_ent.prefab) or nil
        local body_prefab = (body and body.prefab) or (body_ent and body_ent.prefab) or nil
        local head_slurper = (head_prefab == "slurper" or head_prefab == "bat_boss" or head_prefab == "bat_boss_shadow")
        local wearing_backpack = (body_prefab == "backpack" or body_prefab == "piggyback" or body_prefab == "krampus_sack" or body_prefab == "icepack" or body_prefab == "seedpouch" or body_prefab == "spicepack")
        local eqs = {}
        eqs.head_insulated = (not head_slurper) and (head_prefab == "eyebrellahat")
        eqs.body_insulated = (not wearing_backpack) and (body_prefab == "raincoat")
        eqs.wearing_yellowamulet = (not wearing_backpack) and (not eqs.body_insulated) and (body_prefab == "yellowamulet")
        eqs.is_insulated = (inv and inv.IsInsulated and inv:IsInsulated() == true)
            or (player.HasTag and player:HasTag("electricdamageimmune") == true)
            or eqs.head_insulated or eqs.body_insulated
        local head_pct = (head_slurper or eqs.head_insulated or not head_prefab) and 0
            or (head and head.percent) or (head_ent and combat_item_pct(head_ent)) or 0
        local body_pct = (wearing_backpack or eqs.wearing_yellowamulet or eqs.body_insulated or not body_prefab) and 0
            or (body and body.percent) or (body_ent and combat_item_pct(body_ent)) or 0
        if (combat_rl.last_head_pct ~= nil and head_prefab == combat_rl.last_head_prefab and head_pct < combat_rl.last_head_pct - 1e-4)
            or (combat_rl.last_body_pct ~= nil and body_prefab == combat_rl.last_body_prefab and body_pct < combat_rl.last_body_pct - 1e-4) then
            hit_this_frame = true
        end
        combat_rl.last_head_pct, combat_rl.last_head_prefab = head_pct, head_prefab
        combat_rl.last_body_pct, combat_rl.last_body_prefab = body_pct, body_prefab
        if hit_this_frame then combat_rl.hits_taken = (combat_rl.hits_taken or 0) + 1 end

        local h_dmg, h_hits, h_st = combat_weapon_eval(hands_prefab, hands_pct)
        if h_st and ruins.is_weapon_good_for_craft_guard(hands_prefab, hands_pct, h_dmg, h_hits, h_st.is_light, h_st.is_speed_tool) then
            iv.has_fresh_weapon = true
        end
        eqs.eq_dmg = h_dmg
        eqs.eq_uses_pct = hands_prefab and (hands_pct or 1.0) or 1.0
        eqs.eq_hits_rem = hands_prefab and h_hits or 50
        eqs.eq_range = (h_st and h_st.range) or 2.0
        eqs.eq_ignites = (h_st and h_st.ignites == true) or false
        eqs.eq_san_drain = (h_st and h_st.san_drain) or 0.0
        if not hands_prefab then eqs.hands_role = 0
        elseif h_st and h_st.is_light then eqs.hands_role = 2
        elseif h_st and h_st.is_speed_tool then eqs.hands_role = 3
        elseif h_st then eqs.hands_role = 1
        else eqs.hands_role = 0 end
        local h_arm = (not head_slurper and not eqs.head_insulated and head_prefab) and COMBAT_ARMOR_STATS[head_prefab] or nil
        local b_arm = (not wearing_backpack and not eqs.wearing_yellowamulet and not eqs.body_insulated and body_prefab) and COMBAT_ARMOR_STATS[body_prefab] or nil
        eqs.head_absorb = (h_arm and head_pct > 0) and h_arm.absorb or 0.0
        eqs.body_absorb = (b_arm and body_pct > 0) and b_arm.absorb or 0.0
        local spd = 1.0
        if h_st and h_st.speed_mult then spd = spd * h_st.speed_mult end
        if eqs.wearing_yellowamulet then spd = spd * 1.20
        elseif b_arm and b_arm.speed_mult then spd = spd * b_arm.speed_mult end
        if body_prefab == "piggyback" then spd = spd * 0.90 end
        if is_on_web then spd = spd * 0.60
        elseif is_on_road then spd = spd * 1.30 end
        eqs.move_speed_mult = r3(spd)

        if combat_rl.pending_craft then
            local pc = combat_rl.pending_craft
            local cur_c = counts[pc.recipe] or 0
            if cur_c > (pc.prev_count or 0) then
                combat_rl.crafts_performed[#combat_rl.crafts_performed + 1] = {
                    recipe = pc.recipe, step = combat_rl.step or pc.step or 0, t = r2(t - (combat_rl.started_at or t)),
                }
                combat_rl.pending_craft = nil
            elseif pc.deadline and t >= pc.deadline and not crafting_now then
                combat_rl.pending_craft = nil
            end
        end

        if (combat_rl.coldness or 0) > 0 and combat_rl.cold_next_decay and t >= combat_rl.cold_next_decay then
            local steps = math.floor((t - combat_rl.cold_next_decay) / 3.0) + 1
            combat_rl.coldness = math.max(0, (combat_rl.coldness or 0) - steps)
            if combat_rl.coldness > 0 then combat_rl.cold_next_decay = combat_rl.cold_next_decay + steps * 3.0
            else combat_rl.cold_next_decay = nil end
        end

        local combat_rep = player.replica and player.replica.combat
        local raw_mobs, raw_hazards, raw_loot, inv_item_cands, solid_obs = {}, {}, {}, {}, {}
        local vis_lan_ent, vis_lan_r, vis_lan_d2 = nil, nil, math.huge
        local any_lan_ent, any_lan_r, any_lan_d2 = nil, nil, math.huge
        local ground_torches, dropped_gear = {}, {}
        local seen_live_mobs, seen_loot_ids, cur_ground_ids = {}, {}, {}
        local nearby_ents = G.TheSim:FindEntities(px, 0, pz, 34)
        eqs.glow_rem = detect_player_glow_rem(player, px, pz, nearby_ents)

        combat_rl.recent_inv_losses = combat_rl.recent_inv_losses or {}
        combat_rl.frog_stolen_ids = combat_rl.frog_stolen_ids or {}
        if combat_rl.prev_inv_counts then
            for pr, prev_c in pairs(combat_rl.prev_inv_counts) do
                if (counts[pr] or 0) < prev_c then combat_rl.recent_inv_losses[pr] = t end
            end
        end
        for pr, lt in pairs(combat_rl.recent_inv_losses) do
            if (t - lt) > 2.0 then combat_rl.recent_inv_losses[pr] = nil end
        end

        local function record_kill(id_str, prefab, is_franken)
            if not combat_rl.kills_set[id_str] then
                combat_rl.kills_set[id_str] = true
                combat_rl.kills_observed[#combat_rl.kills_observed + 1] = {
                    target_id = id_str, prefab = prefab, frankenpig = is_franken == true and true or nil,
                }
                if is_shadow_prefab(prefab) then
                    combat_rl.shadow_hold_until = nil
                end
            end
        end

        for _, ent in ipairs(nearby_ents) do
            if ent and ent:IsValid() and ent ~= player and not ent:HasTag("INLIMBO") and ent.Transform then
                local pr = ent.prefab
                local ex, ey, ez = ent.Transform:GetWorldPosition()
                local dx, dz = ex - px, ez - pz
                local d2 = dx * dx + dz * dz
                local id_str = tostring(ent.GUID)
                local guid_num = tonumber(ent.GUID) or 0
                local can_see_ent = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true)

                local fire_parent = (pr == "fire" and ent.entity and ent.entity.GetParent) and ent.entity:GetParent() or nil
                local is_houndfire_child = (pr == "fire" and fire_parent ~= nil and fire_parent.prefab == "houndfire")
                local fx_spec = not is_houndfire_child and COMBAT_FX_HAZARDS[pr] or nil
                if fx_spec and d2 <= 1024 then
                    local hvx, hvz = update_ent_vel(combat_rl.vel_cache, "h:" .. id_str, ex, ez, t)
                    local active_flag = fx_spec.active
                    if pr == "cavein_boulder" and (not ey or ey <= 0.3) then active_flag = false end
                    raw_hazards[#raw_hazards + 1] = {
                        tier = fx_spec.tier, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez), vx = r2(hvx), vz = r2(hvz), r = fx_spec.r,
                            is_damaging = fx_spec.damaging == true, is_light_source = fx_spec.light == true,
                            is_active_or_landed = active_flag == true, can_see = can_see_ent,
                        },
                    }
                elseif pr == "lantern" and d2 <= 1024 then
                    local raw_lr = lantern_light_radius(ent, nearby_ents)
                    if can_see_ent and is_closer_ent(d2, ent, vis_lan_d2, vis_lan_ent) then vis_lan_d2, vis_lan_ent, vis_lan_r = d2, ent, raw_lr end
                    if is_closer_ent(d2, ent, any_lan_d2, any_lan_ent) then any_lan_d2, any_lan_ent, any_lan_r = d2, ent, raw_lr end
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 2, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = r2(raw_lr),
                            is_damaging = false, is_light_source = raw_lr > 0.5, is_active_or_landed = raw_lr > 0.5,
                            is_interactable = (d2 <= 12.25 and can_see_ent), can_see = can_see_ent, vis = can_see_ent,
                        },
                    }
                elseif pr == "torch" and d2 <= 1024 then
                    local raw_lr = read_light_radius(ent.Light)
                    local landed = not ent:HasTag("FX") and not ent:HasTag("activeprojectile")
                    local lit_torch = ent:HasTag("fire") or raw_lr > 0.5
                    if landed and lit_torch then
                        ground_torches[#ground_torches + 1] = {target_id = id_str, prefab = "torch", x = r2(ex), z = r2(ez)}
                    end
                    if lit_torch or landed then
                        raw_hazards[#raw_hazards + 1] = {
                            tier = 2, d2 = d2, guid_num = guid_num,
                            rec = {
                                id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = r2(raw_lr > 0 and raw_lr or 2.0),
                                is_damaging = false, is_light_source = lit_torch, is_active_or_landed = landed,
                                is_interactable = (landed and d2 <= 12.25 and can_see_ent), can_see = can_see_ent, landed = landed,
                            },
                        }
                    end
                elseif COMBAT_FISSURES[pr] and d2 <= 1024 then
                    local raw_lr = read_light_radius(ent.Light)
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 1, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = 5.5,
                            is_damaging = false, is_light_source = raw_lr > 0.5, is_active_or_landed = raw_lr > 0.5, can_see = can_see_ent,
                        },
                    }
                    if pr == "nightmarelight" and d2 <= 600.25 then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(1.0) or 1.0
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif COMBAT_WEB_ZONES[pr] and d2 <= 1024 then
                    local web_destructible = (pr:sub(1, 9) == "spiderden")
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 3, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = COMBAT_WEB_ZONES[pr],
                            is_damaging = false, is_light_source = false, is_active_or_landed = true,
                            is_destructible = web_destructible, destructible = web_destructible, can_see = can_see_ent,
                        },
                    }
                    if d2 <= 600.25 and pr ~= "dropperweb" then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(0.75) or 0.75
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif COMBAT_AMBIENT_LIGHTS[pr] and d2 <= 600.25 then
                    local raw_lr = read_light_radius(ent.Light)
                    if d2 <= 324 and (raw_lr > 0.5 or pr == "lava_pond") then
                        raw_hazards[#raw_hazards + 1] = {
                            tier = 3, d2 = d2, guid_num = guid_num,
                            rec = {
                                id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = r2(raw_lr > 0 and raw_lr or 3.0),
                                is_damaging = pr == "lava_pond", is_light_source = raw_lr > 0.5, is_active_or_landed = true, can_see = can_see_ent,
                            },
                        }
                    end
                    if pr == "lava_pond" or pr == "campfire" or pr == "firepit" or pr == "pigtorch" or pr:sub(1, 9) == "mushtree_" then
                        local def_r = (pr == "lava_pond") and 2.0 or (pr:sub(1, 9) == "mushtree_" and 0.5 or 0.4)
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(def_r) or def_r
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif COMBAT_GEAR_PREFABS[pr] and not ent:HasTag("animal") and not ent:HasTag("bird") and d2 <= 1024 then
                    if d2 <= 144 then
                        dropped_gear[#dropped_gear + 1] = {target_id = id_str, prefab = pr, x = r2(ex), z = r2(ez)}
                    end
                    seen_loot_ids[id_str] = true
                    raw_loot[#raw_loot + 1] = {
                        tier = 0, kind = 0, d2 = d2, guid_num = guid_num, id = id_str, prefab = pr, x = ex, z = ez,
                        dropped_gear = true, urgent = false, wanted = true, edible = false, meat_edible = false, stackable = false, can_see = can_see_ent,
                    }
                elseif pr ~= "minotaur" and not ent:HasTag("player") and not ent:HasTag("FX") then
                    local mob_combat = ent.replica and ent.replica.combat
                    local is_goal = combat_rl.target_set[id_str] == true
                    local stance = crl_mob_stance(id_str, pr)
                    local targeting_now = (mob_combat and mob_combat.GetTarget and mob_combat:GetTarget() == player) == true
                    local is_charged_goat = (pr == "lightninggoat") and (
                        ent:HasTag("charged") == true or ent:HasTag("electricdamageimmune") == true
                        or (ent.AnimState and ent.AnimState.GetBuild and ent.AnimState:GetBuild() == "lightning_goat_shocked_build")
                    )
                    local is_hostile_now = stance == "hostile" or ent:HasTag("hostile") == true or ent:HasTag("werepig") == true
                        or is_charged_goat or (pr == "pigman" and ent:HasTag("monster") == true)
                        or (pr == "monkey" and ent:HasTag("nightmare") == true) or COMBAT_AGGRESSIVE_PREFABS[pr] == true
                    local is_structure = ent:HasTag("structure") == true or ent:HasTag("hive") == true or ent:HasTag("wall") == true
                    local is_ambient_passive = (pr == "butterfly" or pr == "mole" or (pr == "bee" and not ent:HasTag("scarytoprey")))
                        and not is_goal and not targeting_now and not is_hostile_now and not ent:HasTag("attack")
                    local is_mob = (not is_structure or is_goal) and (not is_ambient_passive) and (
                        combat_rl_species[pr]
                        or (mob_combat ~= nil and (is_goal or targeting_now or is_hostile_now or ent:HasTag("monster")))
                    )
                    if is_mob then
                        local is_dead = ent:HasTag("isdead") == true
                        local is_franken = (pr == "pigman" and ent:HasTag("monster") == true)
                        if is_dead then
                            if combat_rl.tracked_mobs[id_str] then record_kill(id_str, pr, is_franken) end
                            if pr == "icehound" and d2 <= 16.0 and not combat_rl.icehound_deaths[id_str] then
                                combat_rl.icehound_deaths[id_str] = true
                                combat_rl.coldness = math.min(4, (combat_rl.coldness or 0) + 2)
                                combat_rl.cold_next_decay = t + 3.0
                            end
                        elseif d2 <= 1024 or is_goal then
                            seen_live_mobs[id_str] = true
                            local targeting = (mob_combat and mob_combat.GetTarget and mob_combat:GetTarget() == player) == true
                            local is_werepig = ((pr == "pigman" or pr == "pigguard") and ent:HasTag("werepig") == true)
                            local is_nightmare = (ent:HasTag("nightmare") == true)
                            local is_monster = (ent:HasTag("monster") == true)
                            local is_vampire_bunny = (pr == "bunnyman" and is_monster)
                            local is_beardlord = (pr == "bunnyman" and (ent:HasTag("beardlord") == true or (san_pct ~= nil and san_pct <= 0.40)))
                            local is_shell = (ent:HasTag("shell") == true)
                            local is_scary = (ent:HasTag("scarytoprey") == true)
                            local is_normal_monkey = (pr == "monkey" and not is_nightmare)
                            local is_hostile = (not is_normal_monkey) and (ent:HasTag("hostile") == true)
                            if is_hostile and is_sanity_shadow(pr) and ent.HostileToPlayerTest then
                                is_hostile = ent:HostileToPlayerTest(player) == true
                            end
                            if not is_normal_monkey and (targeting or is_werepig or is_franken or is_charged_goat or (pr == "monkey" and is_nightmare) or COMBAT_AGGRESSIVE_PREFABS[pr]) then
                                is_hostile = true
                            end
                            if stance == "hostile" then is_hostile = true
                            elseif stance == "ignore" then is_hostile = false end
                            local an, af = detect_anim(ent, COMBAT_MOB_ANIMS)
                            local mvx, mvz = update_ent_vel(combat_rl.vel_cache, "m:" .. id_str, ex, ez, t)
                            local mrot = ent.Transform:GetRotation() or 0
                            local phys_r = (ent.GetPhysicsRadius and ent:GetPhysicsRadius(0.5)) or 0.5
                            local is_atk = ent:HasTag("attack") == true
                            local is_sleep = ent:HasTag("sleeping") == true
                            local is_noatk = ent:HasTag("noattack") == true
                            local is_invis = ent:HasTag("invisible") == true
                            local is_hiding = (ent:HasTag("hiding") == true or is_shell)
                            local is_burning = ent:HasTag("fire") == true
                            local mob_on_web = (creep and creep.OnCreep and creep:OnCreep(ex, 0, ez) == true) or false
                            local can_hit = can_see_ent and not is_noatk and not is_invis
                                and stance ~= "ignore" and stance ~= "safe"
                                and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(ent) == true)
                            local is_variant = is_franken or is_beardlord or is_charged_goat
                                or pr == "knight_nightmare" or pr == "bishop_nightmare" or pr == "rook_nightmare"
                                or ((pr == "slurtle" or pr == "snurtle") and is_shell)
                                or (pr == "bee" and is_scary)
                                or (pr == "beefalo" and (is_scary or ent:HasTag("hostile") == true))
                            local prev_tr = combat_rl.tracked_mobs[id_str]
                            if is_shadow_prefab(pr) and (is_hostile or targeting)
                                and (an == "disappear" or an == "appear" or is_invis or is_noatk) then
                                combat_rl.shadow_hold_until = math.max(combat_rl.shadow_hold_until or 0, t + 1.5)
                            end
                            combat_rl.tracked_mobs[id_str] = {
                                prefab = pr, x = ex, z = ez, last_seen = t,
                                frankenpig = is_franken, targeting = targeting, hostile = is_hostile,
                                was_attacked = (prev_tr and prev_tr.was_attacked == true) or false,
                                saw_death = (prev_tr and prev_tr.saw_death == true) or (an == "death" or an == "death_2"),
                            }
                            raw_mobs[#raw_mobs + 1] = {
                                p0 = is_goal and 0 or 1,
                                p1 = ((not is_normal_monkey) and (targeting or is_atk)) and 0 or 1,
                                p2 = is_hostile and 0 or 1,
                                d2 = d2, guid_num = guid_num,
                                rec = {
                                    id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                                    vx = r2(mvx), vz = r2(mvz), rot = r2(mrot), phys_r = r2(phys_r),
                                    anim = an, anim_frame = af, frame = af,
                                    atk = is_atk, targeting = targeting, hostile = is_hostile,
                                    sleeping = is_sleep, dead = false, noattack = is_noatk,
                                    invisible = is_invis, hiding = is_hiding, burning = is_burning,
                                    can_see = can_see_ent, can_hit = can_hit, on_web = mob_on_web,
                                    monster = is_monster, nightmare = is_nightmare, werepig = is_werepig,
                                    beardlord = is_beardlord, vampire_bunny = is_vampire_bunny,
                                    charged = is_charged_goat or nil,
                                    electricdamageimmune = (is_charged_goat and ent:HasTag("electricdamageimmune") == true) or nil,
                                    build = (pr == "lightninggoat" and ent.AnimState and ent.AnimState.GetBuild and ent.AnimState:GetBuild()) or nil,
                                    shell = is_shell, scarytoprey = is_scary, variant = is_variant,
                                },
                            }
                        end
                    elseif not combat_is_inv_item(ent) and d2 <= 600.25 then
                        local is_pond = COMBAT_WATER_PONDS[pr] == true
                        local is_perm = COMBAT_PERMANENT_BARRIERS[pr] == true
                        local is_obs = is_pond or is_perm or ent:HasTag("wall") or ent:HasTag("blocker")
                            or ent:HasTag("tree") or ent:HasTag("boulder") or ent:HasTag("statue")
                            or ent:HasTag("structure") or ent:HasTag("gravestone")
                            or (pr and (pr:sub(1, 5) == "rock_" or pr == "rock1" or pr == "rock2"
                                or pr:sub(1, 10) == "stalagmite" or pr:sub(1, 5) == "wall_"
                                or pr:sub(1, 13) == "ruins_statue_" or pr:sub(1, 13) == "ruins_rubble_"))
                        if is_obs then
                            local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(0) or 0
                            if rad <= 0.05 then
                                if is_perm then rad = (pr == "pillar_ruins") and 2.35 or 1.25
                                elseif is_pond then rad = 2.0
                                elseif ent:HasTag("wall") or ent:HasTag("gravestone") then rad = 0.5
                                elseif ent:HasTag("tree") or ent:HasTag("boulder") or ent:HasTag("statue") or ent:HasTag("structure") then rad = 0.75 end
                            end
                            if rad > 0.05 and rad <= 4.5 then
                                solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5}
                                if d2 <= 196 then
                                    raw_hazards[#raw_hazards + 1] = {
                                        tier = 4, d2 = d2, guid_num = guid_num,
                                        rec = {
                                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez), r = r2(rad),
                                            is_damaging = false, is_light_source = false, is_active_or_landed = true,
                                            is_destructible = (not is_perm and not is_pond), destructible = (not is_perm and not is_pond),
                                            is_water = is_pond, can_see = can_see_ent,
                                        },
                                    }
                                end
                            end
                        end
                    elseif combat_is_inv_item(ent) and not ent:HasTag("animal") and not ent:HasTag("bird")
                        and not ent:HasTag("activeprojectile") and d2 <= 1024 then
                        cur_ground_ids[id_str] = true
                        inv_item_cands[#inv_item_cands + 1] = {
                            ent = ent, id = id_str, guid_num = guid_num, prefab = pr, x = ex, z = ez, d2 = d2, can_see = can_see_ent,
                        }
                    end
                end
            end
        end

        for id_str, tr in pairs(combat_rl.tracked_mobs) do
            if not seen_live_mobs[id_str] then
                local ent = G.Ents[tonumber(id_str)]
                local observed_dead = (ent and ent:IsValid() and ent:HasTag("isdead") == true) or (tr.saw_death == true)
                if observed_dead then
                    record_kill(id_str, tr.prefab, tr.frankenpig)
                    combat_rl.tracked_mobs[id_str] = nil
                elseif not ent or not ent:IsValid() then
                    combat_rl.tracked_mobs[id_str] = nil
                end
            elseif tr.prefab == "frog" then
                combat_rl.frog_seen_at = t
            end
        end

        local prev_ground = combat_rl.seen_ground_loot or {}
        local lmode = combat_rl.loot_mode or "urgent_only"
        local lm_urgent = (lmode == "urgent_only" or lmode == "wanted" or lmode == "all_drops")
        local lm_wanted = (lmode == "wanted" or lmode == "all_drops")
        for _, cand in ipairs(inv_item_cands) do
            local ent, id_str, pr, d2 = cand.ent, cand.id, cand.prefab, cand.d2
            local ex, ez, can_see_ent, guid_num = cand.x, cand.z, cand.can_see, cand.guid_num
            local frog_stolen = combat_rl.frog_stolen_ids[id_str] == true
            if not frog_stolen and d2 <= 144 and not prev_ground[id_str]
                and combat_rl.frog_seen_at ~= nil and (t - combat_rl.frog_seen_at) <= 6.0
                and combat_rl.recent_inv_losses[pr] ~= nil and (t - combat_rl.recent_inv_losses[pr]) <= 2.0 then
                combat_rl.frog_stolen_ids[id_str] = true
                frog_stolen = true
            end
            if frog_stolen then
                dropped_gear[#dropped_gear + 1] = {target_id = id_str, prefab = pr, x = r2(ex), z = r2(ez)}
            end
            local in_opt = (combat_rl.want_loot_optional_set and combat_rl.want_loot_optional_set[pr] == true) == true
            local is_urgent = lm_urgent and (combat_rl.want_loot_urgent_set and combat_rl.want_loot_urgent_set[pr] == true) == true
            local is_wanted = (frog_stolen == true) or is_urgent or (lm_wanted and in_opt) or (lmode == "all_drops")
            local is_supply = COMBAT_SUPPLY_PREFABS[pr] == true
            local l_tier, l_kind = nil, nil
            if frog_stolen then l_tier, l_kind = 0, 0
            elseif is_urgent then l_tier, l_kind = 1, 1
            elseif (lm_wanted and in_opt) or (lmode == "all_drops" and not is_supply) then l_tier, l_kind = 2, 2
            elseif is_supply and (lmode == "all_drops" or is_wanted) then l_tier, l_kind = 3, 3 end
            if l_tier ~= nil then
                seen_loot_ids[id_str] = true
                local is_stk = (ent.replica and ent.replica.stackable ~= nil) or (ent.HasTag and ent:HasTag("stackable") == true) or is_supply
                raw_loot[#raw_loot + 1] = {
                    tier = l_tier, kind = l_kind, d2 = d2, guid_num = guid_num, id = id_str, prefab = pr, x = ex, z = ez,
                    dropped_gear = frog_stolen == true, urgent = is_urgent == true, wanted = is_wanted == true,
                    edible = combat_is_mob_edible(ent) == true, meat_edible = combat_is_meat_item(ent) == true,
                    stackable = is_stk == true, can_see = can_see_ent,
                }
            end
        end
        for sid in pairs(combat_rl.frog_stolen_ids) do
            if not cur_ground_ids[sid] then combat_rl.frog_stolen_ids[sid] = nil end
        end
        combat_rl.seen_ground_loot = cur_ground_ids

        table.sort(raw_mobs, function(a, b)
            if a.p0 ~= b.p0 then return a.p0 < b.p0 end
            if a.p1 ~= b.p1 then return a.p1 < b.p1 end
            if a.p2 ~= b.p2 then return a.p2 < b.p2 end
            if math.abs(a.d2 - b.d2) > 1e-6 then return a.d2 < b.d2 end
            return a.guid_num < b.guid_num
        end)
        local mobs, slot_guids = {}, {}
        for i = 1, math.min(16, #raw_mobs) do
            mobs[i] = raw_mobs[i].rec
            slot_guids[i] = raw_mobs[i].rec.id
        end
        combat_rl.last_slot_guids = slot_guids

        table.sort(raw_hazards, function(a, b)
            if a.tier ~= b.tier then return a.tier < b.tier end
            if math.abs(a.d2 - b.d2) > 1e-6 then return a.d2 < b.d2 end
            return a.guid_num < b.guid_num
        end)
        local hazards = {}
        for i = 1, math.min(12, #raw_hazards) do hazards[i] = raw_hazards[i].rec end

        if combat_rl.prev_inv_counts then
            local rem_gain = {}
            for pr, cur_c in pairs(counts) do
                local prev_c = combat_rl.prev_inv_counts[pr] or 0
                if cur_c > prev_c then rem_gain[pr] = cur_c - prev_c end
            end
            if combat_rl.pending_pickup_credits then
                for pr, used_n in pairs(combat_rl.pending_pickup_credits) do
                    if rem_gain[pr] then rem_gain[pr] = math.max(0, rem_gain[pr] - used_n) end
                end
                combat_rl.pending_pickup_credits = {}
            end
            local recent = combat_rl.recent_vanished_loot or {}
            for lid, meta in pairs(combat_rl.last_loot_meta or {}) do
                if not seen_loot_ids[lid] and not combat_rl.loot_collected_set[lid] and not recent[lid] then
                    recent[lid] = {id = lid, prefab = meta.prefab, kind = meta.kind, vanished_at = t, d2 = meta.d2 or math.huge}
                end
            end
            local cand = {}
            for lid, rec in pairs(recent) do
                if seen_loot_ids[lid] or combat_rl.loot_collected_set[lid] or (t - (rec.vanished_at or t)) > 0.5 then
                    recent[lid] = nil
                else
                    cand[#cand + 1] = rec
                end
            end
            local pursue_str = combat_rl.pursuing_id and tostring(combat_rl.pursuing_id) or nil
            table.sort(cand, function(a, b)
                local pa = (pursue_str and a.id == pursue_str) and 0 or 1
                local pb = (pursue_str and b.id == pursue_str) and 0 or 1
                if pa ~= pb then return pa < pb end
                if math.abs((a.d2 or 0) - (b.d2 or 0)) > 1e-6 then return (a.d2 or 0) < (b.d2 or 0) end
                return (tonumber(a.id) or 0) < (tonumber(b.id) or 0)
            end)
            for _, rec in ipairs(cand) do
                local g = rem_gain[rec.prefab] or 0
                if g > 0 then
                    rem_gain[rec.prefab] = g - 1
                    combat_rl.loot_collected_set[rec.id] = true
                    combat_rl.loot_collected[#combat_rl.loot_collected + 1] = {target_id = rec.id, prefab = rec.prefab, kind = rec.kind}
                    recent[rec.id] = nil
                end
            end
            combat_rl.recent_vanished_loot = recent
        end
        local next_counts = {}
        for k, v in pairs(counts) do next_counts[k] = v end
        combat_rl.prev_inv_counts = next_counts

        for lid in pairs(combat_rl.loot_first_seen or {}) do
            if not seen_loot_ids[lid] then combat_rl.loot_first_seen[lid] = nil end
        end
        for _, it in ipairs(raw_loot) do
            if not combat_rl.loot_first_seen[it.id] then combat_rl.loot_first_seen[it.id] = t end
        end

        table.sort(raw_loot, function(a, b)
            if a.tier ~= b.tier then return a.tier < b.tier end
            if math.abs(a.d2 - b.d2) > 1e-6 then return a.d2 < b.d2 end
            return a.guid_num < b.guid_num
        end)
        local loot_arr, loot_guids, loot_meta, rem_wanted = {}, {}, {}, {}
        for i = 1, math.min(8, #raw_loot) do
            local it = raw_loot[i]
            local age_s = math.max(0, t - (combat_rl.loot_first_seen[it.id] or t))
            local contested = false
            for _, rm in ipairs(raw_mobs) do
                local m = rm.rec
                if not m.dead and not m.sleeping then
                    local md2 = (m.x - it.x)^2 + (m.z - it.z)^2
                    local not_targeting = (m.targeting ~= true)
                    if m.prefab == "monkey" and m.nightmare ~= true and not_targeting and md2 <= 100.0 then
                        contested = true; break
                    elseif it.edible then
                        local is_hound = m.prefab and m.prefab:find("hound") ~= nil
                        local is_spider = m.prefab and m.prefab:sub(1, 6) == "spider"
                        if m.werepig == true and md2 <= 100.0 then contested = true; break
                        elseif it.meat_edible and is_hound and not_targeting and md2 <= 900.0 then contested = true; break
                        elseif not_targeting and md2 <= 100.0 and (m.prefab == "pigman" or (it.meat_edible and is_spider)) then contested = true; break end
                    end
                end
            end
            local in_fire = false
            for _, rh in ipairs(raw_hazards) do
                local h = rh.rec
                if h.prefab == "houndfire" or h.prefab == "fire" then
                    if ((h.x - it.x)^2 + (h.z - it.z)^2) <= 12.25 then in_fire = true; break end
                end
            end
            local inv_room
            if COMBAT_BACKPACK_PREFABS[it.prefab] then
                inv_room = (main_free > 0) or (not body_prefab)
            else
                inv_room = (free_slots > 0) or (it.stackable == true and iv.stackable_room[it.prefab] == true)
            end
            local can_pickup_now = (it.d2 <= 64.0) and (it.can_see == true) and inv_room
            loot_arr[i] = {
                id = it.id, prefab = it.prefab, x = r2(it.x), z = r2(it.z),
                kind = it.kind, kind_id = it.kind, dropped_gear = it.dropped_gear, urgent = it.urgent, wanted = it.wanted,
                can_pickup_now = can_pickup_now, contested_by_mob = contested,
                edible_by_mobs = it.edible, in_fire_danger = in_fire, can_see = it.can_see, age_s = r2(age_s),
            }
            loot_guids[i] = it.id
            loot_meta[it.id] = {
                prefab = it.prefab, kind = it.kind, dropped_gear = it.dropped_gear,
                urgent = it.urgent, wanted = it.wanted, can_pickup_now = can_pickup_now, d2 = it.d2,
            }
            if it.dropped_gear or it.urgent or it.wanted then
                rem_wanted[#rem_wanted + 1] = {target_id = it.id, prefab = it.prefab, kind = it.kind, x = r2(it.x), z = r2(it.z)}
            end
        end
        combat_rl.last_loot_guids = loot_guids
        combat_rl.last_loot_meta = loot_meta
        combat_rl.last_remaining_wanted_loot = rem_wanted

        local ground_lantern_r = vis_lan_ent ~= nil and vis_lan_r or any_lan_r
        local ground_lantern_id = vis_lan_ent ~= nil and tostring(vis_lan_ent.GUID) or (any_lan_ent ~= nil and tostring(any_lan_ent.GUID) or nil)
        if iv.lantern_pct ~= nil then
            combat_rl.last_lantern_id = iv.carried_lantern_id
            combat_rl.last_lantern_pct = iv.lantern_pct
            combat_rl.last_lantern_t = t
        elseif ground_lantern_r ~= nil then
            if ground_lantern_r > 0.5 then
                local rad_est = math.max(0.01, math.min(1, (ground_lantern_r - 3) / 2))
                if combat_rl.last_lantern_id == ground_lantern_id and combat_rl.last_lantern_pct and combat_rl.last_lantern_t then
                    local decayed = math.max(0.01, combat_rl.last_lantern_pct - math.max(0, t - combat_rl.last_lantern_t) / 468)
                    if rad_est > decayed + 0.05 or (rad_est >= 0.995 and decayed < 0.995) then
                        combat_rl.last_lantern_pct, combat_rl.last_lantern_t = rad_est, t
                        iv.lantern_pct = rad_est
                    else
                        iv.lantern_pct = decayed
                    end
                else
                    combat_rl.last_lantern_id, combat_rl.last_lantern_pct, combat_rl.last_lantern_t = ground_lantern_id, rad_est, t
                    iv.lantern_pct = rad_est
                end
            else
                iv.lantern_pct = 0
                combat_rl.last_lantern_id, combat_rl.last_lantern_pct, combat_rl.last_lantern_t = ground_lantern_id, 0, t
            end
        end
        if ground_lantern_id then combat_rl.ground_lantern_id = ground_lantern_id end
        combat_rl.ground_torch_ids = ground_torches
        combat_rl.dropped_gear = dropped_gear

        if is_frozen then combat_rl.coldness = 0; combat_rl.cold_next_decay = nil end
        local cold_val = is_frozen and 4 or (combat_rl.coldness or 0)

        local ws = world_state() or {}
        local w_shard = ws.shard or ((world and world.HasTag and world:HasTag("cave")) and "caves" or "surface")
        local w_phase = ws.phase or "day"
        local w_full_moon = (world and world.state and world.state.isfullmoon == true) or false
        local needs_light_flag = (w_shard == "caves") or (w_phase == "night" and not w_full_moon)
        local holding_lit_hand = (hands_prefab == "lantern" or hands_prefab == "torch") and ((hands_pct or 0) > 0)
        local rays16 = compute_rays16(player, px, pz, solid_obs, needs_light_flag, holding_lit_hand)

        local rem_s = combat_rl.timeout_seconds and combat_rl.started_at and combat_rl.started_at > 0
            and math.max(0, combat_rl.timeout_seconds - (t - combat_rl.started_at)) or 180

        local goal_ids, g_urgent, g_optional = {}, {}, {}
        for i, gid in ipairs(combat_rl.target_ids or {}) do goal_ids[i] = gid end
        if lm_urgent then for i, pr in ipairs(combat_rl.want_loot_urgent or {}) do g_urgent[i] = pr end end
        if lm_wanted then for i, pr in ipairs(combat_rl.want_loot_optional or {}) do g_optional[i] = pr end end

        local p_rec = {
            x = r2(px), z = r2(pz), vx = r2(pvx), vz = r2(pvz), rot = r2(player.Transform:GetRotation() or 0),
            move_speed_mult = eqs.move_speed_mult,
            hp = r2(hp_cur), max_hp = r2(hp_max), hun = r2(hun_cur), san = r2(san_cur), wetness = r2(wet_pct),
            busy = is_busy, moving = is_moving, mv = is_moving, attacking = is_attacking, atk = is_attacking,
            crafting = crafting_now, flinching = (panim == "hit" or panim == "hit_darkness"),
            electrocuted = is_electrocuted, frozen = is_frozen, coldness = r2(cold_val), in_cold_chill = cold_val > 0,
            in_light = is_in_light, lit = is_in_light, light_val = r2(lval), lval = r2(lval),
            glow_rem = (eqs.glow_rem and eqs.glow_rem > 0) and r2(eqs.glow_rem) or nil,
            fire_dmg = is_fire_dmg, on_road = is_on_road, on_web = is_on_web,
            carrying_meat = iv.carrying_meat, head_slurper = head_slurper, slurper_head = head_slurper,
            wearing_backpack = wearing_backpack, is_insulated = eqs.is_insulated,
            head_insulated = eqs.head_insulated, body_insulated = eqs.body_insulated,
            wearing_yellowamulet = eqs.wearing_yellowamulet,
            anim = panim, frame = pframe,
            hands = hands_prefab, hands_pct = r2(hands_pct), hands_role = eqs.hands_role,
            eq_dmg = r2(eqs.eq_dmg), eq_uses_pct = r2(eqs.eq_uses_pct), eq_hits_rem = eqs.eq_hits_rem,
            eq_range = r2(eqs.eq_range), eq_ignites = eqs.eq_ignites, eq_san_drain = r3(eqs.eq_san_drain),
            best_inv_dmg = r2(iv.best_inv_dmg), best_inv_hits = iv.best_inv_hits, backup_melee_cnt = iv.backup_melee_cnt,
            has_speed_item = iv.has_speed_item, speed_item_bonus = r3(iv.speed_item_bonus),
            body = body_prefab, body_pct = r2(body_pct), body_absorb = r2(eqs.body_absorb), body_dur_pct = r2(body_pct),
            head = head_prefab, head_pct = r2(head_pct), head_absorb = r2(eqs.head_absorb), head_dur_pct = r2(head_pct),
            spare_head_cnt = iv.spare_head_cnt, best_spare_head_abs = r2(iv.best_spare_head_abs), best_spare_head_pct = r2(iv.best_spare_head_pct),
            spare_body_cnt = iv.spare_body_cnt, best_spare_body_abs = r2(iv.best_spare_body_abs), best_spare_body_pct = r2(iv.best_spare_body_pct),
            beard = ruins and ruins.summarize_beard and ruins.summarize_beard(G, player) or nil,
            inv = {
                free_slots = free_slots, items = iv.items, has_fresh_weapon = iv.has_fresh_weapon,
                has_hambat = iv.hambat_cnt > 0, hambat_cnt = iv.hambat_cnt, hambat_pct = r2(iv.hambat_pct),
                has_spear = iv.spear_cnt > 0, spear_cnt = iv.spear_cnt, spear_pct = r2(iv.spear_pct),
                has_axe = iv.axe_cnt > 0, axe_cnt = iv.axe_cnt, best_axe = iv.best_axe,
                has_pickaxe = iv.pickaxe_cnt > 0, pickaxe_cnt = iv.pickaxe_cnt, best_pickaxe = iv.best_pickaxe,
                has_hammer = iv.hammer_cnt > 0, hammer_cnt = iv.hammer_cnt,
                best_inv_dmg = r2(iv.best_inv_dmg), best_inv_hits = iv.best_inv_hits, backup_melee_cnt = iv.backup_melee_cnt,
                has_speed_item = iv.has_speed_item, speed_item_bonus = r3(iv.speed_item_bonus),
                spare_armorwood = iv.spare_armorwood, armorwood_cnt = iv.armorwood_cnt,
                spare_hats = iv.spare_hats, footballhat_cnt = iv.hat_cnt,
                spare_head_cnt = iv.spare_head_cnt, best_spare_head_abs = r2(iv.best_spare_head_abs), best_spare_head_pct = r2(iv.best_spare_head_pct),
                spare_body_cnt = iv.spare_body_cnt, best_spare_body_abs = r2(iv.best_spare_body_abs), best_spare_body_pct = r2(iv.best_spare_body_pct),
                has_lantern = iv.has_lantern_carried, lantern_pct = r2(iv.lantern_pct), lantern_id = ground_lantern_id,
                bulb_cnt = iv.bulb_cnt, torch_cnt = iv.torch_cnt, usable_torch_cnt = iv.usable_torch_cnt, glow_cnt = iv.glow_cnt,
                quick_heal_cnt = iv.quick_heal_cnt, meat_heal_cnt = iv.meat_heal_cnt, slow_heal_cnt = iv.meat_heal_cnt,
                panflute_uses = iv.panflute_uses,
                can_craft_torch = cr.torch, can_craft_footballhat = cr.hat, can_craft_hat = cr.hat,
                can_craft_armorwood = cr.armorwood, can_craft_armorgrass = cr.armorgrass,
                can_craft_head_armor = cr.head_armor, can_craft_body_armor = cr.body_armor,
                can_craft_weapon = cr.weapon, can_craft_hambat = cr.hambat, can_craft_spear = cr.spear,
                can_craft_axe = cr.axe, can_craft_pickaxe = cr.pickaxe, best_craft_weapon_dmg = r2(cr.best_weapon_dmg),
                torch_skill = has_torch_toss,
                grass_cnt = counts.cutgrass or 0, twigs_cnt = counts.twigs or 0,
                rope_cnt = counts.rope or 0, skin_cnt = counts.pigskin or 0, log_cnt = counts.log or 0,
                flint_cnt = counts.flint or 0, meat_cnt = counts.meat or 0, marble_cnt = counts.marble or 0,
            },
            clr16 = rays16, rays16 = rays16,
        }

        return {
            schema_version = "combat_v2",
            session = session, combat_gen = combat_rl.gen or 0, t = G.walltime(), sim_t = r2(t), seq = frame_seq, lc = lc,
            world = {shard = w_shard, phase = w_phase, full_moon = w_full_moon, nightmare_phase = ws.nightmare_phase, day = ws.day, season = ws.season},
            goal = {
                mode = combat_rl.mode or "defend_only", target_ids = goal_ids,
                flee_dx = r3(combat_rl.flee_dx or 0), flee_dz = r3(combat_rl.flee_dz or 0),
                flee_bearing = combat_rl.has_flee_bearing and {x = r3(combat_rl.flee_dx or 0), z = r3(combat_rl.flee_dz or 0)} or nil,
                has_flee_bearing = combat_rl.has_flee_bearing == true,
                allow_heal = combat_rl.allow_heal == true, heal_allowed = combat_rl.allow_heal == true,
                allow_craft = combat_rl.allow_craft == true, allow_incombat_craft = combat_rl.allow_craft == true,
                allow_panflute = combat_rl.allow_panflute == true, preserve_backpack = combat_rl.preserve_backpack == true,
                loot_mode = lmode, loot_mode_urgent = lm_urgent, loot_mode_wanted = lm_wanted,
                want_loot_urgent = g_urgent, want_loot_optional = g_optional,
                max_hits_abort = combat_rl.max_hits_abort, time_budget_rem = r2(rem_s),
            },
            p = p_rec, mobs = mobs, hazards = hazards, loot = loot_arr, rpcs = rpcs,
        }
    end

    local function crl_mark_refuel_superseded(t)
        local pr = combat_rl.pending_refuel
        if pr and not pr.superseded then
            pr.superseded = true
            pr.deadline = math.min(pr.deadline or (t + 0.6), t + 0.6)
        end
    end

    local function crl_clear_pursuit(keep_flag)
        if combat_rl.pursuing_verb == 12 then crl_mark_refuel_superseded(now()) end
        if not keep_flag then combat_rl.pursuing = false end
        combat_rl.pursuing_id = nil
        combat_rl.pursuing_verb = nil
        combat_rl.pursuing_target = nil
        combat_rl.pursuing_prefab = nil
        combat_rl.pursuing_prev_count = nil
        combat_rl.pursuing_deadline = nil
        combat_rl.pursuing_best_d = nil
        combat_rl.pursuing_progress_at = nil
    end

    local function crl_release_attack()
        if combat_rl.pursuing and G.RPC and G.RPC.StopControl and G.CONTROL_ATTACK then
            G.SendRPCToServer(G.RPC.StopControl, G.CONTROL_ATTACK)
        end
    end

    local function crl_release_movement(clear_restore)
        local had_motion = combat_rl.last_move ~= 0 or combat_rl.pursuing or combat_rl.pending_toss ~= nil
        local was_pursuing = combat_rl.pursuing
        if had_motion and lifecycle() == "in_game" and G.SendRPCToServer and G.RPC then
            pcall(crl_release_attack)
            pcall(G.SendRPCToServer, G.RPC.StopWalking)
            local player = G.ThePlayer
            if was_pursuing and player and player:IsValid() and player.Transform and G.ACTIONS and G.ACTIONS.WALKTO then
                local px, _, pz = player.Transform:GetWorldPosition()
                pcall(G.SendRPCToServer, G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
        end
        if not clear_restore and combat_rl.pending_toss then
            local prev_h = combat_rl.pending_toss.prev_hands
            if prev_h and COMBAT_WEAPON_RESTORE[prev_h] then
                local t = now()
                combat_rl.restore_hands = {prefab = prev_h, after = t, toss_confirm_by = t, attempts = 0}
            end
        end
        combat_rl.last_move = 0
        crl_clear_pursuit()
        combat_rl.pending_toss = nil
        if clear_restore then combat_rl.restore_hands = nil end
    end

    local function crl_apply_move(player, px, pz, move, dx, dz, req_id)
        if req_id and combat_rl.move_hold_req_id and req_id <= combat_rl.move_hold_req_id then return end
        if move and move > 0 then combat_rl.action_hold_until = 0 end
        crl_release_attack()
        crl_clear_pursuit(true)
        if move and move > 0 and type(dx) == "number" and type(dz) == "number" then
            local frame_cur = combat_rl.last_frame
            local on_web_cur = (frame_cur and frame_cur.p and frame_cur.p.on_web == true) or false
            local sdx, sdz, steered = control_mod.steer_around_dropperweb(frame_cur and frame_cur.hazards, px, pz, dx, dz, on_web_cur)
            if combat_rl.mode == "evade_and_escape" and combat_rl.has_flee_bearing then
                local wmap = G.TheWorld and G.TheWorld.Map
                if wmap and wmap.IsPassableAtPoint then
                    local ok1, p1 = pcall(wmap.IsPassableAtPoint, wmap, px + sdx * 1.5, 0, pz + sdz * 1.5)
                    local ok2, p2 = pcall(wmap.IsPassableAtPoint, wmap, px + sdx * 3.0, 0, pz + sdz * 3.0)
                    if (ok1 and not p1) or (ok2 and not p2) then
                        local fdx, fdz = combat_rl.flee_dx or 0, combat_rl.flee_dz or 0
                        if (fdx * fdx + fdz * fdz) > 0.25 then
                            local okf, pf = pcall(wmap.IsPassableAtPoint, wmap, px + fdx * 3.0, 0, pz + fdz * 3.0)
                            if okf and pf then
                                sdx, sdz, steered = fdx, fdz, true
                            end
                        end
                    end
                end
            end
            if steered or combat_rl.last_move ~= move or combat_rl.pursuing or not player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.DirectWalking, sdx, sdz)
            end
            combat_rl.last_move = steered and -1 or move
            combat_rl.pursuing = false
        else
            if combat_rl.last_move ~= 0 or combat_rl.pursuing or player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.StopWalking)
                if combat_rl.pursuing and G.ACTIONS and G.ACTIONS.WALKTO then
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                end
            end
            combat_rl.last_move = 0
            combat_rl.pursuing = false
        end
    end

    local function crl_verb_ready(verb, cd)
        local t = now()
        if t < (combat_rl.verb_cd[verb] or 0) then return false end
        combat_rl.verb_cd[verb] = t + cd
        return true
    end

    local function crl_record_rtt(ms)
        if type(ms) ~= "number" or ms < 0 then return end
        local ms_r = r2(ms)
        combat_rl.rtt_last_ms = ms_r
        if not combat_rl.rtt_max_ms or ms_r > combat_rl.rtt_max_ms then combat_rl.rtt_max_ms = ms_r end
        combat_rl.rtt_count = (combat_rl.rtt_count or 0) + 1
        local idx = ((combat_rl.rtt_head or 0) % 64) + 1
        combat_rl.rtt_head = idx
        combat_rl.rtt_samples = combat_rl.rtt_samples or {}
        combat_rl.rtt_samples[idx] = ms_r
    end

    local function crl_rtt_stats()
        local arr = combat_rl.rtt_samples or {}
        local n = #arr
        if n == 0 then return {samples = 0, last_ms = nil, p50_ms = nil, max_ms = nil} end
        local sorted = {}
        for i = 1, n do sorted[i] = arr[i] end
        table.sort(sorted)
        local p50 = ((n % 2) == 1) and sorted[(n + 1) / 2] or r2((sorted[n / 2] + sorted[n / 2 + 1]) * 0.5)
        return {samples = combat_rl.rtt_count or n, last_ms = combat_rl.rtt_last_ms, p50_ms = p50, max_ms = combat_rl.rtt_max_ms}
    end

    local function crl_is_neural_backend(b) return b == "rl" or b == "lua" end

    local function crl_lookup_global(name, getter)
        if G.rawget then
            local gv = G.rawget(G, name)
            if gv ~= nil then return gv end
        end
        local ok_v, v = pcall(getter)
        if ok_v and v ~= nil then return v end
        return nil
    end

    local function crl_current_shard()
        local w = G.TheWorld
        if w and w.HasTag and w:HasTag("cave") then return "caves" end
        return "surface"
    end

    local function crl_clear_weight_global()
        pcall(function() DST_MCP_CombatLuaWeights = nil end)
        if G.rawset then pcall(G.rawset, G, "DST_MCP_CombatLuaWeights", nil) end
    end

    local function crl_unload_lua_engine()
        combat_rl.lua_engine = nil
        combat_rl.lua_info = nil
        combat_rl.lua_shard = nil
        combat_rl.lua_error = nil
        crl_clear_weight_global()
        if G.package and type(G.package.loaded) == "table" then
            G.package.loaded["dst_mcp/combat_surface_weights"] = nil
            G.package.loaded["dst_mcp/combat_caves_weights"] = nil
        end
    end
    combat_rl.unload_lua_engine = crl_unload_lua_engine

    local function crl_ensure_lua_engine()
        local want_shard = crl_current_shard()
        if combat_rl.lua_engine and combat_rl.lua_shard == want_shard then return combat_rl.lua_engine, nil end
        if combat_rl.lua_engine and combat_rl.lua_shard ~= want_shard then crl_unload_lua_engine() end
        if not combat_rl.lua_mod then
            local cand = crl_lookup_global("DST_MCP_CombatLua", function() return DST_MCP_CombatLua end)
            if type(cand) ~= "table" or type(cand.create_engine) ~= "function" then cand = nil end
            local last_err = nil
            if not cand and modimport then
                local ok_m, res_m = pcall(modimport, "scripts/dst_mcp/combat_lua_runtime.lua")
                if ok_m then
                    if type(res_m) == "table" and type(res_m.create_engine) == "function" then cand = res_m
                    else
                        local g_c = crl_lookup_global("DST_MCP_CombatLua", function() return DST_MCP_CombatLua end)
                        if type(g_c) == "table" and type(g_c.create_engine) == "function" then cand = g_c end
                    end
                else
                    last_err = tostring(res_m)
                end
            end
            if not cand and G.require then
                local ok_r, res_r = pcall(G.require, "dst_mcp/combat_lua_runtime")
                if ok_r and type(res_r) == "table" and type(res_r.create_engine) == "function" then cand = res_r
                elseif not ok_r and not last_err then last_err = tostring(res_r) end
            end
            if not cand then
                combat_rl.lua_shard = want_shard
                combat_rl.lua_error = "combat_lua_runtime.lua unavailable" .. (last_err and (": " .. last_err) or "")
                return nil, combat_rl.lua_error
            end
            combat_rl.lua_mod = cand
        end
        local file_base = (want_shard == "caves") and "combat_caves_weights" or "combat_surface_weights"
        local shard_global = (want_shard == "caves") and "DST_MCP_CombatCavesWeights" or "DST_MCP_CombatSurfaceWeights"
        local spec = crl_lookup_global(shard_global, function()
            if want_shard == "caves" then return DST_MCP_CombatCavesWeights end
            return DST_MCP_CombatSurfaceWeights
        end)
        if type(spec) ~= "table" or type(spec.obs_schema_version) ~= "string" then spec = nil end
        local w_err = nil
        if not spec and modimport then
            crl_clear_weight_global()
            local ok_wm, res_wm = pcall(modimport, "scripts/dst_mcp/" .. file_base .. ".lua")
            if ok_wm then
                if type(res_wm) == "table" and type(res_wm.obs_schema_version) == "string" then spec = res_wm
                else
                    local g_w = crl_lookup_global("DST_MCP_CombatLuaWeights", function() return DST_MCP_CombatLuaWeights end)
                    if type(g_w) == "table" and type(g_w.obs_schema_version) == "string" then spec = g_w end
                end
            else
                w_err = tostring(res_wm)
            end
            crl_clear_weight_global()
        end
        if not spec and G.require then
            crl_clear_weight_global()
            local ok_w, res_w = pcall(G.require, "dst_mcp/" .. file_base)
            if ok_w then
                if type(res_w) == "table" and type(res_w.obs_schema_version) == "string" then spec = res_w
                else
                    local g_w = crl_lookup_global("DST_MCP_CombatLuaWeights", function() return DST_MCP_CombatLuaWeights end)
                    if type(g_w) == "table" and type(g_w.obs_schema_version) == "string" then spec = g_w end
                end
            elseif not w_err then
                w_err = tostring(res_w)
            end
            crl_clear_weight_global()
            if G.package and type(G.package.loaded) == "table" then G.package.loaded["dst_mcp/" .. file_base] = nil end
        end
        if not spec then
            combat_rl.lua_shard = want_shard
            combat_rl.lua_error = file_base .. ".lua not installed; export a CombatLuaStudent checkpoint to mod/scripts/dst_mcp/" .. file_base .. ".lua"
                .. (w_err and (" (" .. w_err .. ")") or "")
            return nil, combat_rl.lua_error
        end
        local ok_e, eng = pcall(combat_rl.lua_mod.create_engine, spec, G, {live_glowberry_guard = true, live_craft_guard = true})
        if not ok_e or type(eng) ~= "table" or type(eng.step_frame) ~= "function" then
            combat_rl.lua_shard = want_shard
            combat_rl.lua_error = "combat_lua engine load failed: " .. tostring(eng)
            return nil, combat_rl.lua_error
        end
        -- Fresh-weapon floor fix for live_craft_guard: unmask verb_mask[20] (CRAFT_WEAPON) when
        -- Wilson only carries a stale/spoiled Ham Bat (< 50% freshness or < 44 effective dmg).
        if type(eng.encoder) == "table" and type(eng.encoder.extract_frame) == "function" then
            local orig_extract = eng.encoder.extract_frame
            eng.encoder.extract_frame = function(frame)
                local res = orig_extract(frame)
                if type(res) == "table" and type(res.verb_mask) == "table" and res.alive == true
                    and res.verb_mask[20] == 0 and type(frame) == "table" then
                    local p = frame.p
                    local g = frame.goal
                    local inv = p and p.inv
                    if p and g and inv and g.allow_craft == true and inv.can_craft_weapon == true
                        and not p.busy and not p.attacking and not p.electrocuted and not p.frozen
                        and not frame_has_good_weapon_for_craft_guard(frame) then
                        res.verb_mask[20] = 1
                    end
                end
                return res
            end
        end
        combat_rl.lua_engine = eng
        combat_rl.lua_info = eng.info
        combat_rl.lua_shard = want_shard
        combat_rl.lua_error = nil
        return eng, nil
    end

    local function crl_lua_status()
        local inf = combat_rl.lua_info
        if combat_rl.lua_engine and type(inf) == "table" then
            return {
                ready = true, shard = combat_rl.lua_shard, arch_variant = inf.arch_variant,
                actor_params = inf.actor_params, weights_sha256 = inf.weights_sha256,
                policy_hz = inf.policy_hz, load_ms = r2(inf.load_ms),
                obs_schema_version = inf.obs_schema_version, obs_schema_hash = inf.obs_schema_hash,
                engine_fingerprint = inf.engine_fingerprint,
            }
        end
        return {ready = false, shard = combat_rl.lua_shard or crl_current_shard(), error = combat_rl.lua_error}
    end

    local function crl_build_receipt(outcome, reason)
        local player = G.ThePlayer
        local hp_after = player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health:GetCurrent() or nil
        local kills = {}
        for i, k in ipairs(combat_rl.kills_observed or {}) do kills[i] = k end
        local dropped_light = {}
        if combat_rl.ground_lantern_id then
            local gl = G.Ents[tonumber(combat_rl.ground_lantern_id)]
            if gl and gl:IsValid() and not gl:HasTag("INLIMBO") and gl.Transform then
                local gx, _, gz = gl.Transform:GetWorldPosition()
                dropped_light[#dropped_light + 1] = {target_id = combat_rl.ground_lantern_id, prefab = "lantern", x = r2(gx), z = r2(gz)}
            end
        end
        local torch_ids = {}
        for _, gt in ipairs(combat_rl.ground_torch_ids or {}) do
            dropped_light[#dropped_light + 1] = gt
            torch_ids[#torch_ids + 1] = gt.target_id
        end
        local dropped_gear = {}
        for i, g in ipairs(combat_rl.dropped_gear or {}) do dropped_gear[i] = g end
        local loot_collected, rem_wanted, crafts, pf_casts = {}, {}, {}, {}
        for i, l in ipairs(combat_rl.loot_collected or {}) do loot_collected[i] = l end
        for i, l in ipairs(combat_rl.last_remaining_wanted_loot or {}) do rem_wanted[i] = l end
        for i, c in ipairs(combat_rl.crafts_performed or {}) do crafts[i] = c end
        for i, pf in ipairs(combat_rl.panflute_casts or {}) do pf_casts[i] = pf end
        combat_rl.receipt_seq = (combat_rl.receipt_seq or 0) + 1
        return {
            receipt_seq = combat_rl.receipt_seq,
            activation_id = combat_rl.activation_id,
            mode = combat_rl.mode,
            outcome = outcome,
            end_reason = reason,
            handoff_reason = reason,
            ambush_triggered = combat_rl.ambush_triggered == true,
            killed = #kills > 0,
            kills_observed = kills,
            confirmed_kills = kills,
            health_before = combat_rl.health_before,
            health_after = r2(hp_after),
            damage_taken = r2(combat_rl.damage_taken or 0),
            hits_taken = combat_rl.hits_taken or 0,
            steps = combat_rl.step or 0,
            dropped_light = dropped_light,
            ground_lantern_id = (#dropped_light > 0 and dropped_light[1].prefab == "lantern") and dropped_light[1].target_id or nil,
            ground_torch_ids = torch_ids,
            dropped_gear = dropped_gear,
            loot_collected = loot_collected,
            remaining_wanted_loot = rem_wanted,
            crafts_performed = crafts,
            panflute_casts = pf_casts,
            panflute_confirmed = combat_rl.panflute_confirmed or 0,
            panflute_interrupted = combat_rl.panflute_interrupted or 0,
            displaced_backpack_id = combat_rl.displaced_backpack_id,
            suspended_command_id = combat_rl.suspended_command_id,
            backend = combat_rl.backend,
            rtt = crl_rtt_stats(),
            lua = combat_rl.backend == "lua" and crl_lua_status() or nil,
        }
    end

    local function crl_outcome_from_reason(reason, explicit_outcome)
        if type(explicit_outcome) == "string" and #explicit_outcome > 0 then return explicit_outcome end
        local r = tostring(reason or "")
        if r == "player_dead" or r == "player_died" or r == "death" or r == "lifecycle=ghost" then return "death" end
        if r == "time_budget_expired" or r == "timeout" then return "timeout" end
        if r == "max_hits_abort" or r == "aborted" then return "aborted" end
        if r == "targets_lost" then return "targets_lost" end
        if r == "escaped_pursuit" or r == "pursuit_dropped" or r == "escaped" then return "escaped" end
        if r == "targets_cleared" or r == "targets_eliminated" or r == "hostiles_cleared"
            or r == "threat_cleared" or r == "threats_cleared" or r == "cleared" then return "cleared" end
        if r:sub(1, 10) == "lifecycle=" or r == "cancelled" or r == "manual_takeover" or r == "stopped_by_agent" then return "cancelled" end
        return "policy_handoff"
    end

    local function crl_finish_encounter(outcome, reason)
        local job_id = combat_rl.job_id
        local suspended_id = combat_rl.suspended_command_id
        local ok_r, receipt = pcall(crl_build_receipt, outcome, reason)
        if not ok_r or type(receipt) ~= "table" then
            combat_rl.receipt_seq = (combat_rl.receipt_seq or 0) + 1
            receipt = {
                receipt_seq = combat_rl.receipt_seq,
                activation_id = combat_rl.activation_id,
                mode = combat_rl.mode,
                outcome = outcome,
                end_reason = reason,
                handoff_reason = reason,
                backend = combat_rl.backend,
                receipt_error = not ok_r and tostring(receipt) or nil,
            }
        end
        combat_rl.last_receipt = receipt
        local combat = ctx.get_combat()
        local released = combat and (combat.orphaned or combat.release_requested) and not combat.encounter
        pcall(combat_rl.stop, reason, true)
        if released then
            combat.owner_id, combat.orphaned, combat.release_requested = nil, false, nil
            sync_combat_loop()
        end
        local active = ctx.get_active()
        if job_id and active and active.id == job_id then
            local ok_status = (outcome == "cleared" or outcome == "escaped" or outcome == "policy_handoff") and "succeeded"
                or (outcome == "cancelled" and "cancelled" or "failed")
            local err_msg = ok_status == "succeeded" and nil or (reason or outcome)
            finish(job_id, ok_status, receipt, err_msg)
        elseif suspended_id and active and active.id == suspended_id then
            if released then
                finish(active.id, "cancelled", nil, "Owner released after local defense")
            elseif outcome ~= "death" and outcome ~= "timeout" and outcome ~= "cancelled" then
                ctx.set_resume_after_combat({encounter = {suspended_at = now()}, deadline = now() + 4, next_try = now()})
                sync_combat_loop()
            end
        end
    end

    local function crl_has_imminent_hazard(frame, player)
        if frame and frame.p and frame.p.fire_dmg == true then return true end
        if player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health.IsTakingFireDamage and player.replica.health:IsTakingFireDamage() == true then
            return true
        end
        local function hazard_threatens(pr, dx, dz, r, active_flag)
            if not pr then return false end
            local d2 = dx * dx + dz * dz
            if pr == "spitter_spit" or pr == "spider_web_spit" or pr == "spider_web_spit_acidinfused"
                or pr == "spider_spitter_projectile" or pr == "monkeyprojectile" then
                return d2 <= 64.0
            elseif pr == "ruinsnightmare_horn_attack" then
                return d2 <= 144.0
            elseif pr == "bishop_charge2_fx" or pr == "bishop_targeting_fx" then
                local thr = (r or 2.5) + 1.0
                return d2 <= thr * thr
            elseif pr == "warningshadow" or pr == "cavein_debris"
                or (pr == "cavein_boulder" and active_flag ~= false) then
                local thr = (r or 2.0) + 1.0
                return d2 <= thr * thr
            elseif pr == "houndfire" or pr == "fire" then
                local thr = r or 3.0
                return d2 < thr * thr
            end
            return false
        end
        if frame and frame.p and type(frame.hazards) == "table" then
            local fpx, fpz = frame.p.x or 0, frame.p.z or 0
            for _, h in ipairs(frame.hazards) do
                if type(h) == "table" and hazard_threatens(h.prefab, (h.x or 0) - fpx, (h.z or 0) - fpz, h.r, h.is_active_or_landed) then
                    return true
                end
            end
        end
        if player and player:IsValid() and player.Transform and G.TheSim and G.TheSim.FindEntities then
            local px, _, pz = player.Transform:GetWorldPosition()
            for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 12.5)) do
                if ent and ent:IsValid() and ent ~= player and not ent:HasTag("INLIMBO") and ent.Transform then
                    local spec = COMBAT_FX_HAZARDS[ent.prefab]
                    if spec then
                        local ex, ey, ez = ent.Transform:GetWorldPosition()
                        local act = spec.active
                        if ent.prefab == "cavein_boulder" and (not ey or ey <= 0.3) then act = false end
                        if hazard_threatens(ent.prefab, ex - px, ez - pz, spec.r, act) then return true end
                    end
                end
            end
        end
        return false
    end

    local function crl_check_handoff(frame, resp)
        if not combat_rl.active then return false end
        local t = now()
        local lc = lifecycle()
        local player = G.ThePlayer
        local hp_now = player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health:GetCurrent() or (frame and frame.p and frame.p.hp)
        if lc == "ghost" or (hp_now ~= nil and hp_now <= 0) then
            crl_finish_encounter("death", "player_died")
            return true
        end
        if combat_rl.timeout_seconds and combat_rl.started_at and (t - combat_rl.started_at) >= combat_rl.timeout_seconds then
            crl_finish_encounter("timeout", "timeout")
            return true
        end
        if combat_rl.max_hits_abort and (combat_rl.hits_taken or 0) >= combat_rl.max_hits_abort then
            crl_finish_encounter("aborted", "max_hits_abort")
            return true
        end
        local inv = player and player:IsValid() and player.replica and player.replica.inventory
        local live_head = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local live_head_pr = live_head and live_head.prefab or nil
        local slurper_latched = (live_head_pr == "slurper" or live_head_pr == "bat_boss" or live_head_pr == "bat_boss_shadow")
            or (frame and frame.p and (frame.p.head_slurper == true or frame.p.slurper_head == true)) == true
        local imminent_hazard = crl_has_imminent_hazard(frame, player)
        local elec_or_frozen = (player and player:IsValid() and (player:HasTag("frozen") == true or player:HasTag("electrocute") == true))
            or (frame and frame.p and (frame.p.electrocuted == true or frame.p.frozen == true)) == true
        local mode = combat_rl.mode or "defend_only"
        local async_reason = nil
        if resp and resp.handoff_ready == true then
            local h_reason = resp.handoff_reason or "policy_handoff"
            local h_outcome = crl_outcome_from_reason(h_reason, resp.handoff_outcome)
            if h_outcome == "death" or h_outcome == "timeout" or h_outcome == "cancelled" or h_outcome == "aborted" then
                crl_finish_encounter(h_outcome, h_reason)
                return true
            end
            async_reason = h_reason
        end
        if not frame then return false end
        if slurper_latched or imminent_hazard then
            combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
            return false
        end
        local mobs = frame.mobs or {}
        local px, pz = frame.p.x or 0, frame.p.z or 0
        local cleared, outcome, reason = false, "cleared", "threats_cleared"
        local function is_normal_monkey_rec(m) return m.prefab == "monkey" and m.nightmare ~= true end

        if mode == "engage_target" then
            local target_alive, close_pursuer = false, false
            for _, m in ipairs(mobs) do
                if not m.dead then
                    if combat_rl.target_set[m.id] then target_alive = true end
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    if not is_normal_monkey_rec(m) and (m.targeting or m.atk) and d2 <= 144 then close_pursuer = true end
                end
            end
            if not target_alive then
                for _, gid in ipairs(combat_rl.target_ids or {}) do
                    if not combat_rl.kills_set[gid] then
                        local gent = G.Ents and G.Ents[tonumber(gid)]
                        if gent and gent:IsValid() and not gent:HasTag("isdead") and not gent:HasTag("INLIMBO") then
                            target_alive = true; break
                        end
                    end
                end
            end
            if not target_alive and not close_pursuer then
                local all_killed = true
                for _, gid in ipairs(combat_rl.target_ids or {}) do
                    if not combat_rl.kills_set[gid] then all_killed = false; break end
                end
                if all_killed then cleared, outcome, reason = true, "cleared", "targets_eliminated"
                else cleared, outcome, reason = true, "targets_lost", "targets_lost" end
            end
        elseif mode == "clear_hostiles" then
            local any_hostile = false
            for _, m in ipairs(mobs) do
                if not m.dead and not is_normal_monkey_rec(m) and (m.hostile or m.targeting) then
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    if d2 <= 1296 then any_hostile = true; break end
                end
            end
            if not any_hostile and player and player:IsValid() and G.TheSim and G.TheSim.FindEntities then
                for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 36)) do
                    if ent and ent:IsValid() and ent ~= player and ent.Transform
                        and ent.prefab ~= "minotaur" and not ent:HasTag("player") and not ent:HasTag("FX")
                        and not ent:HasTag("INLIMBO") and not ent:HasTag("isdead")
                        and not ent:HasTag("structure") and not ent:HasTag("hive") and not ent:HasTag("wall")
                        and not ent:HasTag("noattack") and not ent:HasTag("invisible")
                        and not (ent.prefab == "monkey" and not ent:HasTag("nightmare")) then
                        local mc = ent.replica and ent.replica.combat
                        if mc then
                            local ex, _, ez = ent.Transform:GetWorldPosition()
                            local d2 = (ex - px)^2 + (ez - pz)^2
                            if d2 <= 1296 then
                                local stance = crl_mob_stance(tostring(ent.GUID), ent.prefab)
                                if stance ~= "ignore" and stance ~= "safe" then
                                    local targeting_now = (mc.GetTarget and mc:GetTarget() == player) == true
                                    local hostile_now = ent:HasTag("hostile") == true
                                    if hostile_now and is_sanity_shadow(ent.prefab) and ent.HostileToPlayerTest then
                                        hostile_now = ent:HostileToPlayerTest(player) == true
                                    end
                                    if stance == "hostile" or ent:HasTag("werepig") == true
                                        or (ent.prefab == "pigman" and ent:HasTag("monster") == true)
                                        or (ent.prefab == "monkey" and ent:HasTag("nightmare") == true)
                                        or COMBAT_AGGRESSIVE_PREFABS[ent.prefab] == true then
                                        hostile_now = true
                                    end
                                    if (hostile_now or targeting_now) and (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true) then
                                        any_hostile = true; break
                                    end
                                end
                            end
                        end
                    end
                end
            end
            if not any_hostile then cleared, outcome, reason = true, "cleared", "hostiles_cleared" end
        elseif mode == "defend_only" then
            local any_threat = false
            for _, m in ipairs(mobs) do
                if not m.dead and not m.sleeping and not is_normal_monkey_rec(m) then
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    local shadow_hostile = is_shadow_prefab(m.prefab) and m.hostile == true
                    if (m.targeting and d2 <= 484) or (shadow_hostile and d2 <= 484) or (m.hostile and d2 <= 196) then
                        any_threat = true; break
                    end
                end
            end
            if not any_threat then cleared, outcome, reason = true, "cleared", "threats_cleared" end
        elseif mode == "evade_and_escape" then
            if combat_rl.start_x == nil then combat_rl.start_x, combat_rl.start_z = px, pz end
            local active_s = t - (combat_rl.started_at or t)
            local bearing_ok = true
            if combat_rl.has_flee_bearing then
                local fdx, fdz = combat_rl.flee_dx or 0, combat_rl.flee_dz or 0
                local fmag = math.sqrt(fdx * fdx + fdz * fdz)
                if fmag > 1e-6 then
                    local proj = (px - (combat_rl.start_x or px)) * (fdx / fmag) + (pz - (combat_rl.start_z or pz)) * (fdz / fmag)
                    bearing_ok = (proj >= 6.0)
                end
            end
            local pursuing_or_close = elec_or_frozen or (not bearing_ok) or (active_s < 1.0)
            if not pursuing_or_close then
                for _, m in ipairs(mobs) do
                    if not m.dead and not m.sleeping and not is_normal_monkey_rec(m) then
                        local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                        if (m.targeting and d2 <= 484) or (m.hostile and d2 <= 196) then pursuing_or_close = true; break end
                    end
                end
            end
            if not pursuing_or_close then cleared, outcome, reason = true, "escaped", "pursuit_dropped" end
        end

        local hold, recovery_id = control_mod.hold_recovery(combat_rl, frame, px, pz, t, mode, cleared)
        combat_rl.recovery_id = recovery_id
        if hold then return false end
        local kills_n = #(combat_rl.kills_observed or {})
        local min_active_s = (mode == "evade_and_escape") and 1.0 or 0.3
        local shadow_tp_hold = (mode == "defend_only" and combat_rl.shadow_hold_until ~= nil and t < combat_rl.shadow_hold_until)
        local clear_debounce_s = (mode == "clear_hostiles" and kills_n == 0) and 1.5 or (shadow_tp_hold and 1.2 or 0.4)
        if cleared then
            if not combat_rl.clear_since then combat_rl.clear_since = t end
            if (t - combat_rl.clear_since) >= clear_debounce_s and (t - (combat_rl.started_at or 0)) >= min_active_s then
                local final_reason = (outcome == "targets_lost") and "targets_lost" or (async_reason or reason)
                crl_finish_encounter(outcome, final_reason)
                return true
            end
        else
            combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
        end
        return false
    end

    local function combat_rl_execute(resp, req_id)
        local combat = ctx.get_combat()
        local active = ctx.get_active()
        if not combat_rl.active or type(resp) ~= "table" or resp.ok ~= true or resp.active ~= true then return end
        if lifecycle() ~= "in_game" or rl_policy.active or (combat and combat.encounter) then return end
        if active and active.id ~= combat_rl.job_id and active.id ~= combat_rl.suspended_command_id then return end
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return end
        local ctrl = player.components and player.components.playercontroller
        if ctrl and ctrl.IsEnabled and not ctrl:IsEnabled() then return end
        local inv = player.replica and player.replica.inventory
        if not inv or not G.SendRPCToServer or not G.RPC or not G.ACTIONS then return end

        local t = now()
        local px, _, pz = player.Transform:GetWorldPosition()
        local panim = detect_anim(player, COMBAT_PLAYER_ANIMS)
        local busy = (ctrl and ctrl.IsBusy and ctrl:IsBusy() == true) or panim == "build_pre" or panim == "build_loop"
        local is_electrocuted = (panim == "shock" or panim == "shock_pst" or panim == "electrocute" or player:HasTag("electrocute") == true)
        local is_frozen = (player:HasTag("frozen") == true or panim == "frozen" or panim == "frozen_loop_pst")
        local in_light_live = (not player.IsInLight) or player:IsInLight() == true
        if in_light_live then
            combat_rl.dark_since = nil
        elseif combat_rl.dark_since == nil then
            combat_rl.dark_since = t
        end
        local dark_dur = combat_rl.dark_since and (t - combat_rl.dark_since) or 0.0
        local hands = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local head = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local body = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.BODY)
        local active_item = inv.GetActiveItem and inv:GetActiveItem()

        if combat_rl.pending_refuel then
            local pr = combat_rl.pending_refuel
            local verified, gone, extinguished = false, false, false
            local ptgt = pr.target
            if pr.kind == "carried" then
                if not ptgt or not ptgt:IsValid() then gone = true
                else
                    local cur_pct = combat_item_pct(ptgt)
                    verified = pr.pct0 ~= nil and cur_pct > pr.pct0 + 0.005
                end
            else
                if not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO") then gone = true
                else
                    local cur_r = lantern_light_radius(ptgt)
                    if cur_r <= 0.5 then extinguished = true
                    else verified = cur_r > (pr.r0 or 0) + 0.01 end
                end
            end
            local expired = pr.deadline and t >= pr.deadline and not busy
            if ((verified or gone or extinguished) and not busy) or expired then
                if verified and not busy then
                    combat_rl.refuel_completed_req_id = combat_rl.req_id
                    combat_rl.verb_cd[12] = math.max(combat_rl.verb_cd[12] or 0, t + 0.15)
                elseif (extinguished or expired) and not pr.superseded and pr.kind == "ground" and combat_rl.pursuing and combat_rl.pursuing_verb == 12 then
                    if not extinguished then combat_rl.verb_cd[12] = math.max(combat_rl.verb_cd[12] or 0, t + 1.0) end
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                combat_rl.pending_refuel = nil
                if combat_rl.pursuing and combat_rl.pursuing_verb == 12 then crl_clear_pursuit() end
            end
        end

        -- 15 Hz Pan Flute cast-lock: prevents DirectWalking / other verbs from self-cancelling PLAY
        -- until exact 0.1 charge drop, hitstun/freeze/electrocution, or bounded timeout!
        if ruins.reconcile_panflute_cast(G, combat_rl, t, busy, panim, is_electrocuted, is_frozen, combat_item_pct) then
            return
        end

        -- 15 Hz Craft cast-lock: prevents DirectWalking from self-cancelling MakeRecipeFromMenu
        -- (especially emergency CRAFT_TORCH during evade_and_escape) before build_pre finishes!
        if combat_rl.pending_craft then
            local pc = combat_rl.pending_craft
            local inv_ok_c, inv_d_c = pcall(inventory)
            local cur_cnt = (inv_ok_c and inv_d_c and inv_d_c.counts and inv_d_c.counts[pc.recipe]) or 0
            if ruins.reconcile_pending_craft(G, combat_rl, t, busy, panim, is_electrocuted, is_frozen, cur_cnt) then
                return
            end
        end

        if active_item then
            if t >= (combat_rl.active_clear_cd or 0) then
                local a_arm = COMBAT_ARMOR_STATS[active_item.prefab]
                local a_wpn = COMBAT_WEAPON_STATS[active_item.prefab]
                local auto_eq = (a_arm and ((a_arm.slot == "head" and not head) or (a_arm.slot == "body" and not body)))
                    or (a_wpn and not a_wpn.is_light and not hands)
                if auto_eq and G.RPC.EquipActiveItem then
                    G.SendRPCToServer(G.RPC.EquipActiveItem)
                elseif G.RPC.ReturnActiveItem then
                    G.SendRPCToServer(G.RPC.ReturnActiveItem)
                end
                combat_rl.active_clear_cd = t + 0.30
            end
            crl_apply_move(player, px, pz, tonumber(resp.move) or 0, tonumber(resp.move_dx) or 0, tonumber(resp.move_dz) or 0, req_id)
            return
        end

        if combat_rl.pending_toss then
            local pt = combat_rl.pending_toss
            if t > pt.expire then
                if pt.prev_hands and COMBAT_WEAPON_RESTORE[pt.prev_hands] and (not hands or hands.prefab == "torch") then
                    combat_rl.restore_hands = {prefab = pt.prev_hands, after = t, toss_confirm_by = t, attempts = 0}
                end
                combat_rl.pending_toss = nil
            elseif hands and hands.prefab == "torch" and not busy and G.ACTIONS.TOSS then
                if combat_rl.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); combat_rl.last_move = 0 end
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, pt.x, pt.z, nil, nil, true, 0, nil, nil, nil, false)
                if pt.prev_hands and COMBAT_WEAPON_RESTORE[pt.prev_hands] then
                    combat_rl.restore_hands = {prefab = pt.prev_hands, after = t + 0.25, toss_confirm_by = t + 0.55, attempts = 0}
                end
                combat_rl.pending_toss = nil
                crl_clear_pursuit()
                return
            else
                return
            end
        end

        local move = tonumber(resp.move) or 0
        local dx = tonumber(resp.move_dx) or 0
        local dz = tonumber(resp.move_dz) or 0
        local verb = tonumber(resp.verb) or 0
        local recovery_id = combat_rl.recovery_id
        if recovery_id then
            if combat_rl.pursuing_verb == 9 and tostring(combat_rl.pursuing_id) == recovery_id
                and t < (combat_rl.pursuing_deadline or 0) then return end
            verb, move = 9, 0
        elseif (verb == 0 or (combat_rl.mode == "evade_and_escape" and verb >= 20 and verb <= 43))
            and head and (head.prefab == "slurper" or head.prefab == "bat_boss" or head.prefab == "bat_boss_shadow")
            and not busy and not active_item and t >= (combat_rl.verb_cd[5] or 0) then
            -- Instant slurper-head survival reflex in ALL combat modes: strip latched head-mob on the run.
            verb = 5
        elseif (verb == 0 or (combat_rl.mode == "evade_and_escape" and verb >= 20 and verb <= 43))
            and not head and not busy and not active_item and t >= (combat_rl.verb_cd[3] or 0)
            and combat_find_best_armor(player, "head") ~= nil then
            -- Instant spare-helmet re-equip in ALL combat modes after a Slurper knocks off or breaks worn headgear.
            verb = 3
        elseif not busy and not active_item and not player:HasTag("attack")
            and not (verb == 3 or verb == 5 or verb == 6 or verb == 7 or verb == 13 or verb == 17) then
            -- Charlie prevention & emergency survival floor:
            -- 1. Never flee into darkness without portable light; in fight modes allow >= 2.2s before overriding weapon hands.
            -- 2. Eat carried quick-heals at <= 55 HP once clear of melee stunlock, or play Pan Flute against sleepable swarms.
            local light_verb = control_mod.eval_dark_escape_light(combat_rl.last_frame, combat_rl.mode, combat_rl.allow_craft, dark_dur)
            if light_verb ~= nil and t >= (combat_rl.verb_cd[light_verb] or 0) then
                verb = light_verb
            elseif (combat_rl.allow_heal or combat_rl.allow_panflute)
                and not (verb == 14 or verb == 15 or verb == 16) then
                local hp_rep = player.replica and player.replica.health
                local hp_now = hp_rep and hp_rep.GetCurrent and hp_rep:GetCurrent() or nil
                if combat_rl.allow_heal and t >= (combat_rl.verb_cd[14] or 0)
                    and control_mod.can_safe_quick_heal(combat_rl.last_frame, hp_now)
                    and combat_find_inv_best(player, COMBAT_QUICK_HEALS, false, 0.20) ~= nil then
                    verb = 14
                elseif combat_rl.allow_panflute and t >= (combat_rl.verb_cd[16] or 0)
                    and control_mod.eval_emergency_panflute(combat_rl.last_frame, hp_now)
                    and combat_find_inv_best(player, {panflute = 1}, false, ruins.panflute_min_pct(combat_rl)) ~= nil then
                    verb = 16
                end
            end
        end
        -- Immediate retargeting for hostile nightmare creatures after spawn/teleport:
        -- never wait for a hostile shadow to walk over and throw its first strike before closing in;
        -- passive sanity hallucinations (hostile=false, targeting=false) are never targeted.
        local shadow_retarget_id = nil
        if verb == 0 and combat_rl.mode ~= "evade_and_escape"
            and not busy and not active_item and not is_electrocuted and not is_frozen
            and not player:HasTag("attack") and control_mod.eval_shadow_retarget then
            local sv, stid = control_mod.eval_shadow_retarget(combat_rl.last_frame, combat_rl.mode, verb, combat_rl.last_slot_guids)
            if sv ~= nil then
                verb = sv
                shadow_retarget_id = stid
            end
        end
        -- Never swing a 10-dmg lantern (or bare fists) when carrying a real melee weapon (>= 25 dmg):
        -- drop the lit lantern first on dark shards (clear of webs) so the next tick equips hambat/spear.
        if combat_rl.mode ~= "evade_and_escape" and verb >= 20 and verb <= 35
            and not busy and not active_item and not player:HasTag("attack") then
            local best_w, best_dmg = combat_find_best_weapon(player)
            if best_w and best_dmg and best_dmg >= 25.0 then
                if hands and hands.prefab == "lantern" and combat_item_pct(hands) > 0.01 then
                    local fcur = combat_rl.last_frame
                    local dark_c = fcur and fcur.world and (fcur.world.shard == "caves" or (fcur.world.phase == "night" and not fcur.world.full_moon))
                    local glow_ok = fcur and fcur.p and ((fcur.p.glow_rem or 0) > 5.0 or fcur.p.head == "molehat" or fcur.p.body == "yellowamulet")
                    local near_web = fcur and control_mod.near_web_hazard and control_mod.near_web_hazard(fcur.hazards, px, pz, 10.0) or false
                    if (not dark_c or glow_ok) and t >= (combat_rl.verb_cd[1] or 0) then
                        verb = 1
                    elseif dark_c and not near_web and t >= (combat_rl.verb_cd[8] or 0)
                        and t >= ((combat_rl.last_lantern_pickup_t or -99) + 1.0) then
                        verb = 8
                    end
                elseif hands == nil and t >= (combat_rl.verb_cd[1] or 0) then
                    verb = 1
                end
            end
        end
        combat_rl.last_verb = verb

        local pv_cur = combat_rl.pursuing_verb
        local is_pickup_pursuit = combat_rl.pursuing and (pv_cur == 9 or pv_cur == 11 or (pv_cur and pv_cur >= 36 and pv_cur <= 43))
        if is_pickup_pursuit then
            local ptgt = combat_rl.pursuing_target
            local pid_str = combat_rl.pursuing_id and tostring(combat_rl.pursuing_id) or nil
            local completed = (not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO"))
            local stalled = combat_rl.pursuing_deadline and t >= combat_rl.pursuing_deadline and not busy
            if (completed and not busy) or stalled then
                if completed and pid_str and pv_cur and pv_cur >= 36 and pv_cur <= 43 and not combat_rl.loot_collected_set[pid_str] then
                    local meta = combat_rl.last_loot_meta and combat_rl.last_loot_meta[pid_str]
                    local pr_name = (meta and meta.prefab) or combat_rl.pursuing_prefab or (ptgt and ptgt.prefab)
                    local inv_ok2, inv_d2 = pcall(inventory)
                    local cur_cnt = (inv_ok2 and inv_d2 and inv_d2.counts and pr_name and inv_d2.counts[pr_name]) or 0
                    if pr_name and cur_cnt > (combat_rl.pursuing_prev_count or 0) then
                        combat_rl.loot_collected_set[pid_str] = true
                        combat_rl.loot_collected[#combat_rl.loot_collected + 1] = {
                            target_id = pid_str, prefab = pr_name, kind = meta and meta.kind or nil,
                        }
                        combat_rl.pending_pickup_credits = combat_rl.pending_pickup_credits or {}
                        combat_rl.pending_pickup_credits[pr_name] = (combat_rl.pending_pickup_credits[pr_name] or 0) + 1
                    end
                end
                if stalled and not completed then
                    combat_rl.verb_cd[pv_cur] = math.max(combat_rl.verb_cd[pv_cur] or 0, t + 1.0)
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                crl_clear_pursuit()
            end
        end

        local function crl_try_restore_hands(gate_attacks)
            if not combat_rl.restore_hands then return false end
            local rh = combat_rl.restore_hands
            local is_attack = gate_attacks and verb >= 20 and verb <= 35
            local awaiting = (not hands) or (hands.prefab == "torch")
            local it = awaiting and rl_find_inv_item(player, rh.prefab, false, rh.prefab == "lantern") or nil
            local exhausted = (rh.attempts or 0) >= 4 and t >= (rh.retry_at or 0)
            local overrides_hand = (verb == 1 or verb == 2 or verb == 6 or verb == 7)
            if exhausted or (not awaiting) or overrides_hand or (awaiting and not it) then
                combat_rl.restore_hands = nil
                return false
            end
            local pv = combat_rl.pursuing_verb
            local ground_pursuit = combat_rl.pursuing and (pv == 9 or pv == 11 or pv == 12 or (pv and pv >= 36 and pv <= 43))
            if ground_pursuit or player:HasTag("attack") or (combat_rl.action_hold_until and t < combat_rl.action_hold_until) then
                return is_attack and awaiting
            end
            local ready = (not hands and t >= rh.after) or (hands and hands.prefab == "torch" and t >= math.max(rh.after, rh.toss_confirm_by or 0))
            if ready and not busy and not active_item and it and G.ACTIONS.EQUIP and t >= (rh.retry_at or 0) then
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                rh.attempts = (rh.attempts or 0) + 1
                rh.retry_at = t + 0.25
            end
            return is_attack and awaiting
        end

        if req_id and combat_rl.move_hold_req_id and req_id <= combat_rl.move_hold_req_id then return end
        if verb == 0 or (verb >= 20 and verb <= 35) then
            if crl_try_restore_hands(true) then return end
        end

        local function can_see(e) return not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, e) == true end

        if verb == 0 then
            if move == 0 then
                if combat_rl.pursuing then
                    local pv = combat_rl.pursuing_verb
                    if pv == 12 then return end
                    if pv == 9 or pv == 11 or (pv and pv >= 36 and pv <= 43) then
                        local ptgt = combat_rl.pursuing_target
                        if ptgt and ptgt:IsValid() and not ptgt:HasTag("INLIMBO")
                            and (not combat_rl.pursuing_deadline or t < combat_rl.pursuing_deadline) then return end
                    elseif pv and pv >= 20 and pv <= 35 then
                        local ptgt = combat_rl.pursuing_target
                        if ptgt and ptgt:IsValid() and ptgt.Transform and not ptgt:HasTag("INLIMBO")
                            and not ptgt:HasTag("isdead") and not ptgt:HasTag("noattack") and not ptgt:HasTag("invisible")
                            and can_see(ptgt) then
                            local tx, _, tz = ptgt.Transform:GetWorldPosition()
                            local d_cur = math.sqrt((tx - px)^2 + (tz - pz)^2)
                            if combat_rl.pursuing_best_d == nil or d_cur < combat_rl.pursuing_best_d - 0.15 then
                                combat_rl.pursuing_best_d = d_cur
                                combat_rl.pursuing_progress_at = t
                            end
                            local progressing = player:HasTag("moving")
                                and combat_rl.pursuing_progress_at ~= nil
                                and (t - combat_rl.pursuing_progress_at) < 0.80
                            if player:HasTag("attack") or (combat_rl.pursuing_deadline and t < combat_rl.pursuing_deadline) or progressing then
                                return
                            end
                        end
                    end
                end
                if combat_rl.action_hold_until and t < combat_rl.action_hold_until then return end
            end
            crl_apply_move(player, px, pz, move, dx, dz, req_id)
            return
        end

        if verb >= 1 and verb <= 7 then
            crl_apply_move(player, px, pz, move, dx, dz, req_id)
            if active_item or busy then return end
            if verb == 1 and crl_verb_ready(1, 0.25) then
                local it, best_dmg, best_hits = combat_find_best_weapon(player)
                if it and G.ACTIONS.EQUIP then
                    local cur_st = hands and COMBAT_WEAPON_STATS[hands.prefab] or nil
                    local cur_is_melee = cur_st ~= nil and not cur_st.is_light and not cur_st.is_speed_tool
                    local cur_dmg, cur_hits = 0, 0
                    if cur_is_melee then cur_dmg, cur_hits = combat_weapon_eval(hands.prefab, combat_item_pct(hands)) end
                    if (not cur_is_melee) or (best_dmg > cur_dmg + 1e-6) or (math.abs(best_dmg - cur_dmg) <= 1e-6 and best_hits > cur_hits) then
                        combat_rl.restore_hands = nil
                        G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                    end
                end
            elseif verb == 2 and crl_verb_ready(2, 0.25) then
                local it, best_mult = combat_find_speed_item(player)
                local cur_st = hands and COMBAT_WEAPON_STATS[hands.prefab] or nil
                local cur_mult = (cur_st and cur_st.speed_mult) or 1.0
                if it and best_mult > cur_mult + 0.01 and G.ACTIONS.EQUIP then
                    combat_rl.restore_hands = nil
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 3 and (not head or (head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow")) and crl_verb_ready(3, 0.25) then
                local it, best_abs, best_pct = combat_find_best_armor(player, "head")
                if it and G.ACTIONS.EQUIP then
                    local head_ins = head and head.prefab == "eyebrellahat"
                    local body_as = (body and not COMBAT_BACKPACK_PREFABS[body.prefab] and body.prefab ~= "yellowamulet" and body.prefab ~= "raincoat") and COMBAT_ARMOR_STATS[body.prefab] or nil
                    local body_ok = (body_as ~= nil) and (combat_item_pct(body) > 0.0)
                    if not (head_ins and body_ok) then
                        local cur_as = (not head_ins and head) and COMBAT_ARMOR_STATS[head.prefab] or nil
                        local cur_abs = cur_as and cur_as.absorb or 0
                        local cur_pct = (cur_as and head) and combat_item_pct(head) or 0
                        local should_swap = (not cur_as) or cur_pct <= 0.0
                            or (best_abs > cur_abs + 0.01)
                            or (best_abs >= cur_abs - 0.01 and cur_pct < 0.25 and best_pct > cur_pct + 0.15)
                        if should_swap then G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
                    end
                end
            elseif verb == 4 and crl_verb_ready(4, 0.25) then
                local it, best_abs, best_pct = combat_find_best_armor(player, "body")
                if it and G.ACTIONS.EQUIP then
                    local is_pack = body and COMBAT_BACKPACK_PREFABS[body.prefab] == true
                    local is_special_body = body and (body.prefab == "yellowamulet" or body.prefab == "raincoat")
                    local head_as = (head and head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow" and head.prefab ~= "eyebrellahat") and COMBAT_ARMOR_STATS[head.prefab] or nil
                    local head_ok = (head_as ~= nil) and (combat_item_pct(head) > 0.0)
                    local blocked_by_pack = (combat_rl.preserve_backpack == true) and is_pack and head_ok
                    local blocked_by_special = is_special_body and head_ok
                    if not blocked_by_pack and not blocked_by_special then
                        local cur_as = (not is_pack and not is_special_body and body) and COMBAT_ARMOR_STATS[body.prefab] or nil
                        local cur_abs = cur_as and cur_as.absorb or 0
                        local cur_pct = (cur_as and body) and combat_item_pct(body) or 0
                        local should_swap = is_pack or is_special_body or (not cur_as) or cur_pct <= 0.0
                            or (best_abs > cur_abs + 0.01)
                            or (best_abs >= cur_abs - 0.01 and cur_pct < 0.25 and best_pct > cur_pct + 0.15)
                        if should_swap then
                            if is_pack then combat_rl.displaced_backpack_id = tostring(body.GUID) end
                            G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                        end
                    end
                end
            elseif verb == 5 and head and (head.prefab == "slurper" or head.prefab == "bat_boss" or head.prefab == "bat_boss_shadow") and crl_verb_ready(5, 0.25) then
                if G.ACTIONS.UNEQUIP then G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.UNEQUIP.code, head)
                elseif G.RPC.DropItemFromInvTile then G.SendRPCToServer(G.RPC.DropItemFromInvTile, head, false) end
            elseif verb == 6 and (not hands or hands.prefab ~= "lantern") and crl_verb_ready(6, 0.25) then
                local it = combat_find_inv_best(player, {lantern = 1}, false, 0.001)
                if it and G.ACTIONS.EQUIP then combat_rl.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            elseif verb == 7 and (not hands or hands.prefab ~= "torch") and crl_verb_ready(7, 0.25) then
                local it = combat_find_inv_best(player, {torch = 1}, false, 0.001)
                if it and G.ACTIONS.EQUIP then combat_rl.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            end
            return
        end

        if verb >= 20 and verb <= 35 then
            if combat_rl.mode == "evade_and_escape" then
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
                return
            end
            local slot_idx = verb - 19
            local tid = shadow_retarget_id
                or ((type(resp.target_id) == "string" or type(resp.target_id) == "number") and tostring(resp.target_id))
                or combat_rl.last_slot_guids[slot_idx]
            local target = tid and G.Ents[tonumber(tid)] or nil
            local stance = target and crl_mob_stance(tostring(target.GUID), target.prefab) or nil
            local normal_monkey_bystander = target and target.prefab == "monkey"
                and not target:HasTag("nightmare") and not combat_rl.target_set[tostring(target.GUID)]
            if target and target:IsValid() and target.Transform and target.prefab ~= "minotaur"
                and not normal_monkey_bystander and stance ~= "ignore" and stance ~= "safe"
                and not target:HasTag("INLIMBO") and not target:HasTag("isdead") and not target:HasTag("noattack")
                and not target:HasTag("invisible") and can_see(target) then
                local tx, _, tz = target.Transform:GetWorldPosition()
                local dist2 = (tx - px)^2 + (tz - pz)^2
                local pr = target.prefab
                local phys_r = (target.GetPhysicsRadius and target:GetPhysicsRadius(0.5)) or 0.5
                local melee_r = 2.0 + phys_r
                local frame_cur = combat_rl.last_frame
                local on_web_cur = (frame_cur and frame_cur.p and frame_cur.p.on_web == true) or false
                if combat_rl.mode ~= "engage_target" and dist2 > melee_r * melee_r
                    and control_mod.should_block_web_chase(frame_cur and frame_cur.hazards, px, pz, tx, tz, on_web_cur) then
                    crl_apply_move(player, px, pz, move, dx, dz, req_id)
                    return
                end
                local can_chain = player:HasTag("attack") and dist2 <= melee_r * melee_r
                if busy and not can_chain then return end
                local is_neutral = COMBAT_NEUTRAL_FORCE[pr]
                    or (pr == "pigman" and not target:HasTag("werepig") and not target:HasTag("monster"))
                    or (pr == "monkey" and not target:HasTag("nightmare"))
                local force_atk = is_neutral == true
                if combat_rl.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); combat_rl.last_move = 0 end
                if can_chain then
                    G.SendRPCToServer(G.RPC.AttackButton, target, force_atk, nil, false, true)
                elseif combat_rl.pursuing_id ~= target.GUID or not player:HasTag("moving") or t >= (combat_rl.atk_retry or 0) then
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.ATTACK.code, tx, tz, target, true, force_atk and 2 or 0, true, nil, nil, false)
                    combat_rl.atk_retry = t + 0.35
                end
                if combat_rl.tracked_mobs[tostring(target.GUID)] then
                    combat_rl.tracked_mobs[tostring(target.GUID)].was_attacked = true
                end
                if is_shadow_prefab(pr) then
                    combat_rl.shadow_hold_until = math.max(combat_rl.shadow_hold_until or 0, t + 1.5)
                end
                crl_clear_pursuit()
                combat_rl.pursuing, combat_rl.pursuing_id, combat_rl.pursuing_verb, combat_rl.pursuing_target = true, target.GUID, verb, target
                combat_rl.pursuing_deadline = t + 0.50
                combat_rl.pursuing_best_d = math.sqrt(dist2)
                combat_rl.pursuing_progress_at = t
            else
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
            end
            return
        end

        if verb == 12 and combat_rl.pending_refuel then return end
        if (verb == 9 or verb == 11 or (verb >= 36 and verb <= 43)) and combat_rl.pursuing and combat_rl.pursuing_verb == verb
            and t < (combat_rl.verb_cd[verb] or 0) then return end

        local dispatched_non_loco = false
        local function crl_commit_non_loco(keep_walk)
            dispatched_non_loco = true
            crl_release_attack()
            if combat_rl.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); combat_rl.last_move = 0 end
            if not keep_walk and combat_rl.pursuing and G.ACTIONS.WALKTO then
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
            crl_clear_pursuit()
        end

        if verb >= 36 and verb <= 43 then
            if combat_rl.mode == "evade_and_escape" then
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
                return
            end
        end
        if (verb == 9 or verb == 11) and combat_rl.mode == "evade_and_escape" and not recovery_id then
            crl_apply_move(player, px, pz, move, dx, dz, req_id)
            return
        end
        if verb >= 36 and verb <= 43 and not busy and not player:HasTag("attack") and t >= (combat_rl.verb_cd[verb] or 0) then
            local loot_idx = verb - 35
            local lid = (type(resp.loot_target_id) == "string" or type(resp.loot_target_id) == "number") and tostring(resp.loot_target_id)
                or ((type(resp.target_id) == "string" or type(resp.target_id) == "number") and tostring(resp.target_id))
                or combat_rl.last_loot_guids[loot_idx]
            local l_ent = lid and G.Ents[tonumber(lid)] or nil
            local l_meta = lid and combat_rl.last_loot_meta and combat_rl.last_loot_meta[lid] or nil
            local lmode = combat_rl.loot_mode or "urgent_only"
            local lm_urgent = (lmode == "urgent_only" or lmode == "wanted" or lmode == "all_drops")
            local lm_wanted = (lmode == "wanted" or lmode == "all_drops")
            local loot_allowed = (l_meta ~= nil) and (l_meta.can_pickup_now == true) and (
                (l_meta.kind == 0 or l_meta.dropped_gear == true)
                or (l_meta.urgent == true and lm_urgent)
                or (l_meta.wanted == true and lm_wanted)
            )
            local function has_live_room(item_ent)
                local pr_i = item_ent.prefab
                local main_used_l, ov_free_l = 0, 0
                local has_stk_room = false
                local function chk_stk(it)
                    if it and it:IsValid() and it.prefab == pr_i then
                        local stk = it.replica and it.replica.stackable
                        if stk then
                            if stk.IsFull then if not stk:IsFull() then has_stk_room = true end
                            elseif stk.MaxSize and (combat_item_stack(it) < (stk:MaxSize() or 1)) then has_stk_room = true end
                        end
                    end
                end
                if inv.GetItems then
                    for _, it in pairs(inv:GetItems() or {}) do
                        if it and it:IsValid() then main_used_l = main_used_l + 1 end
                        chk_stk(it)
                    end
                end
                local ov_l = inv.GetOverflowContainer and inv:GetOverflowContainer()
                if ov_l and ov_l.GetItems then
                    local ov_u = 0
                    for _, it in pairs(ov_l:GetItems() or {}) do
                        if it and it:IsValid() then ov_u = ov_u + 1 end
                        chk_stk(it)
                    end
                    local ov_s = (ov_l.GetNumSlots and ov_l:GetNumSlots()) or 0
                    if ov_s > 0 then
                        ov_free_l = math.max(0, ov_s - ov_u)
                        if ov_l.IsFull and ov_l:IsFull() then ov_free_l = 0 end
                    end
                end
                local m_slots = (inv.GetNumSlots and inv:GetNumSlots()) or 15
                local m_free = math.max(0, m_slots - main_used_l)
                if inv.IsFull and inv:IsFull() then m_free = 0 end
                if COMBAT_BACKPACK_PREFABS[pr_i] then return m_free > 0 or (body == nil) end
                local is_stk = (item_ent.replica and item_ent.replica.stackable ~= nil)
                    or (item_ent.HasTag and item_ent:HasTag("stackable") == true)
                    or (COMBAT_SUPPLY_PREFABS[pr_i] == true)
                return (m_free + ov_free_l) > 0 or (is_stk and has_stk_room)
            end
            if loot_allowed and l_ent and l_ent:IsValid() and l_ent.Transform and not l_ent:HasTag("INLIMBO")
                and not l_ent:HasTag("animal") and not l_ent:HasTag("bird")
                and can_see(l_ent) and has_live_room(l_ent) and G.ACTIONS.PICKUP then
                local ex, _, ez = l_ent.Transform:GetWorldPosition()
                if ((ex - px)^2 + (ez - pz)^2) <= 64.0 then
                    local same_retry = combat_rl.pursuing and combat_rl.pursuing_verb == verb and combat_rl.pursuing_id == l_ent.GUID
                    local prev_dl = same_retry and combat_rl.pursuing_deadline or nil
                    local prev_cnt = same_retry and combat_rl.pursuing_prev_count or nil
                    if prev_cnt == nil then
                        local inv_ok3, inv_d3 = pcall(inventory)
                        prev_cnt = (inv_ok3 and inv_d3 and inv_d3.counts and inv_d3.counts[l_ent.prefab]) or 0
                    end
                    crl_verb_ready(verb, 0.35)
                    crl_commit_non_loco(same_retry)
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, l_ent, true, 0, nil, nil, nil, false)
                    combat_rl.pursuing, combat_rl.pursuing_id, combat_rl.pursuing_verb, combat_rl.pursuing_target = true, l_ent.GUID, verb, l_ent
                    combat_rl.pursuing_prefab, combat_rl.pursuing_prev_count = l_ent.prefab, prev_cnt
                    combat_rl.pursuing_deadline = prev_dl or (t + 2.5)
                    combat_rl.move_hold_req_id = combat_rl.req_id
                end
            end
        elseif verb == 8 and not busy and not active_item and t >= (combat_rl.verb_cd[8] or 0) then
            local mobs_vis = combat_rl.last_frame and type(combat_rl.last_frame.mobs) == "table" and #combat_rl.last_frame.mobs > 0
            if mobs_vis and t >= ((combat_rl.last_lantern_pickup_t or -99) + 1.0) then
                local it = rl_find_inv_item(player, "lantern", true, true)
                if it then
                    crl_verb_ready(8, 1.0)
                    combat_rl.last_lantern_drop_t = t
                    combat_rl.verb_cd[9] = math.max(combat_rl.verb_cd[9] or 0, t + 1.0)
                    crl_commit_non_loco(false)
                    combat_rl.ground_lantern_id = tostring(it.GUID)
                    combat_rl.dropped_lantern_id = tostring(it.GUID)
                    if combat_rl.restore_hands then
                        if combat_rl.restore_hands.prefab == "lantern" then combat_rl.restore_hands = nil
                        else combat_rl.restore_hands.after = math.max(combat_rl.restore_hands.after, t + 0.25) end
                    end
                    combat_rl.move_hold_req_id = combat_rl.req_id
                    G.SendRPCToServer(G.RPC.DropItemFromInvTile, it, false)
                end
            end
        elseif verb == 9 and not busy and t >= (combat_rl.verb_cd[9] or 0) then
            if t >= ((combat_rl.last_lantern_drop_t or -99) + 1.0) then
                local gl = rl_find_nearest(px, pz, recovery_id and 24 or 3.5, function(e)
                    return e.prefab == "lantern" and can_see(e) and (not recovery_id or tostring(e.GUID) == recovery_id)
                end)
                if gl and G.ACTIONS.PICKUP then
                    local same_retry = combat_rl.pursuing and combat_rl.pursuing_verb == 9 and combat_rl.pursuing_id == gl.GUID
                    local prev_dl = same_retry and combat_rl.pursuing_deadline or nil
                    crl_verb_ready(9, 0.35)
                    combat_rl.last_lantern_pickup_t = t
                    combat_rl.verb_cd[8] = math.max(combat_rl.verb_cd[8] or 0, t + 1.0)
                    crl_commit_non_loco(same_retry)
                    local ex, _, ez = gl.Transform:GetWorldPosition()
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gl, true, 0, nil, nil, nil, false)
                    combat_rl.pursuing, combat_rl.pursuing_id, combat_rl.pursuing_verb, combat_rl.pursuing_target = true, gl.GUID, 9, gl
                    combat_rl.pursuing_deadline = prev_dl or (t + (recovery_id and 4.5 or 2.5))
                    combat_rl.move_hold_req_id = combat_rl.req_id
                end
            end
        elseif verb == 10 and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[10] or 0) then
            if not control_mod.can_toss_torch(combat_rl.last_frame, combat_rl.mode) then
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
                return
            end
            local ux, uz, dist = dx, dz, 4.0
            if move <= 0 or (ux * ux + uz * uz) < 0.01 then
                local rot_rad = -math.rad(player.Transform:GetRotation() or 0)
                ux, uz, dist = math.cos(rot_rad), math.sin(rot_rad), 1.5
            end
            local map = G.TheWorld and G.TheWorld.Map
            local tx, tz = px + ux * dist, pz + uz * dist
            if map and map.IsPassableAtPoint then
                for _, scale in ipairs({1.0, 0.75, 0.5, 0.25, 0.0}) do
                    local cx, cz = px + ux * dist * scale, pz + uz * dist * scale
                    if map:IsPassableAtPoint(cx, 0, cz) then tx, tz = cx, cz; break end
                end
            end
            if hands and hands.prefab == "torch" and G.ACTIONS.TOSS then
                crl_verb_ready(10, 0.50)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, tx, tz, nil, nil, true, 0, nil, nil, nil, false)
                if combat_rl.restore_hands then combat_rl.restore_hands.after = math.max(combat_rl.restore_hands.after, t + 0.25) end
            else
                local torch_item = rl_find_inv_item(player, "torch", false, true)
                if torch_item and G.ACTIONS.EQUIP then
                    local prev_prefab = (hands and hands.prefab) or (combat_rl.restore_hands and combat_rl.restore_hands.prefab) or nil
                    crl_verb_ready(10, 0.50)
                    crl_commit_non_loco(false)
                    combat_rl.restore_hands = nil
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, torch_item)
                    combat_rl.pending_toss = {x = tx, z = tz, expire = t + 0.9, prev_hands = prev_prefab}
                end
            end
        elseif verb == 11 and not busy and not player:HasTag("attack") and t >= (combat_rl.verb_cd[11] or 0) then
            local gt = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "torch" and not e:HasTag("FX") and not e:HasTag("activeprojectile") and can_see(e) end)
            if gt and G.ACTIONS.PICKUP then
                local same_retry = combat_rl.pursuing and combat_rl.pursuing_verb == 11 and combat_rl.pursuing_id == gt.GUID
                local prev_dl = same_retry and combat_rl.pursuing_deadline or nil
                crl_verb_ready(11, 0.35)
                crl_commit_non_loco(same_retry)
                local ex, _, ez = gt.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gt, true, 0, nil, nil, nil, false)
                combat_rl.pursuing, combat_rl.pursuing_id, combat_rl.pursuing_verb, combat_rl.pursuing_target = true, gt.GUID, 11, gt
                combat_rl.pursuing_deadline = prev_dl or (t + 2.5)
                combat_rl.move_hold_req_id = combat_rl.req_id
            end
        elseif verb == 12 and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[12] or 0) then
            local stale_refuel = req_id and combat_rl.refuel_completed_req_id and req_id <= combat_rl.refuel_completed_req_id
            local bulb = (not stale_refuel) and rl_find_inv_item(player, "lightbulb", false, false) or nil
            local bulb_wet = bulb and ((bulb.GetIsWet and bulb:GetIsWet() == true) or (bulb.HasTag and bulb:HasTag("wet") == true)) or false
            local refuel_act = (bulb_wet and G.ACTIONS.ADDWETFUEL) or G.ACTIONS.ADDFUEL
            if bulb and refuel_act then
                local lamp = rl_find_inv_item(player, "lantern", true, false)
                local lamp_pct0 = lamp and combat_item_pct(lamp) or nil
                if lamp and G.RPC.ControllerUseItemOnItemFromInvTile and (lamp_pct0 == nil or lamp_pct0 < 0.995) then
                    crl_verb_ready(12, 0.25)
                    crl_commit_non_loco(false)
                    combat_rl.pending_refuel = {kind = "carried", target = lamp, pct0 = lamp_pct0, deadline = t + 1.0}
                    G.SendRPCToServer(G.RPC.ControllerUseItemOnItemFromInvTile, refuel_act.code, lamp, bulb)
                    combat_rl.move_hold_req_id = combat_rl.req_id
                    combat_rl.action_hold_until = t + 0.30
                else
                    local gl = rl_find_nearest(px, pz, 3.5, function(e)
                        if e.prefab ~= "lantern" or not can_see(e) then return false end
                        local r = lantern_light_radius(e)
                        local pct = (r - 3) / 2
                        return r > 0.5 and pct >= 0.015 and pct < 0.995
                    end)
                    if gl and G.RPC.ControllerUseItemOnSceneFromInvTile then
                        local gl_r = lantern_light_radius(gl)
                        crl_verb_ready(12, 0.25)
                        crl_commit_non_loco(false)
                        G.SendRPCToServer(G.RPC.ControllerUseItemOnSceneFromInvTile, refuel_act.code, bulb, gl)
                        combat_rl.pending_refuel = {kind = "ground", target = gl, r0 = gl_r, deadline = t + 2.5}
                        combat_rl.pursuing, combat_rl.pursuing_id, combat_rl.pursuing_verb, combat_rl.pursuing_target = true, gl.GUID, 12, gl
                        combat_rl.pursuing_deadline = t + 2.5
                        combat_rl.move_hold_req_id = combat_rl.req_id
                    end
                end
            end
        elseif verb == 13 and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[13] or 0) then
            local ws = world_state()
            local needs_light = (ws.shard == "caves") or (ws.phase == "night" and not ws.isfullmoon)
            local glow_rem_now = detect_player_glow_rem(player, px, pz, G.TheSim and G.TheSim:FindEntities(px, 0, pz, 4) or nil)
            local in_light_now = (player.IsInLight and player:IsInLight() == true)
                or (player.LightWatcher and player.LightWatcher.IsInLight and player.LightWatcher:IsInLight() == true)
            local hands_pf = hands and hands.prefab or nil
            local hands_free_lit = in_light_now and hands_pf ~= "lantern" and hands_pf ~= "torch" and combat_rl.mode ~= "evade_and_escape"
            local it = (needs_light and glow_rem_now <= 22.0 and not hands_free_lit)
                and combat_find_inv_best(player, COMBAT_GLOW_FOODS, false, 0.20) or nil
            if it and G.ACTIONS.EAT then
                crl_verb_ready(13, 2.0)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.30
            end
        elseif verb == 14 and combat_rl.allow_heal and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[14] or 0) then
            local it = combat_find_inv_best(player, COMBAT_QUICK_HEALS, false, 0.20)
            if it and G.ACTIONS.EAT then
                crl_verb_ready(14, 1.25)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.30
            end
        elseif verb == 15 and combat_rl.allow_heal and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[15] or 0) then
            local it = combat_find_inv_best(player, COMBAT_MEAT_HEALS, false, 0.20)
            if it and G.ACTIONS.EAT then
                crl_verb_ready(15, 0.65)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.45
            end
        elseif verb == 16 and combat_rl.allow_panflute and not busy and not active_item and t >= (combat_rl.verb_cd[16] or 0) then
            -- PLAY_PANFLUTE: never waste a charge on immune shadows (crawlinghorror/terrorbeak/nightmare),
            -- and during evade_and_escape only stop to play when actually swarmed by sleepable mobs;
            -- enforce hard last-charge reserve (>= 15% unless use_last_panflute) + 15 Hz cast-lock.
            if not control_mod.has_sleepable_panflute_target(combat_rl.last_frame, 14.5)
                or (combat_rl.mode == "evade_and_escape" and not control_mod.eval_emergency_panflute(combat_rl.last_frame, nil)) then
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
                return
            end
            local it = combat_find_inv_best(player, {panflute = 1}, false, ruins.panflute_min_pct(combat_rl))
            if it and G.ACTIONS.PLAY then
                local pct_before = combat_item_pct(it)
                crl_verb_ready(16, 1.2)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.PLAY.code, it)
                ruins.start_panflute_cast(G, combat_rl, it, pct_before, t)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 1.80
            end
        elseif (verb == 17 or verb == 18 or verb == 19) and combat_rl.allow_craft and not busy and not player:HasTag("attack") and t >= (combat_rl.verb_cd[verb] or 0) then
            local builder = player.replica and player.replica.builder
            if builder and not (builder.IsBusy and builder:IsBusy()) and G.AllRecipes then
                local inv_ok, inv_data = pcall(inventory)
                local counts = (inv_ok and inv_data and inv_data.counts) or {}
                local rec_to_make, rec_name = nil, nil
                if verb == 17 then
                    if combat_can_craft_recipe(builder, "torch", counts, 0, "twigs", 2) and (counts.cutgrass or 0) >= 2 and G.AllRecipes.torch then
                        rec_to_make, rec_name = G.AllRecipes.torch, "torch"
                    end
                elseif verb == 18 then
                    local is_pack = body and COMBAT_BACKPACK_PREFABS[body.prefab] == true
                    local is_special_body = body and (body.prefab == "yellowamulet" or body.prefab == "raincoat")
                    local head_as = (head and head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow" and head.prefab ~= "eyebrellahat") and COMBAT_ARMOR_STATS[head.prefab] or nil
                    local body_as = (not is_pack and not is_special_body and body) and COMBAT_ARMOR_STATS[body.prefab] or nil
                    local head_pct_now = head_as and combat_item_pct(head) or 0.0
                    local body_pct_now = body_as and combat_item_pct(body) or 0.0
                    local has_usable_spare = false
                    local function chk_arm_spare(it)
                        if it and it:IsValid() and COMBAT_ARMOR_STATS[it.prefab] and combat_item_pct(it) >= 0.25 then
                            has_usable_spare = true
                        end
                    end
                    if inv and inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do chk_arm_spare(it) end end
                    local ov_a = inv and inv.GetOverflowContainer and inv:GetOverflowContainer()
                    if ov_a and ov_a.GetItems then for _, it in pairs(ov_a:GetItems() or {}) do chk_arm_spare(it) end end
                    local already_armored = (head_pct_now >= 0.35) or (body_pct_now >= 0.35) or has_usable_spare
                    local head_ok = (head_as ~= nil) and (head_pct_now > 0.0)
                    local can_body_craft = ((not combat_rl.preserve_backpack) or (not is_pack) or (not head_ok))
                        and (not (is_special_body and head_ok))
                    if not already_armored then
                        if combat_can_craft_recipe(builder, "footballhat", counts, 1, "pigskin", 1) then
                            if (counts.rope or 0) >= 1 and G.AllRecipes.footballhat then rec_to_make, rec_name = G.AllRecipes.footballhat, "footballhat"
                            elseif (counts.cutgrass or 0) >= 3 and G.AllRecipes.rope then rec_to_make, rec_name = G.AllRecipes.rope, "rope" end
                        elseif can_body_craft and combat_can_craft_recipe(builder, "armorwood", counts, 2, "log", 8) then
                            if (counts.rope or 0) >= 2 and G.AllRecipes.armorwood then rec_to_make, rec_name = G.AllRecipes.armorwood, "armorwood"
                            elseif (counts.cutgrass or 0) >= 3 and G.AllRecipes.rope then rec_to_make, rec_name = G.AllRecipes.rope, "rope" end
                        elseif can_body_craft and combat_can_craft_recipe(builder, "armorgrass", counts, 0, "cutgrass", 10) and (counts.twigs or 0) >= 2 and G.AllRecipes.armorgrass then
                            rec_to_make, rec_name = G.AllRecipes.armorgrass, "armorgrass"
                        end
                    end
                elseif verb == 19 then
                    -- Fresh-weapon floor fix: stale Ham Bat (< 50% freshness / < 44 dmg) must NOT block CRAFT_WEAPON!
                    local has_good_wpn = false
                    if hands and hands:IsValid() then
                        local hpct = combat_item_pct(hands)
                        local hd, hh, hst = combat_weapon_eval(hands.prefab, hpct)
                        if hst and ruins.is_weapon_good_for_craft_guard(hands.prefab, hpct, hd, hh, hst.is_light, hst.is_speed_tool) then
                            has_good_wpn = true
                        end
                    end
                    if not has_good_wpn then
                        local function chk_wpn_spare(it)
                            if not (it and it:IsValid()) then return end
                            local wpct = combat_item_pct(it)
                            local wd, wh, wst = combat_weapon_eval(it.prefab, wpct)
                            if wst and ruins.is_weapon_good_for_craft_guard(it.prefab, wpct, wd, wh, wst.is_light, wst.is_speed_tool) then
                                has_good_wpn = true
                            end
                        end
                        if inv and inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do chk_wpn_spare(it) end end
                        local ov_w = inv and inv.GetOverflowContainer and inv:GetOverflowContainer()
                        if ov_w and ov_w.GetItems then for _, it in pairs(ov_w:GetItems() or {}) do chk_wpn_spare(it) end end
                    end
                    if not has_good_wpn then
                        if combat_can_craft_recipe(builder, "hambat", counts, 0, "pigskin", 1) and (counts.twigs or 0) >= 2 and (counts.meat or 0) >= 2 and G.AllRecipes.hambat then
                            rec_to_make, rec_name = G.AllRecipes.hambat, "hambat"
                        elseif combat_can_craft_recipe(builder, "spear", counts, 1, "twigs", 2) and (counts.flint or 0) >= 1 then
                            if (counts.rope or 0) >= 1 and G.AllRecipes.spear then rec_to_make, rec_name = G.AllRecipes.spear, "spear"
                            elseif (counts.cutgrass or 0) >= 3 and G.AllRecipes.rope then rec_to_make, rec_name = G.AllRecipes.rope, "rope" end
                        elseif combat_can_craft_recipe(builder, "axe", counts, 0, "twigs", 1) and (counts.flint or 0) >= 1 and G.AllRecipes.axe then
                            rec_to_make, rec_name = G.AllRecipes.axe, "axe"
                        elseif combat_can_craft_recipe(builder, "pickaxe", counts, 0, "twigs", 2) and (counts.flint or 0) >= 2 and G.AllRecipes.pickaxe then
                            rec_to_make, rec_name = G.AllRecipes.pickaxe, "pickaxe"
                        end
                    end
                end
                if rec_to_make and rec_to_make.rpc_id ~= nil then
                    crl_verb_ready(verb, 0.60)
                    crl_commit_non_loco(false)
                    combat_rl.pending_craft = {
                        recipe = rec_name, prev_count = counts[rec_name] or 0,
                        step = combat_rl.step or 0, started_at = t,
                        start_deadline = t + 0.40, deadline = t + 1.60,
                        saw_busy = false, busy_ended_at = nil,
                    }
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, rec_to_make.rpc_id)
                    combat_rl.move_hold_req_id = combat_rl.req_id
                    combat_rl.action_hold_until = t + 0.35
                end
            end
        end

        if dispatched_non_loco then
            if combat_rl.restore_hands and verb ~= 8 and verb ~= 10 then
                combat_rl.restore_hands.after = math.max(combat_rl.restore_hands.after, t + 0.15)
            end
        else
            crl_try_restore_hands(false)
        end
    end

    local function crl_pick_flee_bearing(px, pz, threat_sum_x, threat_sum_z, threat_n, hazards, mobs, prev_dx, prev_dz)
        if not threat_n or threat_n <= 0 then
            if type(prev_dx) == "number" and type(prev_dz) == "number" and (prev_dx * prev_dx + prev_dz * prev_dz) > 0.25 then
                threat_sum_x, threat_sum_z, threat_n = px - prev_dx * 8.0, pz - prev_dz * 8.0, 1
            else
                return 0, 0, false
            end
        end
        local away_x = px - (threat_sum_x / threat_n)
        local away_z = pz - (threat_sum_z / threat_n)
        local alen = math.sqrt(away_x * away_x + away_z * away_z)
        if alen > 1e-3 then
            away_x, away_z = away_x / alen, away_z / alen
        else
            away_x, away_z = 1.0, 0.0
        end
        local wmap = G.TheWorld and G.TheWorld.Map
        local creep = G.TheWorld and G.TheWorld.GroundCreep
        local web_pts = {}
        if type(hazards) == "table" then
            for _, h in ipairs(hazards) do
                if h and h.prefab == "dropperweb" then web_pts[#web_pts + 1] = {h.x or 0, h.z or 0} end
            end
        elseif G.TheSim and G.TheSim.FindEntities then
            for _, e in ipairs(G.TheSim:FindEntities(px, 0, pz, 26)) do
                if e and e:IsValid() and e.prefab == "dropperweb" and e.Transform then
                    local wx, _, wz = e.Transform:GetWorldPosition()
                    web_pts[#web_pts + 1] = {wx, wz}
                end
            end
        end
        if wmap and wmap.IsPassableAtPoint then
            local passable_fn = function(cx, cz)
                local ok_p, pass = pcall(wmap.IsPassableAtPoint, wmap, cx, 0, cz)
                return ok_p and pass == true
            end
            local web_fn = (creep and creep.OnCreep) and function(cx, cz)
                local ok_w, on_web = pcall(creep.OnCreep, creep, cx, 0, cz)
                return ok_w and on_web == true
            end or nil
            return control_mod.pick_passable_flee_bearing(px, pz, away_x, away_z, passable_fn, web_fn, web_pts, mobs, prev_dx, prev_dz)
        end
        return away_x, away_z, true
    end

    local function combat_rl_tick()
        if not combat_rl.active then return end
        local lc = lifecycle()
        if lc ~= "in_game" then
            if lc == "ghost" then crl_finish_encounter("death", "player_died")
            else crl_finish_encounter("cancelled", "left_world") end
            return
        end
        local combat = ctx.get_combat()
        local combat_api = ctx.get_combat_api()
        if (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused()) then
            if combat_rl.last_move ~= 0 or combat_rl.pursuing then crl_release_movement(false) end
            return
        end
        local active = ctx.get_active()
        if rl_policy.active or (combat and combat.encounter) then return end
        if active and active.id ~= combat_rl.job_id and active.id ~= combat_rl.suspended_command_id then return end
        if G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        local t = now()
        if (combat_rl.last_move ~= 0 or combat_rl.pursuing or combat_rl.pending_toss ~= nil)
            and combat_rl.last_ok_at and (t - combat_rl.last_ok_at) >= 1.0 then
            crl_release_movement()
        end
        if combat_rl.backend ~= "lua" and is_mcp then
            if combat_rl.inflight_count >= 4 and combat_rl.inflight_at and (t - combat_rl.inflight_at) < 1.5 then return end
            if combat_rl.inflight_at and (t - combat_rl.inflight_at) >= 1.5 then combat_rl.inflight_count = 0 end
        end
        local rpcs = combat_rl.rpcs
        combat_rl.rpcs = {}
        combat_rl.step = combat_rl.step + 1
        local frame = build_combat_frame(lc, rpcs, combat_rl.step)
        if not frame then return end
        combat_rl.last_frame = frame
        local pending_handoff = combat_rl.pending_async_handoff
        combat_rl.pending_async_handoff = nil
        if crl_check_handoff(frame, pending_handoff) then return end

        -- Mid-fight escalation: if a defend_only self-defense encounter snowballs into a gang-up,
        -- Rook overlap, Nightmare Monkey pack, tentacle hazard, or low-HP multi-mob stunlock,
        -- immediately transition to evade_and_escape with a web-avoiding flee bearing.
        if combat_rl.mode == "defend_only" and combat_rl.job_id == nil then
            local need_flee, tx_sum, tz_sum, t_n = control_mod.eval_midfight_flee(frame)
            if need_flee then
                local fpx, fpz = (frame.p and frame.p.x) or 0, (frame.p and frame.p.z) or 0
                local fdx, fdz, has_flee = crl_pick_flee_bearing(fpx, fpz, tx_sum, tz_sum, t_n, frame.hazards, frame.mobs, nil, nil)
                combat_rl.mode = "evade_and_escape"
                combat_rl.flee_dx, combat_rl.flee_dz, combat_rl.has_flee_bearing = fdx, fdz, has_flee
                combat_rl.flee_refresh_t = t
                combat_rl.flee_prog_x, combat_rl.flee_prog_z, combat_rl.flee_prog_t = fpx, fpz, t
                combat_rl.start_x, combat_rl.start_z = fpx, fpz
                combat_rl.loot_mode = "none"
                combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
                combat_rl.timeout_seconds = math.min(combat_rl.timeout_seconds or 90, (t - (combat_rl.started_at or t)) + 20)
                crl_release_attack()
                crl_clear_pursuit(true)
                if type(frame.goal) == "table" then
                    frame.goal.mode = "evade_and_escape"
                    frame.goal.flee_dx, frame.goal.flee_dz = r3(fdx), r3(fdz)
                    frame.goal.flee_bearing = has_flee and {x = r3(fdx), z = r3(fdz)} or nil
                    frame.goal.has_flee_bearing = has_flee
                    frame.goal.loot_mode = "none"
                    frame.goal.loot_mode_urgent = false
                    frame.goal.loot_mode_wanted = false
                end
                local player = G.ThePlayer
                local dark_shard = (frame.world and (frame.world.shard == "caves" or (frame.world.phase == "night" and not frame.world.full_moon)))
                if dark_shard and player and player:IsValid() and G.ACTIONS and G.ACTIONS.EQUIP and G.RPC and G.RPC.UseItemFromInvTile then
                    local hp_f = frame.p and frame.p.hands
                    local glow_ok = (frame.p and frame.p.glow_rem or 0) > 5.0
                    if hp_f ~= "lantern" and hp_f ~= "torch" and not glow_ok then
                        local light_it = rl_find_inv_item(player, "lantern", false, true)
                            or rl_find_inv_item(player, "torch", false, true)
                        if light_it then
                            combat_rl.restore_hands = nil
                            pcall(G.SendRPCToServer, G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, light_it)
                        end
                    end
                end
            end
        end

        -- Dynamic chasm-aware flee bearing: never let evade_and_escape pin Wilson against an
        -- IMPASSABLE chasm cliff or run headfirst into a fresh Ruins pack on a stale static bearing.
        if combat_rl.mode == "evade_and_escape" and frame.p then
            local fpx, fpz = frame.p.x or 0, frame.p.z or 0
            if combat_rl.flee_prog_x == nil then
                combat_rl.flee_prog_x, combat_rl.flee_prog_z, combat_rl.flee_prog_t = fpx, fpz, t
            elseif ((fpx - combat_rl.flee_prog_x)^2 + (fpz - combat_rl.flee_prog_z)^2) >= 2.25 then
                combat_rl.flee_prog_x, combat_rl.flee_prog_z, combat_rl.flee_prog_t = fpx, fpz, t
            end
            local stalled = (t - (combat_rl.flee_prog_t or t)) >= 0.45
            local fwd_blocked = false
            local wmap = G.TheWorld and G.TheWorld.Map
            if combat_rl.has_flee_bearing and wmap and wmap.IsPassableAtPoint then
                local cfdx, cfdz = combat_rl.flee_dx or 0, combat_rl.flee_dz or 0
                for _, d_chk in ipairs({ 3, 6, 9 }) do
                    local ok_c, pass_c = pcall(wmap.IsPassableAtPoint, wmap, fpx + cfdx * d_chk, 0, fpz + cfdz * d_chk)
                    if ok_c and not pass_c then fwd_blocked = true; break end
                end
            end
            if fwd_blocked or stalled or (t - (combat_rl.flee_refresh_t or 0)) >= 0.45 then
                local tx_s, tz_s, tn_s = 0, 0, 0
                for _, m in ipairs(frame.mobs or {}) do
                    if m and not m.dead and not m.sleeping and (m.targeting == true or m.hostile == true)
                        and not (m.prefab == "monkey" and m.nightmare ~= true) then
                        local mx, mz = m.x or fpx, m.z or fpz
                        if ((mx - fpx)^2 + (mz - fpz)^2) <= 256.0 then
                            tx_s, tz_s, tn_s = tx_s + mx, tz_s + mz, tn_s + 1
                        end
                    end
                end
                local nfdx, nfdz, nhas = crl_pick_flee_bearing(
                    fpx, fpz, tx_s, tz_s, tn_s, frame.hazards, frame.mobs,
                    combat_rl.has_flee_bearing and combat_rl.flee_dx or nil,
                    combat_rl.has_flee_bearing and combat_rl.flee_dz or nil
                )
                if nhas then
                    combat_rl.flee_dx, combat_rl.flee_dz, combat_rl.has_flee_bearing = nfdx, nfdz, true
                    combat_rl.flee_refresh_t = t
                    if stalled then combat_rl.flee_prog_t = t end
                    if type(frame.goal) == "table" then
                        frame.goal.flee_dx, frame.goal.flee_dz = r3(nfdx), r3(nfdz)
                        frame.goal.flee_bearing = {x = r3(nfdx), z = r3(nfdz)}
                        frame.goal.has_flee_bearing = true
                    end
                end
            end
        end

        if combat_rl.backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then
                crl_finish_encounter("cancelled", "lua_policy_unavailable: " .. tostring(lerr))
                return
            end
            combat_rl.req_id = combat_rl.req_id + 1
            local my_id = combat_rl.req_id
            local t0 = G.walltime and G.walltime() or t
            local ok_step, resp = pcall(eng.step_frame, frame)
            local t1 = G.walltime and G.walltime() or now()
            if not ok_step or type(resp) ~= "table" or resp.ok ~= true then
                local step_err = "combat_lua_step_failed: "
                    .. tostring((not ok_step and resp) or (type(resp) == "table" and resp.error) or "invalid_response")
                report_error(step_err)
                crl_finish_encounter("cancelled", step_err)
                return
            end
            local lat_ms = (type(resp.latency_ms) == "number" and resp.latency_ms > 0)
                and resp.latency_ms or math.max(0, (t1 - t0) * 1000.0)
            crl_record_rtt(lat_ms)
            if resp.active == true then
                combat_rl.fail_streak = 0
                combat_rl.last_ok_at = now()
            end
            combat_rl.last_applied = my_id
            pcall(combat_rl_execute, resp, my_id)
            return
        end

        if is_mcp and ctx.http_post_act then
            local ok, payload = pcall(json.encode_compliant, frame)
            if not ok or not payload then return end
            combat_rl.req_id = combat_rl.req_id + 1
            local my_id = combat_rl.req_id
            local my_gen = combat_rl.gen
            local sent_at = t
            combat_rl.inflight_count = combat_rl.inflight_count + 1
            combat_rl.inflight_at = t
            ctx.http_post_act(combat_rl.url, payload, function(body, success, status)
                if my_gen ~= combat_rl.gen then return end
                combat_rl.inflight_count = math.max(0, combat_rl.inflight_count - 1)
                local reply_t = now()
                if success and status == 200 then crl_record_rtt((reply_t - sent_at) * 1000.0) end
                if not combat_rl.active or my_id <= combat_rl.last_applied then return end
                if (reply_t - sent_at) >= 1.0 then
                    combat_rl.fail_streak = (combat_rl.fail_streak or 0) + 1
                    crl_release_movement()
                    return
                end
                if not success or status ~= 200 then
                    combat_rl.fail_streak = (combat_rl.fail_streak or 0) + 1
                    if combat_rl.fail_streak >= 2 or (combat_rl.last_ok_at and (reply_t - combat_rl.last_ok_at) >= 0.75) then
                        crl_release_movement()
                    end
                    return
                end
                local dok, resp = pcall(json.decode, body)
                if not dok or type(resp) ~= "table" then
                    combat_rl.fail_streak = (combat_rl.fail_streak or 0) + 1
                    if combat_rl.fail_streak >= 2 or (combat_rl.last_ok_at and (reply_t - combat_rl.last_ok_at) >= 0.75) then
                        crl_release_movement()
                    end
                    return
                end
                if resp.stale == true then return end
                if resp.ok == true and resp.active == true then
                    combat_rl.fail_streak = 0
                    combat_rl.last_ok_at = reply_t
                end
                combat_rl.last_applied = my_id
                if resp.handoff_ready == true then
                    local h_reason = resp.handoff_reason or "policy_handoff"
                    local h_outcome = crl_outcome_from_reason(h_reason, resp.handoff_outcome)
                    if h_outcome == "death" or h_outcome == "timeout" or h_outcome == "cancelled" then
                        local ok_h, ended = pcall(crl_check_handoff, nil, resp)
                        if ok_h and ended then return end
                    else
                        combat_rl.pending_async_handoff = resp
                    end
                end
                pcall(combat_rl_execute, resp, my_id)
            end)
        end
    end

    local function crl_reset_encounter_stats()
        combat_rl.step = 0
        combat_rl.kills_observed = {}
        combat_rl.kills_set = {}
        combat_rl.loot_collected = {}
        combat_rl.loot_collected_set = {}
        combat_rl.crafts_performed = {}
        combat_rl.panflute_casts = {}
        combat_rl.panflute_confirmed = 0
        combat_rl.panflute_interrupted = 0
        combat_rl.pending_panflute = nil
        combat_rl.last_remaining_wanted_loot = {}
        combat_rl.ground_lantern_id = nil
        combat_rl.dropped_lantern_id = nil
        combat_rl.ground_torch_ids = {}
        combat_rl.dropped_gear = {}
        combat_rl.displaced_backpack_id = nil
        combat_rl.suspended_command_id = nil
        combat_rl.ambush_triggered = false
        combat_rl.local_handoff = false
        combat_rl.hits_taken = 0
        combat_rl.damage_taken = 0
        local player = G.ThePlayer
        local hp0 = player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health:GetCurrent() or nil
        combat_rl.health_before = hp0
        combat_rl.last_hp = hp0
        combat_rl.rtt_samples = {}
        combat_rl.rtt_head = 0
        combat_rl.rtt_count = 0
        combat_rl.rtt_last_ms = nil
        combat_rl.rtt_max_ms = nil
    end

    local function crl_start_loop(cfg)
        if combat_rl.active or combat_rl.task then combat_rl.stop("superseded", true) end
        crl_reset_encounter_stats()
        if combat_rl.backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then
                report_error("combat_lua start failed: " .. tostring(lerr))
                combat_rl.activation_id = cfg.activation_id
                combat_rl.mode = cfg.mode or "defend_only"
                combat_rl.ambush_triggered = cfg.ambush_triggered == true
                combat_rl.local_handoff = cfg.local_handoff == true
                combat_rl.last_receipt = crl_build_receipt("cancelled", "lua_policy_unavailable: " .. tostring(lerr))
                combat_rl.activation_id = nil
                combat_rl.ambush_triggered = false
                combat_rl.local_handoff = false
                return false, lerr
            end
            eng.reset()
        end
        combat_rl.gen = (combat_rl.gen or 0) + 1
        combat_rl.active = true
        combat_rl.encounter_active = true
        combat_rl.mode = cfg.mode or "defend_only"
        combat_rl.target_ids = {}
        combat_rl.target_set = {}
        for _, tid in ipairs(cfg.target_ids or {}) do
            local s = tostring(tid)
            combat_rl.target_ids[#combat_rl.target_ids + 1] = s
            combat_rl.target_set[s] = true
        end
        combat_rl.flee_dx = tonumber(cfg.flee_dx) or 0
        combat_rl.flee_dz = tonumber(cfg.flee_dz) or 0
        combat_rl.has_flee_bearing = cfg.has_flee_bearing == true
        combat_rl.flee_refresh_t = 0
        combat_rl.flee_prog_x, combat_rl.flee_prog_z, combat_rl.flee_prog_t = nil, nil, nil
        combat_rl.allow_heal = cfg.allow_heal ~= false
        combat_rl.allow_craft = cfg.allow_craft ~= false
        combat_rl.allow_panflute = cfg.allow_panflute ~= false
        combat_rl.use_last_panflute = cfg.use_last_panflute == true
        combat_rl.preserve_backpack = cfg.preserve_backpack ~= false
        combat_rl.loot_mode = "urgent_only"
        combat_rl.max_hits_abort = nil
        crl_set_loot_cfg(cfg)
        combat_rl.timeout_seconds = tonumber(cfg.timeout_seconds) or 180
        combat_rl.url = cfg.url or combat_rl.url
        if is_mcp and not combat_rl.url and ctx.http_default_url then
            combat_rl.url = ctx.http_default_url(nil)
        end
        local def_hz = (combat_rl.backend == "lua")
            and ((combat_rl.lua_info and combat_rl.lua_info.policy_hz) or 15)
            or 10
        combat_rl.hz = math.min(20, math.max(5, tonumber(cfg.hz) or def_hz))
        combat_rl.activation_id = cfg.activation_id
        combat_rl.ambush_triggered = cfg.ambush_triggered == true
        combat_rl.local_handoff = cfg.local_handoff == true
        combat_rl.job_id = cfg.job_id
        combat_rl.suspended_command_id = cfg.suspended_command_id
        combat_rl.revoked_activation_id = nil
        combat_rl.revoked_reason = nil
        local t = now()
        combat_rl.started_at = t
        combat_rl.last_ok_at = t
        combat_rl.inflight_count = 0
        combat_rl.req_id = 0
        combat_rl.last_applied = 0
        combat_rl.fail_streak = 0
        combat_rl.step = 0
        combat_rl.last_move = 0
        combat_rl.last_verb = 0
        combat_rl.pursuing = false
        combat_rl.pursuing_id = nil
        combat_rl.pursuing_verb = nil
        combat_rl.pursuing_target = nil
        combat_rl.pursuing_prefab = nil
        combat_rl.pursuing_prev_count = nil
        combat_rl.pursuing_deadline = nil
        combat_rl.pending_refuel = nil
        combat_rl.pending_panflute = nil
        combat_rl.refuel_completed_req_id = nil
        combat_rl.move_hold_req_id = nil
        combat_rl.pending_toss = nil
        combat_rl.dark_since = nil
        combat_rl.restore_hands = nil
        combat_rl.action_hold_until = 0
        combat_rl.active_clear_cd = 0
        combat_rl.last_lantern_drop_t = -99
        combat_rl.last_lantern_pickup_t = -99
        combat_rl.verb_cd = {}
        combat_rl.rpcs = {}
        combat_rl.tracked_mobs = {}
        combat_rl.kills_observed = {}
        combat_rl.kills_set = {}
        combat_rl.last_slot_guids = {}
        combat_rl.last_loot_guids = {}
        combat_rl.last_loot_meta = {}
        combat_rl.loot_first_seen = {}
        combat_rl.loot_collected = {}
        combat_rl.loot_collected_set = {}
        combat_rl.crafts_performed = {}
        combat_rl.panflute_casts = {}
        combat_rl.panflute_confirmed = 0
        combat_rl.panflute_interrupted = 0
        combat_rl.pending_craft = nil
        combat_rl.pending_pickup_credits = {}
        combat_rl.recent_vanished_loot = {}
        combat_rl.frog_seen_at = nil
        combat_rl.frog_stolen_ids = {}
        combat_rl.recent_inv_losses = {}
        combat_rl.seen_ground_loot = {}
        combat_rl.last_remaining_wanted_loot = {}
        combat_rl.prev_inv_counts = nil
        combat_rl.loot_hold_since = nil
        combat_rl.loot_hold_first_at = nil
        combat_rl.loot_hold_loot_n = 0
        combat_rl.loot_hold_kills_n = 0
        combat_rl.disengaged_activation_id = nil
        combat_rl.rtt_samples = {}
        combat_rl.rtt_head = 0
        combat_rl.rtt_count = 0
        combat_rl.rtt_last_ms = nil
        combat_rl.rtt_max_ms = nil
        combat_rl.displaced_backpack_id = nil
        combat_rl.ground_lantern_id = nil
        combat_rl.dropped_lantern_id = nil
        combat_rl.ground_torch_ids = {}
        combat_rl.dropped_gear = {}
        combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
        combat_rl.pending_async_handoff = nil
        combat_rl.hits_taken = 0
        combat_rl.last_head_pct = nil
        combat_rl.last_head_prefab = nil
        combat_rl.last_body_pct = nil
        combat_rl.last_body_prefab = nil
        local player = G.ThePlayer
        if player and player:IsValid() and player.Transform then
            local sx, _, sz = player.Transform:GetWorldPosition()
            combat_rl.start_x, combat_rl.start_z = sx, sz
        else
            combat_rl.start_x, combat_rl.start_z = nil, nil
        end
        local hp0 = player and player:IsValid() and player.replica and player.replica.health
            and player.replica.health:GetCurrent() or nil
        combat_rl.health_before = hp0
        combat_rl.last_hp = hp0
        combat_rl.damage_taken = 0
        -- Prefer axe / real melee weapon over fragile mining/digging tools on combat entry.
        if combat_rl.mode ~= "evade_and_escape" and player and player:IsValid()
            and G.ACTIONS and G.ACTIONS.EQUIP and G.RPC and G.RPC.UseItemFromInvTile then
            local inv = player.replica and player.replica.inventory
            local hands = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS) or nil
            local hp = hands and hands.prefab or nil
            if hp == "pickaxe" or hp == "goldenpickaxe" or hp == "shovel" or hp == "goldenshovel" or hp == "hammer" then
                local best_w, best_dmg, best_hits = combat_find_best_weapon(player)
                if best_w and best_w ~= hands then
                    local cur_dmg, cur_hits = combat_weapon_eval(hp, combat_item_pct(hands))
                    if best_dmg > cur_dmg + 1e-6 or (math.abs(best_dmg - cur_dmg) <= 1e-6 and best_hits > cur_hits) then
                        pcall(G.SendRPCToServer, G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, best_w)
                    end
                end
            end
        end
        install_rpc_hook()
        if combat_rl.task then combat_rl.task:Cancel(); combat_rl.task = nil end
        if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
            local frames = G.FRAMES or (1 / 30)
            local tick_period
            if combat_rl.hz == 15 then tick_period = 1.85 * frames
            elseif combat_rl.hz == 10 then tick_period = 2.85 * frames
            else tick_period = math.max(frames, (1 / combat_rl.hz) - 0.005) end
            combat_rl.task = G.TheGlobalInstance:DoStaticPeriodicTask(tick_period, function()
                local ok_t, err_t = pcall(combat_rl_tick)
                if not ok_t then
                    local msg = "combat_rl_tick_failed: " .. tostring(err_t)
                    report_error(msg)
                    if combat_rl.active then pcall(crl_finish_encounter, "cancelled", msg) end
                end
            end)
        end
        sync_combat_loop()
        return true, nil
    end

    function combat_rl.start_overlap_escape(cfg)
        if type(cfg) ~= "table" then return false, "invalid_overlap_cfg" end
        combat_rl.backend = "lua"
        combat_rl.revoked_activation_id = nil
        combat_rl.revoked_reason = nil
        return crl_start_loop({
            mode = cfg.mode or "evade_and_escape",
            target_ids = {},
            flee_dx = cfg.flee_dx,
            flee_dz = cfg.flee_dz,
            has_flee_bearing = cfg.has_flee_bearing == true,
            allow_heal = combat_rl.allow_heal,
            allow_craft = combat_rl.allow_craft,
            allow_panflute = combat_rl.allow_panflute,
            use_last_panflute = combat_rl.use_last_panflute,
            preserve_backpack = combat_rl.preserve_backpack,
            loot_mode = cfg.loot_mode or "none",
            timeout_seconds = cfg.timeout_seconds or 30,
            hz = 15,
            activation_id = cfg.activation_id,
            ambush_triggered = false,
            local_handoff = true,
        })
    end

    function combat_rl.check_ambush()
        local combat = ctx.get_combat()
        if not crl_is_neural_backend(combat_rl.backend) or not combat_rl.ambush_armed or combat_rl.active then return false end
        if combat_rl.backend == "lua" and combat_rl.lua_error ~= nil and combat_rl.lua_shard == crl_current_shard() then return false end
        if rl_policy.active or (combat and combat.encounter) or lifecycle() ~= "in_game" then return false end
        if combat_rl.revoked_activation_id ~= nil then return false end
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return false end
        local ctrl = player.components and player.components.playercontroller
        if ctrl and ctrl.IsEnabled and not ctrl:IsEnabled() then return false end
        local px, _, pz = player.Transform:GetWorldPosition()
        local ambush_never = {
            minotaur = true, butterfly = true, mole = true,
            tentacle = true, tentacle_pillar = true, tentacle_pillar_arm = true,
            bigshadowtentacle = true, shadowtentacle = true,
        }
        local tentacle_hazards = {
            tentacle = true, tentacle_pillar_arm = true,
            bigshadowtentacle = true, shadowtentacle = true,
        }
        local unarmored_flee_prefabs = {
            merm = true, tallbird = true, beefalo = true, pigguard = true, werepig = true,
            knight = true, bishop = true, rook = true, knight_nightmare = true,
            bishop_nightmare = true, rook_nightmare = true, spider_warrior = true,
            spider_dropper = true, spider_spitter = true, slurper = true, worm = true,
            hound = true, firehound = true, icehound = true,
        }
        local ambush_target = nil
        local near_tentacle = false
        local danger_hostile = false
        local targeting_non_bat = 0
        local targeting_non_shadow = 0
        local targeting_shadows = 0
        local nearby_bats = 0
        local targeting_nightmare_monkeys = 0
        local targeting_slurpers = 0
        local targeting_rook = false
        local threat_sum_x, threat_sum_z, threat_n = 0, 0, 0
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 12.5)) do
            if ent and ent:IsValid() and ent ~= player and ent.Transform
                and not ent:HasTag("INLIMBO") and not ent:HasTag("player") and not ent:HasTag("isdead")
                and not ent:HasTag("invisible") and not ent:HasTag("sleeping") then
                local ex, _, ez = ent.Transform:GetWorldPosition()
                local d2 = (ex - px) * (ex - px) + (ez - pz) * (ez - pz)
                if tentacle_hazards[ent.prefab] and d2 <= 81.0 then
                    near_tentacle = true
                    threat_sum_x, threat_sum_z, threat_n = threat_sum_x + ex, threat_sum_z + ez, threat_n + 1
                elseif not ambush_never[ent.prefab] and (ent.prefab ~= "monkey" or ent:HasTag("nightmare")) then
                    local mc = ent.replica and ent.replica.combat
                    local targeting = mc and mc.GetTarget and mc:GetTarget() == player
                    local stance = crl_mob_stance(tostring(ent.GUID), ent.prefab)
                    local is_shadow = is_shadow_prefab(ent.prefab)
                    local hostile_shadow = is_shadow and is_hostile_shadow(ent, player)
                        and not ent:HasTag("noattack")
                        and (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true)
                    if ent.prefab == "bat" and d2 <= 100.0 and stance ~= "ignore" and stance ~= "safe" then
                        nearby_bats = nearby_bats + 1
                    end
                    local shadow_engage = hostile_shadow and d2 <= 156.25
                    local normal_engage = (not is_shadow or hostile_shadow or targeting) and targeting and d2 <= 110.25
                        and (ent:HasTag("attack") or ent:HasTag("hostile") or stance == "hostile" or COMBAT_AGGRESSIVE_PREFABS[ent.prefab] or ent:HasTag("werepig") or ent:HasTag("monster"))
                    if (shadow_engage or normal_engage) and stance ~= "ignore" and stance ~= "safe" then
                        if not ambush_target then ambush_target = ent end
                        threat_sum_x, threat_sum_z, threat_n = threat_sum_x + ex, threat_sum_z + ez, threat_n + 1
                        if unarmored_flee_prefabs[ent.prefab] then danger_hostile = true end
                        if ent.prefab ~= "bat" then
                            targeting_non_bat = targeting_non_bat + 1
                            if ent.prefab == "crawlinghorror" or ent.prefab == "terrorbeak" then
                                targeting_shadows = targeting_shadows + 1
                            else
                                targeting_non_shadow = targeting_non_shadow + 1
                            end
                        end
                        if ent.prefab == "slurper" then targeting_slurpers = targeting_slurpers + 1 end
                        if ent.prefab == "monkey" and ent:HasTag("nightmare") then
                            targeting_nightmare_monkeys = targeting_nightmare_monkeys + 1
                        end
                        if ent.prefab == "rook" or ent.prefab == "rook_nightmare" then
                            targeting_rook = true
                        end
                    end
                end
            end
        end
        if not ambush_target then return false end
        local inv = player.replica and player.replica.inventory
        local head_eq = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD) or nil
        local head_latched = head_eq ~= nil and (head_eq.prefab == "slurper" or head_eq.prefab == "bat_boss" or head_eq.prefab == "bat_boss_shadow")
        local body_eq = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.BODY) or nil
        local has_armor = (not head_latched and head_eq and COMBAT_ARMOR_STATS[head_eq.prefab] ~= nil and combat_item_pct(head_eq) > 0.01)
            or (body_eq and not COMBAT_BACKPACK_PREFABS[body_eq.prefab] and COMBAT_ARMOR_STATS[body_eq.prefab] ~= nil and combat_item_pct(body_eq) > 0.01)
        local hp_rep = player.replica and player.replica.health
        local hp_cur = hp_rep and hp_rep.GetCurrent and hp_rep:GetCurrent() or nil
        local should_flee = near_tentacle
            or ((not has_armor) and (danger_hostile or targeting_non_bat >= 2))
            or (targeting_slurpers >= 2)
            or (targeting_nightmare_monkeys >= 2)
            or (targeting_rook and targeting_non_bat >= 2)
            or (targeting_non_bat >= 4)
            or (nearby_bats >= 6)
            or (hp_cur ~= nil and hp_cur <= 55 and nearby_bats >= 4)
            or (hp_cur ~= nil and hp_cur <= 45 and targeting_non_bat >= 2)
        if should_flee and (not near_tentacle) and has_armor and targeting_shadows >= 1 and targeting_non_shadow == 0 and nearby_bats == 0 and targeting_non_bat <= 3 then
            should_flee = false
        end
        if should_flee then
            local dark_ambush = (crl_current_shard() == "caves")
                or (G.TheWorld and G.TheWorld.state and G.TheWorld.state.isnight and not G.TheWorld.state.isfullmoon)
            if dark_ambush then
                local hands_eq = inv and inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS) or nil
                local has_light = (hands_eq and (hands_eq.prefab == "lantern" or hands_eq.prefab == "torch") and combat_item_pct(hands_eq) > 0)
                    or (head_eq and head_eq.prefab == "molehat" and combat_item_pct(head_eq) > 0)
                    or (body_eq and body_eq.prefab == "yellowamulet" and combat_item_pct(body_eq) > 0)
                    or (rl_find_inv_item(player, "lantern", false, true) ~= nil)
                    or (rl_find_inv_item(player, "torch", false, true) ~= nil)
                    or (rl_find_inv_item(player, "molehat", false, true) ~= nil)
                    or (rl_find_inv_item(player, "yellowamulet", false, true) ~= nil)
                    or (player.replica and player.replica.builder and player.replica.builder.CanBuild and player.replica.builder:CanBuild("torch") == true)
                if not has_light then should_flee = false end
            end
        end
        local flee_dx, flee_dz, has_flee = 0, 0, false
        if should_flee and threat_n > 0 then
            flee_dx, flee_dz, has_flee = crl_pick_flee_bearing(px, pz, threat_sum_x, threat_sum_z, threat_n, nil)
        end
        if combat_rl.backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then
                combat_rl.ambush_armed = false
                report_error("combat_lua ambush disarmed: " .. tostring(lerr))
                sync_combat_loop()
                return false
            end
        end
        local active = ctx.get_active()
        local suspended_id = nil
        if active and active.verb ~= "attack" then
            suspended_id = active.id
            pcall(stop_player)
        end
        local ok_s, serr = crl_start_loop({
            mode = should_flee and "evade_and_escape" or "defend_only",
            target_ids = {},
            flee_dx = flee_dx,
            flee_dz = flee_dz,
            has_flee_bearing = has_flee,
            allow_heal = combat_rl.allow_heal,
            allow_craft = combat_rl.allow_craft,
            allow_panflute = combat_rl.allow_panflute,
            use_last_panflute = combat_rl.use_last_panflute,
            preserve_backpack = combat_rl.preserve_backpack,
            loot_mode = combat_rl.loot_mode,
            want_loot_urgent = combat_rl.want_loot_urgent,
            want_loot_optional = combat_rl.want_loot_optional,
            timeout_seconds = should_flee and 20 or 90,
            url = combat_rl.url,
            hz = combat_rl.hz,
            activation_id = "ambush:" .. tostring((combat_rl.gen or 0) + 1),
            ambush_triggered = true,
            suspended_command_id = suspended_id,
        })
        if not ok_s then
            combat_rl.ambush_armed = false
            report_error("combat_rl ambush start failed: " .. tostring(serr))
            sync_combat_loop()
            return false
        end
        return true
    end

    function combat_rl.start_for_job(job, target, args)
        local job_backend = (is_mcp and args and (args.backend == "lua" or args.backend == "rl")) and args.backend
            or ((is_mcp and crl_is_neural_backend(combat_rl.backend)) and combat_rl.backend or "lua")
        local url = (is_mcp and ctx.http_default_url) and ctx.http_default_url(args and args.port) or nil
        combat_rl.backend = job_backend
        if job_backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then error("combat_lua unavailable: " .. tostring(lerr)) end
        end
        local job_mode = (args and (args.mode == "engage_target" or args.mode == "clear_hostiles" or args.mode == "defend_only"))
            and args.mode or "engage_target"
        local job_targets = {}
        if args and type(args.target_ids) == "table" and #args.target_ids > 0 then
            for _, tid in ipairs(args.target_ids) do job_targets[#job_targets + 1] = tostring(tid) end
        else
            job_targets[1] = tostring(target.GUID)
        end
        local def_hz = (job_backend == "lua") and ((combat_rl.lua_info and combat_rl.lua_info.policy_hz) or 15) or 10
        local ok_s, serr = crl_start_loop({
            mode = job_mode,
            target_ids = job_targets,
            allow_heal = args and args.allow_heal,
            allow_craft = args and args.allow_craft,
            allow_panflute = args and args.allow_panflute,
            use_last_panflute = args and args.use_last_panflute,
            preserve_backpack = true,
            loot_mode = args and args.loot_mode,
            want_loot_urgent = args and args.want_loot_urgent,
            want_loot_optional = args and args.want_loot_optional,
            max_hits_abort = args and args.max_hits_abort,
            timeout_seconds = 180,
            url = url,
            hz = tonumber(args and args.hz) or def_hz,
            activation_id = "job:" .. tostring(job.id),
            ambush_triggered = false,
            job_id = job.id,
        })
        if not ok_s then error(tostring(serr or "Failed to start combat_rl loop")) end
    end

    function combat_rl.stop(reason, keep_receipt)
        if combat_rl.task then combat_rl.task:Cancel(); combat_rl.task = nil end
        local was_active = combat_rl.active
        if was_active and not keep_receipt and reason ~= "disconnected" then
            local ok_r, rec = pcall(crl_build_receipt, "cancelled", reason or "stopped")
            if ok_r and type(rec) == "table" then
                combat_rl.last_receipt = rec
            else
                combat_rl.receipt_seq = (combat_rl.receipt_seq or 0) + 1
                combat_rl.last_receipt = {
                    receipt_seq = combat_rl.receipt_seq,
                    activation_id = combat_rl.activation_id,
                    mode = combat_rl.mode,
                    outcome = "cancelled",
                    end_reason = reason or "stopped",
                    handoff_reason = reason or "stopped",
                    backend = combat_rl.backend,
                }
            end
        end
        combat_rl.gen = (combat_rl.gen or 0) + 1
        combat_rl.active = false
        combat_rl.encounter_active = false
        combat_rl.activation_id = nil
        combat_rl.job_id = nil
        combat_rl.suspended_command_id = nil
        combat_rl.ambush_triggered = false
        combat_rl.local_handoff = false
        combat_rl.inflight_count = 0
        combat_rl.fail_streak = 0
        combat_rl.refuel_completed_req_id = nil
        combat_rl.move_hold_req_id = nil
        combat_rl.action_hold_until = 0
        combat_rl.pending_refuel = nil
        combat_rl.pending_panflute = nil
        combat_rl.pending_craft = nil
        combat_rl.dark_since = nil
        combat_rl.frog_seen_at = nil
        combat_rl.frog_stolen_ids = {}
        combat_rl.recent_inv_losses = {}
        combat_rl.seen_ground_loot = {}
        combat_rl.disengaged_activation_id = nil
        combat_rl.loot_hold_since = nil
        combat_rl.loot_hold_first_at = nil
        combat_rl.rpcs = {}
        combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
        combat_rl.pending_async_handoff = nil
        if was_active and reason ~= "disconnected" then
            crl_release_movement(true)
        else
            combat_rl.last_move = 0
            crl_clear_pursuit()
            combat_rl.pending_toss = nil
            combat_rl.restore_hands = nil
        end
        local combat = ctx.get_combat()
        if was_active and combat and (combat.orphaned or combat.release_requested) and not combat.encounter then
            combat.owner_id, combat.orphaned, combat.release_requested = nil, false, nil
        end
        sync_combat_loop()
        if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
    end

    function combat_rl.revoke(reason)
        if not combat_rl.active and not combat_rl.ambush_armed then return end
        local act_id = combat_rl.activation_id or ("local:" .. tostring(combat_rl.gen))
        local job_id = combat_rl.job_id
        combat_rl.revoked_activation_id = act_id
        combat_rl.revoked_reason = reason or "Manual gameplay input took control"
        combat_rl.ambush_armed = false
        if combat_rl.active then
            combat_rl.last_receipt = crl_build_receipt("cancelled", combat_rl.revoked_reason)
            combat_rl.stop("manual_takeover", true)
            local active = ctx.get_active()
            if job_id and active and active.id == job_id then
                finish(job_id, "cancelled", combat_rl.last_receipt, combat_rl.revoked_reason)
            end
        end
    end

    function combat_rl.sync(cfg)
        if type(cfg) ~= "table" then return end
        -- Never re-arm general combat or ambush defense while AG Specialist (`rl_policy`) owns control!
        if rl_policy.active == true then
            if combat_rl.active then combat_rl.stop("guardian_active") end
            combat_rl.ambush_armed = false
            sync_combat_loop()
            return
        end
        local disarm_act_id = type(cfg.disarm_activation_id) == "string" and #cfg.disarm_activation_id > 0 and cfg.disarm_activation_id or nil
        if cfg.active ~= true and disarm_act_id ~= nil and combat_rl.active
            and combat_rl.activation_id ~= nil and combat_rl.activation_id ~= disarm_act_id then
            return
        end
        if combat_rl.active and (combat_rl.job_id ~= nil or combat_rl.ambush_triggered == true or combat_rl.local_handoff == true) then
            if cfg.active ~= true and disarm_act_id ~= nil and disarm_act_id == combat_rl.activation_id then
                local job_id = combat_rl.job_id
                if combat_rl.ambush_triggered or cfg.ambush_armed == false then combat_rl.ambush_armed = false end
                combat_rl.stop("disabled")
                local active = ctx.get_active()
                if job_id and active and active.id == job_id then
                    finish(job_id, "cancelled", combat_rl.last_receipt, "Combat RL activation disarmed")
                end
            end
            return
        end
        local want_act_id = type(cfg.activation_id) == "string" and #cfg.activation_id > 0 and cfg.activation_id or nil
        if combat_rl.active and combat_rl.disengaged_activation_id ~= nil then
            if cfg.active == true and (want_act_id == nil or want_act_id == combat_rl.disengaged_activation_id) then return end
        end
        local prev_backend = combat_rl.backend
        if not is_mcp then
            combat_rl.backend = "lua"
        elseif cfg.backend == "rl" or cfg.backend == "lua" then
            combat_rl.backend = cfg.backend
        end
        if combat_rl.backend == "lua" then crl_ensure_lua_engine() end
        local url_ok = false
        if is_mcp and ctx.http_url_valid then
            if ctx.http_url_valid(cfg.url) then combat_rl.url = cfg.url end
            url_ok = ctx.http_url_valid(combat_rl.url) == true
        end
        if tonumber(cfg.hz) then
            combat_rl.hz = math.min(20, math.max(5, tonumber(cfg.hz)))
        elseif combat_rl.backend ~= prev_backend then
            combat_rl.hz = (combat_rl.backend == "lua")
                and ((combat_rl.lua_info and combat_rl.lua_info.policy_hz) or 15)
                or 10
        end
        if cfg.allow_heal ~= nil then combat_rl.allow_heal = cfg.allow_heal == true end
        if cfg.allow_craft ~= nil then combat_rl.allow_craft = cfg.allow_craft == true end
        if cfg.allow_panflute ~= nil then combat_rl.allow_panflute = cfg.allow_panflute == true end
        if cfg.use_last_panflute ~= nil then combat_rl.use_last_panflute = cfg.use_last_panflute == true end
        if cfg.preserve_backpack ~= nil then combat_rl.preserve_backpack = cfg.preserve_backpack == true end
        crl_set_loot_cfg(cfg)

        local want_active = cfg.active == true and (combat_rl.backend == "lua" or url_ok)
        if not want_active then
            if combat_rl.active and not combat_rl.ambush_triggered and not combat_rl.job_id and not combat_rl.local_handoff then
                combat_rl.stop("disabled")
            end
            if not combat_rl.active then
                combat_rl.revoked_activation_id = nil
                combat_rl.revoked_reason = nil
                if cfg.ambush_armed ~= nil then
                    if combat_rl.backend == "lua" and combat_rl.lua_error ~= nil and combat_rl.lua_shard == crl_current_shard() then
                        combat_rl.ambush_armed = false
                    else
                        combat_rl.ambush_armed = (cfg.ambush_armed == true)
                    end
                end
            end
            sync_combat_loop()
            return
        end
        if combat_rl.revoked_activation_id ~= nil then
            if want_act_id == nil or want_act_id == combat_rl.revoked_activation_id then return end
        end
        if want_act_id ~= nil and combat_rl.last_receipt and combat_rl.last_receipt.activation_id == want_act_id then
            return
        end
        if cfg.ambush_armed ~= nil then
            if combat_rl.backend == "lua" and combat_rl.lua_error ~= nil and combat_rl.lua_shard == crl_current_shard() then
                combat_rl.ambush_armed = false
            else
                combat_rl.ambush_armed = (cfg.ambush_armed == true)
            end
        end
        local changed = (not combat_rl.active) or (combat_rl.activation_id ~= want_act_id) or (combat_rl.mode ~= (cfg.mode or "defend_only"))
        if changed then
            crl_start_loop({
                mode = cfg.mode or "defend_only",
                target_ids = cfg.target_ids,
                flee_dx = cfg.flee_dx,
                flee_dz = cfg.flee_dz,
                has_flee_bearing = cfg.has_flee_bearing == true,
                allow_heal = cfg.allow_heal,
                allow_craft = cfg.allow_craft,
                allow_panflute = cfg.allow_panflute,
                use_last_panflute = cfg.use_last_panflute,
                preserve_backpack = cfg.preserve_backpack,
                loot_mode = cfg.loot_mode,
                want_loot_urgent = cfg.want_loot_urgent,
                want_loot_optional = cfg.want_loot_optional,
                max_hits_abort = cfg.max_hits_abort,
                timeout_seconds = cfg.timeout_seconds,
                url = combat_rl.url,
                hz = combat_rl.hz,
                activation_id = want_act_id,
                ambush_triggered = false,
            })
        end
    end

    function combat_rl.apply_control(ctrl)
        if type(ctrl) ~= "table" then return end
        combat_rl.mob_policy = type(ctrl.mob_policy) == "table" and ctrl.mob_policy or nil
        if ctrl.intent == "disengage" and combat_rl.active then
            combat_rl.disengaged_activation_id = combat_rl.activation_id or ("local:" .. tostring(combat_rl.gen))
            if combat_rl.mode ~= "evade_and_escape" then
                combat_rl.mode = "evade_and_escape"
                combat_rl.target_ids = {}
                combat_rl.target_set = {}
                combat_rl.loot_mode = "none"
                combat_rl.clear_since = nil
        combat_rl.shadow_hold_until = nil
                combat_rl.loot_hold_since = nil
                combat_rl.loot_hold_first_at = nil
            end
        end
    end

    function combat_rl.snapshot()
        local rtt = crl_rtt_stats()
        return {
            active = combat_rl.active == true,
            backend = combat_rl.backend,
            ambush_armed = combat_rl.ambush_armed == true,
            ambush_triggered = combat_rl.ambush_triggered == true,
            local_handoff = combat_rl.local_handoff == true,
            mode = combat_rl.mode,
            hz = combat_rl.hz,
            activation_id = combat_rl.activation_id,
            revoked_activation_id = combat_rl.revoked_activation_id,
            revoked_reason = combat_rl.revoked_reason,
            suspended_command_id = combat_rl.suspended_command_id,
            step = combat_rl.step or 0,
            panflute_cast_locked = combat_rl.pending_panflute ~= nil,
            panflute_confirmed = combat_rl.panflute_confirmed or 0,
            panflute_interrupted = combat_rl.panflute_interrupted or 0,
            rtt = rtt,
            lua = (combat_rl.backend == "lua" or combat_rl.lua_engine ~= nil or combat_rl.lua_error ~= nil) and crl_lua_status() or nil,
            encounter = combat_rl.active and {
                active = true,
                mode = combat_rl.mode,
                backend = combat_rl.backend,
                ambush_triggered = combat_rl.ambush_triggered == true,
                step = combat_rl.step or 0,
                damage_taken = r2(combat_rl.damage_taken or 0),
                kills_observed = combat_rl.kills_observed,
                suspended_command_id = combat_rl.suspended_command_id,
                rtt = rtt,
            } or {active = false},
            last_receipt = combat_rl.last_receipt,
        }
    end

    combat_rl.build_frame = build_combat_frame
end

DST_MCP_CombatHost = M
return M
