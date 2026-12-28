local G = GLOBAL
local pcall, error, tonumber = G.pcall, G.error, G.tonumber
local pairs, ipairs, print = G.pairs, G.ipairs, G.print
local math, table, tostring, type = G.math, G.table, G.tostring, G.type
local json = G.json
local MCP_BRIDGE_INCLUDED = true
local cm = {}
-- [[MCP_BRIDGE_BEGIN]]
local endpoint = "http://127.0.0.1:8766/exchange"
local demo_endpoint = "http://127.0.0.1:8766/demo"
-- [[MCP_BRIDGE_END]]
local session = "dst-" .. tostring({}):gsub("table: ", "")
local seq = 0
local request_generation = 0
local transport = {}
local results = {}
local seen = {}
local active = nil
local last_passage_at = nil
local pending_join = nil
local last_error = nil
local task = nil
local work_watchdog = nil
local emergency_light = nil
local last_ack = nil
local adapter_version = "0.27.0"
local poi_watch = {list = {}, set = {}}
local armor = {}
local beard = {}
local viewer = {permitted = false, count = 0}
local travel_camera = {permitted = false, turns = 0}
local demo_rec = {active = false, run_id = nil, source = "human", hz = 20, seq = 0, buffer = {}, rpcs = {}, ghost_frames = 0}
local rl_policy = {
    active = false, backend = "lua", hz = 15,
    -- [[MCP_BRIDGE_BEGIN]]
    url = "http://127.0.0.1:8767/act",
    -- [[MCP_BRIDGE_END]]
    rpcs = {}, inflight_count = 0, req_id = 0, last_applied = 0, gen = 0,
    activation_id = nil, revoked_activation_id = nil, revoked_reason = nil,
    last_ok_at = 0, fail_streak = 0, step = 0, last_move = 0, last_verb = 0,
    pursuing = false, verb_cd = {},
    rtt_samples = {}, rtt_head = 0, rtt_count = 0, rtt_last_ms = nil, rtt_max_ms = nil,
    lua_mod = nil, lua_engine = nil, lua_info = nil, lua_error = nil,
}
local map_unet = {
    mod = nil, client = nil, active_net = nil, error = nil,
    active_id = nil, completed_result = nil, latest_result = nil, sent_result_id = nil, last_completed_id = nil,
}
local combat_rl = {
    active = false, backend = "lua", ambush_armed = false,
    -- [[MCP_BRIDGE_BEGIN]]
    url = "http://127.0.0.1:8769/act",
    -- [[MCP_BRIDGE_END]]
    hz = 15, mode = "defend_only",
    target_ids = {}, target_set = {}, flee_dx = 0, flee_dz = 0, has_flee_bearing = false,
    allow_heal = true, allow_craft = true, allow_panflute = true, preserve_backpack = true,
    loot_mode = "urgent_only", want_loot_urgent = {"meat", "pigskin"}, want_loot_urgent_set = {meat = true, pigskin = true},
    want_loot_optional = {}, want_loot_optional_set = {}, max_hits_abort = nil,
    hits_taken = 0, last_head_pct = nil, last_head_prefab = nil, last_body_pct = nil, last_body_prefab = nil,
    mob_policy = nil,
    timeout_seconds = 180, started_at = 0, activation_id = nil,
    revoked_activation_id = nil, revoked_reason = nil, owner_id = nil,
    ambush_triggered = false, encounter_active = false, job_id = nil, suspended_command_id = nil,
    rpcs = {}, inflight_count = 0, req_id = 0, last_applied = 0, gen = 0,
    last_ok_at = 0, fail_streak = 0, step = 0, last_move = 0, last_verb = 0,
    pursuing = false, verb_cd = {}, vel_cache = {}, player_vel = {},
    cold_until = 0, coldness = 0, icehound_deaths = {}, tracked_mobs = {},
    kills_observed = {}, kills_set = {}, last_slot_guids = {},
    last_loot_guids = {}, last_loot_meta = {}, loot_first_seen = {},
    loot_collected = {}, loot_collected_set = {}, crafts_performed = {},
    pending_craft = nil, pending_pickup_credits = {}, recent_vanished_loot = {},
    frog_seen_at = nil, frog_stolen_ids = {}, recent_inv_losses = {}, seen_ground_loot = {},
    last_remaining_wanted_loot = {}, loot_hold_since = nil, loot_hold_first_at = nil,
    loot_hold_loot_n = 0, loot_hold_kills_n = 0, disengaged_activation_id = nil,
    rtt_samples = {}, rtt_head = 0, rtt_count = 0, rtt_last_ms = nil, rtt_max_ms = nil,
    lua_mod = nil, lua_engine = nil, lua_info = nil, lua_shard = nil, lua_error = nil,
    last_lantern_drop_t = -99, last_lantern_pickup_t = -99,
    health_before = nil, damage_taken = 0, last_hp = nil,
    displaced_backpack_id = nil, ground_lantern_id = nil, dropped_lantern_id = nil, ground_torch_ids = {},
    last_receipt = nil, receipt_seq = 0, clear_since = nil,
}
local cave_light = {}
local field_station = nil
local cooking
local combat = nil
local combat_update = nil
local combat_loop = nil
local combat_attached = false
local resume_after_combat = nil
local control_mod = nil
do
    local ok_ctrl, ctrl_ret = pcall(modimport, "scripts/dst_mcp/control.lua")
    if ok_ctrl then
        local c_tbl = (type(ctrl_ret) == "table" and ctrl_ret)
            or (G.rawget and G.rawget(G, "DST_MCP_Control"))
        if c_tbl == nil then
            local ok_c, cv = pcall(function() return DST_MCP_Control end)
            if ok_c then c_tbl = cv end
        end
        if type(c_tbl) == "table" and type(c_tbl.new) == "function" then
            control_mod = c_tbl
            pcall(function() DST_MCP_Control = nil end)
        end
    end
end
if not control_mod then
    error("Control module (scripts/dst_mcp/control.lua) could not be loaded; reinstall the client mod")
end
local disconnected = false
local on_network_disconnect = G.OnNetworkDisconnect
G.OnNetworkDisconnect = function(...)
    disconnected = true
    viewer.permitted = false
    travel_camera.permitted, travel_camera.run = false, nil
    viewer.close("disconnected")
    if rl_policy.stop then pcall(rl_policy.stop, "disconnected") end
    if combat_rl.stop then pcall(combat_rl.stop, "disconnected") end
    if combat_rl.unload_lua_engine then pcall(combat_rl.unload_lua_engine) end
    if map_unet.disconnect then pcall(map_unet.disconnect) end
    if cm.on_disconnect then pcall(cm.on_disconnect) end
    combat_rl.ambush_armed = false
    if demo_rec.flush then pcall(demo_rec.flush, true) end
    return on_network_disconnect(...)
end
local performance = nil
local watchdog_ms = 0
local watchdog_ticks = 0
local observation_count = 0
-- Scheduler callback intervals are a proxy for client frame gaps, not GPU
-- presentation timestamps. Cumulative counters let a caller compare windows.
local frame_timing = {samples = 0, total_ms = 0, max_ms = 0, over_33_ms = 0, over_50_ms = 0, over_100_ms = 0}
local last_frame_time = nil
local position_timing = {samples = 0, stationary = 0, over_025 = 0, over_050 = 0, distance = 0, max_step = 0}
local previous_position = nil

local products = {
    sapling = "twigs", grass = "cutgrass", carrot_planted = "carrot",
    twigs = "twigs", cutgrass = "cutgrass", carrot = "carrot", pumpkin = "pumpkin", pumpkin_cooked = "pumpkin_cooked",
    berrybush = "berries", berrybush2 = "berries", berrybush_juicy = "berries_juicy",
    berries = "berries", berries_juicy = "berries_juicy", seeds = "seeds", flower = "petals", petals = "petals",
    cactus = "cactus_meat", oasis_cactus = "cactus_meat", cactus_meat = "cactus_meat", cactus_meat_cooked = "cactus_meat_cooked",
    flint = "flint", rocks = "rocks", goldnugget = "goldnugget", log = "log",
    pinecone = "pinecone", acorn = "acorn", silk = "silk", spidergland = "spidergland",
    smallmeat = "smallmeat", cookedsmallmeat = "cookedsmallmeat", cookedmeat = "cookedmeat",
    monstermeat = "monstermeat", nitre = "nitre", panflute = "panflute",
    backpack = "backpack", butterflywings = "butterflywings", butter = "butter",
    torch = "torch", lantern = "lantern", lightbulb = "lightbulb", charcoal = "charcoal", meatballs = "meatballs", meat = "meat", pigskin = "pigskin", boards = "boards", cutstone = "cutstone",
    transistor = "transistor", livinglog = "livinglog", green_cap = "green_cap", blue_cap = "blue_cap",
    lichen = "cutlichen", cutlichen = "cutlichen", cave_banana_tree = "cave_banana", cave_banana = "cave_banana",
    wormlight_lesser = "wormlight_lesser", wormlight_plant = "wormlight_lesser",
    thulecite = "thulecite", nightmarefuel = "nightmarefuel", redgem = "redgem", bluegem = "bluegem",
    purplegem = "purplegem", yellowgem = "yellowgem", orangegem = "orangegem", greengem = "greengem",
    minotaurhorn = "minotaurhorn", atrium_key = "atrium_key", thulecite_pieces = "thulecite_pieces",
    support_pillar_scaffold_blueprint = "support_pillar_scaffold_blueprint", chesspiece_minotaur_sketch = "chesspiece_minotaur_sketch",
    armorruins = "armorruins", ruinshat = "ruinshat", ruins_bat = "ruins_bat",
    orangestaff = "orangestaff", yellowstaff = "yellowstaff", orangeamulet = "orangeamulet", yellowamulet = "yellowamulet",
}
local mushroom_caps = {green_mushroom = "green_cap", blue_mushroom = "blue_cap"}
for prefab, cap in pairs(mushroom_caps) do products[prefab] = cap end
local bulb_plants = {flower_cave = 1, flower_cave_double = 2, flower_cave_triple = 3}
for prefab in pairs(bulb_plants) do products[prefab] = "lightbulb" end
local portable_lights = {lantern = true, torch = true}
local tree_products = {
    evergreen = {"log"}, evergreen_sparse = {"log"}, deciduoustree = {"log"},
    twiggytree = {"log", "twigs"}, evergreen_stump = {"log"},
    livingtree = {"livinglog"}, livingtree_halloween = {"livinglog"},
}
local charcoal_trees = {evergreen = true, evergreen_sparse = true, evergreen_burnt = true,
    deciduoustree = true, deciduoustree_burnt = true, twiggytree = true}
local rock_products = {
    rock1 = {"rocks", "flint", "nitre"}, rock2 = {"rocks", "flint", "goldnugget"},
    cave_entrance = {"rocks", "flint"},
    rock_flintless = {"rocks"}, rock_flintless_med = {"rocks"}, rock_flintless_low = {"rocks"},
    ruins_statue_head = {"thulecite"}, ruins_statue_head_nogem = {"thulecite"},
    ruins_statue_mage = {"thulecite"}, ruins_statue_mage_nogem = {"thulecite"},
}
local recipe_names = {"torch", "axe", "pickaxe", "researchlab", "backpack", "shovel", "rope", "armorwood", "spear", "campfire",
    "researchlab2", "hammer", "boards", "cutstone", "transistor", "hambat", "footballhat", "transmute_goldnugget", "transmute_rocks", "transmute_meat", "transmute_smallmeat", "goldenaxe", "goldenpickaxe", "lantern", "cookpot", "nightmare_timepiece"}
local catalog = {watch = {}, witnessed = {}}
local combat_species = {mole = true, butterfly = true, spider = true, spider_warrior = true, tallbird = true, beefalo = true, catcoon = true, slurper = true,
    hound = true, firehound = true, icehound = true, frog = true, pigman = true, bee = true, killerbee = true, monkey = true,
    crawlinghorror = true, terrorbeak = true, crawlingnightmare = true, nightmarebeak = true,
    knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
    lightninggoat = true, otter = true, minotaur = true}
-- Full general neural combat roster (minotaur is routed to its dedicated Boss Specialist).
local combat_rl_species = {
    spider = true, spider_warrior = true, spider_hider = true, spider_spitter = true, spider_dropper = true,
    tallbird = true, beefalo = true, pigman = true, pigguard = true,
    hound = true, firehound = true, icehound = true,
    merm = true, mermguard = true, bee = true, killerbee = true,
    frog = true, butterfly = true, mole = true,
    bunnyman = true, slurtle = true, snurtle = true, worm = true,
    monkey = true,
    knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
    crawlinghorror = true, crawlingnightmare = true, terrorbeak = true, nightmarebeak = true, ruinsnightmare = true,
    bat = true, slurper = true, catcoon = true, lightninggoat = true, otter = true,
}
local function is_sanity_shadow(prefab) return prefab == "crawlinghorror" or prefab == "terrorbeak" end
local weapons = {hammer = 1, pickaxe = 2, goldenpickaxe = 2, axe = 3, goldenaxe = 3, spear = 4, hambat = 5}
local function weapon_damage(prefab, freshness)
    local tuning = G.TUNING
    if not tuning then return end
    if prefab == "spear" then return tuning.SPEAR_DAMAGE end
    if prefab == "hambat" and freshness and tuning.HAMBAT_DAMAGE and tuning.HAMBAT_MIN_DAMAGE_MODIFIER then
        local minimum = tuning.HAMBAT_MIN_DAMAGE_MODIFIER
        return tuning.HAMBAT_DAMAGE * (minimum + (1 - minimum) * freshness)
    end
end
local hammer_products = {pighead = {"pigskin", "twigs"}, pighouse = {"pigskin", "boards", "cutstone"}}
-- Dens are visible landmarks for an explicitly chosen hunt, never automatic
-- attack targets. They share the same client visibility/range filter as labs.
local structure_names = {researchlab = true, researchlab2 = true, campfire = true, firepit = true, cookpot = true, spiderden = true,
    pighouse = true, pighead = true, pigking = true, resurrectionstone = true, tallbirdnest = true,
    livingtree = true, livingtree_halloween = true, minotaurchest = true}
local cave_destinations = {cave_entrance_open = "caves", cave_exit = "surface"}
local site_landmarks = {multiplayer_portal = true, multiplayer_portal_moonrock = true, wormhole = true,
    cave_entrance = true, cave_entrance_open = true, cave_exit = true, rock_moon = true, rock_moon_shell = true,
    gravestone = true, mound = true,
    lichen = true, daywalker_pillar = true, mushtree_tall = true, mushtree_medium = true, mushtree_small = true,
    monkeybarrel = true, dropperweb = true, ancient_altar = true, ancient_altar_broken = true,
    nightmarelight = true, nightmarefissure = true,
    stalagmite = true, stalagmite_full = true, stalagmite_med = true, stalagmite_low = true,
    stalagmite_tall = true, stalagmite_tall_full = true, stalagmite_tall_med = true, stalagmite_tall_low = true}
for prefab in pairs(bulb_plants) do site_landmarks[prefab] = true end
-- Public species definitions are available to the client; never read a
-- creature/item's authoritative edible, health, fuel, or AI components.
local function food_values(prefab)
    local definition = G.VEGGIES and G.VEGGIES[prefab]
    if definition then return definition.hunger, definition.health, definition.sanity, definition.perishtime end
    local raw = prefab:match("^(.*)_cooked$")
    definition = raw and G.VEGGIES and G.VEGGIES[raw]
    if definition then return definition.cooked_hunger, definition.cooked_health, definition.cooked_sanity, definition.cooked_perishtime end
    local tuning = G.TUNING
    if not tuning then return end
    if prefab == "seeds" then return tuning.CALORIES_TINY / 2, 0, 0, tuning.PERISH_SUPERSLOW end
    if prefab == "seeds_cooked" then return tuning.CALORIES_TINY / 2, tuning.HEALING_TINY, 0, tuning.PERISH_MED end
    if prefab == "butterflywings" then return tuning.CALORIES_TINY, tuning.HEALING_MEDSMALL, 0, tuning.PERISH_FAST end
    if prefab == "meat" then return tuning.CALORIES_MED, tuning.HEALING_TINY, -(tuning.SANITY_SMALL or 0), tuning.PERISH_FAST end
    if prefab == "cookedmeat" then return tuning.CALORIES_MED, tuning.HEALING_SMALL, 0, tuning.PERISH_MED end
    if prefab == "smallmeat" then return tuning.CALORIES_SMALL, 0, -(tuning.SANITY_SMALL or 0), tuning.PERISH_FAST end
    if prefab == "cookedsmallmeat" then return tuning.CALORIES_SMALL, tuning.HEALING_TINY, 0, tuning.PERISH_MED end
    if prefab == "meatballs" then return tuning.CALORIES_SMALL * 5, tuning.HEALING_SMALL, tuning.SANITY_TINY, tuning.PERISH_MED end
    if prefab == "blue_cap" then return tuning.CALORIES_SMALL, tuning.HEALING_MED, -tuning.SANITY_MED, tuning.PERISH_MED end
    if prefab == "cutlichen" then return tuning.CALORIES_SMALL, tuning.HEALING_SMALL, -tuning.SANITY_TINY, tuning.PERISH_TWO_DAY end
    if prefab == "wormlight_lesser" then return tuning.CALORIES_SMALL, tuning.HEALING_SMALL, -tuning.SANITY_SMALL, tuning.PERISH_MED end
    if prefab == "butter" then return tuning.CALORIES_MED, tuning.HEALING_LARGE, 0, tuning.PERISH_SUPERSLOW end
end
-- These visible creatures can proactively attack Wilson without the generic
-- hostile tag (notably tallbirds). This is species knowledge, not server AI.
local hazard_species = {
    tallbird = true, tentacle = true, killerbee = true, hound = true,
    firehound = true, icehound = true, merm = true, mermguard = true,
    walrus = true, leif = true, leif_sparse = true,
}

local function now()
    return G.GetStaticTime()
end

local function report_error(message)
    message = tostring(message)
    if last_error ~= message then
        print((MCP_BRIDGE_INCLUDED and "[DST MCP] " or "[Constant Mind] ") .. message)
    end
    last_error = message
end

function transport.failed(message)
    transport.error = message
    transport.delay = math.min(8, (transport.delay or 1) * 2)
    transport.retry_at = now() + transport.delay
    report_error(message)
end

function transport.connected()
    return last_ack ~= nil and now() - last_ack <= 2 and transport.error == nil
end

-- [[MCP_BRIDGE_BEGIN]]
function transport.update_marker()
    local root = G.TheFrontEnd and G.TheFrontEnd.overlayroot
    if not root then return end
    if not transport.marker then
        local marker = root:AddChild(G.require("widgets/text")(G.UIFONT, 18))
        marker:SetHAnchor(G.ANCHOR_LEFT)
        marker:SetVAnchor(G.ANCHOR_BOTTOM)
        marker:SetScaleMode(G.SCALEMODE_PROPORTIONAL)
        marker:SetPosition(156, 30)
        marker:SetClickable(false)
        transport.marker = marker
    end
    local connected = transport.connected()
    local status = connected and "DST MCP: connected" or ((combat and combat.encounter) or combat_rl.active)
        and "DST MCP: waiting (local defense)" or "DST MCP: waiting for bridge"
    if status == transport.marker_status then return end
    transport.marker:SetString(status)
    if connected then transport.marker:SetColour(0.55, 0.92, 0.64, 1)
    else transport.marker:SetColour(1, 0.76, 0.43, 1) end
    transport.marker_status = status
end
-- [[MCP_BRIDGE_END]]

local cave_edge = {}
local function finish(id, status, result, message)
    if active and active.id == id and active.verb == "follow_cave_edge" and active.world == G.TheWorld and G.ThePlayer then
        result = result or {}
        result.landing = cave_edge.landing()
        result.from = {x=active.start_x,z=active.start_z}
        result.end_reason = active.edge_reason or (status=="succeeded" and "arrived" or "interrupted")
    end
    if not result and active and active.id == id and active.verb == "attack" then
        result = {target_id = tostring(active.target_id), prefab = active.prefab,
            attempts = active.attempts or 0, observed_swings = active.observed_swings or 0,
            dodges = active.dodges or 0, dodge_resumes = active.dodge_resumes or 0, phase = active.phase or "approach"}
    end
    results[#results + 1] = {id = id, status = status, result = result, error = message}
    if active and active.id == id then
        viewer.close("action_finished")
        last_passage_at = status == "succeeded" and (active.verb == "move_to" or active.verb == "follow_cave_edge") and now() or nil
        active = nil
    end
end

local function screen()
    return G.TheFrontEnd and G.TheFrontEnd:GetActiveScreen() or nil
end

-- DST's shard transition resets Lua, then starts a new client using these
-- settings. Never serialize the settings table: it also contains credentials.
local function migration_connection()
-- [[MCP_BRIDGE_BEGIN]]
    local settings = G.Settings
    if not settings or not G.RESET_ACTION or settings.reset_action ~= G.RESET_ACTION.JOIN_SERVER then return nil end
    local host = settings.serverIp
    if type(host) ~= "string" or host == "" then return nil end
    host = host:lower()
    if host ~= "127.0.0.1" and host ~= "localhost" and host ~= "::1" and host ~= "[::1]"
        and host ~= "::ffff:127.0.0.1" then return {loopback = false} end
    local port = tonumber(settings.serverPort)
    if port and port >= 1 and port <= 65535 and port == math.floor(port) then return {host = "127.0.0.1", port = port} end
-- [[MCP_BRIDGE_END]]
    return nil
end

local function migrating()
    return not disconnected and not G.TheWorld and not G.ThePlayer and G.TheFrontEnd ~= nil
        and G.IsMigrating ~= nil and G.IsMigrating()
end

local function lifecycle()
    if disconnected then return "disconnected" end
    if G.ThePlayer and G.ThePlayer:IsValid() then
        return G.ThePlayer:HasTag("playerghost") and "ghost" or "in_game"
    end
    local current = screen()
    if current and current.name == "LobbyScreen" and current.cb then return "character_select" end
    if G.TheWorld or not current or current.name == "LoadingScreen" or current.name == "ConnectingToGamePopup"
        or migrating() then return "loading" end
    return "frontend"
end

-- The Tab screen takes focus and may autopause. Reuse its native map texture
-- in a passive HUD child; the controller and manual Tab retain their usual UI.
function viewer.close(reason)
    viewer.run = nil
    if not viewer.widget then return end
    local widget, source = viewer.widget, viewer.source
    viewer.widget, viewer.source = nil, nil
    viewer.capture_view = nil
    viewer.last_reason = reason
    viewer.last_duration = now() - viewer.opened
    viewer.cooldown = now() + (viewer.last_duration < 2 and 12 or 90)
    local ok, message = pcall(function()
        if widget.inst:IsValid() then widget:Kill() end
    end)
    if not ok then report_error("Viewer map widget cleanup: " .. tostring(message)) end
    -- The normal map may have opened since our last tick, including underneath
    -- another screen. Its renderer now belongs to the game until Tab closes.
    ok, message = pcall(function()
        if source and source:IsValid() and source.MiniMap:IsVisible()
            and not G.TheFrontEnd:GetOpenScreenOfType("MapScreen") then
            source.MiniMap:ToggleVisibility()
        end
    end)
    if not ok then report_error("Viewer map texture cleanup: " .. tostring(message)) end
end

function viewer.hud_walking()
    local player = G.ThePlayer
    local controller = player.components.playercontroller
    return player.HUD ~= nil and screen() == player.HUD and controller:IsEnabled()
        and not controller:IsBusy() and player:HasTag("moving")
end

function viewer.walking(t)
    return active and last_ack and t-last_ack <= 1 and lifecycle() == "in_game"
        and combat:allows(active.owner_id) and not combat.encounter and not combat.paused
        and not emergency_light and not resume_after_combat and viewer.hud_walking()
end

function travel_camera.tick()
    local t, camera = now(), G.TheCamera
    local encounter = combat.encounter
    local escaping = encounter and encounter.phase == "disengage" and encounter.dodge_x
        and last_ack and t-last_ack <= 1 and lifecycle() == "in_game" and not combat.paused
        and not emergency_light and viewer.hud_walking()
    local walk = escaping and encounter or viewer.walking(t) and active
    local destination_x = walk and (escaping and walk.dodge_x or walk.x)
    local destination_z = walk and (escaping and walk.dodge_z or walk.z)
    if not destination_x or not destination_z or viewer.widget or not camera or not camera:CanControl()
        or walk.id == travel_camera.manual_walk or t < (travel_camera.manual_until or 0) then
        travel_camera.run = nil
        return
    end
    local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
    local run = travel_camera.run
    if not run or run.id ~= walk.id then
        travel_camera.run = {id=walk.id, x=x, z=z, at=t}
        return
    end
    -- A click can initially lead away from its destination around water.
    -- Sample displacement over a stride to ignore brief sidesteps and jitter.
    if t-run.at < 0.7 then return end
    local dx, dz = x-run.x, z-run.z
    run.x, run.z, run.at, run.sampled = x, z, t, true
    local distance = math.sqrt(dx*dx + dz*dz)
    if distance < 2.5 or (destination_x-x)^2 + (destination_z-z)^2 < 3^2 then return end
    local down, right = camera:GetDownVec(), camera:GetRightVec()
    -- The 30-degree margin keeps neighboring 45-degree views from alternating.
    if -(dx*down.x + dz*down.z) >= distance * math.cos(math.rad(30)) then return end
    local controller = G.ThePlayer.components.playercontroller
    local before = camera:GetHeadingTarget()
    if dx*right.x + dz*right.z > 0 then controller:RotLeft() else controller:RotRight() end
    if camera:GetHeadingTarget() ~= before then
        travel_camera.turns = travel_camera.turns + 1
        run.turned = true
    end
end

function viewer.open(player, t, x, z)
    local source = G.TheWorld.minimap
    local controller = player.components.playercontroller
    if not source or not source.MiniMap or source.MiniMap:IsVisible() or not controller:IsMapControlsEnabled() then return end
    local widget = G.require("widgets/mapwidget")(player)
    viewer.widget, viewer.opened, viewer.last_x, viewer.last_z, viewer.travelled = widget, t, x, z, 0
    player.HUD:AddChild(widget)
    widget:StopUpdating() -- MapWidget's update is for mouse dragging.
    widget:SetClickable(false)
    widget.bg:SetClickable(false)
    widget.img:SetClickable(false)
    widget.centerreticle:SetClickable(false)
    widget.centerreticle:Hide()
    viewer.source = source
    source.MiniMap:ToggleVisibility()
    widget:UpdateTexture()
    viewer.count = viewer.count + 1
    widget:MoveToFront()
    return true
end

function viewer.capture_safe(player, t)
    return viewer.safe and player and player.HUD and screen() == player.HUD and last_ack and t-last_ack <= 1
        and not active and not emergency_light and not combat.encounter and not combat.paused
        and not player:HasTag("moving") and player.components.playercontroller:IsEnabled()
        and not player.components.playercontroller:IsBusy()
end

function viewer.capture_projection()
    local view = viewer.capture_view
    if not view or not viewer.widget or now() - viewer.opened < 0.35 or not viewer.capture_safe(G.ThePlayer, now()) then return end
    local step, points = 32, {}
    for _, offset in ipairs({{0, 0}, {step, 0}, {0, step}, {step, step}}) do
        local x, z = view.x + offset[1], view.z + offset[2]
        -- DST's own MapScreen uses these normalized coordinates about the screen center.
        local u, v = viewer.widget:WorldPosToMapPos(x, z, 0)
        points[#points + 1] = {x = x, z = z, u = u, v = v}
    end
    return {id = view.id, points = points}
end

function viewer.tick()
    local t, player = now(), G.ThePlayer
    if viewer.capture_request then
        if not viewer.capture_safe(player, t) then viewer.close("capture_unsafe"); return end
        if not viewer.widget and viewer.last_capture ~= viewer.capture_request then
            local x, _, z = player.Transform:GetWorldPosition()
            if viewer.open(player, t, x, z) then
                viewer.last_capture = viewer.capture_request
                viewer.capture_view = {id = viewer.capture_request, x = x, z = z}
            end
        end
        return
    end
    if not viewer.safe or not viewer.walking(t) or active.verb ~= "move_to" then
        viewer.close("travel_interrupted")
        return
    end
    local phase = G.TheWorld.state and G.TheWorld.state.phase
    if phase ~= "day" and phase ~= "dusk" and not viewer.travel_light then viewer.close("light"); return end
    if viewer.cooldown and t < viewer.cooldown then return end
    local x, _, z = player.Transform:GetWorldPosition()
    local remaining = math.sqrt((active.x-x)^2 + (active.z-z)^2)
    local run = viewer.run
    if not run or run.id ~= active.id then
        viewer.run = {id=active.id, at=t, last_progress=t, x=x, z=z, distance=0}
        return
    end
    local walked = math.sqrt((x-run.x)^2 + (z-run.z)^2)
    if walked >= 0.25 then run.distance, run.last_progress, run.x, run.z = run.distance+walked, t, x, z end
    if t-run.last_progress >= 0.75 then viewer.close("stalled"); return end
    if viewer.widget then
        viewer.travelled = viewer.travelled + math.sqrt((x-viewer.last_x)^2 + (z-viewer.last_z)^2)
        viewer.last_x, viewer.last_z = x, z
        if remaining <= 6 then viewer.close("approaching_destination")
        elseif t-viewer.opened >= 4 then viewer.close("completed") end
        return
    end
    local elapsed, progress = t-run.at, run.distance
    -- Leave roughly a second of normal running for the viewer to see the arrival.
    if elapsed < 0.5 or progress < 2.5 or remaining < 12 then return end
    -- Give the first stride a chance to frame the route and let the native
    -- turn settle before revealing a stationary map.
    local framing = travel_camera.run
    if framing and (not framing.sampled or framing.turned and
        math.abs((G.TheCamera:GetHeading() - G.TheCamera:GetHeadingTarget() + 180) % 360 - 180) > 2) then return end
    viewer.open(player, t, x, z)
end

function beard.container(player)
    local inv = player.replica.inventory
    local slot = G.EQUIPSLOTS and G.EQUIPSLOTS.BEARD
    local sack = slot and inv.GetEquippedItem and inv:GetEquippedItem(slot)
    local container = sack and sack.replica and sack.replica.container
    if container and container:IsOpenedBy(player) then return sack, container end
end


local function inventory()
    local data = {items = {}, equipped = {}, counts = {twigs = 0, cutgrass = 0, carrot = 0}}
    local player = G.ThePlayer
    local inv = player and player.replica and player.replica.inventory
    if not inv then return data end
    local sack, beard_container = beard.container(player)
    local added = {}
    local function add(item, slot, location)
        if item and item:IsValid() and not added[item] then
            added[item] = true
            local stack = item.replica and item.replica.stackable
            local count = stack and stack:StackSize() or 1
            local record = {item_id = tostring(item.GUID), slot = slot, location = location, prefab = item.prefab, count = count}
            if stack and stack.MaxSize then record.max_stack = stack:MaxSize() end
            local classified = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local percent = classified and classified.percentused and classified.percentused:value()
            if percent and percent ~= 255 then record.percent = percent / 100 end
            local perish = classified and classified.perish and classified.perish:value()
            if perish and perish ~= 63 then record.perish_percent = perish / 62 end
            record.weapon_damage = weapon_damage(item.prefab, record.perish_percent)
            local food_hunger, food_health, food_sanity, shelf_life = food_values(item.prefab)
            if food_hunger and G.TUNING then
                if record.perish_percent and shelf_life then
                    -- Estimated in ordinary storage at the base perish rate.
                    record.perish_days = record.perish_percent * shelf_life / G.TUNING.TOTAL_DAY_TIME
                end
                local stale, spoiled = item:HasTag("stale"), item:HasTag("spoiled")
                record.hunger_value = food_hunger * (spoiled and G.TUNING.SPOILED_FOOD_HUNGER or stale and G.TUNING.STALE_FOOD_HUNGER or 1)
                record.health_value = food_health <= 0 and food_health or food_health * (spoiled and G.TUNING.SPOILED_FOOD_HEALTH or stale and G.TUNING.STALE_FOOD_HEALTH or 1)
                record.sanity_value = food_sanity < 0 and food_sanity or spoiled and G.TUNING.SANITY_SMALL * -1 or stale and 0 or food_sanity
            end
            local picker = player.components.playeractionpicker
            if picker and picker.GetInventoryActions and G.ACTIONS then
                local actions = picker:GetInventoryActions(item)
                record.can_eat = actions[1] ~= nil and actions[1].action == G.ACTIONS.EAT
            end
            if location == "beard" then
                data.beard.items[#data.beard.items + 1] = record
                data.beard.counts[item.prefab] = (data.beard.counts[item.prefab] or 0) + count
                return
            end
            if location == "equipped" then
                record.equipped = slot
                data.equipped[slot] = record
            elseif location == "active" then
                data.active_item = record
            end
            data.items[#data.items + 1] = record
            data.counts[item.prefab] = (data.counts[item.prefab] or 0) + count
        end
    end
    for slot, item in pairs(inv:GetItems()) do add(item, slot, "inventory") end
    if inv.GetEquips then
        for slot, item in pairs(inv:GetEquips()) do add(item, slot, "equipped") end
    end
    local overflow = inv.GetOverflowContainer and inv:GetOverflowContainer()
    if overflow then
        for slot, item in pairs(overflow:GetItems()) do add(item, slot, "backpack") end
    end
    if beard_container then
        data.beard = {sack_id = tostring(sack.GUID), slots = beard_container:GetNumSlots(), counts = {}, items = {}}
        for slot, item in pairs(beard_container:GetItems()) do add(item, slot, "beard") end
    end
    add(inv:GetActiveItem(), nil, "active")
    data.full = inv:IsFull() and (not overflow or not overflow.IsFull or overflow:IsFull())
    if inv.GetNumSlots then
        local occupied = 0
        for _ in pairs(inv:GetItems()) do occupied = occupied + 1 end
        data.main_free_slots = math.max(0, inv:GetNumSlots() - occupied)
        data.free_slots = data.main_free_slots
        if overflow and overflow.GetNumSlots then
            occupied = 0
            for _ in pairs(overflow:GetItems()) do occupied = occupied + 1 end
            data.free_slots = data.free_slots + math.max(0, overflow:GetNumSlots() - occupied)
        end
    end
    return data
end

local function action_for(target, wanted)
    local player = G.ThePlayer
    local picker = player and player.components.playeractionpicker
    if not picker or not target:IsValid() then return nil end
    -- Typed automation chooses a scene/tool action, not whatever the current
    -- mouse-modifier context would do. A held force-inspect key otherwise makes
    -- every visible resource LOOKAT and falsely removes it from observations.
    -- These native picker methods still apply component rules/action filters;
    -- the server independently validates the explicit, unmodified click.
    if wanted == "ATTACK" then
        -- The native mouse picker constructs ATTACK from the combat replica;
        -- it is not an EQUIPPED component action supplied by an axe or spear.
        -- Keep native target validation and action filters without inheriting
        -- the physical force-inspect modifier from GetLeftClickActions.
        local combat = player.replica.combat
        if not target.replica or not target.replica.combat or not combat or not combat:CanTarget(target) then return nil end
        for _, action in ipairs(picker:SortActionList({G.ACTIONS.ATTACK}, target, nil)) do
            if action.action == G.ACTIONS.ATTACK then return action end
        end
        return nil
    end
    if wanted == "MIGRATE" or wanted == "JUMPIN" or wanted == "RUMMAGE" or wanted == "HARVEST" then
        for _, action in ipairs(picker:GetSceneActions(target)) do
            if action.action == G.ACTIONS[wanted] then return action end
        end
        return nil
    end
    local tool = wanted and player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS) or nil
    local actions = wanted and (tool and picker:GetEquippedItemActions(target, tool) or {}) or picker:GetSceneActions(target)
    for _, action in ipairs(actions) do
        if wanted and action.action == G.ACTIONS[wanted]
            or not wanted and (action.action == G.ACTIONS.PICK or action.action == G.ACTIONS.PICKUP) then return action end
    end
    if wanted and tool then
        for _, action in ipairs(picker:GetEquippedItemActions(target, tool, true)) do
            if action.action == G.ACTIONS[wanted] then return action, true end
        end
    end
    return nil
end

local function visible(target, radius)
    return target and target:IsValid() and target.entity:IsVisible() and not target:HasTag("INLIMBO")
        and G.ThePlayer:GetDistanceSqToInst(target) <= (radius or 35)^2 and G.CanEntitySeeTarget(G.ThePlayer, target)
end

-- Only replicated, stationary colliders that still block characters are obstacles.
-- Stumps and opened gates can retain their prefab and lose their collision mask.
local function obstacle_clearance(player, entity)
    local physics = entity.Physics
    if not physics or not entity:HasTag("blocker") or physics:GetMass() ~= 0
        or G.bit.band(physics:GetCollisionMask(), G.COLLISION.CHARACTERS) == 0 then return nil end
    local radius = physics:GetRadius()
    if radius > 0 then return radius + player:GetPhysicsRadius(0.5) end
end

local function obstructs_leg(x, z, tx, tz, ox, oz, clearance, pickup)
    local dx, dz, ax, az = tx - x, tz - z, ox - x, oz - z
    local length_sq, dot = dx*dx + dz*dz, ax*dx + az*dz
    if dot <= 0 or length_sq == 0 then return false end -- moving out of contact
    -- Drops touching a bush can replicate just inside the contact radius.
    -- Allow rounding at the pickup endpoint only, never on a crossing leg.
    if pickup and dot >= length_sq then clearance = clearance - 0.001 end
    local along = math.min(1, dot / length_sq)
    return (ax - along*dx)^2 + (az - along*dz)^2 < clearance^2
end

local function obstacle_on_approach(x, z, tx, tz, target_id, obstacles, pickup)
    for _, obstacle in ipairs(obstacles) do
        if obstacle.target_id ~= target_id and obstructs_leg(x, z, tx, tz, obstacle.x, obstacle.z, obstacle.clearance, pickup) then
            return obstacle
        end
    end
end

local function packable_station(target)
    return field_station ~= nil and field_station.entity == target
        and field_station.player == G.ThePlayer and field_station.world == G.TheWorld
        and target:IsValid() and target.prefab == "researchlab" and target:HasTag("HAMMER_workable")
        and not target:HasTag("burnt") and not target:HasTag("fire")
end

local function stationary_source(source)
    return tree_products[source.prefab] or portable_lights[source.prefab] or bulb_plants[source.prefab]
        or source.prefab == "campfire" or source.prefab == "firepit"
end

local function stationary_lights()
    local player = G.ThePlayer
    if not player then return {} end
    local px, _, pz = player.Transform:GetWorldPosition()
    local by_source = {}
    for _, entity in ipairs(G.TheSim:FindEntities(px, 0, pz, 35)) do
        local light = entity.Light
        if light and light.IsEnabled and light:IsEnabled() and light.GetCalculatedRadius then
            local source = entity
            for _ = 1, 4 do
                if stationary_source(source) then break end
                source = source.entity and source.entity.GetParent and source.entity:GetParent()
                if not source then break end
            end
            if source and source ~= player and visible(source)
                and not source:HasTag("activeprojectile") and not source:HasTag("FX")
                and stationary_source(source) and not (portable_lights[source.prefab] and source.entity.GetParent and source.entity:GetParent()) then
                -- Rendered light is observable; fuel duration and server fire
                -- propagation are not. Leave a margin before the dim fringe.
                local radius = math.max(0, light:GetCalculatedRadius() * 0.75 - 0.5)
                if radius > 0 then
                    local id = tostring(source.GUID)
                    local x, _, z = source.Transform:GetWorldPosition()
                    if not by_source[id] or radius > by_source[id].radius then
                        local spring = G.TheWorld and G.TheWorld.state and G.TheWorld.state.season == "spring"
                        local minimum = tree_products[source.prefab] and 3.5 * (spring and G.TUNING.SPRING_FIRE_RANGE_MOD or 1) or 0
                        by_source[id] = {target_id = id, prefab = source.prefab, x = x, z = z, radius = radius, min_radius = minimum}
                    end
                end
            end
        end
    end
    local result = {}
    for _, light in pairs(by_source) do result[#result + 1] = light end
    return result
end

local function stationary_light_at(x, z)
    for _, light in ipairs(stationary_lights()) do
        local distance = (light.x - x)^2 + (light.z - z)^2
        if distance <= light.radius^2 and distance >= light.min_radius^2 then return light end
    end
end

local function light_covers_segment(light, x, z, tx, tz)
    local start = (x - light.x)^2 + (z - light.z)^2
    local finish = (tx - light.x)^2 + (tz - light.z)^2
    if start > light.radius^2 or finish > light.radius^2 then return false end
    local dx, dz = tx - x, tz - z
    local length = dx * dx + dz * dz
    local t = length > 0 and math.max(0, math.min(1, ((light.x - x) * dx + (light.z - z) * dz) / length)) or 0
    return (x + t * dx - light.x)^2 + (z + t * dz - light.z)^2 >= light.min_radius^2
end

local function lit_segment(x, z, tx, tz)
    for _, light in ipairs(stationary_lights()) do
        if light_covers_segment(light, x, z, tx, tz) then return true end
    end
    return false
end

local function isolated_tree(target)
    if not tree_products[target.prefab] or tree_products[target.prefab][1] == "livinglog" or not target:HasTag("canlight")
        or target:HasTag("stump") or target:HasTag("burnt") or target:HasTag("fire")
        or not visible(target, 12) then return false end
    local player = G.ThePlayer
    local world = G.TheWorld
    -- A revealed map does not certify a currently dark forest. Every clearance
    -- sample must also be visible now; ordinary torchlight usually cannot
    -- establish a twelve-unit survey at night, while full moon light can.
    if not world or not world.state or not player.CanSeePointOnMiniMap or not G.CanEntitySeePoint then return false end
    if world.state.phase == "night" then
        local hands = inventory().equipped[G.EQUIPSLOTS.HANDS]
        if not hands or hands.prefab ~= "torch" or (hands.percent or 0) <= 0.2 then return false end
    end
    local x, _, z = target.Transform:GetWorldPosition()
    local px, _, pz = player.Transform:GetWorldPosition()
    local spring = world.state.season == "spring"
    local clearance = 3.5 * (spring and G.TUNING.SPRING_FIRE_RANGE_MOD or 1) + 0.5
    if (x - px)^2 + (z - pz)^2 < clearance^2 then return false end
    -- Reject crowded trees before sampling the entire disk for fog and darkness.
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 12)) do
        if entity ~= target and entity ~= player and entity:IsValid() and not entity:HasTag("INLIMBO") then
            local ex, _, ez = entity.Transform:GetWorldPosition()
            if (ex - x)^2 + (ez - z)^2 <= 12^2 and (entity:HasTag("canlight") or entity:HasTag("fire")
                or entity:HasTag("structure") or structure_names[entity.prefab]
                or entity.replica and entity.replica.combat or entity:HasTag("animal") or entity:HasTag("monster")) then return false end
        end
    end
    local steps = math.max(1, math.ceil(math.sqrt((x - px)^2 + (z - pz)^2)))
    if not world.Map then return false end
    for step = 0, steps do
        local tx, tz = px + (x - px) * step / steps, pz + (z - pz) * step / steps
        if not player:CanSeePointOnMiniMap(tx, 0, tz) or not world.Map:IsPassableAtPoint(tx, 0, tz)
            or not G.CanEntitySeePoint(player, tx, 0, tz) then return false end
    end
    for dx = -12, 12, 3 do
        for dz = -12, 12, 3 do
            if dx * dx + dz * dz <= 12^2 and (not player:CanSeePointOnMiniMap(x + dx, 0, z + dz)
                or not G.CanEntitySeePoint(player, x + dx, 0, z + dz)) then return false end
        end
    end
    return true
end

local function work_kind(target)
    if target:HasTag("fire") then return nil end
    if target:HasTag("burnt") then
        if charcoal_trees[target.prefab] and target:HasTag("CHOP_workable") then return "CHOP", "axe", {"charcoal"} end
        return nil
    end
    if tree_products[target.prefab] then
        if target:HasTag("stump") and target:HasTag("DIG_workable") then return "DIG", "shovel", {tree_products[target.prefab][1]} end
        if target:HasTag("CHOP_workable") then return "CHOP", "axe", tree_products[target.prefab] end
    elseif rock_products[target.prefab] and target:HasTag("MINE_workable") then
        return "MINE", "pickaxe", rock_products[target.prefab]
    elseif hammer_products[target.prefab] and target:HasTag("HAMMER_workable") then
        return "HAMMER", "hammer", hammer_products[target.prefab]
    elseif mushroom_caps[target.prefab] and target:HasTag("DIG_workable") then
        return "DIG", "shovel", {mushroom_caps[target.prefab]}
    end
end

local function world_state()
    if not G.TheWorld or not G.TheWorld.state then return nil end
    local world = G.TheWorld.state
    local result = {day = world.cycles + 1, phase = world.phase, season = world.season, time = world.time}
    local world_id = G.TheNet and G.TheNet.GetSessionIdentifier and G.TheNet:GetSessionIdentifier()
    if type(world_id) == "string" and world_id ~= "" then result.id = world_id end
    local server_name = G.TheNet and G.TheNet.GetServerName and G.TheNet:GetServerName()
    if type(server_name) == "string" and server_name ~= "" then result.server_name = server_name end
    result.shard = G.TheWorld.HasTag and G.TheWorld:HasTag("cave") and "caves" or "surface"
    result.full_moon = result.shard == "surface" and (world.isfullmoon == true or world.moonphase == "full")
    if result.shard == "caves" then result.cave_phase = world.cavephase end
    if result.shard == "caves" and world.nightmarephase ~= "none" then
        result.nightmare_phase = world.nightmarephase
    end
    local net = G.TheWorld.net
    local clock = net and net.components and net.components.clock
    if clock and clock.GetTimeUntilPhase then
        result.time_to_night = world.phase == "night" and 0 or clock:GetTimeUntilPhase("night")
        result.time_to_day = clock:GetTimeUntilPhase("day")
    end
    return result
end

-- These are public ground labels, not world-generation biome identities. Roads
-- are recorded separately because a road can cross several kinds of ground.
local terrain_classes = {
    ROCKY = "rocky", METEOR = "rocky", GRASS = "grassland", SAVANNA = "savanna",
    FOREST = "forest", DECIDUOUS = "forest", MARSH = "marsh", DIRT = "dirt",
    DESERT_DIRT = "desert", ROAD = "road", WOODFLOOR = "floor", CARPET = "floor", CHECKER = "floor",
    MUD = "mud", FUNGUS = "fungus", FUNGUSRED = "fungus", FUNGUSGREEN = "fungus",
}
local map_survey = nil

-- The caller must establish minimap visibility before reading any map field.
local function land_passability(map, x, z)
    -- Native land movement includes the visible shoreline overhang, but must
    -- not borrow walkability from a boat or permit open water.
    local passable, overhang = map:IsPassableAtPoint(x, 0, z, false, true)
    return not not passable, not not overhang
end

local function visible_web(player, x, z)
    local creep = G.TheWorld and G.TheWorld.GroundCreep
    if creep and player and player.player_classified and player.CanSeePointOnMiniMap and player:CanSeePointOnMiniMap(x, 0, z)
        and G.CanEntitySeePoint and G.CanEntitySeePoint(player, x, 0, z) then return not not creep:OnCreep(x, 0, z) end
end

local function terrain_at(map, x, z, passable, overhang)
    local tile = map.GetTileAtPoint and map:GetTileAtPoint(x, 0, z)
    local name = tile ~= nil and G.INVERTED_WORLD_TILES and G.INVERTED_WORLD_TILES[tile]
        or tile ~= nil and G.GROUND_NAMES and G.GROUND_NAMES[tile] or nil
    if type(name) ~= "string" then name = nil end
    local road = G.RoadManager and G.RoadManager.IsOnRoad and G.RoadManager:IsOnRoad(x, 0, z)
        or tile ~= nil and G.GROUND_ROADWAYS and G.GROUND_ROADWAYS[tile] or false
    local terrain_class = overhang and "shore" or name and name:sub(1, 6) == "OCEAN_" and "water"
        or name and terrain_classes[name:upper()] or "other"
    return {x = x, z = z, tile = tile, terrain_type = name, terrain_class = terrain_class,
        road = not not road, passable = passable, overhang = not not overhang, web = visible_web(G.ThePlayer, x, z)}
end

local function resource_approach(player, x, z, avoid_webs, solid_ground)
    local map = G.TheWorld and G.TheWorld.Map
    if not map or not player.CanSeePointOnMiniMap or not player.player_classified then
        return {reachable = false, reason = "unrevealed"}
    end
    local px, _, pz = player.Transform:GetWorldPosition()
    local steps = math.max(1, math.ceil(math.sqrt((x - px)^2 + (z - pz)^2) * (solid_ground and 2 or 1)))
    local last_x, last_z
    for step = 0, steps do
        local sx, sz = px + (x - px) * step / steps, pz + (z - pz) * step / steps
        if not player:CanSeePointOnMiniMap(sx, 0, sz) then
            return {reachable = false, reason = "unrevealed", x = last_x, z = last_z}
        end
        local passable, overhang = land_passability(map, sx, sz)
        if not passable or solid_ground and overhang then
            local reason = map:IsOceanAtPoint(sx, 0, sz, true) and "water" or "blocked"
            return {reachable = false, reason = reason, x = last_x, z = last_z}
        end
        local web = visible_web(player, sx, sz)
        if web and (step > 0 or avoid_webs) then return {reachable = false, reason = "webbed ground"} end
        if avoid_webs and web == nil then return {reachable = false, reason = "outside current light"} end
        last_x, last_z = sx, sz
    end
    return {reachable = true, reason = "clear", x = x, z = z}
end

local function require_web_free_leg(player, x, z)
    local approach = resource_approach(player, x, z, true)
    if not approach.reachable then error("Choose another bridge-edge step: " .. approach.reason) end
end

-- Only inspect the destination on the revealed map. DST owns the route around
-- water and cave voids, including detours through unseen ground.
local function route_landing(player, x, z)
    local map = G.TheWorld and G.TheWorld.Map
    if map and player.player_classified and player.CanSeePointOnMiniMap and player:CanSeePointOnMiniMap(x, 0, z)
        and land_passability(map, x, z) and not visible_web(player, x, z) then return {x = x, z = z} end
end

-- A ground click beside a solid work target must land on the target's bank.
-- Check only the last two units here. The game's locomotor owns the approach.
local function target_landing(player, target, solid)
    local x, z = target.x, target.z
    if not route_landing(player, x, z) then return nil end
    if solid then
        local px, _, pz = player.Transform:GetWorldPosition()
        local gap = math.sqrt((px-x)^2 + (pz-z)^2)
        if gap > 2 then
            local dx, dz = (px-x)/gap, (pz-z)/gap
            for _, turn in ipairs({0, 1, -1, 2, -2, 3, -3, 4}) do
                local a = turn*math.pi/4
                local sx, sz = dx*math.cos(a)-dz*math.sin(a), dx*math.sin(a)+dz*math.cos(a)
                local foot = route_landing(player, x+2*sx, z+2*sz)
                if foot and route_landing(player, x+sx, z+sz) then return foot end
            end
        end
    end
    return {x=x, z=z}
end

-- Validate a place to stand within prototyping range. The station's own
-- collision shape makes its center an unsuitable movement destination.
local function station_approach(player, x, z)
    local px, _, pz = player.Transform:GetWorldPosition()
    local distance = math.sqrt((px - x)^2 + (pz - z)^2)
    if distance <= 2 then return resource_approach(player, px, pz) end
    local dx, dz = (px - x) / distance, (pz - z) / distance
    local first
    for _, turn in ipairs({0, 1, -1, 2, -2}) do
        local a = turn * math.pi / 4
        local sx, sz = x + 2 * (dx * math.cos(a) - dz * math.sin(a)), z + 2 * (dx * math.sin(a) + dz * math.cos(a))
        local approach = resource_approach(player, sx, sz)
        if approach.reachable then return approach end
        first = first or approach
    end
    return first
end

local function require_resource_approach(player, x, z, target, station, pickup)
    local approach = station and station_approach(player, x, z) or resource_approach(player, x, z)
    if not approach.reachable and (approach.reason == "water" or approach.reason == "blocked" or approach.reason == "unrevealed")
        and route_landing(player, x, z) then return end
    if not approach.reachable then error("Resource direct land approach is " .. approach.reason .. "; choose a reachable target or landward route") end
    local px, _, pz = player.Transform:GetWorldPosition()
    for _, entity in ipairs(G.TheSim:FindEntities(px, 0, pz, 35, {"blocker"})) do
        if entity ~= target and visible(entity) then
            local clearance = obstacle_clearance(player, entity)
            local ox, _, oz = entity.Transform:GetWorldPosition()
            if clearance and obstructs_leg(px, pz, approach.x, approach.z, ox, oz, clearance, pickup) then
                error("Resource direct land approach is blocked by " .. entity.prefab .. "; choose a different lookout")
            end
        end
    end
end

local function survey_corridors(player, map, x, z)
    local gx, gz = math.floor(x / 4 + 0.5) * 4, math.floor(z / 4 + 0.5) * 4
    if not resource_approach(player, gx, gz).reachable then return {}, {} end
    local rays = {}
    for _, direction in ipairs({{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) do
        local dx, dz = direction[1], direction[2]
        local length = 0
        for step = 1, 24 do
            local sx, sz = gx + step * dx, gz + step * dz
            if not player:CanSeePointOnMiniMap(sx, 0, sz) or not land_passability(map, sx, sz) then break end
            if step % 4 == 0 then length = step end
        end
        if length > 0 then rays[#rays + 1] = {x = gx, z = gz, to_x = gx + length * dx, to_z = gz + length * dz} end
    end
    if x == gx and z == gz then return rays, rays end
    local connected = {{x = x, z = z, to_x = gx, to_z = gz}}
    for _, ray in ipairs(rays) do connected[#connected + 1] = ray end
    return rays, connected
end

local function survey_map(player, map, x, z, world_id)
    local time = now()
    if map_survey and map_survey.player == player and map_survey.world == G.TheWorld
        and map_survey.map == map and map_survey.world_id == world_id
        and time >= map_survey.time and time - map_survey.time < 1
        and (x - map_survey.x)^2 + (z - map_survey.z)^2 < 16 then
        local at_origin = x == map_survey.x and z == map_survey.z
        return map_survey.samples, map_survey.frontiers, at_origin and map_survey.connected or map_survey.rays
    end
    local samples, frontiers, sampled = {}, {}, {}
    local function sample(px, pz, passable, overhang)
        local key = tostring(math.floor(px * 100 + 0.5)) .. ":" .. tostring(math.floor(pz * 100 + 0.5))
        local record = sampled[key]
        if not record then
            record = terrain_at(map, px, pz, passable, overhang)
            sampled[key], samples[#samples + 1] = record, record
        end
        return record
    end
    if player:CanSeePointOnMiniMap(x, 0, z) then
        local origin_passable, origin_overhang = land_passability(map, x, z)
        sample(x, z, origin_passable, origin_overhang)
        if origin_passable then
            for step = 0, 15 do
                local angle = step * math.pi / 8
                local dx, dz = math.cos(angle), math.sin(angle)
                local last_x, last_z, last_overhang, approach_x, approach_z = x, z, origin_overhang, x, z
                local crossed_gap, on_land, bank = false, true, nil
                for distance = 2, 48, 2 do
                    local px, pz = x + distance * dx, z + distance * dz
                    -- A revealed bank beyond a gap can be clicked. It does not
                    -- establish a land corridor across that gap.
                    if not player:CanSeePointOnMiniMap(px, 0, pz) then
                        if on_land then
                            local edge = sample(last_x, last_z, true, last_overhang)
                            if not edge.web then
                                frontiers[#frontiers + 1] = {x = edge.x, z = edge.z, tile = edge.tile,
                                    terrain_type = edge.terrain_type, terrain_class = edge.terrain_class, road = edge.road,
                                    heading_x = dx, heading_z = dz, unknown_x = px, unknown_z = pz,
                                    approach_x = crossed_gap and edge.x or approach_x, approach_z = crossed_gap and edge.z or approach_z,
                                    native_route = crossed_gap or nil}
                            end
                        end
                        crossed_gap, on_land = true, false
                    else
                        local passable, overhang = land_passability(map, px, pz)
                        if passable then
                            last_x, last_z, last_overhang = px, pz, overhang
                            if distance % 4 == 0 then
                                local point = sample(px, pz, true, overhang)
                                if crossed_gap and not point.web then bank = point end
                            end
                            if distance <= 28 then approach_x, approach_z = px, pz end
                        elseif on_land then
                            sample(px, pz, false, overhang)
                            crossed_gap = true
                        end
                        on_land = passable
                    end
                end
                if bank then bank.native_route = true end
            end
        end
    end
    local rays, connected = survey_corridors(player, map, x, z)
    map_survey = {player = player, world = G.TheWorld, map = map, world_id = world_id,
        time = time, x = x, z = z, samples = samples, frontiers = frontiers, rays = rays, connected = connected}
    return samples, frontiers, connected
end

local function placement(recipe)
    local player = G.ThePlayer
    local builder = player.replica.builder
    if not builder or not builder.CanBuildAtPoint then return nil end
    local px, _, pz = player.Transform:GetWorldPosition()
    for radius = 2, 6, 2 do
        for step = 0, 7 do
            local angle = step * math.pi / 4
            local x, z = px + radius * math.cos(angle), pz + radius * math.sin(angle)
            if builder:CanBuildAtPoint(G.Vector3(x, 0, z), recipe, 0) then return {x = x, z = z} end
        end
    end
end

local function confirmed_buffer(builder, name)
    -- IsBuildBuffered also counts an optimistic inventory preview on the
    -- remote client. Read the replicated paid build before confirming it.
    if G.ThePlayer.components.playercontroller.ismastersim then return builder:IsBuildBuffered(name) end
    local builds = builder.classified and builder.classified.bufferedbuilds
    return builds ~= nil and builds[name] ~= nil and builds[name]:value() == true
end

local function recipes(requested, skip_placement)
    local result = {}
    local player = G.ThePlayer
    local builder = player and player.replica and player.replica.builder
    if not builder or not G.AllRecipes then return result end
    local names = requested and {requested} or {}
    if not requested then
        local added = {}
        local function include(name, dependencies)
            if added[name] then return end
            added[name] = true
            names[#names + 1] = name
            local recipe = G.AllRecipes[name]
            if dependencies and recipe then
                for _, ing in ipairs(recipe.ingredients) do
                    if G.AllRecipes[ing.type] then include(ing.type, true) end
                end
            end
        end
        for _, name in ipairs(catalog.watch) do include(name, true) end
        for _, name in ipairs(recipe_names) do include(name, false) end
    end
    for _, name in ipairs(names) do
        local recipe = G.AllRecipes[name]
        local can_learn = recipe and builder:CanLearn(name)
        -- Native CanLearn checks the activated builder skill. Omit inaccessible
        -- skill recipes rather than inventing a prototyper dependency for them.
        if recipe and can_learn then
            local known = builder:KnowsRecipe(recipe)
            local can_prototype = can_learn and G.CanPrototypeRecipe(recipe.level, builder:GetTechTrees())
            local buffered = confirmed_buffer(builder, name)
            local record = {
                name = name, product = recipe.product, ingredients = {}, known = known,
                needs_prototyper = not known and not can_prototype,
                can_build = buffered or (builder:HasIngredients(recipe) and (known or can_prototype)),
                structure = recipe.placer ~= nil, buffered = buffered,
                supported = true, technology = {}, amount = recipe.numtogive or 1,
            }
            for technology, level in pairs(recipe.level or {}) do
                if level > 0 then record.technology[technology] = level end
            end
            for _, ingredient in ipairs(recipe.ingredients) do
                local modifier = builder:IngredientMod()
                record.ingredients[#record.ingredients + 1] = {
                    prefab = ingredient.type, amount = math.max(1, G.RoundBiasedUp(ingredient.amount * modifier)),
                }
            end
            for _, group in ipairs({"character_ingredients", "tech_ingredients"}) do
                if recipe[group] and #recipe[group] > 0 then
                    record[group] = {}
                    for _, ingredient in ipairs(recipe[group]) do
                        record[group][#record[group]+1] = {prefab = ingredient.type, amount = ingredient.amount}
                    end
                end
            end
            if record.structure and not skip_placement then record.placement = placement(recipe) end
            result[name] = record
        end
    end
    return result
end

function catalog.disposition(prefab, id, epic)
    local policy = combat and combat.policy or {}
    local target = policy.targets and policy.targets[tostring(id)]
    if target then return target, "target override" end
    local rule = policy.prefabs and policy.prefabs[prefab]
    if rule then return rule, "prefab override" end
    if prefab == "minotaur" then return "safe", "Guardian arrival stop" end
    if epic or prefab == "dragonfly" then return "safe", "boss" end
    if prefab == "butterfly" or prefab == "catcoon" or prefab == "mole" then return "hostile", "short hunt" end
    if is_sanity_shadow(prefab) then return "hostile", "targetable sanity nightmare" end
    return "ignore", "ordinary passage"
end

function catalog.routine(prefab) return combat:routine(prefab) end

function catalog.mob_page(query)
    if not catalog.identities then
        local ids = {}
        for _, entry in pairs(G.require("screens/redux/scrapbookdata")) do
            if entry.type == "creature" or entry.type == "giant" then ids[entry.prefab] = entry.type end
        end
        for prefab in pairs(combat_species) do ids[prefab] = ids[prefab] or "variant" end
        catalog.identities = ids
    end
    local names, observations = {}, {}
    for prefab in pairs(catalog.witnessed) do catalog.identities[prefab] = catalog.identities[prefab] or "witnessed" end
    for _, mob in ipairs(catalog.observed or {}) do
        catalog.identities[mob.prefab] = catalog.identities[mob.prefab] or "witnessed"
        observations[mob.prefab] = observations[mob.prefab] or {}
        table.insert(observations[mob.prefab], mob)
    end
    for prefab in pairs(catalog.identities) do
        if prefab:find((query.query or ""):lower(), 1, true) then names[#names+1] = prefab end
    end
    table.sort(names)
    local offset, page = query.offset or 0, {}
    local last = math.min(offset + (query.limit or 32), #names)
    for n = offset+1, last do
        local name = names[n]
        local flag, reason = catalog.disposition(name, nil, catalog.identities[name] == "giant")
        page[#page+1] = {prefab=name, category=catalog.identities[name], disposition=flag, reason=reason,
            routine=combat:routine(name), observed=observations[name] or {}}
    end
    return {id=query.id,total=#names,offset=offset,next_offset=last<#names and last or nil,mobs=page}
end

function catalog.page(query)
    if query.catalog == "mobs" then return catalog.mob_page(query) end
    local builder = G.ThePlayer.replica.builder
    local matches = {}
    local query_text = (query.query or ""):lower()
    for name, recipe in pairs(G.AllRecipes) do
        if type(name) == "string" and type(recipe.product) == "string" and
            (not query.exact or name == query.exact) and
            (name:lower():find(query_text, 1, true) or recipe.product:lower():find(query_text, 1, true)) and builder:CanLearn(name) then
            matches[#matches+1] = name
        end
    end
    table.sort(matches)
    local offset = query.offset or 0
    local last = math.min(offset + (query.limit or 32), #matches)
    local page = {id = query.id, total = #matches, offset = offset, recipes = {}, next_offset = last < #matches and last or nil}
    for index = offset + 1, last do
        local name = matches[index]
        page.recipes[name] = recipes(name, true)[name]
    end
    return page
end

local function observe()
    observation_count = observation_count + 1
    local current = screen()
    local state = {
        screen = current and current.name or nil,
        lifecycle = lifecycle(),
        migrating = migrating(),
        connection = migration_connection(),
        inventory = inventory(),
        targets = {},
        structures = {}, watched_pois = {}, poi_watch = {}, threats = {}, mobs = {}, lights = {}, obstacles = {}, exploration_points = {}, map_samples = {}, fog_frontiers = {}, map_corridors = {},
        adapter = {version = adapter_version, capabilities = {"held_work", "stationary_light", "toss_torch", "isolated_ignition", "observed_map", "skills", "unequip", "portable_station", "viewer_map", "viewer_camera", "demo_record", "rl_policy", "ag_lua", "combat_rl", "combat_v2", "combat_lua", "map_lua", "poi_watch", "drop_light", "drop_item", "cook_meatballs", "cook_meat", "cook_green_cap", "cook_blue_cap", "refuel_lantern", "feed_beefalo", "play_pan_flute"}},
        active_command = active and {id = active.id, verb = active.verb} or nil,
        local_control = combat and combat:snapshot() or nil,
        rl_policy = rl_policy.snapshot and rl_policy.snapshot() or {
            active = rl_policy.active == true,
            backend = rl_policy.backend,
            hz = rl_policy.hz,
            activation_id = rl_policy.activation_id,
            revoked_activation_id = rl_policy.revoked_activation_id,
            revoked_reason = rl_policy.revoked_reason,
        },
        combat_rl = combat_rl.snapshot and combat_rl.snapshot() or {
            active = combat_rl.active == true,
            backend = combat_rl.backend,
            ambush_armed = combat_rl.ambush_armed == true,
        },
        map_unet = map_unet.status and map_unet.status() or {ready = false},
        map_predict_result = map_unet.completed_result,
        last_error = last_error,
        available_characters = {"wilson"},
    }
    if map_unet.completed_result ~= nil then
        map_unet.sent_result_id = map_unet.completed_result.id
    end
    state.adapter.performance = performance
    if combat and combat.encounter and combat.encounter.trial_recovery then state.adapter.client_clock = now() end
    state.adapter.frame_timing = frame_timing
    state.adapter.position_timing = position_timing
    if active and active.verb == "attack" then
        local encounter = combat and combat.encounter
        state.active_command.combat = encounter and {target_id = tostring(encounter.target_id), prefab = encounter.prefab,
            phase = encounter.phase, attempts = encounter.attempts, observed_swings = encounter.observed_swings,
            dodges = encounter.dodges, dodge_resumes = encounter.dodge_resumes} or {
            target_id = tostring(active.target_id), prefab = active.prefab, phase = active.phase or "approach",
            attempts = active.attempts or 0, observed_swings = active.observed_swings or 0}
    end
    state.adapter.counters = {watchdog_ticks = watchdog_ticks, observations = observation_count}
    if state.lifecycle == "character_select" then
        state.character_selection = {character = "wilson", name = "Wilson", owned = G.IsCharacterOwned("wilson")}
    end
    local player = G.ThePlayer
    if state.lifecycle == "disconnected" or not player or not player:IsValid() then return state end
    if G.TheCamera and G.TheCamera.GetHeadingTarget then
        state.viewer_camera = {heading=G.TheCamera:GetHeading(), target_heading=G.TheCamera:GetHeadingTarget(), turns=travel_camera.turns}
    end
    local x, _, z = player.Transform:GetWorldPosition()
    state.player = {prefab = player.prefab, name = player:GetDisplayName(), x = x, z = z}
    local controller = player.components.playercontroller
    state.player.busy = emergency_light ~= nil or resume_after_combat ~= nil or armor.craft ~= nil
        or controller and controller:IsBusy() or false
    state.player.restoring_light = emergency_light ~= nil
    state.player.controls_enabled = controller and controller:IsEnabled() or false
    state.player.moving = player:HasTag("moving")
    if active and active.verb == "move_to" and active.native_detour then state.native_route_id = active.id end
    state.player.attacking = player:HasTag("attack")
    state.player.spawn_protected = player:HasTag("spawnprotection")
    state.player.working = player:HasTag("working") or player:HasTag("prechop") or player:HasTag("premine") or player:HasTag("predig")
    state.player.movement_prediction = controller and controller.locomotor ~= nil or false
    state.player.skills = {}
    local skills = player.components.skilltreeupdater
    if skills and skills.GetActivatedSkills then
        for skill, activated in pairs(skills:GetActivatedSkills() or {}) do
            if activated then state.player.skills[#state.player.skills + 1] = skill end
        end
        table.sort(state.player.skills)
    end
    local picker = player.components.playeractionpicker
    local function pressed(control)
        return control ~= nil and controller ~= nil and controller.IsControlPressed ~= nil and controller:IsControlPressed(control) or false
    end
    local active_item = player.replica.inventory and player.replica.inventory:GetActiveItem()
    state.controller = {
        force_inspect = pressed(G.CONTROL_FORCE_INSPECT), force_attack = pressed(G.CONTROL_FORCE_ATTACK),
        force_trade = pressed(G.CONTROL_FORCE_TRADE), force_stack = pressed(G.CONTROL_FORCE_STACK),
        active_item_id = active_item and tostring(active_item.GUID) or nil,
        has_action_filter = picker ~= nil and picker.actionfilter ~= nil,
        has_left_click_override = picker ~= nil and picker.leftclickoverride ~= nil,
    }
    if player.IsInLight then state.player.in_light = player:IsInLight() end
    for _, key in ipairs({"health", "hunger", "sanity"}) do
        local replica = player.replica[key]
        if replica then
            state.player[key] = {current = replica:GetCurrent(), percent = replica:GetPercent()}
            if key == "hunger" then state.player.hunger.max = replica:Max() end
        end
    end
    state.world = world_state()
    if state.world and state.world.shard == "caves" and player:HasTag("nightmaretracker") then
        local icons = G.GlobalMapIconsDB and G.GlobalMapIconsDB.prefabs.globalmapicon
        if icons then
            -- The replica has no icon-name getter. Identify the restriction
            -- with a local tag probe, after checking Wilson's own visibility.
            local probe = G.CreateEntity()
            probe.persists = false
            local markers = {}
            for icon in pairs(icons) do
                local map = icon.MiniMapEntity
                if icon:IsValid() and map and map:EntityHasRestriction(player.GUID)
                    and not map:EntityHasRestriction(probe.GUID) then
                    probe:AddTag("nightmaretracker")
                    if map:EntityHasRestriction(probe.GUID) then
                        local mx, _, mz = icon.Transform:GetWorldPosition()
                        markers[#markers + 1] = {x = mx, z = mz}
                    end
                    probe:RemoveTag("nightmaretracker")
                end
            end
            probe:Remove()
            state.medallion_markers = markers
        end
    end
    state.recipes = recipes()
    state.recipe_watch = catalog.watch
    state.poi_watch = poi_watch.list
    if catalog.query and catalog.query.catalog ~= "mobs" then
        local ok, page = pcall(catalog.page, catalog.query)
        state.recipe_page = ok and page or {id = catalog.query.id, error = tostring(page)}
    end
    state.lights = stationary_lights()
    local scorch_marks, visible_pois = {}, {}
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 35)) do
        if visible(entity) then
            local tx, _, tz = entity.Transform:GetWorldPosition()
            if entity ~= player and entity.prefab and not entity:HasTag("INLIMBO") and not entity:HasTag("isdead") then
                visible_pois[#visible_pois + 1] = {prefab = entity.prefab, x = tx, z = tz}
            end
            local record = {target_id = tostring(entity.GUID), prefab = entity.prefab, x = tx, z = tz, distance = math.sqrt((tx - x)^2 + (tz - z)^2)}
            local clearance = obstacle_clearance(player, entity)
            if clearance then
                state.obstacles[#state.obstacles + 1] = {target_id = record.target_id, prefab = entity.prefab,
                    x = tx, z = tz, clearance = clearance}
            end
            local kind, tool, yields = work_kind(entity)
            local picked = products[entity.prefab] and action_for(entity)
            if mushroom_caps[entity.prefab] and kind == "DIG" then record.work_actions = {"DIG"} end
            if picked then
                record.product, record.action = products[entity.prefab], picked.action.id
                if bulb_plants[entity.prefab] then record.count = bulb_plants[entity.prefab] end
                if record.action == "PICKUP" then
                    local stack = entity.replica and entity.replica.stackable
                    record.count = stack and stack:StackSize() or 1
                end
                state.targets[#state.targets + 1] = record
            elseif entity.prefab == "tumbleweed" then
                local pick = action_for(entity)
                if pick and pick.action == G.ACTIONS.PICK then
                    record.action, record.products = "OPEN", {"cutgrass", "twigs"}
                    state.targets[#state.targets + 1] = record
                end
            elseif kind then
                record.action, record.required_tool, record.products = kind, tool, yields
                record.burnt = entity:HasTag("burnt") or nil
                record.ignitable = kind == "CHOP" and not record.burnt and isolated_tree(entity)
                state.targets[#state.targets + 1] = record
            end
            if charcoal_trees[entity.prefab] and entity:HasTag("fire") then
                record.burning = true
                state.targets[#state.targets + 1] = record
            end
            if entity.prefab == "burntground" then scorch_marks[#scorch_marks + 1] = record end
            if structure_names[entity.prefab] or site_landmarks[entity.prefab] then
                record.route_landing = target_landing(player, record, true)
                if cave_destinations[entity.prefab] or entity.prefab == "wormhole" then
                    record.travel_available = action_for(entity, entity.prefab == "wormhole" and "JUMPIN" or "MIGRATE") ~= nil
                    record.map_visible = player.CanSeePointOnMiniMap ~= nil and player.player_classified ~= nil
                        and player:CanSeePointOnMiniMap(tx, 0, tz)
                    if entity.prefab == "wormhole" then record.approach = resource_approach(player, tx, tz, true) end
                end
                if entity.prefab == "researchlab" or entity.prefab == "researchlab2" then
                    record.approach = station_approach(player, tx, tz)
                    if packable_station(entity) then record.packable = true end
                end
                local container = entity.replica and entity.replica.container
                if container and container.IsOpenedBy and container:IsOpenedBy(player) then
                    record.opened = true
                end
                state.structures[#state.structures + 1] = record
            end
            if poi_watch.set[entity.prefab] then
                local map_visible = player.CanSeePointOnMiniMap ~= nil and player.player_classified ~= nil
                    and player:CanSeePointOnMiniMap(tx, 0, tz)
                state.watched_pois[#state.watched_pois + 1] = {
                    target_id = record.target_id, prefab = entity.prefab, x = tx, z = tz,
                    distance = record.distance, map_visible = map_visible,
                }
            end
            -- The ordinary and guard prefabs keep their identities across
            -- transformation. The native werepig tag changes with the form.
            local werepig = (entity.prefab == "pigman" or entity.prefab == "pigguard") and entity:HasTag("werepig")
            if werepig then record.werepig = true end
            -- The native pigman replica uses this tag for its Halloween display name.
            if entity.prefab == "pigman" and entity:HasTag("monster") then record.frankenpig = true end
            if entity:HasTag("nightmare") then record.nightmare_corrupted = true end
            local combat = entity.replica and entity.replica.combat
            local targeting_player = combat and combat.GetTarget and combat:GetTarget() == player or false
            record.targeting_player, record.attacking = targeting_player, entity:HasTag("attack")
            local hostile = entity:HasTag("hostile")
            if hostile and is_sanity_shadow(entity.prefab) then
                -- These sanity shadows always carry the hostile tag, including
                -- harmless hallucinations. Their native client predicate uses
                -- replicated sanity/target state and is also used by the native
                -- controller. Do not infer danger from our attack whitelist.
                hostile = entity:HostileToPlayerTest(player)
            end
            local aggressive = werepig or hazard_species[entity.prefab] == true
            local mob_entity = entity ~= player and not entity:HasTag("player") and (combat or entity:HasTag("animal") or entity:HasTag("monster"))
            local flag, policy_reason = catalog.disposition(entity.prefab, entity.GUID, entity:HasTag("epic"))
            record.disposition, record.policy_reason = flag, policy_reason
            local fightable = mob_entity and (combat_species[entity.prefab] or combat) and not entity:HasTag("noattack") and not entity:HasTag("isdead")
                and (entity.prefab ~= "monkey" or entity:HasTag("nightmare"))
                and (not is_sanity_shadow(entity.prefab) or hostile or targeting_player)
            if fightable then
                record.attackable = action_for(entity, "ATTACK") ~= nil
                if not kind and not picked and not structure_names[entity.prefab] and not site_landmarks[entity.prefab] then
                    record.action = "ATTACK"
                    state.targets[#state.targets + 1] = record
                end
            end
            if (hostile or aggressive or targeting_player) and not entity:HasTag("isdead") then
                record.targeting_player = targeting_player
                record.hazard = targeting_player and "attacking_player" or aggressive and "aggressive_species" or "hostile_tag"
                record.attackable = record.attackable == true
                state.threats[#state.threats + 1] = record
            end
            if mob_entity then
                local guardian_approach
                if entity.prefab == "minotaur" and state.lifecycle == "in_game" and not entity:HasTag("isdead")
                    and state.world and state.world.shard == "caves" then
                    guardian_approach = resource_approach(player, tx, tz, false, true).reachable
                end
                state.mobs[#state.mobs + 1] = {target_id = tostring(entity.GUID), prefab = entity.prefab,
                    x = tx, z = tz, distance = record.distance, targeting_player = targeting_player, werepig = record.werepig, frankenpig = record.frankenpig,
                    dead = entity:HasTag("isdead"), attacking = entity:HasTag("attack"), busy = entity:HasTag("busy"), moving = entity:HasTag("moving"),
                    attackable = record.attackable == true, disposition = flag, policy_reason = policy_reason,
                    routine = catalog.routine(entity.prefab), guardian_approach = guardian_approach,
                    nightmare_corrupted = entity:HasTag("nightmare"),
                    hostile = hostile or aggressive or targeting_player}
            end
        end
    end
    table.sort(state.targets, function(a, b) return a.distance < b.distance end)
    while #state.targets > 100 do table.remove(state.targets) end
    catalog.observed = state.mobs
    for _,mob in ipairs(state.mobs) do catalog.witnessed[mob.prefab]=true end
    local engaged_sanity = 0
    for _,m in ipairs(state.mobs) do
        if is_sanity_shadow(m.prefab) and m.attackable and m.hostile and m.distance<=18 then engaged_sanity=engaged_sanity+1 end
    end
    for _,group in ipairs({state.mobs,state.threats,state.targets}) do
        for _,m in ipairs(group) do
            if is_sanity_shadow(m.prefab) then
                if not m.attackable then m.disposition,m.policy_reason="ignore","unavailable sanity shadow"
                elseif engaged_sanity>=3 then m.disposition,m.policy_reason="safe","three engaged nightmares" end
            end
        end
    end
    if catalog.query and catalog.query.catalog == "mobs" then
        local ok,page=pcall(catalog.mob_page,catalog.query)
        state.recipe_page=ok and page or {id=catalog.query.id,error=tostring(page)}
    end
    table.sort(state.threats, function(a, b) return a.distance < b.distance end)
    -- Local retreat endpoints refresh immediately. The larger, cached survey
    -- distinguishes already known ground from actual fog boundaries.
    local map = G.TheWorld and G.TheWorld.Map
    if map and player.CanSeePointOnMiniMap and player.player_classified then
        -- Natural meteor clearings have scorched dirt and boulders. Ordinary
        -- burnt ground alone (including a player fire) is ambiguous.
        for _, mark in ipairs(scorch_marks) do
            if player:CanSeePointOnMiniMap(mark.x, 0, mark.z) and terrain_at(map, mark.x, mark.z).terrain_type == "DIRT" then
                local rocks = 0
                for _, target in ipairs(state.targets) do
                    if (target.prefab == "rock1" or target.prefab == "rock2")
                        and (target.x-mark.x)^2 + (target.z-mark.z)^2 <= 24^2 then rocks = rocks + 1 end
                end
                if rocks >= 2 then state.structures[#state.structures + 1] = mark end
            end
        end
        if player:CanSeePointOnMiniMap(x, 0, z) then
            local passable, overhang = land_passability(map, x, z)
            state.terrain = terrain_at(map, x, z, passable, overhang)
            if map.GetTileCenterPoint then
                -- Only sample Wilson's revealed current tile. Different
                -- worlds can have their tile boundaries two units apart.
                local cx, _, cz = map:GetTileCenterPoint(x, 0, z)
                state.terrain.tile_center = {x = cx, z = cz}
            end
        end
        if state.world and state.world.shard == "caves" and state.terrain and state.terrain.terrain_class ~= "mud" then
            state.mud_landings = {}
            for direction = 0, 7 do
                local angle = direction * math.pi / 4
                for radius = 12, 36, 8 do
                    local sx, sz = x + radius*math.cos(angle), z + radius*math.sin(angle)
                    local landed = route_landing(player, sx, sz)
                    if landed and terrain_at(map, sx, sz, true).terrain_class == "mud" then
                        state.mud_landings[#state.mud_landings+1] = landed
                        break
                    end
                end
            end
        end
        for step = 0, 7 do
            local angle, passable = step * math.pi / 4, true
            for distance = 2, 12, 2 do
                local px, pz = x + distance * math.cos(angle), z + distance * math.sin(angle)
                if not player:CanSeePointOnMiniMap(px, 0, pz) or not land_passability(map, px, pz) or visible_web(player, px, pz) then passable = false; break end
            end
            if passable then
                local tx, tz = x + 12 * math.cos(angle), z + 12 * math.sin(angle)
                passable = not obstacle_on_approach(x, z, tx, tz, nil, state.obstacles)
            end
            if passable then
                local px, pz = x + 12 * math.cos(angle), z + 12 * math.sin(angle)
                local _, overhang = land_passability(map, px, pz)
                state.exploration_points[#state.exploration_points + 1] = terrain_at(map, px, pz, true, overhang)
            end
        end
        state.map_samples, state.fog_frontiers, state.map_corridors = survey_map(player, map, x, z, state.world and state.world.id)
        if state.lifecycle == "in_game" and map_unet.observe then
            pcall(map_unet.observe, state.world and state.world.id, state.world and state.world.shard,
                state.terrain, state.map_samples, visible_pois, state.targets, state.watched_pois, player)
            if map_unet.status then state.map_unet = map_unet.status() end
        end
        if state.lifecycle == "in_game" and cm.oracle and cm.oracle.ingest_local_survey then
            pcall(cm.oracle.ingest_local_survey, state.world and state.world.id, state.world and state.world.shard,
                state.terrain, state.map_samples, state.fog_frontiers, visible_pois, state.targets, state.watched_pois, player,
                state.mobs, state.threats)
        end
        for _, records in ipairs({state.targets, state.threats}) do
            for _, target in ipairs(records) do
                if not target.approach and (target.product or target.products
                    or target.prefab == "tallbird" or target.prefab == "beefalo" or target.prefab == "catcoon") then
                    target.approach = resource_approach(player, target.x, target.z)
                    if target.approach.reachable and (target.product or target.products) then
                        local blocker = obstacle_on_approach(x, z, target.x, target.z, target.target_id,
                            state.obstacles, target.action == "PICKUP")
                        if blocker then target.approach = {reachable = false, reason = "collider", blocked_by = blocker.target_id} end
                    end
                end
                if (target.product or target.products) and not target.route_landing and target.approach and not target.approach.reachable
                    and (target.approach.reason == "water" or target.approach.reason == "blocked"
                        or target.approach.reason == "unrevealed" or target.approach.reason == "collider") then
                    target.route_landing = target_landing(player, target, target.required_tool ~= nil)
                end
            end
        end
    end
    return state
end

local function require_player()
    if lifecycle() ~= "in_game" then error("The client must be alive and in a world") end
    local player = G.ThePlayer
    local controller = player.components.playercontroller
    if not controller or not controller:IsEnabled() then error("Player controls are unavailable; close blocking menus") end
    return player, controller
end

-- Match the native left-click path, including both prediction modes. The
-- dedicated server still recomputes and validates the requested action.
local combat_attack_held = false
local function release_combat_attack()
    if not combat_attack_held then return end
    combat_attack_held=false
    local controller=G.ThePlayer and G.ThePlayer.components.playercontroller
    if not controller then return end
    controller.remote_controls[G.CONTROL_PRIMARY]=nil
    if not controller.ismastersim then
        G.SendRPCToServer(G.RPC.AttackButton,nil,false,nil,true,true)
    end
end

local function perform(action, target, x, z, right, held, interrupt_swing)
    local _, controller = require_player()
    -- With Lag Comp OFF, client IsBusy() is 150ms stale after hit-flinch/attack animations; match native OnLeftClick/DoAction
    -- (playercontroller.lua:4609) by letting urgent combat WALKTO send RPC.LeftClick immediately instead of stunlocking Wilson for 0.5-0.9s!
    if controller:IsBusy() and not (interrupt_swing and action.action==G.ACTIONS.WALKTO) then
        error("Player is busy; wait for the current animation")
    end
    release_combat_attack()
    controller:ClearActionHold()
    if not controller.ismastersim then
        local platform, px, pz = controller:GetPlatformRelativePosition(x, z)
        -- A typed command must not inherit physical keyboard modifiers, which
        -- would change server action picking while this agent controls play.
        -- Native EncodeControlMods assigns bit 2 to FORCE_ATTACK. Neutral
        -- neutral prey/creatures need explicit force-attack;
        -- never inherit physical inspect/trade/stack modifiers.
        local controlmods = action.action == G.ACTIONS.ATTACK and target
            and (catalog.disposition(target.prefab, target.GUID) == "hostile" or target.prefab == "butterfly" or target.prefab == "beefalo" or target.prefab == "catcoon"
                or target.prefab == "pigman" or target.prefab == "frog") and 2 or 0
        local control = right and G.CONTROL_SECONDARY or G.CONTROL_PRIMARY
        local function send(noforce)
            controller.remote_controls[control] = held and 0 or nil
            if right then
                G.SendRPCToServer(G.RPC.RightClick, action.action.code, px, pz, target,
                    nil, not held, controlmods, noforce, action.action.mod_name, platform, platform ~= nil)
            else
                G.SendRPCToServer(G.RPC.LeftClick, action.action.code, px, pz, target,
                    not held, controlmods, noforce, action.action.mod_name, platform, platform ~= nil)
            end
        end
        if controller.locomotor == nil then
            action.non_preview_cb = function() send(action.action.canforce) end
        else
            if controller.remote_controls[control] == nil then
                controller.remote_controls[control] = 0
                G.SendRPCToServer(right and G.RPC.RightClick or G.RPC.LeftClick)
            end
            if action.action ~= G.ACTIONS.WALKTO and controller:CanLocomote() then
                action.preview_cb = function() send(nil) end
            end
        end
    end
    controller:DoAction(action)
    if not held then
        if right then controller:OnRightClick(false) else controller:OnLeftUp() end
    end
end

local function stop_player()
    viewer.close("stopped")
    local player = G.ThePlayer
    local controller = player and player.components.playercontroller
    if not controller then return end
    release_combat_attack()
    controller:ClearActionHold()
    controller:RemoteStopAllControls()
    if controller.locomotor then
        controller.locomotor:Clear()
        controller.locomotor:Stop()
    end
    if not controller.ismastersim then
        local x, _, z = player.Transform:GetWorldPosition()
        local platform, px, pz = controller:GetPlatformRelativePosition(x, z)
        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil,
            true, 0, nil, nil, platform, platform ~= nil)
        controller:RemoteStopWalking()
    end
end

function cave_edge.landing()
    local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
    return terrain_at(G.TheWorld.Map,x,z,land_passability(G.TheWorld.Map,x,z))
end

function cave_edge.revealed(player, x, z)
    return player:CanSeePointOnMiniMap(x, 0, z) and G.CanEntitySeePoint(player, x, 0, z)
end

function cave_edge.boundary(player, x, z, dx, dz, limit)
    for step = 1, limit do
        local sx, sz = x + dx * step / 8, z + dz * step / 8
        if not cave_edge.revealed(player, sx, sz) then return end
        if not land_passability(G.TheWorld.Map, sx, sz) then return step / 8 end
    end
end

function cave_edge.update(job)
    local player, controller = require_player()
    if last_ack and now() - last_ack > 2 then error("Cave edge walk lost its bridge connection") end
    local x, _, z = player.Transform:GetWorldPosition()
    if not cave_edge.held_light() or not player:IsInLight() then
        error("Cave edge walk requires working carried light")
    end
    local dx, dz = job.x - x, job.z - z
    local distance = math.sqrt(dx * dx + dz * dz)
    -- The collision contour can lie to one side of the requested waypoint.
    -- Stop at its transverse line if Wilson actually reached it on the edge.
    local reached_line = dx * job.forward_x + dz * job.forward_z <= 0 and distance <= 1.75
        and cave_edge.boundary(player, x, z, job.normal_x, job.normal_z, 10)
    if distance <= 0.65 or reached_line then
        stop_player()
        finish(job.id, "succeeded", {x = x, z = z, directional = true, on_web = visible_web(player, x, z)})
        return
    end
    if controller:IsBusy() or emergency_light then
        controller:RemoteStopWalking()
        return
    end
    if (x - job.last_x)^2 + (z - job.last_z)^2 >= 0.2^2 then
        job.last_x, job.last_z, job.progress = x, z, now()
    elseif now() - job.progress > 1.8 then
        job.edge_reason = "stalled"
        error("Wilson stopped advancing along the cave edge")
    end
    local outward_x, outward_z, gap
    for _, offset in ipairs({0, 1, -1, 2, -2, 3, -3, 4, -4}) do
        local turn = offset * math.pi / 12
        local c, s = math.cos(turn), math.sin(turn)
        local nx, nz = job.normal_x * c - job.normal_z * s, job.normal_x * s + job.normal_z * c
        local along = job.side * (-nz * dx + nx * dz) / distance
        local edge_gap = along > 0.2 and cave_edge.boundary(player, x, z, nx, nz, 12)
        if edge_gap and (not gap or edge_gap < gap) then outward_x, outward_z, gap = nx, nz, edge_gap end
    end
    if not gap then job.edge_reason="boundary_ended"; error("Lost the adjacent cave boundary in the direction of travel") end
    job.normal_x, job.normal_z = outward_x, outward_z
    -- Press out against the collision boundary. Increase the sideways input
    -- once it is close enough for the native movement to slide along it.
    local push = gap > 0.375 and 1.25 or 0.55
    if now() - job.progress > 0.45 then
        -- At a corner, pressing out can pin both axes. Try a tangent before
        -- reapplying pressure once the observed position advances.
        push = 0
    end
    local vx, vz = push * outward_x - job.side * outward_z, push * outward_z + job.side * outward_x
    local length = math.sqrt(vx * vx + vz * vz)
    controller:RemoteDirectWalking(vx / length, vz / length)
end

function cave_edge.start(command)
    local player, controller = require_player()
    if not G.TheWorld:HasTag("cave") or controller.ismastersim or controller.locomotor
        or not controller.RemoteDirectWalking then error("Cave edge walking requires the remote client with lag compensation off") end
    local args = command.args
    local x, _, z = player.Transform:GetWorldPosition()
    local dx, dz = args.x - x, args.z - z
    local vx, vz = args.void_x - x, args.void_z - z
    local distance, side_distance = math.sqrt(dx * dx + dz * dz), math.sqrt(vx * vx + vz * vz)
    if distance < 1 or distance > 8 or side_distance < 0.125 or side_distance > 4 then
        error("Choose a waypoint 1 to 8 units along the edge and adjacent void within 4 units")
    end
    if not cave_edge.revealed(player, args.x, args.z) or not land_passability(G.TheWorld.Map, args.x, args.z)
        or not cave_edge.revealed(player, args.void_x, args.void_z)
        or land_passability(G.TheWorld.Map, args.void_x, args.void_z)
        or not cave_edge.boundary(player, x, z, vx / side_distance, vz / side_distance, 12) then
        error("Stage beside a locally visible cave boundary with revealed ground along it")
    end
    local cross = vx * dz - vz * dx
    if math.abs(cross) < 0.35 * distance * side_distance then error("The waypoint must lead sideways along the edge") end
    stop_player()
    return {id = command.id, owner_id = command.owner_id, verb = command.verb,
        x = args.x, z = args.z, forward_x = dx / distance, forward_z = dz / distance,
        normal_x = vx / side_distance, normal_z = vz / side_distance,
        side = cross > 0 and 1 or -1,
        start_x=x, start_z=z, world=G.TheWorld, last_x = x, last_z = z, progress = now(), deadline = now() + 12}
end

local function owned_item(id)
    for _, item in ipairs(inventory().items) do
        if item.item_id == id then
            local entity = G.Ents[tonumber(id)]
            if entity and entity:IsValid() then return entity, item end
        end
    end
    error("Item is no longer in this survivor's inventory")
end

local function inventory_busy(player)
    local classified = player.replica.inventory.classified
    return player:HasTag("busy") or classified and classified.IsBusy and classified:IsBusy()
end

local function request_lantern_refuel(player, lamp, bulb)
    local controller, inv = player.components.playercontroller, player.replica.inventory
    if inventory_busy(player) or controller:IsBusy() or inv:GetActiveItem() then
        return false, "Wait for idle hands before refueling"
    end
    local action = controller:GetItemUseAction(bulb, lamp)
    if not action or action.action ~= G.ACTIONS.ADDFUEL and action.action ~= G.ACTIONS.ADDWETFUEL then
        return false, "The native inventory action cannot fuel this lantern"
    end
    inv:ControllerUseItemOnItemFromInvTile(lamp, bulb)
    return true
end

local function lantern_refuel_result(data, job)
    if (data.counts.lightbulb or 0) ~= job.before - 1 then return end
    for _, item in ipairs(data.items) do
        if item.item_id == job.item_id and item.percent and item.percent > job.fuel_before then
            return {item_id = job.item_id, consumed = 1, fuel = "lightbulb",
                fuel_before = job.fuel_before, fuel_after = item.percent}
        end
    end
end

function beard.start(command)
    local player = require_player()
    local inv = player.replica.inventory
    local sack, container = beard.container(player)
    if not container then error("Wilson needs equipped, open beard storage") end
    if inv:GetActiveItem() or inventory_busy(player) or container:IsBusy() then error("Finish the current inventory action first") end
    local data, storing = inventory(), command.args.direction == "store"
    local candidates = storing and data.items or data.beard.items
    for _, item in ipairs(candidates) do
        if item.item_id == command.args.item_id then
            local source
            if not storing then source = container
            elseif item.location == "inventory" then source = inv
            elseif item.location == "backpack" then source = inv:GetOverflowContainer() end
            local entity = source and source:GetItemInSlot(item.slot)
            if not entity or tostring(entity.GUID) ~= item.item_id then error("Choose a stack in the indicated storage") end
            local job = {id = command.id, verb = command.verb, direction = command.args.direction, sack_id = tostring(sack.GUID),
                product = item.prefab, count = item.count, carried = data.counts[item.prefab] or 0,
                hidden = data.beard.counts[item.prefab] or 0, deadline = now() + 8}
            source:MoveItemFromAllOfSlot(item.slot, storing and sack or player)
            return job
        end
    end
    error("The requested stack is no longer in the indicated storage")
end

local function native_item_action(item, wanted, trial_recovery)
    local player, controller = require_player()
    local attacking = trial_recovery and wanted == "EQUIP" and not controller.locomotor and player:HasTag("attack")
    if controller:IsBusy() and not attacking then error("Player is busy; wait for the current animation") end
    local inv = player.replica.inventory
    if inventory_busy(player) then error("Inventory action is busy; wait for native crafting or item transfer to finish") end
    if inv:GetActiveItem() then error("Put away the active cursor item before using inventory items") end
    local picker = player.components.playeractionpicker
    local actions = picker and picker:GetInventoryActions(item) or {}
    -- UseItemFromInvTile executes the first native action, so never dispatch a
    -- differently ranked action (for example DROP or REPAIR).
    if not actions[1] or actions[1].action ~= G.ACTIONS[wanted] then error("The native inventory action is not " .. wanted) end
    inv:UseItemFromInvTile(item)
end

local function pan_flute_sleeping(mob)
    local anim = mob.AnimState
    return mob:HasTag("sleeping") or anim and (anim:IsCurrentAnimation("sleep_pre")
        or anim:IsCurrentAnimation("sleep_loop"))
end

local function toss_held_torch(player, x, z)
    local skills = player.components.skilltreeupdater
    if not skills or not skills:IsActivated("wilson_torch_7") then error("Wilson's Torch Toss skill is not active") end
    local torch = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
    if not torch or torch.prefab ~= "torch" then error("Equip a torch before tossing it") end
    if type(x) ~= "number" or type(z) ~= "number" or x ~= x or z ~= z then error("Invalid torch landing point") end
    local px, _, pz = player.Transform:GetWorldPosition()
    if (x - px)^2 + (z - pz)^2 > 6^2 then error("Torch landing point must be within 6 world units") end
    local map = G.TheWorld and G.TheWorld.Map
    if not map or not player.CanSeePointOnMiniMap or not player:CanSeePointOnMiniMap(x, 0, z)
        or not map:IsPassableAtPoint(x, 0, z) then error("Torch landing point must be revealed passable ground") end
    local picker = player.components.playeractionpicker
    local action
    for _, candidate in ipairs(picker:GetPointSpecialActions(G.Vector3(x, 0, z), torch, true)) do
        if candidate.action == G.ACTIONS.TOSS then action = candidate; break end
    end
    if not action then error("Native Torch Toss action unavailable") end
    perform(action, nil, x, z, true)
    return torch
end

local function held_combat_light()
    local item = G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
    if not item or not portable_lights[item.prefab] then return nil end
    local replica = item.replica.inventoryitem
    local fuel = replica and replica.classified and replica.classified.percentused
    local percent = fuel and fuel:value()
    if percent and percent > 0 and percent ~= 255 then return item, percent / 100 end
end
cave_edge.held_light = held_combat_light

local function best_portable_light(data, minimum_fuel)
    local best
    for _, item in ipairs(data.items) do
        if portable_lights[item.prefab] and (item.percent or 0) > (minimum_fuel or 0) and
            (not best or item.prefab == "lantern" and best.prefab ~= "lantern"
                or item.prefab == best.prefab and item.percent > best.percent) then best = item end
    end
    return best
end

local function equip_combat_light()
    local best = best_portable_light(inventory())
    if not best then return false end
    native_item_action(G.Ents[tonumber(best.item_id)], "EQUIP")
    return true
end

local function recover_combat_light(encounter, px, pz, range, id)
    id = id or encounter.work_lantern_id or encounter.herd_torch
    local light = id and G.Ents[id]
    if not light or not visible(light, range or 2) or light:HasTag("activeprojectile") then return false end
    for _, mob in pairs(encounter.opponents) do
        if mob.visible and not mob.dead and (mob.targeting or mob.attacking)
            and (mob.x-px)^2 + (mob.z-pz)^2 <= 6^2 then return false end
    end
    local action = action_for(light)
    if not action or action.action ~= G.ACTIONS.PICKUP then return false end
    local x, _, z = light.Transform:GetWorldPosition()
    if range and not resource_approach(G.ThePlayer,x,z,true).reachable then return false end
    perform(action, light, x, z)
    return true
end

local function needs_work_light(world)
    local player = G.ThePlayer
    return world and (world.shard == "caves" or world.phase == "night"
        and not (world.full_moon and player and player.IsInLight and player:IsInLight()))
end

local function prepare_emergency_light(allow_craft)
    local world = world_state()
    if lifecycle() == "in_game" and needs_work_light(world) then
        emergency_light = {deadline = now() + (allow_craft and 7 or 4), allow_craft = allow_craft}
    end
end

local emergency_fuel_floor = 0.12

local function restore_emergency_light()
    if not emergency_light then return end
    if lifecycle() ~= "in_game" then emergency_light = nil; return end
    local world = world_state()
    if not needs_work_light(world) then emergency_light = nil; return end
    local player = G.ThePlayer
    local current = screen()
    if not current or current.name ~= "HUD" or not player.components.playercontroller:IsEnabled() then return end
    local data = inventory()
    local hands = data.equipped[G.EQUIPSLOTS.HANDS]
    local fuel = hands and portable_lights[hands.prefab] and hands.percent or 0
    local minimum_fuel = emergency_light.allow_craft and emergency_fuel_floor or 0
    if fuel > minimum_fuel or fuel > 0 and hands.item_id == emergency_light.item_id then emergency_light = nil; return end
    if now() >= emergency_light.deadline then
        emergency_light = nil
        report_error("Emergency light could not be equipped after work stopped; immediate attention required")
        return
    end
    if emergency_light.item_id or G.ThePlayer.components.playercontroller:IsBusy() or inventory_busy(G.ThePlayer) then return end
    local best = best_portable_light(data, minimum_fuel)
    if not best and fuel == 0 and player.IsInLight and not player:IsInLight() then
        best = best_portable_light(data)
    end
    if not best and emergency_light.allow_craft then
        if emergency_light.crafting then return end
        local builder = player.replica.builder
        local torch = recipes("torch").torch
        if builder and not builder:IsBusy() and torch and torch.can_build then
            emergency_light.crafting = true
            builder:MakeRecipeFromMenu(G.AllRecipes.torch)
            return
        end
        best = best_portable_light(data)
        if fuel > 0 and (not best or best.item_id == hands.item_id) then emergency_light = nil; return end
    end
    if not best then
        emergency_light = nil
        report_error("Work stopped in darkness without a fueled portable light; immediate attention required")
        return
    end
    native_item_action(G.Ents[tonumber(best.item_id)], "EQUIP")
    emergency_light.item_id = best.item_id
end

-- The dedicated server continues to burn fuel while the full map is open.
-- Close only the native map of an actively controlled survivor in danger.
function cave_light.protect_map()
    local current = screen()
    if not combat.owner_id or combat.orphaned or not current or current.name ~= "MapScreen" or lifecycle() ~= "in_game" then return end
    if now() < (cave_light.map_check or 0) then return end
    cave_light.map_check = now() + 0.25
    if not needs_work_light(world_state()) then return end
    local player = G.ThePlayer
    local x, _, z = player.Transform:GetWorldPosition()
    local hands = inventory().equipped[G.EQUIPSLOTS.HANDS]
    if player:IsInLight() and (hands and portable_lights[hands.prefab] and (hands.percent or 0) > 0.08 or stationary_light_at(x,z)) then return end
    G.TheFrontEnd:PopScreen()
    prepare_emergency_light(true)
end

-- Use the actual walking tangent. A native route can turn around a cave gap
-- before it points at the destination. Confirm each nearby bulb is emitting.
function cave_light.walk(job, x, z)
    local world, player = G.TheWorld, G.ThePlayer
    if not world.HasTag or not world:HasTag("cave") or now() < (job.light_check or 0) then return end
    job.light_check = now() + 0.30
    if player.components.playercontroller:IsBusy() or inventory_busy(player) then return end
    if job.light_resume then
        job.light_resume = nil
        if not player:HasTag("moving") and (x-job.x)^2 + (z-job.z)^2 > 1 then
            perform(G.BufferedAction(player,nil,G.ACTIONS.WALKTO,nil,G.Vector3(job.x,0,job.z)),nil,job.x,job.z)
        end
    end
    local dx, dz = x - (job.walk_x or x), z - (job.walk_z or z)
    if dx*dx+dz*dz < 0.01 then dx, dz = job.x-x, job.z-z end
    local length = math.sqrt(dx*dx+dz*dz)
    if length < 0.1 then return end
    local lights = stationary_lights()
    local function covered(step, margin)
        local sx, sz = x + step*dx/length, z + step*dz/length
        for _, light in ipairs(lights) do
            if bulb_plants[light.prefab] and light.radius > margin
                and (sx-light.x)^2+(sz-light.z)^2 <= (light.radius-margin)^2 then return true end
        end
        return false
    end
    local held = held_combat_light()
    local horizon = math.min(6, math.sqrt((job.x-x)^2+(job.z-z)^2))
    if held and viewer.safe and covered(0,1) and covered(horizon/2,1) and covered(horizon,1) then
        if inventory().full then return end
        native_item_action(held,"UNEQUIP")
        job.bulb_travel, job.light_resume = true, true
    elseif not held and (not player:IsInLight() or not covered(0,0) or not covered(math.min(3,horizon),0)) then
        if equip_combat_light() then job.light_resume = true
        elseif job.bulb_travel and not emergency_light then
            stop_player()
            prepare_emergency_light(true)
            job.light_resume = true
        end
    end
end

local function visible_loot(x, z, yields)
    local found = {}
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 6)) do
        if visible(entity) then
            for _, prefab in ipairs(yields) do
                if entity.prefab == prefab then found[tostring(entity.GUID)] = prefab; break end
            end
        end
    end
    return found
end

local function tumbleweed_drops(x, z, radius)
    local seen = {}
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, radius)) do
        if visible(entity) and (entity.prefab == "tumbleweedbreakfx" or entity.replica and entity.replica.inventoryitem) then
            seen[tostring(entity.GUID)] = entity.prefab
        end
    end
    return seen
end

-- Completion needs a depleted original target and fresh expected output at
-- the worksite. In a pig-house fight the resident itself can drop pigskin;
-- boards or cut stone distinguish the demolished house after the encounter.
local function finish_depleted_work(job, after_defense)
    local target = G.Ents[job.target_id]
    local valid = target and target:IsValid()
    if valid and target:HasTag(job.kind .. "_workable") then return false end
    local drops, products_seen = {}, {}
    for id, prefab in pairs(visible_loot(job.x, job.z, job.products)) do
        if not job.loot_before[id] then
            drops[#drops + 1] = {target_id = id, prefab = prefab}
            products_seen[prefab] = true
        end
    end
    if job.pack_station then
        if valid or not (products_seen.goldnugget and products_seen.log and products_seen.rocks) then return false end
    elseif after_defense and job.prefab == "pighouse" then
        if not (products_seen.boards or products_seen.cutstone) then return false end
    elseif #drops == 0 and not (job.kind == "CHOP" and valid and target:HasTag("stump")) then
        return false
    end
    local result = {target_id = tostring(job.target_id), action = job.kind, depleted = true, drops = drops, collected = false}
    if job.prefab == "cave_entrance" then
        if valid or not products_seen.rocks or not products_seen.flint then return false end
        for _, entity in ipairs(G.TheSim:FindEntities(job.x, 0, job.z, 1)) do
            if entity.prefab == "cave_entrance_open" and visible(entity) then
                local x, _, z = entity.Transform:GetWorldPosition()
                if (x - job.x)^2 + (z - job.z)^2 < 1 then
                    result.opened_target_id = tostring(entity.GUID)
                    break
                end
            end
        end
        if not result.opened_target_id then return false end
    end
    if mushroom_caps[job.prefab] or job.products[1] == "livinglog" then
        if #drops == 0 then return false end
        if job.kind == "DIG" then
            if valid then return false end
            result.source_removed = true
        elseif valid and target:HasTag("stump") and target:HasTag("DIG_workable") then
            result.stump = true
        end
    end
    if job.pack_station then
        field_station = nil
        result.packed_station, result.product, result.x, result.z = true, job.prefab, job.x, job.z
    end
    stop_player()
    finish(job.id, "succeeded", result)
    return true
end

local function repeat_safety(job)
    local player = G.ThePlayer
    local controller = player.components.playercontroller
    if not controller or not controller:IsEnabled() then return "Player controls became unavailable; controls released" end
    local health = player.replica.health
    if health and health.IsTakingFireDamage and health:IsTakingFireDamage() then return "Safety interruption: fire damage" end
    if health and health:GetCurrent() <= 0 then return "Player has no health; controls released" end
    if job.backend == "rl" or job.backend == "lua" then return end
    if job.prefab ~= "minotaur" and player.IsInLight and not player:IsInLight() then
        return "Safety interruption: darkness; equip light before continuing"
    end
    local world = world_state()
    local x, _, z = player.Transform:GetWorldPosition()
    if job.verb == "work" or (job.verb == "attack" and job.prefab ~= "minotaur") then
        if needs_work_light(world) then
            local tx, tz = job.x, job.z
            local target = job.verb == "attack" and G.Ents[job.target_id]
            if target and target:IsValid() then tx, _, tz = target.Transform:GetWorldPosition() end
            local hand = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            local lit_mole = target and target.prefab == "mole" and hand and hand.prefab == "lantern" and G.CanEntitySeePoint(player,tx,0,tz)
            if not lit_mole and not lit_segment(x, z, tx, tz) then
                return "Safety interruption: stationary work light was lost"
            end
        end
    end
    if last_ack and now() - last_ack > 5 then return "Local bridge stopped acknowledging; controls released" end
end

local function hunt_butterfly(job, target, attack)
    local flag=catalog.disposition(target.prefab,target.GUID,false)
    if flag~="hostile" or G.ThePlayer:GetDistanceSqToInst(target)>8^2 then
        stop_player(); error("Butterfly hunt ended outside its short hostile opportunity")
    end
    local player, controller = require_player()
    local x, _, z = target.Transform:GetWorldPosition()
    local px, _, pz = player.Transform:GetWorldPosition()
    local t = now()
    local dx, dz = 0, 0
    if job.sample_time and t > job.sample_time then
        dx, dz = (x - job.sample_x) / (t - job.sample_time), (z - job.sample_z) / (t - job.sample_time)
        -- Lead only motion actually observed in the last client sample.
        local speed = math.sqrt(dx * dx + dz * dz)
        if speed > 6 then dx, dz = dx * 6 / speed, dz * 6 / speed end
    end
    job.sample_x, job.sample_z, job.sample_time = x, z, t
    -- ATTACK is not a native busy state. Never replace an unfinished swing
    -- with walking simply because the butterfly moved during its windup.
    if controller:IsBusy() or player:HasTag("attack") or t < (job.hunt_retry or 0) then return end
    local gap = math.sqrt((x - px)^2 + (z - pz)^2)
    if gap <= 0.6 then
        perform(attack, target, x, z)
        job.attempts = (job.attempts or 0) + 1
        job.phase = "swing"
        job.hunt_retry, job.walk_x, job.walk_z = t + 0.8, nil, nil
        return
    end
    -- A maximum-range axe swing misses prey fleeing during the native attack
    -- windup. Close the gap with ordinary walking before asking for ATTACK.
    -- The short lead uses replicated motion, never authoritative creature AI.
    -- A butterfly circling within a few steps can turn sharply before a
    -- distant intercept. Shorten the lead as Wilson closes on it.
    local lead = math.min(0.6, gap / 6)
    local wx, wz = x + dx * lead, z + dz * lead
    local map = G.TheWorld and G.TheWorld.Map
    local function walkable(tx, tz)
        local distance = math.sqrt((tx - px)^2 + (tz - pz)^2)
        if distance > 35 or not map or not player.CanSeePointOnMiniMap then return false end
        local steps = math.max(1, math.ceil(distance))
        for step = 1, steps do
            local sx, sz = px + (tx - px) * step / steps, pz + (tz - pz) * step / steps
            if not player:CanSeePointOnMiniMap(sx, 0, sz) or not map:IsPassableAtPoint(sx, 0, sz) then return false end
        end
        local world = world_state()
        if needs_work_light(world) and not lit_segment(px, pz, tx, tz) then return false end
        return true
    end
    if not walkable(wx, wz) then
        wx, wz = x, z
        if not walkable(wx, wz) then error("Butterfly approach has no observed passable ground route") end
    end
    if t >= (job.walk_retry or 0) and (not job.walk_x
        or (wx - job.walk_x)^2 + (wz - job.walk_z)^2 >= 0.4^2
        or not player:HasTag("moving")) then
        perform(G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(wx, 0, wz)), nil, wx, wz)
        job.phase = "approach"
        job.walk_x, job.walk_z, job.walk_retry = wx, wz, t + math.min(0.5, lead)
    end
end

local function combat_world_phase()
    local state = G.TheWorld and G.TheWorld.state
    if G.TheWorld and G.TheWorld.HasTag and G.TheWorld:HasTag("cave") then return "night" end
    local player = G.ThePlayer
    if state and state.phase == "night" and (state.isfullmoon == true or state.moonphase == "full")
        and player and player.IsInLight and player:IsInLight() then return "full_moon" end
    return state and state.phase
end

local function combat_terrain(px, pz, x, z)
    local player, map = G.ThePlayer, G.TheWorld and G.TheWorld.Map
    if not map or not player.CanSeePointOnMiniMap then return false end
    local steps = math.max(1, math.ceil(math.sqrt((x - px)^2 + (z - pz)^2)))
    for i = 1, steps do
        local sx, sz = px + (x - px) * i / steps, pz + (z - pz) * i / steps
        if not player:CanSeePointOnMiniMap(sx, 0, sz) or not map:IsPassableAtPoint(sx, 0, sz) then return false end
    end
    return true
end

local function combat_ground(px, pz, x, z, lights, carried_light)
    if not combat_terrain(px, pz, x, z) then return false end
    if carried_light or combat_world_phase() ~= "night" then return true end
    for _, light in ipairs(lights) do
        if light_covers_segment(light, px, pz, x, z) then return true end
    end
    return false
end

local function combat_room(x, z)
    -- This score ranks destinations. The actual leg still uses the exact
    -- coordinates, live light and creature clearances before moving.
    local e = combat.encounter or combat.route or {}
    x, z = math.floor(x + 0.5), math.floor(z + 0.5)
    local key = tostring(x) .. "," .. tostring(z)
    e.terrain_room = e.terrain_room or {}
    local known = e.terrain_room[key]
    if known and now() < known.expires then return known.count end
    local count = 0
    if combat_terrain(x, z, x, z) then
        for direction = 0, 7 do
            local angle = direction * math.pi / 4
            if combat_terrain(x, z, x + 3*math.cos(angle), z + 3*math.sin(angle)) then count = count + 1 end
        end
    end
    e.terrain_room[key] = {count = count, expires = now() + 2}
    return count
end

local function combat_clearance(mobs, px, pz, x, z)
    local dx, dz = x - px, z - pz
    local length2 = dx * dx + dz * dz
    local safe, minimum, ending, initial = true, math.huge, math.huge, math.huge
    for _, mob in ipairs(mobs) do
        local mx, _, mz = mob.Transform:GetWorldPosition()
        local start = math.sqrt((px - mx)^2 + (pz - mz)^2)
        local along = length2 > 0 and math.max(0, math.min(1, ((mx - px) * dx + (mz - pz) * dz) / length2)) or 0
        local gap = math.sqrt((px + along * dx - mx)^2 + (pz + along * dz - mz)^2)
        minimum, ending, initial = math.min(minimum, gap), math.min(ending, math.sqrt((x - mx)^2 + (z - mz)^2)), math.min(initial, start)
        -- A close attacker may already violate clearance. Permit outward
        -- escape without letting another creature's close origin hide a
        -- segment that approaches this one unnecessarily.
        if gap + 0.01 < math.min(3, start) then safe = false end
    end
    return safe, minimum, ending, initial
end

local function sync_combat_loop()
    if not combat_loop or not combat then return end
    local needed = combat.owner_id ~= nil or combat.armed or combat.encounter ~= nil
        or ((combat_rl.backend == "rl" or combat_rl.backend == "lua") and (combat_rl.active or combat_rl.ambush_armed))
    if needed and not combat_attached then
        combat_loop:AddOnUpdateFn(combat_update)
        combat_attached = true
    elseif not needed and combat_attached then
        combat_loop:RemoveOnUpdateFn(combat_update)
        combat_attached = false
    end
end

local function combat_result(e, outcome)
    local confirmed_kills, avoided = {}, {}
    for prefab in pairs(e.avoidance_prefabs) do avoided[#avoided + 1] = prefab end
    table.sort(avoided)
    for _,opponent in pairs(e.opponents) do
        if opponent.dead then confirmed_kills[#confirmed_kills + 1] = {target_id = tostring(opponent.id), prefab = opponent.prefab, frankenpig = opponent.frankenpig} end
    end
    return {confirmed_kills = confirmed_kills,target_id = tostring(e.job and e.job.target_id or e.target_id), prefab = e.job and e.job.prefab or e.prefab,
        outcome = outcome, herd = e.herd_stats, frankenpig = e.frankenpig, reason = e.avoidance and "avoidance_escape" or nil, avoidance_prefabs = e.avoidance and avoided or nil,
        killed = outcome == "killed", attempts = e.attempts, observed_swings = e.observed_swings,
        nightmarefuel_picked = e.fuel_picked,
        dodges = e.dodges, dodge_resumes = e.dodge_resumes, phase = e.phase,
        health_before = e.health_before, health_after = e.health, trace = combat.trace}
end

local function resume_suspended(e)
    if not active then return end
    active.deadline = active.deadline + now() - e.suspended_at
    active.movement_progress = nil
    local player = G.ThePlayer
    if active.verb == "follow_cave_edge" then
        local x, _, z = player.Transform:GetWorldPosition()
        active.last_x,active.last_z,active.progress=x,z,now()
    elseif active.verb == "move_to" then
        local x, _, z = player.Transform:GetWorldPosition()
        if (x-active.x)^2+(z-active.z)^2>64^2 then error("Defense carried the waypoint out of range; choose a closer destination") end
        active.walk_x, active.walk_z = x, z
        if active.avoid_webs then require_web_free_leg(player, active.x, active.z) end
        perform(G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(active.x, 0, active.z)), nil, active.x, active.z)
    elseif active.verb == "work" or active.verb == "harvest" or active.verb == "open_tumbleweed" then
        local target = G.Ents[active.target_id]
        if active.verb == "open_tumbleweed" and (not target or not target:IsValid()) then return end
        if not target or not target:IsValid() or not visible(target) then error("Suspended resource changed; replan after defense") end
        if active.verb == "work" then
            if active.pack_station and not packable_station(target) then error("Temporary science machine changed while work was suspended") end
            local hands = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            if not hands or hands.GUID ~= active.tool_id then error("Suspended work tool changed; replan after defense") end
        end
        local action, right = action_for(target, active.kind)
        if not action then error("Suspended resource action is no longer available; replan after defense") end
        local x, _, z = target.Transform:GetWorldPosition()
        require_resource_approach(player, x, z, target, active.pack_station)
        perform(action, target, x, z, active.kind == "HAMMER" or right, active.verb == "work")
    end
end

function armor.attached(item)
    return item and (item.prefab == "slurper" or item.prefab == "bat_boss" or item.prefab == "bat_boss_shadow")
end

function armor.helmet(data, prefer_weaker)
    local head = data.equipped.head
    local wearing = head and head.prefab == "footballhat" and head.percent ~= 0
    if armor.pending then
        if head and head.item_id == armor.pending.item_id then armor.pending = nil
        elseif now() < armor.pending.deadline then return true
        else armor.pending = nil end
    end
    if wearing and not prefer_weaker then return true end
    local chosen, remaining = nil, wearing and (head.percent or 1) or math.huge
    for _, item in ipairs(data.items) do
        if item.prefab == "footballhat" and item.location ~= "equipped" and item.location ~= "active"
            and item.percent ~= 0 and (item.percent or 1) < remaining then
            chosen, remaining = item, item.percent or 1
        end
    end
    if not chosen then return wearing end
    native_item_action(G.Ents[tonumber(chosen.item_id)], "EQUIP")
    armor.pending = {item_id = chosen.item_id, deadline = now() + 0.8}
    return true
end

function armor.provision(data, player, t, px, pz)
    local pending = armor.craft
    if pending then
        if (data.counts[pending.recipe] or 0) <= pending.before and t < pending.deadline then return end
        armor.craft = nil
    end
    if (data.counts.footballhat or 0) >= 2 or (data.counts.pigskin or 0) < 1 or data.full then return end
    local _, fuel = held_combat_light()
    if (fuel or 0) <= emergency_fuel_floor and not stationary_light_at(px,pz) then return end
    local builder = player.replica.builder
    if not builder or builder:IsBusy() or player:HasTag("moving") then return end
    local hat = recipes("footballhat",true).footballhat
    if not hat or hat.needs_prototyper then return end
    local name = (data.counts.rope or 0) > 0 and "footballhat" or "rope"
    local recipe = name == "footballhat" and hat or recipes("rope",true).rope
    if not recipe or not recipe.can_build then return end
    builder:MakeRecipeFromMenu(G.AllRecipes[name])
    armor.craft = {recipe = name, before = data.counts[name] or 0, deadline = t + 3}
end

function armor.remember_backpack(player)
    local pack = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.BODY)
    if pack and pack.prefab == "backpack" then
        armor.parked_backpack = {id = pack.GUID, player = player, world = G.TheWorld}
    end
end

function armor.recover_backpack(radius)
    local player, parked = G.ThePlayer, armor.parked_backpack
    if not parked then return false end
    local body = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.BODY)
    if parked.player ~= player or parked.world ~= G.TheWorld or body and body.prefab == "backpack" then
        armor.parked_backpack = nil
        return false
    end
    local bag = G.Ents[parked.id]
    if not visible(bag, radius) or bag.prefab ~= "backpack" then return false end
    local px, _, pz = player.Transform:GetWorldPosition()
    local x, _, z = bag.Transform:GetWorldPosition()
    for _, mob in ipairs(G.TheSim:FindEntities(px, 0, pz, radius + 7)) do
        local replica = mob.replica and mob.replica.combat
        local focused = replica and replica.GetTarget and replica:GetTarget() == player
        if (focused or mob:HasTag("hostile") and mob:HasTag("attack")) and not mob:HasTag("isdead") and visible(mob) then
            local mx, _, mz = mob.Transform:GetWorldPosition()
            local dx, dz = x - px, z - pz
            local length = dx * dx + dz * dz
            local along = length > 0 and math.max(0, math.min(1, ((mx-px)*dx + (mz-pz)*dz)/length)) or 0
            if (mx-px-along*dx)^2 + (mz-pz-along*dz)^2 <= 7^2 then return false end
        end
    end
    if parked.pickup_until then return now() < parked.pickup_until end
    if inventory_busy(player) or player.components.playercontroller:IsBusy()
        or body and inventory().main_free_slots == 0 then return false end
    local action, right = action_for(bag)
    if not action or action.action ~= G.ACTIONS.PICKUP or not resource_approach(player, x, z, true).reachable
        or not combat_ground(px, pz, x, z, stationary_lights(), held_combat_light()) then return false end
    parked.pickup_until = now() + (radius <= 2.5 and 1.25 or 2.5)
    stop_player()
    perform(action, bag, x, z, right)
    return true
end

-- [[MCP_BRIDGE_BEGIN]]
function armor.watchdog()
    if not combat.armed or combat.paused or lifecycle() ~= "in_game" then armor.craft = nil; return end
    local player = G.ThePlayer
    if armor.player ~= player or armor.world ~= G.TheWorld then
        armor.player, armor.world = player, G.TheWorld
        armor.last_helmet, armor.displaced, armor.craft, armor.pending, armor.replacing, armor.remove_retry = nil, nil, nil, nil, nil, nil
    end
    if combat.encounter or active or emergency_light then armor.craft = nil end
    local equipped = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HEAD)
    if equipped and equipped.prefab == "footballhat" then armor.last_helmet = equipped.GUID end
    local t = now()
    if player.components.playercontroller:IsBusy() or inventory_busy(player) or player.replica.inventory:GetActiveItem() then return end
    if armor.attached(equipped) then
        -- Remove a biting bat even in a chase and with no spare helmet.
        -- Waiting for clearance can outlast both the stun window and Wilson.
        if active and active.detach and active.item_id == tostring(equipped.GUID) then return end
        if t >= (armor.remove_retry or 0) then
            armor.remove_retry = t + 0.35
            armor.pending, armor.replacing = nil, true
            armor.displaced = armor.last_helmet
            if equipped.prefab == "slurper" then
                native_item_action(equipped, "UNEQUIP")
            else
                player.replica.inventory:DropItemFromInvTile(equipped, false)
            end
        end
        return
    end
    if armor.replacing then
        armor.replacing = not equipped and armor.helmet(inventory(), true)
        if armor.replacing then return end
    end
    if combat.encounter or active or emergency_light then return end
    local cave = G.TheWorld:HasTag("cave")
    if equipped and equipped.prefab ~= "footballhat" or not equipped and not cave then return end
    if t < (armor.next_check or 0) then return end
    armor.next_check = t + 0.2
    local data = inventory()
    local head = data.equipped.head
    if armor.helmet(data, true) and not head then return end
    local px, _, pz = player.Transform:GetWorldPosition()
    for _, mob in ipairs(G.TheSim:FindEntities(px,0,pz,9)) do
        local replica = mob.replica and mob.replica.combat
        if replica and replica.GetTarget and replica:GetTarget() == player and visible(mob,9) then armor.craft = nil; return end
    end
    local dropped = armor.displaced and G.Ents[armor.displaced]
    if dropped and visible(dropped,7) and not data.full then
        local action, right = action_for(dropped)
        local x, _, z = dropped.Transform:GetWorldPosition()
        if action and action.action == G.ACTIONS.PICKUP
            and combat_ground(px,pz,x,z,stationary_lights(),held_combat_light())
            and resource_approach(player,x,z,true).reachable then
            if t >= (armor.pickup_retry or 0) then
                armor.pickup_retry = t + 1.5
                perform(action,dropped,x,z,right)
            end
            return
        end
    end
    if cave then armor.provision(data,player,t,px,pz) end
end
-- [[MCP_BRIDGE_END]]

local combat_api = {
    now = now, lifecycle = lifecycle, visible = visible, stop = stop_player, sync = sync_combat_loop,
    rl_active = function() return combat_rl.active == true end,
    active_id = function() return active and active.id end,
    travel_goal = function()
        if active and (active.verb == "move_to" or active.verb == "follow_cave_edge") then return active.x, active.z end
        local hint=combat.encounter and combat.encounter.next_waypoint
        if hint and not combat.orphaned and not combat.release_requested then return hint.x,hint.z end
    end,
    ordinary_walk = function()
        return active and active.verb == "move_to" and not active.avoid_webs
    end,
    lantern_ready = function()
        local light, fuel = held_combat_light()
        return light and light.prefab=="lantern" and fuel>0
    end,
    recent_walk = function()
        return not active and last_passage_at and now() - last_passage_at < 1
    end,
    travelling = function()
        return G.ThePlayer:HasTag("moving") or active and active.verb == "follow_cave_edge"
            or active and active.verb == "move_to" and now() - active.started_at < 0.25
    end,
    rook_passage_allowed = function(rook)
        local x, _, z = rook.Transform:GetWorldPosition()
        for _, station in ipairs(G.TheSim:FindEntities(x, 0, z, 20, {"ancient_station"})) do
            if visible(station) then return false end
        end
        return true
    end,
    nearby = function()
        local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
        return G.TheSim:FindEntities(x, 0, z, 35)
    end,
    falling_hazards = function(px, pz)
        if not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return {} end
        local hazards = {}
        for _, entity in ipairs(G.TheSim:FindEntities(px, 0, pz, 12)) do
            local prefab = entity.prefab
            if (prefab == "warningshadow" or prefab == "cavein_debris" or prefab == "cavein_boulder") and visible(entity, 12) then
                local x, y, z = entity.Transform:GetWorldPosition()
                if prefab ~= "cavein_boulder" or y > 0.6 then
                    hazards[#hazards + 1] = {id=entity.GUID, x=x, z=z, radius=prefab == "warningshadow" and 3 or 2.6, prefab=prefab}
                end
            end
        end
        return hazards
    end,
    active_fissures = function(px, pz, vicinity)
        if not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return {} end
        local world = world_state()
        local points = {}
        if not world or world.shard ~= "caves" or not world.nightmare_phase or world.nightmare_phase == "calm" then return points end
        for _, entity in ipairs(vicinity or G.TheSim:FindEntities(px, 0, pz, 29)) do
            if (entity.prefab == "nightmarelight" or entity.prefab == "nightmarefissure") and visible(entity, 29) then
                local x, _, z = entity.Transform:GetWorldPosition()
                points[#points + 1] = {x=x, z=z}
            end
        end
        return points
    end,
    paused = function()
        local current = screen()
        local player = G.ThePlayer
        local controller = player and player.components and player.components.playercontroller
        return (current and current.name ~= "HUD") or (controller and controller.IsEnabled and not controller:IsEnabled()) or false
    end,
    extend = function(seconds)
        local player = G.ThePlayer
        if player and player.Transform then
            local x, _, z = player.Transform:GetWorldPosition()
            if needs_work_light(world_state()) and not held_combat_light() and not stationary_light_at(x,z) then prepare_emergency_light(true) end
        end
        -- Encounter resumption accounts for its whole suspended interval. Do
        -- not count a map pause twice against the interrupted job's deadline.
        if combat.encounter then return end
        if combat_rl.active then
            if combat_rl.started_at then combat_rl.started_at = combat_rl.started_at + seconds end
            if combat_rl.last_ok_at then combat_rl.last_ok_at = combat_rl.last_ok_at + seconds end
            if active and active.deadline then active.deadline = active.deadline + seconds end
            return
        end
        if resume_after_combat then
            resume_after_combat.deadline = resume_after_combat.deadline + seconds
            return
        end
        if active then
            active.deadline = active.deadline + seconds
            if active.verb == "move_to" or active.verb == "work" or active.verb == "harvest" then
                resume_after_combat = {encounter = {suspended_at = now()}, deadline = now() + 4, next_try = now()}
            end
        end
    end,
    lights = function()
        if combat_world_phase() ~= "night" then return {} end
        local e = combat.encounter
        if e and e.herd_lights and now() < e.herd_light_scan then return e.herd_lights end
        return stationary_lights()
    end,
    resume_walk = function()
        if active then resume_suspended({suspended_at=now()}) end
    end,
    blocked_walk = stop_player,
    ready_attack = function(mob)
        local hand=G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local mole = mob.prefab == "mole" and (not hand or hand.prefab == "lantern")
        return (mole or hand and weapons[hand.prefab] and (mob.prefab~="mole" or hand.prefab~="hammer")) and action_for(mob,"ATTACK")~=nil
    end,
    ready_shadows = function(weapon)
        local p=G.ThePlayer
        local x,_,z=p.Transform:GetWorldPosition()
        local inv=p.replica.inventory
        local head=inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local body=inv:GetEquippedItem(G.EQUIPSLOTS.BODY)
        return weapon and (head and head.prefab=="footballhat" or body and body.prefab=="armorwood")
            and (p.LightWatcher and p.LightWatcher:IsInLight() or p.IsInLight and p:IsInLight())
            and combat_room(x, z) >= 4
    end,
    disposition = function(mob) return catalog.disposition(mob.prefab, mob.GUID, mob:HasTag("epic")) end,
    supported = function(prefab) return combat_species[prefab] and prefab ~= "butterfly" end,
    ground = function(px,pz,x,z,lights,escaping)
        return combat_ground(px,pz,x,z,lights,escaping and held_combat_light())
    end,
    safety = function()
        local player = G.ThePlayer
        local health = player.replica.health
        if health.IsTakingFireDamage and health:IsTakingFireDamage() then return "fire damage" end
        if player.IsInLight and not player:IsInLight() then return "darkness" end
    end,
    light = function()
        if combat_world_phase() ~= "night" then return end
        if held_combat_light() then return end
        if not equip_combat_light() then error("Dark encounter has no usable owned light; retain control and seek lit terrain") end
    end,
    escape_refuel = function(e, t, clear)
        local pending = e.escape_refuel_pending
        if pending then
            local result = lantern_refuel_result(inventory(), pending)
            if result or t >= pending.deadline then e.escape_refuel_pending = nil end
            if result then
                result.status = "confirmed"
                return result
            end
            return
        end
        if not clear or t < (e.escape_refuel_retry or 0)
            or not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return end
        local lamp, fuel = held_combat_light()
        if not lamp or lamp.prefab ~= "lantern" or fuel > 0.27 then return end
        local data = inventory()
        local before = data.counts.lightbulb or 0
        if before == 0 then return end
        for _, item in ipairs(data.items) do
            if item.prefab == "lightbulb" then
                e.escape_refuel_retry = t + 2
                local bulb = G.Ents[tonumber(item.item_id)]
                if not bulb or not request_lantern_refuel(G.ThePlayer, lamp, bulb) then return end
                e.escape_refuel_pending = {item_id=tostring(lamp.GUID), before=before,
                    fuel_before=fuel, deadline=t+3}
                return {status="requested", item_id=tostring(lamp.GUID), fuel_before=fuel}
            end
        end
    end,
    emergency_meal = function(e, t)
        if not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return false end
        local player = G.ThePlayer
        local hunger = player.replica.hunger
        if not hunger or hunger:GetCurrent() > 4 or t < (e.emergency_meal_retry or 0)
            or not player:IsInLight() or player:HasTag("spawnprotection") or inventory_busy(player)
            or player.components.playercontroller:IsBusy() or player.replica.inventory:GetActiveItem() then return false end
        local food
        for _, item in ipairs(inventory().items) do
            if item.can_eat and (item.prefab == "cutlichen" or item.prefab == "cave_banana")
                and (not food or item.prefab == "cave_banana") then food = item end
        end
        if not food then return false end
        e.emergency_meal_retry = t + 5
        stop_player()
        native_item_action(G.Ents[tonumber(food.item_id)], "EAT")
        return true
    end,
    world_phase = combat_world_phase,
    room = combat_room,
    herd_light_ready = function(escaping, target)
        if combat_world_phase() ~= "night" then return true end
        local player, e, t = G.ThePlayer, combat.encounter, now()
        local holding, held_fuel = held_combat_light()
        if escaping and holding then return true end
        local px, _, pz = player.Transform:GetWorldPosition()
        if t >= (e.herd_light_scan or 0) then
            e.herd_lights, e.herd_light_scan = stationary_lights(), t + 0.2
        end
        local lit, nearest, gap = false, nil, math.huge
        for _, light in ipairs(e.herd_lights) do
            if light_covers_segment(light, px, pz, px, pz) then lit = true; break end
            if holding and not escaping and light.min_radius == 0 then
                local edge = math.sqrt((px-light.x)^2 + (pz-light.z)^2) - light.radius
                if edge < gap and edge <= 4 and combat_ground(px,pz,light.x,light.z,{},true) then
                    nearest, gap = light, edge
                end
            end
        end
        if not escaping and lit then e.herd_toss_at = nil; return true end
        if nearest then return false, "recenter", nearest end
        if emergency_light then return escaping and lit, "light_pending" end
        -- A successful TOSS request can leave the item in HANDS for several
        -- replicas, then leave both hands and the ground apparently empty in
        -- flight. Wait for rendered light before making any equipment decision.
        local lit_escape = escaping and lit
        -- Inventory retries can wait half a second. A dodge under an already
        -- rendered light must still run on the frame the beefalo commits.
        if e.herd_toss_at and t - e.herd_toss_at < 10 then return lit_escape, "light_pending" end
        if t < (e.herd_light_retry or 0) or player.components.playercontroller:IsBusy() then return lit_escape, "light_pending" end
        e.herd_light_retry = t + 0.5
        if not holding then
            local ok, equipped = pcall(equip_combat_light)
            if not ok then e.last_error = tostring(equipped); return lit_escape, "light_pending" end
            if equipped then return lit_escape, "light_pending" end
            if lit_escape and recover_combat_light(e, px, pz) then return false, "light_pending" end
            return lit, "no_work_light"
        end
        local skills = player.components.skilltreeupdater
        local can_toss = skills and skills:IsActivated("wilson_torch_7")
        if holding.prefab == "lantern" and target and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and (is_sanity_shadow(target.prefab) or target.prefab == "crawlingnightmare" or target.prefab == "nightmarebeak"
                or target.prefab == "monkey" and target:HasTag("nightmare")) then
            local inv = player.replica.inventory
            local spare, data = nil, inventory()
            -- The emergency watchdog replaces a light at 12%. Allow a
            -- further two fuel ticks for the equip and toss to replicate.
            for _, item in ipairs(data.items) do
                if item.prefab == "torch" and (item.percent or 0) > (spare and spare.percent or emergency_fuel_floor + 0.02) then
                    spare = item
                end
            end
            local isolated = true
            for id, opponent in pairs(e.opponents) do
                if id ~= target.GUID and opponent.visible and not opponent.dead and (opponent.attacking or opponent.targeting) then
                    isolated = false
                    break
                end
            end
            local opponent = e.opponents[target.GUID]
            if target:HasTag("attack") or opponent and opponent.attacking or inventory_busy(player) or inv:GetActiveItem() then
                return false, "light_pending"
            end
            if not spare and t < (e.work_torch_retry or 0) then return false, "light_pending" end
            if not spare and isolated and not data.full and held_fuel >= 0.30 then
                local torch, builder = recipes("torch").torch, player.replica.builder
                if builder and not builder:IsBusy() and torch and torch.can_build then
                    e.work_torch_retry = t + 5
                    builder:MakeRecipeFromMenu(G.AllRecipes.torch)
                    return false, "light_pending"
                end
            end
            if spare then
                if can_toss then
                    native_item_action(G.Ents[tonumber(spare.item_id)], "EQUIP")
                    return false, "light_pending"
                end
                local isolated_monkey = target.prefab == "monkey" and isolated
                for _, mob in ipairs(G.TheSim:FindEntities(px,0,pz,28)) do
                    if mob.prefab == "monkey" and (mob ~= target or not isolated_monkey)
                        and not mob:HasTag("isdead") and visible(mob,28) then
                        return false, "no_work_light"
                    end
                end
                inv:DropItemFromInvTile(holding, false)
                e.work_lantern_id, e.work_lantern_x, e.work_lantern_z, e.herd_toss_at = holding.GUID, px, pz, t
                return false, "light_pending"
            end
        end
        -- Place a light only once the herd has split and Wilson has a named
        -- opponent to fight here. The next tick verifies actual rendered light.
        if holding.prefab ~= "torch" or not target or not can_toss then
            return false, "no_work_light"
        end
        local x, z = px, pz
        if held_fuel >= 0.30 and G.TheWorld.HasTag and G.TheWorld:HasTag("cave") then
            local function footprint(cx, cz)
                local count = 0
                for direction = 0, 7 do
                    local angle = direction * math.pi / 4
                    if combat_terrain(cx, cz, cx + 2 * math.cos(angle), cz + 2 * math.sin(angle)) then
                        count = count + 1
                    end
                end
                return count
            end
            local room = footprint(px, pz)
            local tx, _, tz = target.Transform:GetWorldPosition()
            local separation = (tx - px)^2 + (tz - pz)^2
            -- Keep the torch within pickup range and preserve Wilson's light
            -- at release. Shift inward only when the revealed floor improves.
            for direction = 0, 7 do
                if room == 8 then break end
                local angle = direction * math.pi / 4
                local sx, sz = px + 1.25 * math.cos(angle), pz + 1.25 * math.sin(angle)
                if (sx - tx)^2 + (sz - tz)^2 >= separation and resource_approach(player, sx, sz, true).reachable then
                    local candidate = footprint(sx, sz)
                    if candidate > room then x, z, room = sx, sz, candidate end
                end
            end
        end
        local ok, reason = pcall(toss_held_torch, player, x, z)
        if not ok then e.last_error = tostring(reason); return false, "no_work_light" end
        e.herd_torch, e.herd_toss_at = holding.GUID, t
        return false, "light_pending"
    end,
    clearance = combat_clearance,
    escape_obstruction = function(px, pz, vicinity)
        -- Sample stationary blockers once for the whole set of candidate legs.
        -- WALKTO can stall in a gap between two props on passable cave tiles.
        local obstacles = {}
        for _, entity in ipairs(vicinity) do
            if entity:HasTag("blocker") and visible(entity) then
                local clearance = obstacle_clearance(G.ThePlayer, entity)
                if clearance then
                    local x, _, z = entity.Transform:GetWorldPosition()
                    obstacles[#obstacles+1] = {target_id=entity.GUID, x=x, z=z, clearance=clearance}
                end
            end
        end
        return function(x, z)
            return obstacle_on_approach(px, pz, x, z, nil, obstacles)
        end
    end,
    web_at = function(x, z) return visible_web(G.ThePlayer, x, z) end,
    escape_webbed = function(x, z, require_lit)
        local world = G.TheWorld
        if require_lit then return not resource_approach(G.ThePlayer, x, z, true).reachable end
        return world.GroundCreep
            and resource_approach(G.ThePlayer, x, z, false).reason == "webbed ground" or false
    end,
    move = function(x,z,interrupt_swing)
        perform(G.BufferedAction(G.ThePlayer,nil,G.ACTIONS.WALKTO,nil,G.Vector3(x,0,z)),nil,x,z,nil,nil,interrupt_swing)
    end,
    attack = function(target)
        local action = action_for(target,"ATTACK")
        if not action then error("Native ATTACK temporarily unavailable") end
        local x,_,z = target.Transform:GetWorldPosition()
        perform(action,target,x,z)
    end,
    attack_held = function(target,approach)
        local action=action_for(target,"ATTACK")
        if not action then error("Native held ATTACK temporarily unavailable") end
        local player,controller=require_player()
        if controller.ismastersim or approach then
            local x,_,z=target.Transform:GetWorldPosition()
            perform(action,target,x,z,nil,true)
        else
            controller:ClearActionHold()
            -- The native explicit-target chain path queues on the server until
            -- its ordinary attack state/cooldown permits the next swing.
            -- Pass force_attack=true for hostile boss/mobs so switching back from clear_shadow never fails IsRecentTarget!
            local force_atk = target and (target.prefab == "minotaur" or target:HasTag("hostile")) or false
            G.SendRPCToServer(G.RPC.AttackButton,target,force_atk,nil,true,false)
        end
        combat_attack_held=true
        controller.remote_controls[G.CONTROL_PRIMARY]=0
    end,
    release_attack = release_combat_attack,
    recover_backpack = armor.recover_backpack,
    protect = function(escaping)
        local player = G.ThePlayer
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return end
        local data = inventory()
        if armor.attached(data.equipped.head) then return end
        if armor.helmet(data, false) then return end
        if escaping and data.equipped.body and data.equipped.body.prefab == "backpack" then return end
        for _, item in pairs(data.equipped) do
            if item.prefab == "armorwood" and item.percent ~= 0 then return end
        end
        local suit
        for _, item in ipairs(data.items) do
            if item.prefab == "armorwood" and item.percent ~= 0 then suit = item end
        end
        if suit then
            if combat_world_phase() == "night" and not held_combat_light() then
                local portable = best_portable_light(data)
                if portable and portable.location == "backpack" then equip_combat_light(); return end
            end
            armor.remember_backpack(player)
            native_item_action(G.Ents[tonumber(suit.item_id)], "EQUIP")
        end
    end,
    axe_state = function()
        local item=G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local classified=item and item.prefab=="axe" and item.replica.inventoryitem and item.replica.inventoryitem.classified
        local percent=classified and classified.percentused and classified.percentused:value()
        return percent and percent~=255 and {id=item.GUID,percent=percent} or nil
    end,
    weapon = function(defending, target_prefab)
        local inv = G.ThePlayer.replica.inventory
        local function rank(item)
            if not item or not item:IsValid() or not weapons[item.prefab] then return 0 end
            local replica = item.replica and item.replica.inventoryitem
            local classified = replica and replica.classified
            local durability = classified and classified.percentused
            if durability and durability:value() == 0 then return 0 end
            if item.prefab == "hambat" then
                local perish = classified and classified.perish and classified.perish:value()
                local damage = perish and perish ~= 63 and weapon_damage("hambat", perish / 62)
                local spear_damage = weapon_damage("spear")
                if damage and spear_damage and damage < spear_damage then return weapons.spear - 0.5 end
            end
            return weapons[item.prefab]
        end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if target_prefab == "mole" and (not held or held.prefab == "lantern") then return held, true end
        local priority = rank(held)
        local weak_bat = priority > 0 and held.prefab == "hambat" and priority < weapons.spear
        if priority > 0 and (not defending or not weak_bat and priority >= weapons.axe) then return held, true end
        local best = priority > 0 and held or nil
        local function consider(items)
            for _, item in pairs(items) do
                local candidate = rank(item)
                if candidate > priority then best, priority = item, candidate end
            end
        end
        consider(inv:GetItems())
        local backpack = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if backpack then consider(backpack:GetItems()) end
        return best, best ~= nil and best == held
    end,
    equip_weapon = function(item)
        native_item_action(item, "EQUIP")
    end,
    guardian_armor = function(allow_craft)
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        local builder = player.replica.builder
        if builder and builder:IsBusy() then return "crafting" end
        local data = inventory()
        local head = data.equipped.head
        -- Swap to a fuller helmet if unequipped or equipped helmet is <= 22% (22% = 99 durability, still absorbs a full 100-dmg Guardian hit!)
        if not head or (head.prefab == "footballhat" and (head.percent or 1) <= 0.22) then
            for _, item in ipairs(data.items) do
                if item.prefab == "footballhat" and item.location ~= "equipped" and item.location ~= "active" and (item.percent or 1) > 0.22 then
                    pcall(native_item_action, G.Ents[tonumber(item.item_id)], "EQUIP")
                    return true
                end
            end
        end
        local ok = pcall(armor.helmet, data, false)
        -- Craft 1 spare footballhat (1 rope -> 1 hat, strictly 1 at a time with 1.2s cooldown!) when < 2 healthy hats (>62%) and < 3 total hats AND safe!
        -- Never craft if total existing helmet durability ALREADY exceeds what remaining HP can burn through (315 dur/hat * 0.25 HP/dur = 78.75 HP/hat),
        -- or if HP <= 55 while already carrying at least one helmet (stopping to craft at low HP only gets Wilson killed)!
        local usable_hats, total_hats, total_hat_pct = 0, 0, 0
        for _, item in ipairs(data.items) do
            if item.prefab == "footballhat" then
                local pct = item.percent or 1
                total_hats = total_hats + 1
                total_hat_pct = total_hat_pct + pct
                if pct > 0.62 then usable_hats = usable_hats + 1 end
            end
        end
        local hp = player.replica.health and player.replica.health:GetCurrent() or 150
        local needed_pct = (hp * 4.0) / 315.0
        if allow_craft == "need_emergency" then
            -- Treat bare-headed, <18% total hat, or <35% total hat at >40 HP as emergency when pigskin available (at <=40 HP, >=18% hat already covers remaining HP!).
            return (total_hats == 0 or (total_hat_pct < 0.35 and hp > 40) or total_hat_pct < 0.18) and (data.counts.pigskin or 0) >= 1
        end
        local armor_already_enough = (total_hats >= 1 and total_hat_pct >= needed_pct + 0.25)
            or (total_hats >= 1 and hp <= 55 and total_hat_pct >= math.max(0.35, needed_pct))
        if allow_craft and not armor_already_enough and usable_hats < 2 and total_hats < 3 and (data.counts.pigskin or 0) >= 1 then
            -- Hold "crafting" while the 1.2s server-replication cooldown is active so combat.lua never calls move() and aborts the craft!
            if now() < (player._dst_mcp_craft_cd or 0) then return "crafting" end
            -- If inventory is full and we need a slot for rope, drop shovel/flint/rocks to make room!
            if data.full and (data.counts.rope or 0) == 0 then
                local inv = player.replica.inventory
                if inv and not inv:GetActiveItem() and not inventory_busy(player) then
                    for _, junk in ipairs({"shovel", "flint", "rocks", "goldenaxe", "goldenpickaxe"}) do
                        for _, item in ipairs(data.items) do
                            if item.prefab == junk and item.location ~= "equipped" and item.location ~= "active" then
                                local ent = G.Ents[tonumber(item.item_id)]
                                if ent and ent:IsValid() then inv:DropItemFromInvTile(ent, false); player._dst_mcp_craft_cd = now() + 0.6; return "crafting" end
                            end
                        end
                    end
                end
            end
            if builder and not builder:IsBusy() and (not data.full or (data.counts.rope or 0) > 0) then
                local hat = recipes("footballhat", true).footballhat
                if hat and not hat.needs_prototyper then
                    local name = (data.counts.rope or 0) > 0 and "footballhat" or "rope"
                    local rec = name == "footballhat" and hat or recipes("rope", true).rope
                    if rec and rec.can_build then
                        if player:HasTag("moving") then
                            stop_player()
                            return "crafting"
                        end
                        builder:MakeRecipeFromMenu(G.AllRecipes[name])
                        player._dst_mcp_craft_cd = now() + (name == "rope" and 0.75 or 1.2)
                        return "crafting"
                    end
                end
            end
        end
        return ok
    end,
    guardian_item_count = function(prefab)
        local player = G.ThePlayer
        if not player or not player:IsValid() then return 0 end
        local data = inventory()
        return (data and data.counts and data.counts[prefab]) or 0
    end,
    guardian_eat = function(prefab)
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        local data = inventory()
        local found = nil
        for _, item in ipairs(data.items) do
            if item.prefab == prefab and item.location ~= "equipped" and item.location ~= "active" and item.can_eat then
                found = G.Ents[tonumber(item.item_id)]
                if found and found:IsValid() then break else found = nil end
            end
        end
        if not found then return false end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) or player:HasTag("moving") or player:HasTag("attack") then
            stop_player()
            return "wait"
        end
        local ok = pcall(native_item_action, found, "EAT")
        return ok and true or false
    end,
    guardian_attack_shadow = function(target)
        local player = G.ThePlayer
        if not player or not player:IsValid() or not target or not target:IsValid() then return false end
        local controller = player.components.playercontroller
        if not controller then return false end
        local tx, _, tz = target.Transform:GetWorldPosition()
        if controller.ismastersim then
            local action = action_for(target, "ATTACK")
            if action then perform(action, target, tx, tz, nil, true); return true end
            return false
        end
        release_combat_attack()
        controller:ClearActionHold()
        -- Native F/Ctrl+F ATTACK via OnRemoteAttackButton(target, force_attack=true, noforce=true, isleftmouse=false, isreleased=true):
        -- Bypasses DoGetMouseActions (never hijacked by ground rocks/flowers/lantern!) and directly buffers BufferedAction(ATTACK)
        -- which walks Wilson cleanly into melee range (<=8.6u) and swings on Frame 1!
        G.SendRPCToServer(G.RPC.AttackButton, target, true, true, false, true)
        combat_attack_held = false
        controller.remote_controls[G.CONTROL_PRIMARY] = nil
        return true
    end,
    guardian_drop_lantern = function()
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return false end
        local inv = player.replica.inventory
        if not inv or inv:GetActiveItem() then return false end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if held and held.prefab == "lantern" then
            inv:DropItemFromInvTile(held, false)
            return true
        end
        local data = inventory()
        for _, item in ipairs(data.items) do
            if item.prefab == "lantern" and item.location ~= "active" and (item.percent or 1) > 0.02 then
                local ent = G.Ents[tonumber(item.item_id)]
                if ent and ent:IsValid() then
                    inv:DropItemFromInvTile(ent, false)
                    return true
                end
            end
        end
        return false
    end,
    guardian_refuel_lantern = function()
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return false end
        local inv = player.replica.inventory
        if not inv or inv:GetActiveItem() then return false end
        local data = inventory()
        local lamp, bulb = nil, nil
        for _, item in ipairs(data.items) do
            if not lamp and item.prefab == "lantern" and item.location ~= "active" and (item.percent or 1) <= 0.55 then
                lamp = G.Ents[tonumber(item.item_id)]
            elseif not bulb and item.prefab == "lightbulb" and item.location ~= "active" then
                bulb = G.Ents[tonumber(item.item_id)]
            end
        end
        if lamp and bulb and lamp:IsValid() and bulb:IsValid() then
            local ok, res = pcall(request_lantern_refuel, player, lamp, bulb)
            return ok and res and true or false
        end
        return false
    end,
    guardian_equip_lantern = function()
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        local inv = player.replica.inventory
        if not inv or inv:GetActiveItem() then return false end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if held and held.prefab == "lantern" then return true end
        local data = inventory()
        for _, item in ipairs(data.items) do
            if item.prefab == "lantern" and item.location ~= "equipped" and item.location ~= "active" and (item.percent or 1) > 0.02 then
                local ent = G.Ents[tonumber(item.item_id)]
                if ent and ent:IsValid() then
                    pcall(native_item_action, ent, "EQUIP")
                    return true
                end
            end
        end
        return false
    end,
    guardian_pickup_lantern = function(equip_it)
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        local inv = player.replica.inventory
        if not inv or inv:GetActiveItem() then return false end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if held and held.prefab == "lantern" then return "have" end
        local data = inventory()
        for _, item in ipairs(data.items) do
            if item.prefab == "lantern" and item.location ~= "active" then
                if equip_it and (item.percent or 1) > 0.02 then
                    local ent = G.Ents[tonumber(item.item_id)]
                    if ent and ent:IsValid() then pcall(native_item_action, ent, "EQUIP") end
                end
                return "have"
            end
        end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return "busy" end
        local px, _, pz = player.Transform:GetWorldPosition()
        local nearest, best_sq = nil, 7.5 * 7.5
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 7.5)) do
            if ent and ent:IsValid() and ent.prefab == "lantern" and not ent:HasTag("INLIMBO") then
                local sq = player:GetDistanceSqToInst(ent)
                if sq < best_sq then nearest, best_sq = ent, sq end
            end
        end
        if not nearest then return false end
        if data.full then
            for _, junk in ipairs({"shovel", "flint", "rocks", "goldenaxe", "goldenpickaxe"}) do
                for _, item in ipairs(data.items) do
                    if item.prefab == junk and item.location ~= "equipped" and item.location ~= "active" then
                        local ent = G.Ents[tonumber(item.item_id)]
                        if ent and ent:IsValid() then inv:DropItemFromInvTile(ent, false); return "busy" end
                    end
                end
            end
        end
        local lx, _, lz = nearest.Transform:GetWorldPosition()
        local picker = player.components.playeractionpicker
        for _, cand in ipairs(picker:GetLeftClickActions(G.Vector3(lx, 0, lz), nearest)) do
            if cand.action == G.ACTIONS.PICKUP then
                perform(cand, nearest, lx, lz, false)
                return "picking"
            end
        end
        return false
    end,
    guardian_toss_torch = function()
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return false end
        local inv = player.replica.inventory
        if not inv or inv:GetActiveItem() then return false end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if held and held.prefab == "torch" then
            local px, _, pz = player.Transform:GetWorldPosition()
            local ok, tossed = pcall(toss_held_torch, player, px, pz)
            return ok and tossed ~= nil
        end
        return false
    end,
    guardian_craft_torch = function(max_torches)
        local player = G.ThePlayer
        if not player or not player:IsValid() then return false end
        local data = inventory()
        if (data.counts.torch or 0) >= (max_torches or 1) then return false end
        if data.full then
            local inv = player.replica.inventory
            if inv and not inv:GetActiveItem() and not inventory_busy(player) then
                for _, junk in ipairs({"shovel", "flint", "rocks", "goldenaxe", "goldenpickaxe", "nitre", "goldnugget"}) do
                    for _, item in ipairs(data.items) do
                        if item.prefab == junk and item.location ~= "equipped" and item.location ~= "active" then
                            local ent = G.Ents[tonumber(item.item_id)]
                            if ent and ent:IsValid() then inv:DropItemFromInvTile(ent, false); return false end
                        end
                    end
                end
            end
            return false
        end
        local builder = player.replica.builder
        if not builder or builder:IsBusy() then return false end
        local torch = recipes("torch", true).torch
        if torch and torch.can_build then
            if player:HasTag("moving") then stop_player(); return "stopping" end
            builder:MakeRecipeFromMenu(G.AllRecipes.torch)
            return true
        end
        return false
    end,
    trial_weapon = function()
        local item = G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if not item then return nil end
        local classified=item.prefab=="spear" and item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
        local percent=classified and classified.percentused and classified.percentused:value()
        return {id=tostring(item.GUID),prefab=item.prefab,wear=percent and percent~=255 and percent or nil}
    end,
    trial_swap = function()
        local inv = G.ThePlayer.replica.inventory
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if not held or not weapons[held.prefab] then return end
        for _, candidate in pairs(inv:GetItems()) do
            local replica = candidate.replica.inventoryitem
            local uses = replica and replica.classified and replica.classified.percentused
            if candidate ~= held and candidate.prefab == held.prefab and (not uses or uses:value() ~= 0) then
                native_item_action(candidate, "EQUIP", true)
                return tostring(candidate.GUID)
            end
        end
    end,
    recover_light = function(e,id)
        local light_id = tostring(id)
        local t, player = now(), G.ThePlayer
        for _, item in ipairs(inventory().items) do
            if item.item_id == light_id then
                if (item.percent or 0) > 0 and not item.equipped and needs_work_light(world_state())
                    and player.IsInLight and not player:IsInLight() then
                    if t >= (e.light_pickup_at or 0) and not player.components.playercontroller:IsBusy() and not inventory_busy(player) then
                        e.light_pickup_at = t+0.45
                        native_item_action(G.Ents[tonumber(light_id)], "EQUIP")
                    end
                    return false
                end
                return true
            end
        end
        if t >= (e.light_pickup_at or 0) and not player.components.playercontroller:IsBusy() and not player:HasTag("moving") then
            local x, _, z = player.Transform:GetWorldPosition()
            e.light_pickup_at = t+0.45
            local light = G.Ents[id]
            if light and visible(light,22) then
                local lx, _, lz = light.Transform:GetWorldPosition()
                if combat_ground(x,z,lx,lz,stationary_lights(),held_combat_light()) then
                    recover_combat_light(e,x,z,22,id)
                else
                    equip_combat_light()
                end
            end
        end
        return false
    end,
    recover_fuel = function(e)
        local t, player = now(), G.ThePlayer
        e.fuel_pickup_deadline = e.fuel_pickup_deadline or t+8
        if t >= e.fuel_pickup_deadline then return true end
        local data = inventory()
        local count = data.counts.nightmarefuel or 0
        local pending = e.fuel_pickup
        if pending then
            if count > pending.before then
                e.fuel_picked = (e.fuel_picked or 0)+count-pending.before
            elseif t < pending.deadline then
                return false
            else
                e.skipped_fuel[pending.id] = true
            end
            e.fuel_pickup = nil
        end
        if player.components.playercontroller:IsBusy() or inventory_busy(player) then return false end
        if data.full then
            local stacks = false
            for _, item in ipairs(data.items) do
                if item.prefab == "nightmarefuel" and item.max_stack and item.count < item.max_stack then stacks = true; break end
            end
            if not stacks then return true end
        end
        local x, _, z = player.Transform:GetWorldPosition()
        local lights, held = stationary_lights(), held_combat_light()
        e.skipped_fuel = e.skipped_fuel or {}
        local nearest, action, nx, nz, gap = nil,nil,nil,nil,math.huge
        for _, drop in ipairs(G.TheSim:FindEntities(x,0,z,9)) do
            if drop.prefab == "nightmarefuel" and not e.skipped_fuel[drop.GUID] and visible(drop,9) then
                local dx, _, dz = drop.Transform:GetWorldPosition()
                local distance = (dx-x)^2+(dz-z)^2
                if distance < gap and resource_approach(player,dx,dz,true).reachable and combat_ground(x,z,dx,dz,lights,held) then
                    local pickup = action_for(drop)
                    if pickup and pickup.action == G.ACTIONS.PICKUP then nearest,action,nx,nz,gap=drop,pickup,dx,dz,distance end
                end
            end
        end
        if not nearest then return true end
        perform(action,nearest,nx,nz)
        e.fuel_pickup = {id=nearest.GUID,before=count,deadline=t+2.5}
        return false
    end,
    cancel = function(reason,status,e)
        resume_after_combat = nil
        emergency_light = nil
        local crl_was_active = combat_rl.active == true
        local crl_job_id = combat_rl.job_id
        combat_rl.ambush_armed = false
        if crl_was_active and combat_rl.stop then
            pcall(combat_rl.stop, reason or "cancelled")
        end
        if rl_policy.active and rl_policy.stop then
            pcall(rl_policy.stop, reason or "cancelled")
        end
        if active then
            local res_payload = e and combat_result(e, status == "cancelled" and "cancelled" or "fault")
                or (crl_was_active and crl_job_id == active.id and combat_rl.last_receipt or nil)
            finish(active.id, status, res_payload, reason)
        end
    end,
    complete = function(e,outcome,released)
        if outcome=="passage" or e.passage_only and not e.job then last_passage_at=now() end
        local _,fuel=held_combat_light()
        if e.disengaging then
            if not fuel then prepare_emergency_light() end
        elseif (fuel or 0)<=emergency_fuel_floor and G.TheWorld and G.TheWorld.HasTag and G.TheWorld:HasTag("cave") then
            local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
            local source = stationary_light_at(x, z)
            if not source or bulb_plants[source.prefab] then prepare_emergency_light(true) end
        end
        if e.job then
            finish(e.job.id,"succeeded",combat_result(e,outcome))
        elseif active then
            if e.avoidance and active.verb ~= "move_to" and active.verb ~= "follow_cave_edge" then finish(active.id,"cancelled",combat_result(e,outcome),"Avoidance escape cleared; replan the useful objective")
            elseif released then finish(active.id,"cancelled",nil,"Owner released after local defense")
            elseif e.lost_passage then
                finish(active.id,"failed",combat_result(e,outcome),"Bishop pinned the route. Cleared pursuit, choose another approach")
            else
                resume_after_combat = {encounter = e, deadline = now() + 4, next_try = now()}
            end
        end
    end,
}
combat = control_mod.new(combat_api)
combat_update = function()
    local ok, reason = pcall(function()
        if control_mod.update_non_combat(combat, combat_api, {skip_debris = combat_rl.active or rl_policy.active}) then
            return
        end
        if combat_rl.active then return end
        if combat_rl.ambush_armed then
            if combat_rl.check_ambush then pcall(combat_rl.check_ambush) end
            if combat_rl.active then return end
        end
        local pending = resume_after_combat
        if not pending or combat.encounter or combat.floor_escape or combat.paused or emergency_light or combat_rl.active then return end
        if not active then resume_after_combat = nil; return end
        local player, t = G.ThePlayer, now()
        if t >= pending.deadline then error("Suspended work could not restore its original tool") end
        if player.components.playercontroller:IsBusy() or player:HasTag("busy") or t < pending.next_try then return end
        pending.next_try = t + 0.4
        if active.verb == "work" then
            if finish_depleted_work(active, true) then
                resume_after_combat = nil
                return
            end
            local target = G.Ents[active.target_id]
            if not target or not target:IsValid() or not visible(target) then
                error("Suspended resource changed; replan after defense")
            end
            local hands = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            if not hands or hands.GUID ~= active.tool_id then
                local tool = owned_item(tostring(active.tool_id))
                native_item_action(tool,"EQUIP")
                return -- The equipped replica, not this request, permits work.
            end
        end
        resume_suspended(pending.encounter)
        resume_after_combat = nil
    end)
    if not ok and resume_after_combat then
        resume_after_combat = nil
        stop_player()
        if active then finish(active.id,"cancelled",{reason="resume_invalidated",replan=true},tostring(reason)) end
    elseif not ok then
        report_error("Local combat controller fault: " .. tostring(reason))
        combat:cancel("Local combat controller fault: " .. tostring(reason),"failed")
    end
end

-- Physical input is intercepted before the native frontend/controller receives
-- it, so an inventory click cannot be undone by the next autonomous update.
local function install_manual_takeover()
    local input = G.TheInput
    if not input then return end
    local on_control, on_mouse, on_key = input.OnControl, input.OnMouseButton, input.OnRawKey
    local function inspecting_map()
        local current=screen()
        return current and current.name=="MapScreen"
    end
    local function over_mod_ui()
        local entity = input.GetHUDEntityUnderMouse and input:GetHUDEntityUnderMouse()
        local widget = entity and entity.widget
        if not widget then return false end
        if cm.hud and cm.hud.is_over_mod_ui and cm.hud.is_over_mod_ui(widget) then return true end
        local hud = G.ThePlayer and G.ThePlayer.HUD
        local controls = hud and hud.controls and hud.controls.mapcontrols
        local button = controls and controls.minimapBtn
        if not button then return false end
        while widget do
            if widget == button then return true end
            widget = widget.parent
        end
        return false
    end
    local controls = {"CONTROL_MOVE_UP","CONTROL_MOVE_DOWN","CONTROL_MOVE_LEFT","CONTROL_MOVE_RIGHT",
        "CONTROL_ATTACK","CONTROL_ACTION","CONTROL_PRIMARY","CONTROL_SECONDARY","CONTROL_CONTROLLER_ATTACK",
        "CONTROL_CONTROLLER_ACTION","CONTROL_CONTROLLER_ALTACTION","CONTROL_INVENTORY_USEONSELF",
        "CONTROL_INVENTORY_USEONSCENE","CONTROL_INVENTORY_DROP"}
    input.OnControl = function(this,control,down,...)
        if down and control ~= nil and (control == G.CONTROL_ROTATE_LEFT or control == G.CONTROL_ROTATE_RIGHT) then
            travel_camera.manual_walk, travel_camera.manual_until, travel_camera.run = active and active.id, now()+5, nil
        end
        if viewer.widget and control == G.CONTROL_MAP then viewer.close("manual_map") end
        if down and not inspecting_map() and not ((control == G.CONTROL_PRIMARY or control == G.CONTROL_SECONDARY) and over_mod_ui()) and (combat.owner_id or combat.armed or combat.encounter or rl_policy.active or combat_rl.active or combat_rl.ambush_armed) then
            for _,name in ipairs(controls) do
                if G[name] and control == G[name] then
                    if (combat_rl.active or combat_rl.ambush_armed) and combat_rl.revoke then pcall(combat_rl.revoke, "Manual gameplay input took control") end
                    if rl_policy.active and rl_policy.revoke then pcall(rl_policy.revoke, "Manual gameplay input took control") end
                    if combat.owner_id or combat.armed or combat.encounter then combat:cancel("Manual gameplay input took control") end
                    if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
                    break
                end
            end
        end
        return on_control(this,control,down,...)
    end
    input.OnMouseButton = function(this,button,down,...)
        if down and not inspecting_map() and not over_mod_ui() and (button == G.MOUSEBUTTON_LEFT or button == G.MOUSEBUTTON_RIGHT)
            and (combat.owner_id or combat.armed or combat.encounter or rl_policy.active or combat_rl.active or combat_rl.ambush_armed) then
            if (combat_rl.active or combat_rl.ambush_armed) and combat_rl.revoke then pcall(combat_rl.revoke, "Manual mouse input took control") end
            if rl_policy.active and rl_policy.revoke then pcall(rl_policy.revoke, "Manual mouse input took control") end
            if combat.owner_id or combat.armed or combat.encounter then combat:cancel("Manual mouse input took control") end
            if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
        end
        return on_mouse(this,button,down,...)
    end
    input.OnRawKey = function(this,key,down,...)
        if down and not inspecting_map() and (combat.owner_id or combat.armed or combat.encounter or rl_policy.active or combat_rl.active or combat_rl.ambush_armed) then
            for _,name in ipairs({"KEY_1","KEY_2","KEY_3","KEY_4","KEY_5","KEY_6","KEY_7","KEY_8","KEY_9","KEY_0"}) do
                if G[name] and key == G[name] then
                    if (combat_rl.active or combat_rl.ambush_armed) and combat_rl.revoke then pcall(combat_rl.revoke, "Manual inventory input took control") end
                    if rl_policy.active and rl_policy.revoke then pcall(rl_policy.revoke, "Manual inventory input took control") end
                    if combat.owner_id or combat.armed or combat.encounter then combat:cancel("Manual inventory input took control") end
                    if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
                    break
                end
            end
        end
        return on_key(this,key,down,...)
    end
end

local function check_movement_progress(job, approaching)
    local player = G.ThePlayer
    local controller = player.components.playercontroller
    -- Replicated walking intent is not displacement. Conversely a resource
    -- swing/pick animation is legitimate stationary work, not an obstruction.
    if not approaching or controller:IsBusy() or player:HasTag("busy") or player:HasTag("doing")
        or player:HasTag("working") or player:HasTag("attack") or player:HasTag("prechop")
        or player:HasTag("premine") or player:HasTag("predig") or player:HasTag("prehammer") then
        job.movement_progress = nil
        return
    end
    local x, _, z = player.Transform:GetWorldPosition()
    local progress, t = job.movement_progress, now()
    -- A long click can reveal a pillar after dispatch. Walking around a
    -- blocker is fine, but a whole arrival disk inside it is unreachable.
    -- Use only the stationary object's own radius, without player padding.
    if job.verb == "move_to" and (x-job.x)^2 + (z-job.z)^2 <= 35^2 then
        for _, entity in ipairs(G.TheSim:FindEntities(job.x, 0, job.z, 6, {"blocker"})) do
            if visible(entity) and obstacle_clearance(player, entity) then
                local radius = entity.Physics:GetRadius()
                local ox, _, oz = entity.Transform:GetWorldPosition()
                if radius > 1 and (ox-job.x)^2 + (oz-job.z)^2 < (radius-1)^2 then
                    error("Move destination is inside visible " .. tostring(entity.prefab) .. "; choose another landing")
                end
            end
        end
    end
    if not progress or (x - progress.x)^2 + (z - progress.z)^2 >= 0.25^2 then
        job.movement_progress = {x = x, z = z, at = t}
    elseif t - progress.at >= 4 then
        error("Movement stalled without 0.25 units of displacement; choose another destination")
    elseif job.verb == "move_to" and not job.native_detour and t - progress.at >= 1.25 and not progress.checked_contact then
        progress.checked_contact = true
        for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 6, {"blocker"})) do
            if visible(entity, 6) then
                local clearance = obstacle_clearance(player, entity)
                local ox, _, oz = entity.Transform:GetWorldPosition()
                if clearance and (ox-x)^2 + (oz-z)^2 <= (clearance+0.5)^2
                    and obstructs_leg(x, z, job.x, job.z, ox, oz, clearance) then
                    error("Movement stalled against visible " .. tostring(entity.prefab) .. "; replan the approach")
                end
            end
        end
    end
end

local function cook_meatballs(command)
    if not cooking then
        modimport("scripts/dst_mcp/cooking.lua")
        if type(DST_MCP_Cooking) ~= "function" then error("Cooking module is missing; install the updated client mod") end
        cooking = DST_MCP_Cooking({now = now, inventory = inventory, visible = visible, action_for = action_for,
            perform = perform, require_resource_approach = require_resource_approach})
        DST_MCP_Cooking = nil
    end
    return cooking.start(command)
end

-- [[MCP_BRIDGE_BEGIN]]
local gift_request, gift_popup
local function update_gifts()
    local player, current = G.ThePlayer, screen()
    if gift_request and (gift_request.player ~= player or now() - gift_request.at > 20) then
        gift_request, gift_popup = nil, nil
    end
    if gift_request and current and current.name == "GiftItemPopUp" and current.owner == player then
        if current.show_menu and gift_popup ~= current then
            gift_popup = current
            current:OnClose()
        end
        return
    end
    if gift_request or not combat.owner_id or combat.encounter or active or lifecycle() ~= "in_game"
        or not player.HUD or current ~= player.HUD or not player:IsInLight() or player:HasTag("moving") then return end
    local controller, controls = player.components.playercontroller, player.HUD.controls
    local toast = controls and controls.item_notification
    if controller:IsBusy() or not toast or not toast.tab_gift.enabled or not toast.numitems or toast.numitems <= 0 then return end
    local x, _, z = player.Transform:GetWorldPosition()
    local station = false
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 12)) do
        if visible(entity, 12) and not entity:HasTag("isdead") then
            local replica = entity.replica and entity.replica.combat
            if replica and replica.GetTarget and replica:GetTarget() == player
                or is_sanity_shadow(entity.prefab) and entity:HostileToPlayerTest(player) then return end
            if (entity.prefab == "researchlab" or entity.prefab == "researchlab2") and visible(entity, 5) then station = true end
        end
    end
    if station then
        gift_request = {player = player, at = now()}
        toast:DoOpenGift()
    end
end
-- [[MCP_BRIDGE_END]]

local function update_action()
    if combat.encounter or combat.lantern_hit or combat.floor_escape or combat.paused or resume_after_combat or combat_rl.active or not active then return end
    local route = combat.route
    if route and route.id == active.id and (route.leg or route.maneuver == "blocked") then
        if route.stalled or now() >= active.deadline then
            stop_player()
            finish(active.id, "failed", {temporary_obstruction=route.limiter or "terrain"},
                route.stalled and "Repeated flanks made no progress. Choose another approach" or "Route deadline reached during local avoidance")
            combat.route = nil
        end
        return
    end
    local job = active
    if job.verb == "select_character" then
        if lifecycle() == "in_game" then
            if G.ThePlayer.prefab == job.character then
                local controller = G.ThePlayer.components.playercontroller
                if controller and controller:IsEnabled() then
                    finish(job.id, "succeeded", {character = G.ThePlayer.prefab})
                end
            else
                finish(job.id, "failed", nil, "Spawned as unexpected character: " .. tostring(G.ThePlayer.prefab))
            end
        end
    elseif lifecycle() ~= "in_game" then
        stop_player()
        finish(job.id, "failed", nil, "Player left the active world")
    elseif job.verb == "follow_cave_edge" then
        cave_edge.update(job)
    elseif job.verb == "move_to" then
        local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
        if emergency_light then return end
        if (x-job.x)^2+(z-job.z)^2 > 1 then cave_light.walk(job,x,z) end
        -- Follow the actual movement tangent. A chord from here to the click
        -- can cross a chasm even when the game is routing around its rim.
        local on_web = visible_web(G.ThePlayer, x, z)
        if on_web and not job.on_web then error("Walking route entered visible webbed ground; choose a clear side") end
        -- Even a checked click can curve onto creep before the next
        -- survey. The remaining chord alone misses that drift.
        if job.walk_x and not on_web then
            local dx, dz = x - job.walk_x, z - job.walk_z
            local length = math.sqrt(dx*dx + dz*dz)
            if length >= 0.1 then
                local ahead = math.min(3, math.sqrt((x-job.x)^2 + (z-job.z)^2))
                for i = 1, math.ceil(ahead) do
                    local step = math.min(i, ahead) / length
                    if visible_web(G.ThePlayer, x+dx*step, z+dz*step) then
                        error("Walking route reaches visible webbed ground; choose a clear side")
                    end
                end
            end
        end
        job.on_web = on_web
        job.walk_x, job.walk_z = x, z
        if (x - job.x)^2 + (z - job.z)^2 <= 1 then
            finish(job.id, "succeeded", {x = x, z = z})
        else
            if job.avoid_webs then
                local approach = resource_approach(G.ThePlayer, job.x, job.z, true)
                if not approach.reachable then
                    stop_player()
                    finish(job.id, "failed", nil, "Bridge-edge step interrupted: " .. approach.reason)
                    return
                end
            end
            check_movement_progress(job, true)
        end
    elseif job.verb == "wormhole_travel" then
        local player = G.ThePlayer
        local x, _, z = player.Transform:GetWorldPosition()
        if (x-job.last_x)^2 + (z-job.last_z)^2 > 8^2 or (player.AnimState and player.AnimState:IsCurrentAnimation("jumpout")) then
            job.crossed = true
        end
        job.last_x, job.last_z = x, z
        if job.crossed and not player:HasTag("busy") then
            for _, exit in ipairs(G.TheSim:FindEntities(x, 0, z, 6)) do
                if exit.prefab == "wormhole" and exit.GUID ~= job.target_id and visible(exit) then
                    local ex, _, ez = exit.Transform:GetWorldPosition()
                    if (ex-job.x)^2 + (ez-job.z)^2 > 1 then
                        finish(job.id, "succeeded", {from = {x = job.x, z = job.z}, to = {x = ex, z = ez},
                            target_id = tostring(job.target_id), arrival_id = tostring(exit.GUID)})
                        return
                    end
                end
            end
        end
    elseif job.verb == "open_tumbleweed" then
        local target = G.Ents[job.target_id]
        if target and target:IsValid() then
            if not visible(target) then error("Tumbleweed rolled out of sight") end
            local x, _, z = target.Transform:GetWorldPosition()
            job.x, job.z = x, z
            check_movement_progress(job, G.ThePlayer:HasTag("moving"))
        else
            local px, _, pz = G.ThePlayer.Transform:GetWorldPosition()
            if (px-job.x)^2 + (pz-job.z)^2 > 6^2 then error("Tumbleweed disappeared beyond picking distance") end
            local drops, opened = {}, false
            for id, prefab in pairs(tumbleweed_drops(job.x, job.z, 6)) do
                if not job.before[id] then
                    opened = true
                    if prefab ~= "tumbleweedbreakfx" then drops[#drops+1] = {target_id=id, prefab=prefab} end
                end
            end
            if opened then
                finish(job.id, "succeeded", {opened=true, target_id=tostring(job.target_id), drops=drops, collected=false})
            else
                job.deadline = math.min(job.deadline, now() + 1.5)
            end
        end
    elseif job.verb == "harvest" then
        local data = inventory()
        local count = data.counts[job.product] or 0
        local gained = count > job.before and (not job.ground_drop or job.pickup_id)
        if gained and job.renewable then
            local patch = G.Ents[job.target_id]
            if not patch or not patch:IsValid() then error("Plant disappeared before a renewable pick was verified") end
            gained = not action_for(patch)
        end
        if gained then
            local world = job.recover_light and world_state()
            local hands = data.equipped[G.EQUIPSLOTS.HANDS]
            if needs_work_light(world) and not (hands and portable_lights[hands.prefab] and (hands.percent or 0) > 0) then
                -- Picking up the only work light also extinguishes it. Verify
                -- the native hand equip before releasing this command.
                if not job.equipping and not G.ThePlayer.components.playercontroller:IsBusy() and not inventory_busy(G.ThePlayer) then
                    local light = owned_item(tostring(job.target_id))
                    native_item_action(light, "EQUIP")
                    job.equipping = true
                end
                return
            end
            finish(job.id, "succeeded", {product = job.product, gained = count - job.before, count = count, source_retained = job.renewable})
        elseif job.ground_drop and not job.pickup_id then
            -- Juicy bushes drop their fruit. A completed PICK or new ground
            -- fruit is only intermediate evidence; collect one new visible
            -- drop through the ordinary scene picker before claiming harvest.
            local unsafe = repeat_safety(job)
            if unsafe then stop_player(); error(unsafe) end
            local controller = G.ThePlayer.components.playercontroller
            local bush = G.Ents[job.target_id]
            local picked = not bush or not bush:IsValid() or not action_for(bush)
            if picked and not controller:IsBusy() and not G.ThePlayer:HasTag("moving") then
                for id in pairs(visible_loot(job.x, job.z, {job.product})) do
                    if not job.loot_before[id] then
                        local fruit = G.Ents[tonumber(id)]
                        local action = action_for(fruit)
                        if action and action.action == G.ACTIONS.PICKUP then
                            local x, _, z = fruit.Transform:GetWorldPosition()
                            require_resource_approach(G.ThePlayer, x, z, fruit)
                            perform(action, fruit, x, z)
                            job.pickup_id = id
                            break
                        end
                    end
                end
            end
        end
        if active then check_movement_progress(job, G.ThePlayer:HasTag("moving")) end
    elseif job.verb == "equip" then
        for slot, item in pairs(inventory().equipped) do
            if item.item_id == job.item_id then finish(job.id, "succeeded", {item_id = job.item_id, prefab = item.prefab, equipped = slot}); break end
        end
    elseif job.verb == "unequip" then
        local data = inventory()
        if job.detach then
            local head = data.equipped[G.EQUIPSLOTS.HEAD]
            local released = G.Ents[tonumber(job.item_id)]
            if (not head or head.item_id ~= job.item_id) and (data.counts[job.product] or 0) == 0
                and released and released.prefab == job.product and visible(released, 12) then
                finish(job.id, "succeeded", {item_id = job.item_id, prefab = job.product, unequipped = true, detached = true})
            end
            return
        end
        for _, item in ipairs(data.items) do
            if item.item_id == job.item_id and (item.location == "inventory" or item.location == "backpack") then
                finish(job.id, "succeeded", {item_id = job.item_id, prefab = item.prefab, unequipped = true, retained = true})
                break
            end
        end
    elseif job.verb == "eat" then
        local count = inventory().counts[job.product] or 0
        local replica = G.ThePlayer.replica
        local hunger, health, sanity = replica.hunger, replica.health, replica.sanity
        local hunger_after = hunger and hunger:GetCurrent() or 0
        local health_after = health and health:GetCurrent() or 0
        local sanity_after = sanity and sanity:GetCurrent() or 0
        if count < job.before and (hunger_after > job.hunger_before or health_after > job.health_before
            or sanity_after > job.sanity_before) then
            finish(job.id, "succeeded", {product = job.product, consumed = job.before - count, hunger_before = job.hunger_before,
                hunger_after = hunger_after, health_before = job.health_before, health_after = health_after,
                sanity_before = job.sanity_before, sanity_after = sanity_after})
        end
    elseif job.verb == "refuel_lantern" then
        local result = lantern_refuel_result(inventory(), job)
        if result then finish(job.id, "succeeded", result) end
    elseif job.verb == "play_pan_flute" then
        local remaining = job.before <= 0.1 and 0 or nil
        for _, item in ipairs(inventory().items) do
            if item.item_id == job.item_id then remaining = item.percent; break end
        end
        if remaining and math.abs(job.before - remaining - 0.1) < 0.02 then
            local asleep = {}
            for _, id in ipairs(job.waking_targets) do
                local mob = G.Ents[id]
                if visible(mob) and pan_flute_sleeping(mob) then asleep[#asleep + 1] = tostring(id) end
            end
            finish(job.id, "succeeded", {item_id = job.item_id, percent_before = job.before,
                percent_after = remaining, slept_target_ids = asleep})
        end
    elseif job.verb == "beard_transfer" then
        local player = G.ThePlayer
        local sack, container = beard.container(player)
        if not sack or tostring(sack.GUID) ~= job.sack_id then error("Wilson's beard storage changed") end
        if not inventory_busy(player) and not container:IsBusy() then
            local data = inventory()
            local hidden, carried = data.beard.counts[job.product] or 0, data.counts[job.product] or 0
            local change = job.direction == "store" and job.count or -job.count
            if hidden == job.hidden + change and carried == job.carried - change then
                finish(job.id, "succeeded", {direction = job.direction, product = job.product, count = job.count, hidden = hidden, carried = carried})
            end
        end
    elseif job.verb == "cook_meatballs" then
        local result = cooking.update(job)
        if result then finish(job.id, "succeeded", result) end
    elseif job.verb == "cook_meat" or job.verb == "cook_green_cap" or job.verb == "cook_blue_cap" then
        local counts = inventory().counts
        if (counts[job.raw] or 0) == job.raw_before - 1 and (counts[job.cooked] or 0) == job.cooked_before + 1 then
            finish(job.id, "succeeded", {target_id = tostring(job.target_id), product = job.cooked, gained = 1, consumed = 1})
        end
    elseif job.verb == "feed_beefalo" then
        if (inventory().counts.cutgrass or 0) == job.before - 1 then
            finish(job.id, "succeeded", {target_id = tostring(job.target_id), product = "cutgrass", consumed = 1})
        end
    elseif job.verb == "drop_light" or job.verb == "drop_item" then
        local target = G.Ents[job.target_id]
        if job.stack_before then
            local source=target and target.replica and target.replica.stackable
            if not source or source:StackSize()~=job.stack_before-1 then return end
            target=nil
            for _,ent in ipairs(G.TheSim:FindEntities(job.x,0,job.z,3)) do
                if ent.prefab==job.product and visible(ent,6) and not job.ground_before[ent.GUID]
                    and action_for(ent) and (not ent.replica.stackable or ent.replica.stackable:StackSize()==1) then
                    if target then error("Ambiguous new ground bait after single drop") end
                    target=ent
                end
            end
        end
        local pickup = target and visible(target, 6) and action_for(target)
        local stack = target and target.replica and target.replica.stackable
        if pickup and pickup.action == G.ACTIONS.PICKUP and not target:HasTag("activeprojectile")
            and (stack and stack:StackSize() or 1) == job.drop_count
            and (inventory().counts[job.product] or 0) == job.before - job.drop_count then
            local x, _, z = target.Transform:GetWorldPosition()
            if job.verb == "drop_item" then
                finish(job.id, "succeeded", {target_id = tostring(target.GUID), prefab = job.product,
                    x = x, z = z, dropped = true, count = job.drop_count})
                return
            end
            local light
            for _, source in ipairs(stationary_lights()) do
                if source.target_id == tostring(job.target_id) then light = source; break end
            end
            if (job.product == "lantern" and light) or (job.product == "torch" and not light) then
                finish(job.id, "succeeded", {target_id = tostring(job.target_id), prefab = job.product, x = x, z = z,
                    dropped = true, lit = light ~= nil, radius = light and light.radius, min_radius = light and light.min_radius})
            end
        end
    elseif job.verb == "loot_container" then
        local player = G.ThePlayer
        local target = G.Ents[job.target_id]
        if not target or not target:IsValid() then error("Target container disappeared") end
        local container = target.replica and target.replica.container
        if not container then error("Target has no container") end
        local t = now()
        if not container:IsOpenedBy(player) then
            if t >= (job.next_open or 0) and not player.components.playercontroller:IsBusy() and not player:HasTag("moving") then
                local action = action_for(target, "RUMMAGE")
                if not action then error("Native RUMMAGE action unavailable on container") end
                local tx, _, tz = target.Transform:GetWorldPosition()
                perform(action, target, tx, tz)
                job.next_open = t + 1.5
            end
            return
        end
        if inventory_busy(player) or container:IsBusy() then return end
        local items = container:GetItems()
        local next_slot, next_item = nil, nil
        for slot = 1, container:GetNumSlots() do
            local ent = items[slot]
            if ent and ent:IsValid() then next_slot, next_item = slot, ent; break end
        end
        if not next_slot then
            finish(job.id, "succeeded", {target_id = tostring(job.target_id), prefab = target.prefab,
                looted = job.looted, remaining = {}})
            return
        end
        local data = inventory()
        if data.full then
            local can_stack = false
            local stackable = next_item.replica and next_item.replica.stackable
            if stackable then
                for _, carried in ipairs(data.items) do
                    if carried.prefab == next_item.prefab and carried.max_stack and carried.count < carried.max_stack then
                        can_stack = true; break
                    end
                end
            end
            if not can_stack then
                local rem = {}
                for slot = 1, container:GetNumSlots() do
                    local ent = items[slot]
                    if ent and ent:IsValid() then
                        local st = ent.replica and ent.replica.stackable
                        rem[#rem + 1] = {prefab = ent.prefab, count = st and st:StackSize() or 1}
                    end
                end
                finish(job.id, "succeeded", {target_id = tostring(job.target_id), prefab = target.prefab,
                    looted = job.looted, remaining = rem, inventory_full = true})
                return
            end
        end
        if t < (job.next_move or 0) then return end
        local st = next_item.replica and next_item.replica.stackable
        local cnt = st and st:StackSize() or 1
        job.looted[#job.looted + 1] = {prefab = next_item.prefab, count = cnt}
        container:MoveItemFromAllOfSlot(next_slot, player)
        job.next_move = t + 0.35
    elseif job.verb == "toss_torch" or job.verb == "ignite" then
        local target = G.Ents[job.target_id]
        if not target or not target:IsValid() then error("Light source disappeared before ignition was verified") end
        local source_lit = false
        for _, light in ipairs(stationary_lights()) do
            if light.target_id == tostring(job.target_id) and (job.verb ~= "toss_torch"
                or not target:HasTag("activeprojectile") and action_for(target) ~= nil) then
                source_lit = true
                if job.verb == "ignite" then
                    local player, controller = require_player()
                    local px, _, pz = player.Transform:GetWorldPosition()
                    if not job.returning then
                        -- The native LIGHT approach can enter the fire's heat
                        -- zone. Return immediately along the witnessed clear
                        -- approach; do not wait for a planner round trip.
                        stop_player()
                        if not controller:IsBusy() then
                            perform(G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(job.return_x, 0, job.return_z)), nil, job.return_x, job.return_z)
                            job.returning = true
                        end
                    elseif (px - job.return_x)^2 + (pz - job.return_z)^2 <= 1
                        and (px - light.x)^2 + (pz - light.z)^2 > light.min_radius^2 then
                        finish(job.id, "succeeded", {target_id = light.target_id, prefab = target.prefab,
                            x = light.x, z = light.z, radius = light.radius, min_radius = light.min_radius, lit = true, retreated = true})
                    end
                else
                    finish(job.id, "succeeded", {target_id = light.target_id, prefab = target.prefab,
                        x = light.x, z = light.z, radius = light.radius, min_radius = light.min_radius, lit = true})
                end
                break
            end
        end
        if job.verb == "ignite" and not source_lit then
            local player, controller = require_player()
            local health = player.replica.health
            if last_ack and now() - last_ack > 5 then error("Ignition interrupted before a lit source was observed: bridge acknowledgment lost") end
            if health and health:GetCurrent() < job.health_before then error("Ignition interrupted before a lit source was observed: damage taken") end
        end
    elseif job.verb == "precraft" then
        if confirmed_buffer(G.ThePlayer.replica.builder, job.recipe.name) then
            finish(job.id, "succeeded", {recipe = job.recipe.name, product = job.product, buffered = true})
        end
    elseif job.verb == "craft" then
        if job.structure then
            local builder = G.ThePlayer.replica.builder
            if not job.placed and confirmed_buffer(builder, job.recipe.name) and now() >= job.next_attempt then
                if not builder:CanBuildAtPoint(G.Vector3(job.x, 0, job.z), job.recipe, 0) then
                    error("Build location became obstructed; the buffered recipe is retained for another placement")
                end
                if not G.ThePlayer.components.playercontroller:IsBusy() and not builder:IsBusy() then
                    builder:MakeRecipeAtPoint(job.recipe, G.Vector3(job.x, 0, job.z), 0)
                    job.placed = true
                end
            end
            if job.placed and not confirmed_buffer(builder, job.recipe.name) then
                for _, entity in ipairs(G.TheSim:FindEntities(job.x, 0, job.z, 2)) do
                    local ex, _, ez = entity.Transform:GetWorldPosition()
                    if visible(entity) and entity.prefab == job.product and not job.structures_before[tostring(entity.GUID)]
                        and (ex - job.x)^2 + (ez - job.z)^2 < 1 then
                        if job.temporary then field_station = {entity = entity, player = G.ThePlayer, world = G.TheWorld} end
                        finish(job.id, "succeeded", {recipe = job.recipe.name, product = job.product, temporary = job.temporary,
                            target_id = tostring(entity.GUID), x = ex, z = ez, built = true})
                        break
                    end
                end
            end
        else
            local data = inventory()
            local count = data.counts[job.product] or 0
            if count > job.before then
                local world = world_state()
                local hands = data.equipped[G.EQUIPSLOTS.HANDS]
                if portable_lights[job.product] and world and not needs_work_light(world) and hands and hands.prefab == job.product then
                    -- Vanilla crafting autoequips into an empty hand slot.
                    -- Stow that torch through the ordinary inventory action
                    -- before completing daylight/dusk reserve preparation.
                    if data.full then error("Crafted light needs an inventory slot before it can be stowed") end
                    if job.stow_id and hands.item_id ~= job.stow_id then error("Equipped light changed while stowing the crafted reserve") end
                    local player = G.ThePlayer
                    local inv = player.replica.inventory
                    if now() >= (job.stow_next or 0) and not player.components.playercontroller:IsBusy()
                        and not player:HasTag("busy") and not (inv.classified and inv.classified.IsBusy and inv.classified:IsBusy()) then
                        if (job.stow_attempts or 0) >= 3 then error("Torch was crafted but native UNEQUIP did not complete after three attempts") end
                        -- Craft completion can precede server-side idle. The
                        -- inventory API silently ignores actions while busy.
                        -- Retry only the verified UNEQUIP of this still-held
                        -- item: the server validates that action code, so a
                        -- late repeat cannot toggle an already stowed item.
                        native_item_action(G.Ents[tonumber(hands.item_id)], "UNEQUIP")
                        job.stow_id, job.stow_next = hands.item_id, now() + 1
                        job.stow_attempts = (job.stow_attempts or 0) + 1
                    end
                else
                    local held_for_night = needs_work_light(world) and hands and hands.item_id == job.stow_id
                    local retained = job.stow_id == nil or held_for_night
                    for _, item in ipairs(data.items) do
                        if item.item_id == job.stow_id and (item.location == "inventory" or item.location == "backpack") then retained = true; break end
                    end
                    if retained then
                        finish(job.id, "succeeded", {recipe = job.recipe.name, product = job.product, gained = count - job.before,
                            count = count, stowed = job.stow_id ~= nil and not held_for_night})
                    end
                end
            elseif job.ground_before then
                -- The native builder can drop its product (for example, a
                -- backpack while wearing armor). Confirm a new nearby entity.
                -- A later pickup has its own inventory receipt.
                for id in pairs(visible_loot(job.x, job.z, {job.product})) do
                    if not job.ground_before[id] then
                        local entity = G.Ents[tonumber(id)]
                        local x, _, z = entity.Transform:GetWorldPosition()
                        if (x - job.x)^2 + (z - job.z)^2 <= 6^2 then
                            finish(job.id, "succeeded", {recipe = job.recipe.name, product = job.product,
                                crafted_ground = true, collected = false, target_id = id, x = x, z = z})
                            break
                        end
                    end
                end
            end
        end
    elseif job.verb == "work" or job.verb == "attack" then
        local target = G.Ents[job.target_id]
        local valid = target and target:IsValid()
        local complete = false
        if job.verb == "attack" then
            -- A disappeared/unloaded target is not kill evidence.
            complete = valid and visible(target) and target:HasTag("isdead")
            if complete then
                stop_player()
                finish(job.id, "succeeded", {target_id = tostring(job.target_id), prefab = job.prefab, killed = true,
                    attempts = job.attempts or 0, observed_swings = job.observed_swings or 0, dodges = job.dodges or 0,
                    dodge_resumes = job.dodge_resumes or 0})
            elseif not valid then error("Target disappeared before death was observed; kill unconfirmed") end
        else
            complete = finish_depleted_work(job)
        end
        if not complete then
            local unsafe = repeat_safety(job)
            if unsafe then stop_player(); error(unsafe) end
            if valid and not visible(target) then stop_player(); error("Target left the observed area") end
            if valid and job.prefab == "butterfly" and job.verb == "attack" then
                local action = action_for(target, "ATTACK")
                if not action then error("Native ATTACK action unavailable; check equipped tool and target") end
                hunt_butterfly(job, target, action)
            elseif job.verb == "work" and (not job.pack_station or valid) then
                check_movement_progress(job, G.ThePlayer:HasTag("moving"))
                local hands = G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
                if not hands or hands.GUID ~= job.tool_id then error("Work tool broke or was unequipped; controls released") end
                -- CHOP/MINE/DIG/HAMMER chain in DST's native stategraph while the
                -- selected mouse control remains held. Do not inject more
                -- clicks or use the HTTP heartbeat as a swing timer.
            end
        end
    end
    if active and now() >= job.deadline then
        stop_player()
        finish(job.id, "failed", nil, "Action timed out without its expected position or inventory change")
    end
end

local function execute(command)
    if type(command) ~= "table" or type(command.id) ~= "string" then error("Malformed bridge command") end
    if seen[command.id] then return end
    -- The bridge repeats deferred commands after the encounter clears.
    if command.verb ~= "stop" and (combat.encounter or combat.lantern_hit or combat.floor_escape or emergency_light or combat_rl.active)
        and combat:allows(command.owner_id) then
        if combat.encounter and not active and command.verb=="move_to" and command.args and not command.args.avoid_webs then
            local x,z=command.args.x,command.args.z
            if type(x)=="number" and type(z)=="number" and math.abs(x)<=10000 and math.abs(z)<=10000 then
                combat.encounter.waiting_walk={x=x,z=z,expires=now()+0.4}
            end
        end
        return
    end
    seen[command.id] = true
    local args = command.args or {}
    if command.verb == "stop" then
        if args.action_id then
            if not combat:allows(command.owner_id) then
                finish(command.id, "cancelled", nil, "Interrupted action belongs to an inactive owner")
                return
            end
            if active and active.id == args.action_id then
                if combat_rl.active and combat_rl.job_id == active.id and combat_rl.stop then
                    pcall(combat_rl.stop, "interrupted_by_planner")
                elseif not combat.encounter and not combat.floor_escape then stop_player() end
                resume_after_combat = nil
                finish(active.id, "cancelled", nil, "Interrupted by the survival planner")
            end
            finish(command.id, "succeeded", {stopped = true, owner_retained = true})
            return
        end
        if command.owner_id and command.owner_id ~= json.null and command.owner_id == combat.revoked_owner_id then
            finish(command.id, "cancelled", {stopped = false}, "Automatic stop belongs to a revoked owner")
            return
        end
        combat:cancel("Stopped by agent", "cancelled", false)
        if rl_policy.stop then pcall(rl_policy.stop, "stopped_by_agent") end
        if combat_rl.stop then pcall(combat_rl.stop, "stopped_by_agent") end
        combat_rl.ambush_armed = false
        emergency_light = nil
        finish(command.id, "succeeded", {stopped = true})
        return
    end
    if active or pending_join then error("Another command is active") end
    if command.verb ~= "join" and command.verb ~= "select_character" and not combat:allows(command.owner_id) then
        finish(command.id, "cancelled", nil, "Gameplay command requires the current unrevoked local owner")
        return
    end
    if emergency_light then error("Emergency light restoration is still in progress") end
    if command.verb == "join" then
-- [[MCP_BRIDGE_BEGIN]]
        if lifecycle() ~= "frontend" then error("Join requires the authenticated frontend") end
        if args.host ~= "127.0.0.1" and args.host ~= "localhost" then error("This development mod only joins localhost") end
        if type(args.port) ~= "number" or args.port < 1 or args.port > 65535 then error("Invalid game server port") end
        pending_join = {id = command.id, host = args.host, port = args.port, password = args.password or ""}
        finish(command.id, "succeeded", {connection_started = true, completion_requires_lifecycle = "character_select or in_game"})
-- [[MCP_BRIDGE_END]]
    elseif command.verb == "select_character" then
        if lifecycle() ~= "character_select" then error("Character selection is not open") end
        if args.character ~= "wilson" then error("The first milestone supports Wilson") end
        if not G.IsCharacterOwned("wilson") then error("Wilson is not available for this account") end
        active = {id = command.id, verb = command.verb, character = "wilson", deadline = now() + 30}
        screen().cb("wilson", "wilson_none", "", "", "", "")
    elseif command.verb == "follow_cave_edge" then
        active = cave_edge.start(command)
    elseif command.verb == "move_to" then
        local player = require_player()
        if type(args.x) ~= "number" or type(args.z) ~= "number" or args.x ~= args.x or args.z ~= args.z
            or math.abs(args.x) > 10000 or math.abs(args.z) > 10000 then error("Invalid destination coordinates") end
        local px, _, pz = player.Transform:GetWorldPosition()
        if (args.x - px)^2 + (args.z - pz)^2 > 64^2 then error("Destination is more than 64 world units away; use shorter waypoints") end
        if visible_web(player, args.x, args.z) then error("Destination is webbed ground; choose a clear side") end
        if not route_landing(player, args.x, args.z) then error("Choose a revealed, passable land destination clear of visible webs") end
        if args.avoid_webs then require_web_free_leg(player, args.x, args.z) end
        local action = G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(args.x, 0, args.z))
        perform(action, nil, args.x, args.z)
        active = {id = command.id, owner_id = command.owner_id, verb = command.verb, x = args.x, z = args.z,
            walk_x = px, walk_z = pz, on_web = visible_web(player, px, pz), started_at = now(),
            next_waypoint = command.next_waypoint,
            avoid_webs = args.avoid_webs, native_detour = args.native_route or not resource_approach(player, args.x, args.z).reachable,
            deadline = now() + 90}
    elseif command.verb == "beard_transfer" then
        active = beard.start(command)
    elseif command.verb == "wormhole_travel" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not visible(target) or target.prefab ~= "wormhole" then error("Choose a visible wormhole") end
        local action, right = action_for(target, "JUMPIN")
        if not action then error("Native jump into this wormhole is unavailable") end
        local x, _, z = target.Transform:GetWorldPosition()
        require_resource_approach(player, x, z, target)
        local px, _, pz = player.Transform:GetWorldPosition()
        perform(action, target, x, z, right)
        active = {id = command.id, owner_id = command.owner_id, verb = command.verb, target_id = target.GUID, x = x, z = z,
            last_x = px, last_z = pz, deadline = now() + 18}
    elseif command.verb == "cave_travel" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        local world = world_state()
        local destination = target and cave_destinations[target.prefab]
        if not destination or not visible(target) or not world or destination == world.shard then
            error("Cave travel requires a visible open entrance or cave stairs on the current shard")
        end
        local action = action_for(target, "MIGRATE")
        if not action then error("The native migration action is unavailable at this cave passage") end
        local x, _, z = target.Transform:GetWorldPosition()
        require_resource_approach(player, x, z, target)
        perform(action, target, x, z)
        finish(command.id, "succeeded", {travel_started = true, target_id = tostring(target.GUID),
            from_shard = world.shard, to_shard = destination})
        last_error = nil
        return true
    elseif command.verb == "open_tumbleweed" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not visible(target) or target.prefab ~= "tumbleweed" then error("Choose a currently visible tumbleweed") end
        local pick = action_for(target)
        if not pick or pick.action ~= G.ACTIONS.PICK then error("The tumbleweed has no native pick action") end
        local x, _, z = target.Transform:GetWorldPosition()
        require_resource_approach(player, x, z, target)
        local px, _, pz = player.Transform:GetWorldPosition()
        local job = {id=command.id, owner_id=command.owner_id, verb=command.verb, target_id=target.GUID, x=x, z=z,
            before=tumbleweed_drops(px, pz, 35), deadline=now()+12}
        perform(pick, target, x, z)
        active = job
    elseif command.verb == "harvest" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() or not products[target.prefab] then error("Harvest target is no longer present") end
        local x, _, z = target.Transform:GetWorldPosition()
        if not visible(target) then
            error("Harvest target is outside the observed area")
        end
        local action = action_for(target)
        if not action then error("Target cannot currently be harvested or picked up") end
        require_resource_approach(player, x, z, target, false, action.action == G.ACTIONS.PICKUP)
        local product = products[target.prefab]
        local before = inventory().counts[product] or 0
        local job = {id = command.id, owner_id = command.owner_id, verb = command.verb, target_id = target.GUID, x = x, z = z,
            product = product, before = before, deadline = now() + 30}
        if mushroom_caps[target.prefab] or bulb_plants[target.prefab] then job.renewable = true end
        if portable_lights[product] then
            for _, light in ipairs(stationary_lights()) do
                if light.target_id == tostring(target.GUID) then job.recover_light = true; break end
            end
        end
        if target.prefab == "berrybush_juicy" then
            job.ground_drop = true
            job.loot_before = visible_loot(x, z, {product})
            job.health_before = G.ThePlayer.replica.health and G.ThePlayer.replica.health:GetCurrent()
        end
        perform(action, target, x, z)
        active = job
    elseif command.verb == "equip" or command.verb == "unequip" or command.verb == "eat" then
        local player = require_player()
        if command.verb == "eat" and player:HasTag("spawnprotection") then error("Wait for arrival protection to end before eating") end
        local item, record = owned_item(args.item_id)
        if command.verb == "equip" and record.equipped then
            finish(command.id, "succeeded", {item_id = args.item_id, prefab = item.prefab, equipped = record.equipped})
        elseif command.verb == "unequip" and not record.equipped then
            if record.location ~= "inventory" and record.location ~= "backpack" then error("Item must be equipped or safely stored before unequipping") end
            finish(command.id, "succeeded", {item_id = args.item_id, prefab = item.prefab, unequipped = true, retained = true})
        else
            local detach = command.verb == "unequip" and armor.attached(item) and record.equipped == G.EQUIPSLOTS.HEAD
            if command.verb == "unequip" and not detach and inventory().full then error("Make room in inventory before unequipping; the item must not drop") end
            local hunger, health, sanity = player.replica.hunger, player.replica.health, player.replica.sanity
            local needs_sanity = (item.prefab == "green_cap_cooked" or item.prefab == "blue_cap_cooked")
                and sanity and sanity:GetPercent() < 1
            if command.verb == "eat" and hunger and health and hunger:GetPercent() >= 1 and health:GetPercent() >= 1 and not needs_sanity then
                error("Hunger and health are full; eating would waste food")
            end
            local job = {id = command.id, verb = command.verb, item_id = args.item_id, product = item.prefab,
                before = inventory().counts[item.prefab] or 0, hunger_before = hunger and hunger:GetCurrent() or 0,
                health_before = health and health:GetCurrent() or 0,
                sanity_before = player.replica.sanity and player.replica.sanity:GetCurrent() or 0, deadline = now() + 10}
            if detach then
                local inv = player.replica.inventory
                if inventory_busy(player) or inv:GetActiveItem() then error("Finish the current inventory action first") end
                inv:DropItemFromInvTile(item, false)
                job.detach = true
            else
                if command.verb == "equip" and item.prefab == "armorwood" then armor.remember_backpack(player) end
                native_item_action(item, command.verb == "equip" and "EQUIP" or command.verb == "unequip" and "UNEQUIP" or "EAT")
            end
            active = job
        end
    elseif command.verb == "play_pan_flute" then
        local player = require_player()
        local item, record = owned_item(args.item_id)
        if item.prefab ~= "panflute" or not record.percent or record.percent <= 0 then error("Choose a carried Pan Flute with a verified charge") end
        if record.percent <= 0.1 and args.use_last_charge ~= true then error("The last Pan Flute charge is reserved") end
        local x, _, z = player.Transform:GetWorldPosition()
        local radius = G.TUNING.PANFLUTE_SLEEPRANGE
        local waking_targets = {}
        for _, mob in ipairs(G.TheSim:FindEntities(x, 0, z, radius, {"sleeper"})) do
            if (mob.prefab == "bishop" or mob.prefab == "bishop_nightmare" or mob.prefab == "monkey" and not mob:HasTag("nightmare"))
                and visible(mob, radius) and not mob:HasTag("isdead") and not pan_flute_sleeping(mob) then
                waking_targets[#waking_targets + 1] = mob.GUID
            end
        end
        if #waking_targets == 0 then error("No awake bishop or ordinary Splumonkey is visible within flute range") end
        native_item_action(item, "PLAY")
        active = {id = command.id, verb = command.verb, item_id = record.item_id, before = record.percent,
            waking_targets = waking_targets, deadline = now() + 7}
    elseif command.verb == "refuel_lantern" then
        local player = require_player()
        local lamp, item = owned_item(args.item_id)
        local bulb = owned_item(args.fuel_id)
        if lamp.prefab ~= "lantern" or bulb.prefab ~= "lightbulb" or not item.percent or item.percent >= 1 then
            error("Choose a carried lantern below full fuel and a carried light bulb")
        end
        local job = {id = command.id, verb = command.verb, item_id = item.item_id, before = inventory().counts.lightbulb,
            fuel_before = item.percent, deadline = now() + 8}
        local requested, reason = request_lantern_refuel(player, lamp, bulb)
        if not requested then error(reason) end
        active = job
    elseif command.verb == "cook_meatballs" then
        active = cook_meatballs(command)
    elseif command.verb == "cook_meat" or command.verb == "cook_green_cap" or command.verb == "cook_blue_cap" then
        local player, controller = require_player()
        local cap, record = owned_item(args.item_id)
        local raw = command.verb == "cook_meat" and "meat" or command.verb == "cook_green_cap" and "green_cap" or "blue_cap"
        if cap.prefab ~= raw or (record.location ~= "inventory" and record.location ~= "backpack") then
            error("Choose a matching raw ingredient carried in inventory or backpack")
        end
        local fire = G.Ents[tonumber(args.target_id)]
        if not visible(fire, 4) or (fire.prefab ~= "campfire" and fire.prefab ~= "firepit") then
            error("Stand by the observed campfire or fire pit before cooking")
        end
        local x, _, z = player.Transform:GetWorldPosition()
        for _, mob in ipairs(G.TheSim:FindEntities(x, 0, z, 12)) do
            if is_sanity_shadow(mob.prefab) and visible(mob, 12) and not mob:HasTag("isdead") then
                local replica = mob.replica and mob.replica.combat
                if mob:HostileToPlayerTest(player) or replica and replica.GetTarget and replica:GetTarget() == player then
                    error("Move away from the hostile nightmare creature before cooking")
                end
            end
        end
        if inventory_busy(player) or controller:IsBusy() or player.replica.inventory:GetActiveItem() then
            error("Wait for idle hands before cooking")
        end
        local counts, cooked = inventory().counts, raw == "meat" and "cookedmeat" or raw .. "_cooked"
        for _, action in ipairs(player.components.playeractionpicker:GetUseItemActions(fire, cap, false)) do
            if action.action == G.ACTIONS.COOK then
                if controller.ismastersim then controller:DoAction(action)
                else controller:RemoteControllerUseItemOnSceneFromInvTile(action, cap) end
                active = {id = command.id, verb = command.verb, owner_id = command.owner_id, target_id = fire.GUID,
                    raw = raw, cooked = cooked, raw_before = counts[raw] or 0, cooked_before = counts[cooked] or 0, deadline = now() + 8}
                return
            end
        end
        error("The fire has no native Cook action for this ingredient")
    elseif command.verb == "feed_beefalo" then
        local player, controller = require_player()
        local grass, record = owned_item(args.item_id)
        if grass.prefab ~= "cutgrass" or (record.location ~= "inventory" and record.location ~= "backpack") then
            error("Choose carried cut grass for the Beefalo")
        end
        local target = G.Ents[tonumber(args.target_id)]
        if not visible(target, 5) or target.prefab ~= "beefalo" or target:HasTag("isdead") then
            error("Stand near the observed living Beefalo before offering grass")
        end
        local replica = target.replica and target.replica.combat
        if replica and replica.GetTarget and replica:GetTarget() == player then
            error("Move away from the attacking Beefalo before offering grass")
        end
        if inventory_busy(player) or controller:IsBusy() or player.replica.inventory:GetActiveItem() then
            error("Wait for idle hands before offering grass")
        end
        local x, _, z = target.Transform:GetWorldPosition()
        require_resource_approach(player, x, z, target)
        local counts = inventory().counts
        local picker = player.components.playeractionpicker
        for _, right_click in ipairs({false, true}) do
            for _, action in ipairs(picker:GetUseItemActions(target, grass, right_click)) do
                if action.action == G.ACTIONS.GIVE or action.action == G.ACTIONS.FEED then
                    if controller.ismastersim then controller:DoAction(action)
                    else controller:RemoteControllerUseItemOnSceneFromInvTile(action, grass) end
                    active = {id = command.id, verb = command.verb, owner_id = command.owner_id,
                        target_id = target.GUID, before = counts.cutgrass, deadline = now() + 8}
                    return
                end
            end
        end
        error("The Beefalo has no native feeding action for this grass")
    elseif command.verb == "drop_light" or command.verb == "drop_item" then
        local player = require_player()
        local item, record = owned_item(args.item_id)
        if command.verb == "drop_light" then
            if not portable_lights[item.prefab] or record.location == "active" then error("Choose a carried torch or lantern to drop") end
            if item.prefab == "lantern" and (record.percent or 0) <= 0 then error("The lantern must have fuel to make a work light") end
        elseif record.location ~= "inventory" and record.location ~= "backpack" then
            error("Choose an item or stack in the inventory or backpack to set down")
        end
        local inv = player.replica.inventory
        if inventory_busy(player) or player.components.playercontroller:IsBusy() or inv:GetActiveItem() then error("Wait for idle hands before dropping an item") end
        local split = command.verb == "drop_item" and record.count > 1 and (item.prefab == "flint" or item.prefab == "rocks")
        local job = {id = command.id, verb = command.verb, target_id = item.GUID, product = item.prefab,
            before = inventory().counts[item.prefab], drop_count = split and 1 or record.count, deadline = now() + 10}
        if split then
            job.ground_before,job.stack_before={},record.count
            local x,_,z=player.Transform:GetWorldPosition()
            for _,ent in ipairs(G.TheSim:FindEntities(x,0,z,6)) do
                if ent.prefab==item.prefab and visible(ent,6) then job.ground_before[ent.GUID]=true end
            end
            job.x,job.z=x,z
        end
        inv:DropItemFromInvTile(item, split)
        active = job
    elseif command.verb == "toss_torch" then
        local player = require_player()
        local torch = toss_held_torch(player, args.x, args.z)
        active = {id = command.id, verb = command.verb, target_id = torch.GUID, deadline = now() + 10}
    elseif command.verb == "ignite" then
        local player = require_player()
        local health = player.replica.health
        if not health or health:GetCurrent() <= 35 then error("Ignition requires more than 35 health") end
        if last_ack and now() - last_ack > 5 then error("Ignition requires a recently acknowledged bridge connection") end
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() or not isolated_tree(target) then
            error("Ignition requires a currently visible twelve-unit isolation survey, a safe approach, and a fueled torch at night")
        end
        local action, right = action_for(target, "LIGHT")
        if not action then error("Native LIGHT action unavailable; equip a torch") end
        local x, _, z = target.Transform:GetWorldPosition()
        local px, _, pz = G.ThePlayer.Transform:GetWorldPosition()
        perform(action, target, x, z, right)
        active = {id = command.id, verb = command.verb, target_id = target.GUID, return_x = px, return_z = pz,
            health_before = health:GetCurrent(), deadline = now() + 15}
    elseif command.verb == "craft" or command.verb == "precraft" then
        local player, controller = require_player()
        if controller:IsBusy() then error("Player is busy; wait before crafting") end
        local precraft = command.verb == "precraft"
        if precraft and (args.x ~= nil or args.z ~= nil) then error("Precraft takes no placement point") end
        if args.temporary ~= nil and (args.temporary ~= true or args.recipe ~= "researchlab" or precraft) then
            error("Only placement of a science machine can designate a temporary station")
        end
        local builder = player.replica.builder
        local available = recipes(args.recipe, precraft)[args.recipe]
        if not builder or not available then error("Recipe is unavailable to this survivor in the native crafting library") end
        if precraft and not available.structure then error("Precraft requires a placeable structure") end
        local world = world_state()
        if not portable_lights[args.recipe] and args.recipe ~= "campfire" and needs_work_light(world) then
            local px, _, pz = player.Transform:GetWorldPosition()
            if not stationary_light_at(px, pz) then error("Night crafting requires observed stationary light") end
        end
        if builder:IsBusy() then error("Inventory is busy; wait before crafting") end
        if not available.can_build then error("Recipe needs ingredients or an accessible prototyper; inspect recipes") end
        local recipe = G.AllRecipes[args.recipe]
        local job = {id = command.id, verb = command.verb, recipe = recipe, product = recipe.product,
            structure = available.structure, before = inventory().counts[recipe.product] or 0, deadline = now() + 30}
        if precraft then
            if not builder:IsBuildBuffered(recipe.name) then builder:BufferBuild(recipe.name) end
        elseif available.structure then
            job.temporary = args.temporary
            local point = args.x == nil and args.z == nil and available.placement or {x = args.x, z = args.z}
            if not point or type(point.x) ~= "number" or type(point.z) ~= "number"
                or point.x ~= point.x or point.z ~= point.z then error("No valid nearby placement; provide clear x,z coordinates") end
            local px, _, pz = player.Transform:GetWorldPosition()
            if (point.x - px)^2 + (point.z - pz)^2 > 12^2 then error("Build point must be within 12 world units") end
            if not builder:CanBuildAtPoint(G.Vector3(point.x, 0, point.z), recipe, 0) then error("Build location is obstructed") end
            job.x, job.z, job.next_attempt, job.structures_before = point.x, point.z, now() + 0.5, {}
            for _, entity in ipairs(G.TheSim:FindEntities(point.x, 0, point.z, 2)) do
                if entity:IsValid() and entity.prefab == job.product then job.structures_before[tostring(entity.GUID)] = true end
            end
            if not builder:IsBuildBuffered(recipe.name) then builder:BufferBuild(recipe.name) end
        else
            if args.x ~= nil or args.z ~= nil then error("Inventory recipes do not take a build position") end
            do
                local px, _, pz = player.Transform:GetWorldPosition()
                job.x, job.z = px, pz
                job.ground_before = {}
                for _, entity in ipairs(G.TheSim:FindEntities(job.x, 0, job.z, 35)) do
                    if visible(entity) and entity.prefab == job.product then job.ground_before[tostring(entity.GUID)] = true end
                end
                for _, item in ipairs(inventory().items) do
                    if item.prefab == job.product then job.ground_before[item.item_id] = true end
                end
            end
            builder:MakeRecipeFromMenu(recipe)
        end
        active = job
    elseif command.verb == "work" or command.verb == "attack" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() then error("Target is no longer present") end
        if not visible(target) and not (command.verb == "attack" and target.prefab == "minotaur" and player:GetDistanceSqToInst(target) <= 35^2) then error("Target is outside the observed area") end
        local kind, _, yields = work_kind(target)
        if args.pack_station ~= nil then
            if command.verb ~= "work" or args.pack_station ~= true or not packable_station(target) then
                error("Packing requires the currently witnessed temporary science machine placed by this survivor")
            end
            local hammer = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            if not hammer or hammer.prefab ~= "hammer" then error("Equip a hammer before packing the science machine") end
            kind, yields = "HAMMER", {"goldnugget", "log", "rocks"}
        end
        local health = player.replica.health
        if command.verb == "attack" and args.backend == "legacy" then
            error("Legacy combat.lua has been retired; use combat_backend='lua' (default) or 'rl'")
        end
        if command.verb == "attack" and target.prefab == "minotaur" then
-- [[MCP_BRIDGE_BEGIN]]
            error("Ancient Guardian (minotaur) uses specialist dst_rl_policy (port 8767), not dst_attack")
-- [[MCP_BRIDGE_END]]
            error("Supported miniboss uses the dedicated Boss Specialist")
        end
        local req_neural = (args.backend == "rl" or args.backend == "lua")
            and args.backend
            or (combat_rl.backend == "rl" and "rl" or "lua")
        local use_combat_rl = command.verb == "attack" and target.prefab ~= "butterfly"
        if command.verb == "attack" then
            if target:HasTag("player") or target:HasTag("noattack") then
                error("The target is unavailable for this expedition")
            end
            local allowed_species = combat_species[target.prefab]
                or (use_combat_rl and combat_rl_species[target.prefab] and (target.prefab ~= "monkey" or target:HasTag("nightmare")))
            if not allowed_species and catalog.disposition(target.prefab, target.GUID, target:HasTag("epic")) ~= "hostile" then
                error("Mark this observed creature hostile before generic combat")
            end
            if is_sanity_shadow(target.prefab) and not target:HostileToPlayerTest(player)
                and not (target.replica.combat and target.replica.combat:GetTarget() == player) then
                error("The observed sanity shadow is harmless to this survivor")
            end
            if target:HasTag("isdead") then error("Target is already dead") end
            if not health or health:GetCurrent() <= 0 then error("Combat requires a living survivor") end
            local hands = inventory().equipped.hands
            if not use_combat_rl and (not hands or not weapons[hands.prefab]) then
                error("Equip an axe, pickaxe, spear, hammer, or hambat before combat")
            end
            kind, yields = "ATTACK", {}
        elseif mushroom_caps[target.prefab] and args.action ~= "DIG" then
            error("Digging destroys the mushroom patch; request DIG explicitly")
        elseif not kind then error("Target has no supported work action")
        elseif args.action and args.action ~= kind then error("Observed work action changed; inspect the target again") end
        local x, _, z = target.Transform:GetWorldPosition()
        if command.verb == "work" then require_resource_approach(player, x, z, target, args.pack_station) end
        local job = {id = command.id, verb = command.verb, backend = use_combat_rl and req_neural or nil, target_id = target.GUID, prefab = target.prefab,
            kind = kind, products = yields, pack_station = args.pack_station, x = x, z = z, loot_before = visible_loot(x, z, yields),
            health_before = health and health:GetCurrent(), next_attempt = now(),
            deadline = now() + (command.verb == "attack" and (target.prefab == "minotaur" and 960 or 180) or 40)}
        if command.verb == "work" then
            job.owner_id = command.owner_id
            local tool = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            job.tool_id = tool and tool.GUID
            local world = world_state()
            local px, _, pz = player.Transform:GetWorldPosition()
            if needs_work_light(world) then
                if not lit_segment(px, pz, x, z) then
                    error("Night work requires stationary light covering both survivor and work target")
                end
            end
        end
        local unsafe = repeat_safety(job)
        if unsafe then error(unsafe) end
        local action, right
        if not use_combat_rl then
            action, right = action_for(target, kind)
            if not action then error("Native " .. kind .. " action unavailable; equip the required tool") end
        end
        active = job
        if command.verb == "attack" and target.prefab == "butterfly" then
            job.deadline = now() + 5
            hunt_butterfly(job, target, action)
        elseif command.verb == "attack" then
            if combat_rl.start_for_job then
                combat_rl.start_for_job(job, target, args)
            else
                error("combat_rl runtime is not initialized")
            end
        else
            -- HAMMER's native repeat checks SECONDARY, including when a mod's
            -- picker exposes the action in its primary list.
            perform(action, target, x, z, kind == "HAMMER" or right, true)
        end
    elseif command.verb == "loot_container" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() then error("Container is no longer present") end
        if not visible(target) then error("Container is outside the observed area") end
        if not (target.replica and target.replica.container) then error("Target has no container") end
        local action = action_for(target, "RUMMAGE")
        if not action and not target.replica.container:IsOpenedBy(player) then error("Native RUMMAGE action unavailable on container") end
        local job = {id = command.id, verb = "loot_container", target_id = target.GUID, prefab = target.prefab,
            looted = {}, next_open = 0, next_move = 0, deadline = now() + 30}
        active = job
        if not target.replica.container:IsOpenedBy(player) then
            local tx, _, tz = target.Transform:GetWorldPosition()
            perform(action, target, tx, tz)
            job.next_open = now() + 1.5
        end
    else
        error("Unsupported command: " .. tostring(command.verb))
    end
    last_error = nil
end

do
    local function r2(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return nil end
        return math.floor(v * 100 + 0.5) / 100
    end
    local player_anims = {"run_loop", "run_pre", "run_pst", "idle_loop", "atk", "atk_pre", "hit", "quick_eat", "eat", "pickup", "build_pre", "build_loop", "build_pst", "death", "ghost_idle"}
    local ag_anims = {"idle", "walk_loop", "taunt", "atk_pre", "paw_loop", "atk", "bite", "gore", "hit", "stun_pre", "stun_jump_pre", "stun_loop", "stun_hit", "stun_pst", "jump_atk_pre", "jump_atk_loop", "jump_atk_pst", "death"}
    local mob_anims = {"atk_walk_pre", "atk_pre", "atk", "atk_loop", "atk_pst", "warrior_atk", "breach_pre", "breach_loop", "breach_pst", "disappear", "appear", "walk_loop", "idle_loop"}
    local pillar_anims = {"fall1", "fall2", "fall3", "fall4", "break_big", "break_small", "idle1", "idle2", "idle3", "idle4"}
    local shadow_prefabs = {crawlinghorror = true, crawlingnightmare = true, terrorbeak = true, nightmarebeak = true,
        ruinsnightmare = true, ruinsnightmare_horn_attack = true, spider_dropper = true, spider_warrior = true, spider = true}
    local tentacle_prefabs = {bigshadowtentacle = true, shadowtentacle = true, minotaur_blood_big = true}
    local loot_prefabs = {minotaurchest = true, minotaurhorn = true, atrium_key = true, thulecite = true, thulecite_pieces = true,
        armorruins = true, ruinshat = true, ruins_bat = true, orangestaff = true, yellowstaff = true, orangeamulet = true, yellowamulet = true,
        redgem = true, bluegem = true, purplegem = true, yellowgem = true, orangegem = true, greengem = true,
        support_pillar_scaffold_blueprint = true, chesspiece_minotaur_sketch = true}
    local function detect_anim(ent, list)
        local anim = ent and ent.AnimState
        if not anim or not anim.IsCurrentAnimation then return nil, nil end
        for _, name in ipairs(list) do
            if anim:IsCurrentAnimation(name) then
                return name, anim.GetCurrentAnimationFrame and anim:GetCurrentAnimationFrame() or nil
            end
        end
        return nil, anim.GetCurrentAnimationFrame and anim:GetCurrentAnimationFrame() or nil
    end
    local function refresh_maps()
        demo_rec.rpc_names = {}
        if type(G.RPC) == "table" then
            for k, v in pairs(G.RPC) do if type(v) == "number" then demo_rec.rpc_names[v] = k end end
        end
        demo_rec.action_names = {}
        if type(G.ACTIONS) == "table" then
            for k, v in pairs(G.ACTIONS) do
                if type(v) == "table" and type(v.code) == "number" then demo_rec.action_names[v.code] = k end
            end
        end
        demo_rec.recipe_names = {}
        if type(G.AllRecipes) == "table" then
            for k, v in pairs(G.AllRecipes) do
                if type(v) == "table" and type(v.rpc_id) == "number" then demo_rec.recipe_names[v.rpc_id] = k end
            end
        end
    end
    local function clean_arg(v)
        local tv = type(v)
        if tv == "number" then return r2(v)
        elseif tv == "boolean" or tv == "string" then return v
        elseif tv == "table" then
            if v.GUID ~= nil then
                return {id = tostring(v.GUID), prefab = type(v.prefab) == "string" and v.prefab or nil}
            elseif type(v.x) == "number" and type(v.z) == "number" then
                return {x = r2(v.x), z = r2(v.z)}
            end
        end
        return nil
    end
    local function on_rpc(code, a1, a2, a3, a4, a5, a6)
        if not demo_rec.active and not rl_policy.active and not combat_rl.active then return end
        local name = (demo_rec.rpc_names and demo_rec.rpc_names[code]) or tostring(code)
        if name == "SetMovementPredictionEnabled" or name == "DoWidgetButtonAction" then return end
        local ev = {t = G.walltime(), sim_t = r2(now()), rpc = name}
        if name == "DirectWalking" or name == "DragWalking" or name == "PredictWalking" or name == "PredictOverrideLocomote" then
            ev.x, ev.z = r2(a1), r2(a2)
        elseif name == "LeftClick" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            ev.x, ev.z = r2(a2), r2(a3)
            local tgt = clean_arg(a4)
            if tgt then ev.target = tgt end
            if a5 ~= nil then ev.released = a5 == true end
        elseif name == "RightClick" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            ev.x, ev.z = r2(a2), r2(a3)
            local tgt = clean_arg(a4)
            if tgt then ev.target = tgt end
            if type(a5) == "number" then ev.rot = r2(a5) end
            if a6 ~= nil then ev.released = a6 == true end
        elseif name == "AttackButton" then
            if type(a1) == "boolean" then ev.released = a1 else
                local tgt = clean_arg(a1)
                if tgt then ev.target = tgt end
            end
            if a2 ~= nil then ev.force = a2 == true end
            if a3 ~= nil then ev.noforce = a3 == true end
            if a4 ~= nil then ev.leftmouse = a4 == true end
            if a5 ~= nil then ev.released = a5 == true end
        elseif name == "ControllerAttackButton" then
            if type(a1) == "boolean" then ev.released = a1 else
                local tgt = clean_arg(a1)
                if tgt then ev.target = tgt end
            end
            if a2 ~= nil then ev.released = a2 == true end
            if a3 ~= nil then ev.noforce = a3 == true end
        elseif name == "ActionButton" or name == "ControllerActionButton" then
            ev.action = (demo_rec.action_names and demo_rec.action_names[a1]) or a1
            local tgt = clean_arg(a2)
            if tgt then ev.target = tgt end
            if a3 ~= nil then ev.released = a3 == true end
            if a4 ~= nil then ev.noforce = a4 == true end
        elseif name == "MakeRecipeFromMenu" or name == "MakeRecipeAtPoint" or name == "BufferBuild" then
            ev.recipe = (type(a1) == "number" and demo_rec.recipe_names and demo_rec.recipe_names[a1]) or tostring(a1)
            if type(a2) == "number" then ev.x = r2(a2) end
            if type(a3) == "number" then ev.z = r2(a3) end
        elseif name == "UseItemFromInvTile" then
            ev.action = (type(a1) == "number" and demo_rec.action_names and demo_rec.action_names[a1]) or a1
            local it = clean_arg(a2)
            if it then ev.item = it end
        elseif name == "DropItemFromInvTile" then
            local it = clean_arg(a1)
            if it then ev.item = it end
            if a2 ~= nil then ev.single = a2 == true end
        elseif name == "EquipActionItem" then
            local it = clean_arg(a1)
            if it then ev.item = it end
        else
            local raw_args = {a1, a2, a3, a4, a5, a6}
            local cleaned, max_i = {}, 0
            for i = 1, 6 do
                local ca = clean_arg(raw_args[i])
                if ca ~= nil then cleaned[i] = ca; max_i = i end
            end
            if max_i > 0 then
                local out = {}
                for i = 1, max_i do out[i] = cleaned[i] ~= nil and cleaned[i] or json.null end
                ev.args = out
            end
            if (name == "ControllerUseItemOnSelfFromInvTile"
                or name == "ControllerUseItemOnSceneFromInvTile" or name == "ControllerUseItemOnItemFromInvTile")
                and type(a1) == "number" and demo_rec.action_names and demo_rec.action_names[a1] then
                ev.action = demo_rec.action_names[a1]
            end
        end
        if MCP_BRIDGE_INCLUDED and demo_rec.active and #demo_rec.rpcs < 64 then demo_rec.rpcs[#demo_rec.rpcs + 1] = ev end
        if rl_policy.active and #rl_policy.rpcs < 64 then rl_policy.rpcs[#rl_policy.rpcs + 1] = ev end
        if combat_rl.active and #combat_rl.rpcs < 64 then combat_rl.rpcs[#combat_rl.rpcs + 1] = ev end
    end
    local function install_rpc_hook()
        if demo_rec.wrapped_fn and G.SendRPCToServer == demo_rec.wrapped_fn then return end
        local orig = G.SendRPCToServer
        if type(orig) ~= "function" then return end
        refresh_maps()
        local function wrapped(code, ...)
            if (MCP_BRIDGE_INCLUDED and demo_rec.active) or rl_policy.active or combat_rl.active then pcall(on_rpc, code, ...) end
            return orig(code, ...)
        end
        demo_rec.wrapped_fn = wrapped
        G.SendRPCToServer = wrapped
    end
    function demo_rec.flush(force)
-- [[MCP_BRIDGE_BEGIN]]
        if #demo_rec.buffer == 0 then return end
        if not demo_rec.run_id then return end
        if demo_rec.flushing and not force and demo_rec.flushed_at and now() - demo_rec.flushed_at < 5 then return end
        local frames = demo_rec.buffer
        demo_rec.buffer = {}
        local ok, payload = pcall(json.encode_compliant, {
            run_id = demo_rec.run_id,
            source = demo_rec.source or "human",
            session = session,
            frames = frames,
        })
        if not ok or not payload then return end
        demo_rec.flushing = true
        demo_rec.flushed_at = now()
        G.TheSim:QueryServer(demo_endpoint, function()
            demo_rec.flushing = false
        end, "POST", payload)
-- [[MCP_BRIDGE_END]]
    end
    local function is_closer_ent(d2, ent, best_d2, best_ent)
        if best_ent == nil then return true end
        if math.abs(d2 - best_d2) > 1e-6 then return d2 < best_d2 end
        return (tonumber(ent.GUID) or 0) < (tonumber(best_ent.GUID) or 0)
    end
    local function read_light_radius(l)
        if not l then return 0 end
        if l.IsEnabled and not l:IsEnabled() then return 0 end
        if l.GetRadius then return l:GetRadius() or 0 end
        if l.GetCalculatedRadius then return l:GetCalculatedRadius() or 0 end
        return 0
    end
    local function lantern_light_radius(gl, ents)
        if not gl or not gl:IsValid() then return 0 end
        local best = read_light_radius(gl.Light)
        local list = ents
        if not list and gl.Transform then
            local gx, _, gz = gl.Transform:GetWorldPosition()
            list = G.TheSim:FindEntities(gx, 0, gz, 1.5)
        end
        for _, e in ipairs(list or {}) do
            if e and e:IsValid() and e.prefab == "lanternlight" and e.Light then
                local par = e.entity and e.entity.GetParent and e.entity:GetParent()
                if par == gl then
                    local r = read_light_radius(e.Light)
                    if r > best then best = r end
                end
            end
        end
        return best
    end
    local function compute_clr8(px, pz, solid_obs)
        local map = G.TheWorld and G.TheWorld.Map
        local can_map = map and map.IsPassableAtPoint
        local out = {}
        local pi4 = math.pi * 0.25
        for i = 0, 7 do
            local ang = i * pi4
            local ux, uz = math.cos(ang), math.sin(ang)
            local best = 20.0
            if can_map then
                for step = 1, 40 do
                    local d = step * 0.5
                    local passable = map:IsPassableAtPoint(px + ux * d, 0, pz + uz * d, false, true)
                    if not passable then
                        -- 2-step binary refinement inside [d - 0.5, d] -> 0.125u precision.
                        local lo, hi = d - 0.5, d
                        for _ = 1, 2 do
                            local mid = (lo + hi) * 0.5
                            if map:IsPassableAtPoint(px + ux * mid, 0, pz + uz * mid, false, true) then
                                lo = mid
                            else
                                hi = mid
                            end
                        end
                        best = lo
                        break
                    end
                end
            end
            for _, ob in ipairs(solid_obs) do
                local rx, rz, r = ob[1] - px, ob[2] - pz, ob[3]
                local proj = rx * ux + rz * uz
                -- Require proj > 0 so rays pointing AWAY from a brushed/hugged obstacle stay open!
                if proj > 0 and proj - r < best then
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
            out[i + 1] = math.floor((best / 20.0) * 1000 + 0.5) / 1000
        end
        return out
    end
    rl_policy.melee_rank = {
        pocketwatch_weapon = 15, sword_lunarplant = 14, nightsword = 13, glasscutter = 12,
        ruins_bat = 11, spear_wathgrithr_lightning_charged = 10, hambat = 9, tentaclespike = 8,
        trident = 7, spear_wathgrithr_lightning = 6, shieldofterror = 6, spear_wathgrithr = 5,
        batbat = 5, multitool_axe_pickaxe = 4, spear = 4, moonglassaxe = 3, whip = 3,
        goldenaxe = 2, axe = 2, goldenpickaxe = 1, pickaxe = 1,
    }
    rl_policy.head_armor = {
        ruinshat = 9, dreadstonehat = 9, slurtlehat = 8, wathgrithr_improvedhat = 7,
        footballhat = 6, wathgrithrhat = 6, beehat = 5, voidclothhat = 6, lunarplanthat = 6,
        eyemaskhat = 6, hivehat = 4, cookiecutterhat = 4, skeletonhat = 4,
    }
    rl_policy.body_armor = {
        armorskeleton = true, armormarble = true, armor_sanity = true, armorruins = true,
        armordreadstone = true, armorwood = true, armor_voidcloth = true, armor_lunarplant = true,
        armor_bramble = true, armordragonfly = true, armorgrass = true, armorsnurtleshell = true,
    }
    local function build_arena_frame(lc, rpcs, frame_seq)
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return nil end
        local px, _, pz = player.Transform:GetWorldPosition()
        local inv_ok, inv_data = pcall(inventory)
        inv_data = (inv_ok and type(inv_data) == "table") and inv_data or {}
        local counts = inv_data.counts or {}
        local hands = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.HANDS]
        local head = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.HEAD]
        local body = inv_data.equipped and inv_data.equipped[G.EQUIPSLOTS.BODY]
        local hambat_pct, melee_pct, lantern_pct, carried_lantern_id, hat_cnt, armor_cnt = nil, nil, nil, nil, 0, 0
        local has_melee = false
        if hands and rl_policy.melee_rank[hands.prefab] then
            has_melee = true
            local mp = hands.perish_percent or hands.percent or 1.0
            if not melee_pct or mp > melee_pct then melee_pct = mp end
        end
        if head and rl_policy.head_armor[head.prefab] then armor_cnt = armor_cnt + 1 end
        if body and rl_policy.body_armor[body.prefab] then armor_cnt = armor_cnt + 1 end
        for _, item in ipairs(inv_data.items or {}) do
            local ic = item.count or 1
            if item.prefab == "footballhat" then hat_cnt = hat_cnt + ic end
            if rl_policy.head_armor[item.prefab] or rl_policy.body_armor[item.prefab] then
                armor_cnt = armor_cnt + ic
            end
            if rl_policy.melee_rank[item.prefab] then
                has_melee = true
                local mp = item.perish_percent or item.percent or 1.0
                if not melee_pct or mp > melee_pct then melee_pct = mp end
            end
            if item.prefab == "hambat" then
                local hpct = item.perish_percent or item.percent
                if hpct and (not hambat_pct or hpct > hambat_pct) then hambat_pct = hpct end
            elseif item.prefab == "lantern" and (not lantern_pct or (item.percent or 0) > lantern_pct) then
                lantern_pct = item.percent
                carried_lantern_id = item.item_id
            end
        end
        local panim, pframe = detect_anim(player, player_anims)
        local ctrl = player.components and player.components.playercontroller
        local p_rec = {
            x = r2(px), z = r2(pz), rot = r2(player.Transform:GetRotation()),
            hp = player.replica.health and r2(player.replica.health:GetCurrent()) or nil,
            hun = player.replica.hunger and r2(player.replica.hunger:GetCurrent()) or nil,
            san = player.replica.sanity and r2(player.replica.sanity:GetCurrent()) or nil,
            mv = player:HasTag("moving") == true,
            busy = ctrl and ctrl.IsBusy and ctrl:IsBusy() == true or false,
            atk = player:HasTag("attack") == true,
            lit = (not player.IsInLight) or player:IsInLight() == true,
            lval = player.LightWatcher and player.LightWatcher.GetLightValue and r2(player.LightWatcher:GetLightValue()) or nil,
            anim = panim, frame = pframe,
            hands = hands and hands.prefab or nil, hands_pct = hands and r2(hands.perish_percent or hands.percent) or nil,
            head = head and head.prefab or nil, head_pct = head and r2(head.percent) or nil,
            body = body and body.prefab or nil, body_pct = body and r2(body.percent) or nil,
            hats = hat_cnt, armor_cnt = armor_cnt,
            has_melee = has_melee, melee_pct = melee_pct and r2(melee_pct) or nil,
            hambat_pct = r2(hambat_pct), lantern_pct = r2(lantern_pct),
            has_lantern = (carried_lantern_id ~= nil) or (hands and hands.prefab == "lantern") == true,
            torch_cnt = counts.torch or 0, glow_cnt = (counts.wormlight or 0) + (counts.wormlight_lesser or 0),
            blue_cnt = (counts.blue_cap or 0) + (counts.perogies or 0), bulb_cnt = counts.lightbulb or 0,
            grass_cnt = counts.cutgrass or 0, rope_cnt = counts.rope or 0,
            twigs_cnt = counts.twigs or 0, skin_cnt = counts.pigskin or 0,
            phase = combat and combat.encounter and combat.encounter.phase or nil,
        }
        local ag_rec, pillars, shadows, tentacles, lights, loot, dropperwebs, solid_obs = nil, {}, {}, {}, {}, {}, {}, {}
        local combat_rep = player.replica and player.replica.combat
        local vis_lan_ent, vis_lan_r, vis_lan_d2 = nil, nil, math.huge
        local any_lan_ent, any_lan_r, any_lan_d2 = nil, nil, math.huge
        local nearby_ents = G.TheSim:FindEntities(px, 0, pz, 48)
        for _, ent in ipairs(nearby_ents) do
            if ent and ent:IsValid() and ent ~= player and not ent:HasTag("INLIMBO") and ent.Transform then
                local pr = ent.prefab
                if pr == "minotaur" then
                    local gx, _, gz = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, ag_anims)
                    ag_rec = {
                        id = tostring(ent.GUID), x = r2(gx), z = r2(gz), rot = r2(ent.Transform:GetRotation()),
                        anim = an, frame = af, p2 = ent:HasTag("shadow_aligned") == true,
                        atk = ent:HasTag("attack") == true, dead = ent:HasTag("isdead") == true,
                        burning = ent:HasTag("fire") == true,
                        can_see = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true),
                        dist = r2(math.sqrt((gx - px)^2 + (gz - pz)^2)),
                    }
                elseif pr == "pillar_ruins" or pr == "ruins_cavein_obstacle" then
                    local ex, ey, ez = ent.Transform:GetWorldPosition()
                    local an = detect_anim(ent, pillar_anims)
                    pillars[#pillars + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), y = r2(ey), z = r2(ez),
                        anim = an, barrier = ent:HasTag("charge_barrier") == true,
                    }
                    if (ex - px)^2 + (ez - pz)^2 <= 576 then
                        if pr == "pillar_ruins" then
                            local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(2.35) or 2.35
                            solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5}
                        elseif not (ey and ey > 0.3) and an ~= "break_big" and (not an or an:sub(1, 4) ~= "fall") then
                            local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(1.0) or 1.0
                            if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                        end
                    end
                elseif shadow_prefabs[pr] and not ent:HasTag("isdead") then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, mob_anims)
                    shadows[#shadows + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez), rot = r2(ent.Transform:GetRotation()),
                        anim = an, frame = af, atk = ent:HasTag("attack") == true,
                        can_hit = combat_rep and combat_rep.CanTarget and combat_rep:CanTarget(ent) == true or false,
                        can_see = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true),
                    }
                elseif tentacle_prefabs[pr] then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local an, af = detect_anim(ent, mob_anims)
                    tentacles[#tentacles + 1] = {
                        id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez),
                        anim = an, frame = af, atk = ent:HasTag("attack") == true,
                    }
                elseif pr == "lantern" or pr == "torch" or pr == "flower_cave" or pr == "flower_cave_double" or pr == "flower_cave_triple" then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    local lr
                    if pr == "lantern" then
                        local raw_lr = lantern_light_radius(ent, nearby_ents)
                        lr = r2(raw_lr)
                        local ld2 = (ex - px)^2 + (ez - pz)^2
                        local seen = not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true
                        if seen and is_closer_ent(ld2, ent, vis_lan_d2, vis_lan_ent) then
                            vis_lan_d2 = ld2
                            vis_lan_ent = ent
                            vis_lan_r = raw_lr
                        end
                        if is_closer_ent(ld2, ent, any_lan_d2, any_lan_ent) then
                            any_lan_d2 = ld2
                            any_lan_ent = ent
                            any_lan_r = raw_lr
                        end
                    else
                        lr = ent.Light and ent.Light.GetCalculatedRadius and r2(ent.Light:GetCalculatedRadius()) or nil
                    end
                    if pr == "lantern" or (pr == "torch" and (ent:HasTag("fire") or (lr and lr > 0.5))) or (lr and lr > 0.5) then
                        local rec = {id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez), r = lr}
                        if pr == "lantern" then rec.vis = (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true) end
                        if pr == "torch" then rec.landed = not ent:HasTag("FX") end
                        lights[#lights + 1] = rec
                    end
                elseif pr == "dropperweb" then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    dropperwebs[#dropperwebs + 1] = {id = tostring(ent.GUID), x = r2(ex), z = r2(ez)}
                elseif loot_prefabs[pr] then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    loot[#loot + 1] = {id = tostring(ent.GUID), prefab = pr, x = r2(ex), z = r2(ez)}
                elseif not ent:HasTag("player") and not ent:HasTag("FX") and not ent:HasTag("shadowcreature")
                    and not ent:HasTag("monster") and not ent:HasTag("character") and not ent:HasTag("inventoryitem")
                    and (ent:HasTag("wall") or ent:HasTag("blocker") or ent:HasTag("statue") or ent:HasTag("boulder")
                        or ent:HasTag("gravestone") or pr == "wall_ruins" or pr == "wall_ruins_2" or pr == "gravestone"
                        or pr == "sacred_chest" or (pr and (pr:sub(1, 13) == "ruins_statue_" or pr:sub(1, 13) == "ruins_rubble_" or pr:sub(1, 13) == "ancient_altar"))) then
                    local ex, _, ez = ent.Transform:GetWorldPosition()
                    if (ex - px)^2 + (ez - pz)^2 <= 576 then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(0) or 0
                        if rad <= 0.05 then
                            if ent:HasTag("wall") or pr == "wall_ruins" or pr == "wall_ruins_2" or pr == "gravestone" then
                                rad = 0.5
                            elseif ent:HasTag("statue") or ent:HasTag("boulder") or (pr and (pr:sub(1, 13) == "ruins_statue_" or pr:sub(1, 13) == "ruins_rubble_" or pr:sub(1, 13) == "ancient_altar")) then
                                rad = 0.75
                            end
                        end
                        if rad > 0.05 and rad <= 4.0 then
                            solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5}
                        end
                    end
                end
            end
        end
        local ground_lantern_r = vis_lan_ent ~= nil and vis_lan_r or any_lan_r
        local ground_lantern_id = vis_lan_ent ~= nil and tostring(vis_lan_ent.GUID) or (any_lan_ent ~= nil and tostring(any_lan_ent.GUID) or nil)
        -- Mirror obs.rs:165 when lantern is dropped on the ground: keep client-visible fuel estimate
        -- (derived from its visible light radius Lerp(3,5,pct) or last carried pct decayed at 1/468 s)
        -- and refresh immediately if visible radius jumps up (e.g. after ground refueling).
        if p_rec.lantern_pct ~= nil then
            demo_rec.last_lantern_id = carried_lantern_id
            demo_rec.last_lantern_pct = p_rec.lantern_pct
            demo_rec.last_lantern_t = now()
        elseif ground_lantern_r ~= nil then
            local est = nil
            if ground_lantern_r > 0.5 then
                local rad_est = math.max(0.01, math.min(1, (ground_lantern_r - 3) / 2))
                if demo_rec.last_lantern_id == ground_lantern_id and demo_rec.last_lantern_pct and demo_rec.last_lantern_t then
                    local decayed = math.max(0.01, demo_rec.last_lantern_pct - math.max(0, now() - demo_rec.last_lantern_t) / 468)
                    if rad_est > decayed + 0.05 or (rad_est >= 0.995 and decayed < 0.995) then
                        demo_rec.last_lantern_pct = rad_est
                        demo_rec.last_lantern_t = now()
                        est = rad_est
                    else
                        est = decayed
                    end
                else
                    demo_rec.last_lantern_id = ground_lantern_id
                    demo_rec.last_lantern_pct = rad_est
                    demo_rec.last_lantern_t = now()
                    est = rad_est
                end
            else
                est = 0
                demo_rec.last_lantern_id = ground_lantern_id
                demo_rec.last_lantern_pct = 0
                demo_rec.last_lantern_t = now()
            end
            p_rec.lantern_pct = r2(est)
        end
        if ground_lantern_id ~= nil then
            p_rec.lantern_id = ground_lantern_id
        end
        p_rec.clr8 = compute_clr8(px, pz, solid_obs)
        local world = G.TheWorld
        local day = world and world.state and world.state.cycles and r2(world.state.cycles + 1 + (world.state.time or 0)) or nil
        return {
            session = session, t = G.walltime(), sim_t = r2(now()), seq = frame_seq, lc = lc, day = day,
            p = p_rec, ag = ag_rec, pillars = pillars, shadows = shadows, tentacles = tentacles,
            lights = lights, loot = loot, dropperwebs = dropperwebs, rpcs = rpcs,
        }
    end
    local function capture_frame()
        if not demo_rec.active then return end
        local lc = lifecycle()
        if lc ~= "in_game" and lc ~= "ghost" then return end
        if lc == "in_game" and G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        if lc == "ghost" then
            if demo_rec.ghost_frames >= 2 then return end
            demo_rec.ghost_frames = demo_rec.ghost_frames + 1
        else
            demo_rec.ghost_frames = 0
        end
        local rpcs = demo_rec.rpcs
        demo_rec.rpcs = {}
        demo_rec.seq = demo_rec.seq + 1
        local frame
        if demo_rec.schema == "combat" and combat_rl.build_frame then
            if combat_rl.active and combat_rl.last_frame then
                local src = combat_rl.last_frame
                frame = {
                    schema_version = src.schema_version, session = src.session, combat_gen = src.combat_gen,
                    t = G.walltime(), sim_t = r2(now()), seq = demo_rec.seq, lc = lc,
                    world = src.world, goal = src.goal, p = src.p, mobs = src.mobs,
                    hazards = src.hazards, loot = src.loot, rpcs = rpcs,
                }
            else
                frame = combat_rl.build_frame(lc, rpcs, demo_rec.seq)
            end
        else
            frame = build_arena_frame(lc, rpcs, demo_rec.seq)
        end
        if not frame then return end
        demo_rec.buffer[#demo_rec.buffer + 1] = frame
        if #demo_rec.buffer >= 10 or lc == "ghost" or (frame.ag and frame.ag.dead) then
            demo_rec.flush(lc == "ghost" or (frame.ag and frame.ag.dead))
        end
    end
    function demo_rec.sync(cfg)
        if type(cfg) ~= "table" then return end
        local want_active = cfg.active == true and type(cfg.run_id) == "string" and #cfg.run_id > 0
        local want_hz = math.min(30, math.max(5, tonumber(cfg.hz) or 20))
        local want_schema = (cfg.schema == "combat") and "combat" or "arena"
        if not want_active then
            if demo_rec.active then
                demo_rec.active = false
                demo_rec.flush(true)
            end
            if demo_rec.task then demo_rec.task:Cancel(); demo_rec.task = nil end
            demo_rec.run_id = nil
            demo_rec.schema = "arena"
            demo_rec.rpcs = {}
            return
        end
        local changed = (not demo_rec.active) or (demo_rec.run_id ~= cfg.run_id) or (demo_rec.hz ~= want_hz) or (demo_rec.schema ~= want_schema)
        if changed then
            if demo_rec.active and demo_rec.run_id ~= cfg.run_id then demo_rec.flush(true) end
            demo_rec.active = true
            demo_rec.run_id = cfg.run_id
            demo_rec.source = cfg.source or "human"
            demo_rec.hz = want_hz
            demo_rec.schema = want_schema
            demo_rec.seq = 0
            demo_rec.ghost_frames = 0
            demo_rec.buffer = {}
            demo_rec.rpcs = {}
            install_rpc_hook()
            if demo_rec.task then demo_rec.task:Cancel(); demo_rec.task = nil end
            if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
                demo_rec.task = G.TheGlobalInstance:DoStaticPeriodicTask(1 / want_hz, function()
                    pcall(capture_frame)
                end)
            end
        end
    end

    -- Minimal RL policy action executor (separate from combat.lua): posts 10 Hz arena snapshots
    -- to loopback live_policy.py and executes returned (move_17, verb_18) via native SendRPCToServer.
    local function rl_find_inv_item(player, prefab, allow_equipped, need_fuel)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_pct = nil, -1
        local function consider(item)
            if not item or not item:IsValid() or item.prefab ~= prefab then return end
            local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local pct = cl and cl.percentused and cl.percentused:value()
            local pval = (pct and pct ~= 255) and (pct / 100) or 1
            if need_fuel and pval <= 0 then return end
            if pval > best_pct then best, best_pct = item, pval end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        if allow_equipped and inv.GetEquips then for _, it in pairs(inv:GetEquips() or {}) do consider(it) end end
        return best
    end
    function rl_policy.find_best_ranked(player, rank_tbl)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_rank, best_pct = nil, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local rk = rank_tbl[item.prefab]
            if not rk then return end
            local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local pct = cl and cl.percentused and cl.percentused:value()
            local per = cl and cl.perish and cl.perish:value()
            local pval = 1.0
            if per and per ~= 63 then pval = per / 62
            elseif pct and pct ~= 255 then pval = pct / 100 end
            if pval <= 0 then return end
            if rk > best_rank or (rk == best_rank and pval > best_pct) then
                best, best_rank, best_pct = item, rk, pval
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best
    end
    local function rl_mark_refuel_superseded(t)
        local pr = rl_policy.pending_refuel
        if pr and not pr.superseded then
            pr.superseded = true
            pr.deadline = math.min(pr.deadline or (t + 0.6), t + 0.6)
        end
    end
    local function rl_clear_pursuit(keep_flag)
        if rl_policy.pursuing_verb == 13 then
            rl_mark_refuel_superseded(now())
        end
        if not keep_flag then rl_policy.pursuing = false end
        rl_policy.pursuing_id = nil
        rl_policy.pursuing_verb = nil
        rl_policy.pursuing_target = nil
        rl_policy.pursuing_deadline = nil
    end
    local function rl_find_nearest(px, pz, max_r, pred)
        local best, best_d2 = nil, max_r * max_r
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, max_r)) do
            if ent and ent:IsValid() and not ent:HasTag("INLIMBO") and ent.Transform and pred(ent) then
                local ex, _, ez = ent.Transform:GetWorldPosition()
                local d2 = (ex - px)^2 + (ez - pz)^2
                if d2 <= max_r * max_r and is_closer_ent(d2, ent, best_d2, best) then
                    best, best_d2 = ent, d2
                end
            end
        end
        return best
    end
    local function rl_release_attack()
        if rl_policy.pursuing and G.RPC and G.RPC.StopControl and G.CONTROL_ATTACK then
            G.SendRPCToServer(G.RPC.StopControl, G.CONTROL_ATTACK)
        end
    end
    local function rl_release_movement(clear_restore)
        local had_motion = rl_policy.last_move ~= 0 or rl_policy.pursuing or rl_policy.pending_toss ~= nil
        local was_pursuing = rl_policy.pursuing
        if had_motion and lifecycle() == "in_game" and G.SendRPCToServer and G.RPC then
            pcall(rl_release_attack)
            pcall(G.SendRPCToServer, G.RPC.StopWalking)
            local player = G.ThePlayer
            if was_pursuing and player and player:IsValid() and player.Transform and G.ACTIONS and G.ACTIONS.WALKTO then
                local px, _, pz = player.Transform:GetWorldPosition()
                pcall(G.SendRPCToServer, G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
        end
        if not clear_restore and rl_policy.pending_toss then
            local prev_h = rl_policy.pending_toss.prev_hands
            if prev_h == "lantern" or (prev_h and rl_policy.melee_rank[prev_h]) then
                local t = now()
                rl_policy.restore_hands = {prefab = prev_h, after = t, toss_confirm_by = t, attempts = 0}
            end
        end
        rl_policy.last_move = 0
        rl_clear_pursuit()
        rl_policy.pending_toss = nil
        if clear_restore then
            rl_policy.restore_hands = nil
        end
    end
    local function rl_apply_move(player, px, pz, move, dx, dz, req_id)
        -- Ignore stale pipelined movement captured before a drop/eat/craft/refuel/pickup/chest dispatch
        -- (ordered by monotonic request ID so same-tick and >300ms delayed pre-dispatch replies cannot
        -- cancel the action), while letting fresh post-dispatch dodges execute immediately.
        if req_id and rl_policy.move_hold_req_id and req_id <= rl_policy.move_hold_req_id then
            return
        end
        if move and move > 0 then
            rl_policy.action_hold_until = 0
        end
        rl_release_attack()
        rl_clear_pursuit(true)
        if move and move > 0 and type(dx) == "number" and type(dz) == "number" then
            if rl_policy.last_move ~= move or rl_policy.pursuing or not player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.DirectWalking, dx, dz)
            end
            rl_policy.last_move = move
            rl_policy.pursuing = false
        else
            if rl_policy.last_move ~= 0 or rl_policy.pursuing or player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.StopWalking)
                if rl_policy.pursuing and G.ACTIONS and G.ACTIONS.WALKTO then
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                end
            end
            rl_policy.last_move = 0
            rl_policy.pursuing = false
        end
    end
    local function rl_verb_ready(verb, cd)
        local t = now()
        if t < (rl_policy.verb_cd[verb] or 0) then return false end
        rl_policy.verb_cd[verb] = t + cd
        return true
    end
    local function rl_execute(resp, req_id)
        if not rl_policy.active or type(resp) ~= "table" or resp.ok ~= true or resp.active ~= true then return end
        if lifecycle() ~= "in_game" or active or (combat and combat.encounter) then return end
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return end
        local ctrl = player.components and player.components.playercontroller
        if ctrl and ctrl.IsEnabled and not ctrl:IsEnabled() then return end
        local inv = player.replica and player.replica.inventory
        if not inv or not G.SendRPCToServer or not G.RPC or not G.ACTIONS then return end
        local t = now()
        local px, _, pz = player.Transform:GetWorldPosition()
        local busy = ctrl and ctrl.IsBusy and ctrl:IsBusy() == true or false
        local hands = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local head = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local active_item = inv.GetActiveItem and inv:GetActiveItem()

        -- Reconcile any in-flight carried or ground lantern refuel strictly from replicated lantern
        -- evidence (percentused for carried, child lanternlight radius for lit ground). Ambiguous
        -- lightbulb losses (e.g. spoilage or unobservable unlit ground refuels) stay pending until
        -- the bounded deadline rather than being treated as verified fuel gains.
        if rl_policy.pending_refuel then
            local pr = rl_policy.pending_refuel
            local verified = false
            local gone = false
            local extinguished = false
            local ptgt = pr.target
            if pr.kind == "carried" then
                if not ptgt or not ptgt:IsValid() then
                    gone = true
                else
                    local cl = ptgt.replica and ptgt.replica.inventoryitem and ptgt.replica.inventoryitem.classified
                    local pct = cl and cl.percentused and cl.percentused:value()
                    local cur_pct = (pct ~= nil and pct ~= 255) and (pct / 100) or nil
                    verified = cur_pct ~= nil and pr.pct0 ~= nil and cur_pct > pr.pct0 + 0.005
                end
            else
                if not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO") then
                    gone = true
                else
                    local cur_r = lantern_light_radius(ptgt)
                    if cur_r <= 0.5 then
                        -- Ground lantern extinguished mid-approach: cancel the refuel walk immediately
                        -- so the policy can pick it up instead of spending a bulb on an unlit lantern.
                        extinguished = true
                    else
                        verified = cur_r > (pr.r0 or 0) + 0.01
                    end
                end
            end

            local expired = pr.deadline and t >= pr.deadline and not busy
            if ((verified or gone or extinguished) and not busy) or expired then
                if verified and not busy then
                    rl_policy.refuel_completed_req_id = rl_policy.req_id
                    rl_policy.verb_cd[13] = math.max(rl_policy.verb_cd[13] or 0, t + 0.15)
                elseif (extinguished or expired) and not pr.superseded and pr.kind == "ground" and rl_policy.pursuing and rl_policy.pursuing_verb == 13 then
                    if not extinguished then
                        rl_policy.verb_cd[13] = math.max(rl_policy.verb_cd[13] or 0, t + 1.0)
                    end
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS and G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                rl_policy.pending_refuel = nil
                if rl_policy.pursuing and rl_policy.pursuing_verb == 13 then
                    rl_clear_pursuit()
                end
            end
        end

        -- Crafting with a full inventory overflows onto the cursor (`active_item`) in DST, which blocks
        -- LeftClick(ATTACK) and inventory RPCs until cleared. Return (or equip bare-head helmet) immediately!
        if active_item then
            if t >= (rl_policy.active_clear_cd or 0) then
                if not head and rl_policy.head_armor[active_item.prefab] and G.RPC.EquipActiveItem then
                    G.SendRPCToServer(G.RPC.EquipActiveItem)
                elseif G.RPC.ReturnActiveItem then
                    G.SendRPCToServer(G.RPC.ReturnActiveItem)
                end
                rl_policy.active_clear_cd = t + 0.30
            end
            rl_apply_move(player, px, pz, tonumber(resp.move) or 0, tonumber(resp.move_dx) or 0, tonumber(resp.move_dz) or 0, req_id)
            return
        end

        -- Mirror player.rs:94-97 zero-downside bookkeeping: auto-equip carried spare head armor when head is bare.
        if not head and not rl_policy.pending_toss and not busy and not active_item and t >= (rl_policy.hat_cd or 0) then
            local spare_hat = rl_policy.find_best_ranked(player, rl_policy.head_armor)
            if spare_hat and G.ACTIONS.EQUIP then
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, spare_hat)
                rl_policy.hat_cd = t + 0.5
            end
        end

        -- Finish 2-step live DST TOSS_TORCH once torch finishes equipping into HANDS.
        if rl_policy.pending_toss then
            local pt = rl_policy.pending_toss
            if t > pt.expire then
                if (pt.prev_hands == "lantern" or (pt.prev_hands and rl_policy.melee_rank[pt.prev_hands]))
                    and (not hands or hands.prefab == "torch") then
                    rl_policy.restore_hands = {prefab = pt.prev_hands, after = t, toss_confirm_by = t, attempts = 0}
                end
                rl_policy.pending_toss = nil
            elseif hands and hands.prefab == "torch" and not busy and G.ACTIONS.TOSS then
                if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, pt.x, pt.z, nil, nil, true, 0, nil, nil, nil, false)
                if pt.prev_hands == "lantern" or (pt.prev_hands and rl_policy.melee_rank[pt.prev_hands]) then
                    rl_policy.restore_hands = {prefab = pt.prev_hands, after = t + 0.25, toss_confirm_by = t + 0.55, attempts = 0}
                end
                rl_policy.pending_toss = nil
                rl_clear_pursuit()
                return
            else
                return
            end
        end

        local move = tonumber(resp.move) or 0
        local dx = tonumber(resp.move_dx) or 0
        local dz = tonumber(resp.move_dz) or 0
        local verb = tonumber(resp.verb) or 0
        rl_policy.last_verb = verb

        -- Check whether the incoming verb will replace the post-toss restore, keep it armed as a
        -- same-item restore attempt, or defer it (dropping a lantern does not fill HANDS, so a
        -- pending hambat restore should defer rather than cancel).
        local function rl_verb_dispatches_hand_change()
            if busy or active_item then return nil end
            if t < (rl_policy.verb_cd[verb] or 0) then return nil end
            if verb == 4 then
                local best_m = (not (hands and rl_policy.melee_rank[hands.prefab])) and rl_policy.find_best_ranked(player, rl_policy.melee_rank) or nil
                if best_m ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == best_m.prefab) and "same" or "cancel"
                end
            elseif verb == 5 then
                if (not hands or hands.prefab ~= "lantern") and rl_find_inv_item(player, "lantern", false, true) ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern") and "same" or "cancel"
                end
            elseif verb == 6 then
                if (not hands or hands.prefab ~= "torch") and rl_find_inv_item(player, "torch", false, false) ~= nil then return "cancel" end
            elseif verb == 7 then
                if rl_find_inv_item(player, "lantern", true, false) ~= nil then
                    return (rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern") and "cancel" or "defer"
                end
            elseif verb == 14 then
                if (hands and hands.prefab == "torch") or rl_find_inv_item(player, "torch", false, false) ~= nil then return "defer" end
            end
            return nil
        end

        -- Clear completed ground pickup/rummage pursuit on concrete replicated completion evidence
        -- on the target entity, or explicitly cancel a stalled/rejected ground action after a bounded
        -- deadline so ownership is never dropped silently. (Ground/carried refuels reconcile above.)
        if rl_policy.pursuing and (rl_policy.pursuing_verb == 8 or rl_policy.pursuing_verb == 15 or rl_policy.pursuing_verb == 17) then
            local ptgt = rl_policy.pursuing_target
            local pverb = rl_policy.pursuing_verb
            local completed = false
            if pverb == 8 or pverb == 15 then
                completed = (not ptgt or not ptgt:IsValid() or ptgt:HasTag("INLIMBO"))
            else
                completed = (not ptgt or not ptgt:IsValid())
                    or (ptgt.AnimState and ptgt.AnimState.IsCurrentAnimation and ptgt.AnimState:IsCurrentAnimation("open") == true)
            end
            local stalled = rl_policy.pursuing_deadline and t >= rl_policy.pursuing_deadline and not busy
            if (completed and not busy) or stalled then
                if stalled and not completed then
                    if pverb then
                        rl_policy.verb_cd[pverb] = math.max(rl_policy.verb_cd[pverb] or 0, t + 1.0)
                    end
                    G.SendRPCToServer(G.RPC.StopWalking)
                    if G.ACTIONS and G.ACTIONS.WALKTO then
                        G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
                    end
                end
                rl_clear_pursuit()
            end
        end

        -- Mirror Klei throw_keep_equip / sim prev_hands restore after 2-step TOSS_TORCH empties HANDS;
        -- confirm from replicated hand slot (`hands.prefab`), defer during ground pickups/refuels/swings
        -- without burning retry budget, recover even if the torch toss was rejected/interrupted past
        -- `toss_confirm_by`, and gate attack verbs until HANDS confirms restoration!
        local function rl_try_restore_hands(gate_attacks)
            if not rl_policy.restore_hands then return false end
            local rh = rl_policy.restore_hands
            local override_mode = rl_verb_dispatches_hand_change()
            local is_attack_verb = gate_attacks and (verb == 1 or verb == 2 or verb == 3 or verb == 16)
            local ground_pursuit = rl_policy.pursuing
                and (rl_policy.pursuing_verb == 8 or rl_policy.pursuing_verb == 13 or rl_policy.pursuing_verb == 15 or rl_policy.pursuing_verb == 17)
            local holding_action = (rl_policy.action_hold_until and t < rl_policy.action_hold_until)
            local awaiting_restore = (not hands) or (hands.prefab == "torch")
            local it = awaiting_restore and rl_find_inv_item(player, rh.prefab, false, rh.prefab == "lantern") or nil
            local exhausted = (rh.attempts or 0) >= 4 and t >= (rh.retry_at or 0)
            if exhausted or (not awaiting_restore) or override_mode == "cancel" or (awaiting_restore and not it) then
                rl_policy.restore_hands = nil
                return false
            elseif override_mode == "same" then
                -- Explicit Equip matching the pending restore target: let the verb branch below send
                -- a single EQUIP RPC while keeping `restore_hands` armed until HANDS confirms it!
                return false
            elseif override_mode == "defer" or holding_action or player:HasTag("attack") then
                rh.after = math.max(rh.after, t + 0.15)
                return is_attack_verb and awaiting_restore
            elseif ground_pursuit then
                -- Defer EQUIP while walking to / completing a ground pickup/refuel (UseItemFromInvTile would
                -- cancel the pending walk) and keep attack verbs gated until pickup/refuel & restore finish.
                return is_attack_verb and awaiting_restore
            else
                local ready_for_equip = (not hands and t >= rh.after)
                    or (hands and hands.prefab == "torch" and t >= math.max(rh.after, rh.toss_confirm_by or 0))
                if ready_for_equip and not busy and not active_item and it and G.ACTIONS.EQUIP then
                    if t >= (rh.retry_at or 0) then
                        G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                        rh.attempts = (rh.attempts or 0) + 1
                        rh.retry_at = t + 0.25
                    end
                end
                -- Keep attack verbs gated until the replicated hand slot confirms restoration
                -- so Wilson never starts a bare-handed attack chain while recovery/EQUIP is in flight.
                -- Do NOT clear `pursuing` here because no replacement locomotion RPC was sent.
                return is_attack_verb and awaiting_restore
            end
        end

        -- Ignore stale pipelined HTTP replies captured BEFORE a drop/eat/craft/refuel/pickup/chest
        -- dispatch. This restores strict synchronous FIFO observation causality across the 2-slot async
        -- HTTP pipeline (matching dst-ag-sim's synchronous LatencyQueue); fresh post-dispatch replies
        -- (`req_id > move_hold_req_id`) still execute immediately and can interrupt actions just like sim.
        if req_id and rl_policy.move_hold_req_id and req_id <= rl_policy.move_hold_req_id then
            return
        end

        if verb <= 6 or verb == 16 then
            if rl_try_restore_hands(true) then return end
        end

        if verb == 0 then
            -- Do not let an ordinary inference HOLD cancel an in-progress walk to refuel a ground lantern.
            -- Stale pre-dispatch moves after drop/eat/craft/carried-refuel are filtered inside rl_apply_move
            -- via req_id <= move_hold_req_id, while fresh post-dispatch dodges execute immediately.
            if move == 0 and rl_policy.pursuing and rl_policy.pursuing_verb == 13 then return end
            rl_apply_move(player, px, pz, move, dx, dz, req_id)
            return
        end

        -- Instant equip verbs execute alongside movement (matching sim lib.rs); guard on `not busy`
        -- so cooldown is not burned on a rejected RPC during hit-flinch or throw_keep_equip recovery.
        if verb == 4 or verb == 5 or verb == 6 then
            rl_apply_move(player, px, pz, move, dx, dz, req_id)
            if active_item or busy then return end
            if verb == 4 and not (hands and rl_policy.melee_rank[hands.prefab]) and rl_verb_ready(4, 0.25) then
                local it = rl_policy.find_best_ranked(player, rl_policy.melee_rank)
                if it and G.ACTIONS.EQUIP then
                    if rl_policy.restore_hands and rl_policy.restore_hands.prefab == it.prefab then
                        rl_policy.restore_hands.attempts = (rl_policy.restore_hands.attempts or 0) + 1
                        rl_policy.restore_hands.retry_at = t + 0.25
                    else
                        rl_policy.restore_hands = nil
                    end
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 5 and (not hands or hands.prefab ~= "lantern") and rl_verb_ready(5, 0.25) then
                local it = rl_find_inv_item(player, "lantern", false, true)
                if it and G.ACTIONS.EQUIP then
                    if rl_policy.restore_hands and rl_policy.restore_hands.prefab == "lantern" then
                        rl_policy.restore_hands.attempts = (rl_policy.restore_hands.attempts or 0) + 1
                        rl_policy.restore_hands.retry_at = t + 0.25
                    else
                        rl_policy.restore_hands = nil
                    end
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 6 and (not hands or hands.prefab ~= "torch") and rl_verb_ready(6, 0.25) then
                local it = rl_find_inv_item(player, "torch", false, false)
                if it and G.ACTIONS.EQUIP then rl_policy.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            end
            return
        end

        local function can_see(e) return not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, e) == true end

        -- Attack verbs (1=AG, 2=BEAK/RUINS, 3=CRAWLER, 16=SPIDER).
        if verb == 1 or verb == 2 or verb == 3 or verb == 16 then
            local combat_rep = player.replica and player.replica.combat
            local target = nil
            if verb == 1 then
                target = rl_find_nearest(px, pz, 48, function(e) return e.prefab == "minotaur" and not e:HasTag("isdead") and can_see(e) end)
            elseif verb == 2 then
                target = rl_find_nearest(px, pz, 30, function(e)
                    return (e.prefab == "terrorbeak" or e.prefab == "ruinsnightmare") and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            elseif verb == 3 then
                target = rl_find_nearest(px, pz, 30, function(e)
                    return e.prefab == "crawlinghorror" and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            else
                target = rl_find_nearest(px, pz, 30, function(e)
                    return e.prefab == "spider_dropper" and not e:HasTag("isdead") and can_see(e)
                        and (not combat_rep or not combat_rep.CanTarget or combat_rep:CanTarget(e))
                end)
            end
            if target then
                local tx, _, tz = target.Transform:GetWorldPosition()
                local dist2 = (tx - px)^2 + (tz - pz)^2
                local melee_r = (verb == 1) and 5.5 or 4.5
                local can_chain = player:HasTag("attack") and dist2 <= melee_r * melee_r
                -- Native DST rejects new attack starts while busy (doshortaction refuel/pickup/drop,
                -- eat, craft, flinch). Never overwrite active ground-refuel pursuit with a rejected attack!
                if busy and not can_chain then return end
                if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
                if can_chain then
                    -- Mid-swing in melee range: arm server chainattack_cb with force_attack=false & isreleased=true
                    -- so CONTROL_ATTACK never sticks and never auto-targets neutral thulecite walls!
                    G.SendRPCToServer(G.RPC.AttackButton, target, false, nil, false, true)
                elseif rl_policy.pursuing_id ~= target.GUID or not player:HasTag("moving") or t >= (rl_policy.atk_retry or 0) then
                    -- Out of range or starting attack: explicit targeted LeftClick(ATTACK, noforce=true)
                    -- walks Wilson straight into melee range from up to 48u without targeting nearby walls!
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.ATTACK.code, tx, tz, target, true, 0, true, nil, nil, false)
                    rl_policy.atk_retry = t + 0.35
                end
                rl_clear_pursuit()
                rl_policy.pursuing = true
                rl_policy.pursuing_id = target.GUID
                rl_policy.pursuing_verb = verb
                rl_policy.pursuing_target = target
            else
                rl_apply_move(player, px, pz, move, dx, dz, req_id)
            end
            return
        end

        -- Repeating an in-flight ground pickup/rummage click while its cooldown is active (or any
        -- carried/ground refuel while an earlier refuel receipt is still settling, even if movement
        -- superseded its walk) must NOT clear `pursuing` or overwrite/overlap `pending_refuel`!
        if verb == 13 and rl_policy.pending_refuel then
            return
        end
        if (verb == 8 or verb == 15 or verb == 17) and rl_policy.pursuing and rl_policy.pursuing_verb == verb
            and t < (rl_policy.verb_cd[verb] or 0) then
            return
        end

        -- Non-locomoting ground/item/craft/toss verbs: only release attack, stop directional
        -- walking, cancel any replaced native target walk, and clear `pursuing` when a replacing
        -- RPC is actually dispatched so a skipped or rejected verb never leaves an untracked walk.
        local dispatched_non_loco = false
        local function rl_commit_non_loco(keep_walk)
            dispatched_non_loco = true
            rl_release_attack()
            if rl_policy.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); rl_policy.last_move = 0 end
            if not keep_walk and rl_policy.pursuing and G.ACTIONS and G.ACTIONS.WALKTO then
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.WALKTO.code, px, pz, nil, true, 0, nil, nil, nil, false)
            end
            rl_clear_pursuit()
        end

        if verb == 7 and not busy and not active_item and t >= (rl_policy.verb_cd[7] or 0) then
            local it = rl_find_inv_item(player, "lantern", true, false)
            if it then
                rl_verb_ready(7, 0.35)
                rl_commit_non_loco(false)
                if rl_policy.restore_hands then
                    if rl_policy.restore_hands.prefab == "lantern" then
                        rl_policy.restore_hands = nil
                    else
                        rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.25)
                    end
                end
                rl_policy.move_hold_req_id = rl_policy.req_id
                G.SendRPCToServer(G.RPC.DropItemFromInvTile, it, false)
            end
        elseif verb == 8 and not busy and t >= (rl_policy.verb_cd[8] or 0) then
            local gl = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "lantern" and can_see(e) end)
            if gl and G.ACTIONS.PICKUP then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 8 and rl_policy.pursuing_id == gl.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(8, 0.35)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = gl.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gl, true, 0, nil, nil, nil, false)
                rl_policy.pursuing = true
                rl_policy.pursuing_id = gl.GUID
                rl_policy.pursuing_verb = 8
                rl_policy.pursuing_target = gl
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 15 and not busy and t >= (rl_policy.verb_cd[15] or 0) then
            local gt = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "torch" and not e:HasTag("FX") and can_see(e) end)
            if gt and G.ACTIONS.PICKUP then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 15 and rl_policy.pursuing_id == gt.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(15, 0.35)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = gt.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.PICKUP.code, ex, ez, gt, true, 0, nil, nil, nil, false)
                rl_policy.pursuing = true
                rl_policy.pursuing_id = gt.GUID
                rl_policy.pursuing_verb = 15
                rl_policy.pursuing_target = gt
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 17 and not busy and t >= (rl_policy.verb_cd[17] or 0) then
            local ch = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "minotaurchest" and can_see(e) end)
            if ch and G.ACTIONS.RUMMAGE then
                local same_retry = rl_policy.pursuing and rl_policy.pursuing_verb == 17 and rl_policy.pursuing_id == ch.GUID
                local prev_deadline = same_retry and rl_policy.pursuing_deadline or nil
                rl_verb_ready(17, 0.45)
                rl_commit_non_loco(same_retry)
                local ex, _, ez = ch.Transform:GetWorldPosition()
                G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.RUMMAGE.code, ex, ez, ch, true, 0, nil, nil, nil, false)
                rl_policy.pursuing = true
                rl_policy.pursuing_id = ch.GUID
                rl_policy.pursuing_verb = 17
                rl_policy.pursuing_target = ch
                rl_policy.pursuing_deadline = prev_deadline or (t + 2.5)
                rl_policy.move_hold_req_id = rl_policy.req_id
            end
        elseif verb == 9 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[9] or 0) then
            local glow_rem_now = 0.0
            local function check_wl(e)
                if not (e and e:IsValid() and e.prefab) then return end
                local dur, max_r
                if e.prefab == "wormlight_light_lesser" then dur, max_r = 60.0, 3.0
                elseif e.prefab == "wormlight_light" then dur, max_r = 240.0, 3.0
                elseif e.prefab == "wormlight_light_greater" then dur, max_r = 480.0, 4.5
                else return end
                local par = e.entity and e.entity.GetParent and e.entity:GetParent() or nil
                if par ~= nil and par ~= player then return end
                local lr = read_light_radius(e.Light)
                if lr > 0.05 then
                    local rem = dur * math.min(1.0, lr / max_r)
                    if rem > glow_rem_now then glow_rem_now = rem end
                end
            end
            if player.wormlight then check_wl(player.wormlight) end
            if player.children then for ch in pairs(player.children) do check_wl(ch) end end
            for _, e in ipairs(G.TheSim and G.TheSim:FindEntities(px, 0, pz, 4) or {}) do check_wl(e) end
            local in_light_now = (player.IsInLight and player:IsInLight() == true)
                or (player.LightWatcher and player.LightWatcher.IsInLight and player.LightWatcher:IsInLight() == true)
            local hands_pf = hands and hands.prefab or nil
            local hands_free_lit = in_light_now and hands_pf ~= "lantern" and hands_pf ~= "torch"
            local it = (glow_rem_now <= 22.0 and not hands_free_lit)
                and (rl_find_inv_item(player, "wormlight", false, false) or rl_find_inv_item(player, "wormlight_lesser", false, false)) or nil
            if it and G.ACTIONS.EAT then
                rl_verb_ready(9, 2.0)
                rl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                rl_policy.move_hold_req_id = rl_policy.req_id
                rl_policy.action_hold_until = t + 0.30
            end
        elseif verb == 10 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[10] or 0) then
            local it = rl_find_inv_item(player, "perogies", false, false) or rl_find_inv_item(player, "blue_cap", false, false)
            if it and G.ACTIONS.EAT then
                rl_verb_ready(10, 0.45)
                rl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                rl_policy.move_hold_req_id = rl_policy.req_id
                rl_policy.action_hold_until = t + 0.30
            end
        elseif verb == 11 and not busy and not player:HasTag("attack") and t >= (rl_policy.verb_cd[11] or 0) then
            local builder = player.replica and player.replica.builder
            if builder and not (builder.IsBusy and builder:IsBusy()) and G.AllRecipes then
                local inv_ok, inv_data = pcall(inventory)
                local counts = (inv_ok and inv_data and inv_data.counts) or {}
                if (counts.rope or 0) >= 1 and (counts.pigskin or 0) >= 1 and G.AllRecipes.footballhat then
                    rl_verb_ready(11, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.footballhat.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                elseif (counts.cutgrass or 0) >= 3 and (counts.pigskin or 0) >= 1 and G.AllRecipes.rope then
                    rl_verb_ready(11, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.rope.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                end
            end
        elseif verb == 12 and not busy and not player:HasTag("attack") and t >= (rl_policy.verb_cd[12] or 0) then
            local builder = player.replica and player.replica.builder
            if builder and not (builder.IsBusy and builder:IsBusy()) and G.AllRecipes and G.AllRecipes.torch then
                local inv_ok, inv_data = pcall(inventory)
                local counts = (inv_ok and inv_data and inv_data.counts) or {}
                if (counts.cutgrass or 0) >= 2 and (counts.twigs or 0) >= 2 then
                    rl_verb_ready(12, 0.60)
                    rl_commit_non_loco(false)
                    G.SendRPCToServer(G.RPC.MakeRecipeFromMenu, G.AllRecipes.torch.rpc_id)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.35
                end
            end
        elseif verb == 13 and not busy and not player:HasTag("attack") and not active_item and t >= (rl_policy.verb_cd[13] or 0) then
            local stale_refuel = req_id and rl_policy.refuel_completed_req_id and req_id <= rl_policy.refuel_completed_req_id
            local bulb = (not stale_refuel) and rl_find_inv_item(player, "lightbulb", false, false) or nil
            local bulb_wet = bulb and (
                (bulb.GetIsWet and bulb:GetIsWet() == true)
                or (bulb.HasTag and bulb:HasTag("wet") == true)
            ) or false
            local refuel_act = (bulb_wet and G.ACTIONS.ADDWETFUEL) or G.ACTIONS.ADDFUEL
            if bulb and refuel_act then
                local lamp = rl_find_inv_item(player, "lantern", true, false)
                local lamp_pct0 = nil
                local can_refuel_carried = false
                if lamp and G.RPC.ControllerUseItemOnItemFromInvTile then
                    local cl = lamp.replica and lamp.replica.inventoryitem and lamp.replica.inventoryitem.classified
                    local pct = cl and cl.percentused and cl.percentused:value()
                    lamp_pct0 = (pct ~= nil and pct ~= 255) and (pct / 100) or nil
                    can_refuel_carried = (lamp_pct0 == nil or lamp_pct0 < 0.995)
                end
                if can_refuel_carried then
                    rl_verb_ready(13, 0.25)
                    rl_commit_non_loco(false)
                    rl_policy.pending_refuel = {
                        kind = "carried",
                        target = lamp,
                        pct0 = lamp_pct0,
                        deadline = t + 1.0,
                    }
                    G.SendRPCToServer(G.RPC.ControllerUseItemOnItemFromInvTile, refuel_act.code, lamp, bulb)
                    rl_policy.move_hold_req_id = rl_policy.req_id
                    rl_policy.action_hold_until = t + 0.30
                else
                    local gl = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "lantern" and can_see(e) end)
                    if gl and G.RPC.ControllerUseItemOnSceneFromInvTile then
                        local gl_r = lantern_light_radius(gl)
                        local gl_pct = (gl_r - 3) / 2
                        -- Only refuel a ground lantern while lit with >= 1.5% fuel (~7.0s burn time,
                        -- r >= 3.03) so it cannot burn out mid-approach or mid-doshortaction before the
                        -- radius receipt confirms. Below 1.5%, pick it up first and refuel in inventory.
                        local can_refuel_gl = gl_r > 0.5 and gl_pct >= 0.015 and gl_pct < 0.995
                        if can_refuel_gl then
                            rl_verb_ready(13, 0.25)
                            rl_commit_non_loco(false)
                            G.SendRPCToServer(G.RPC.ControllerUseItemOnSceneFromInvTile, refuel_act.code, bulb, gl)
                            rl_policy.pending_refuel = {
                                kind = "ground",
                                target = gl,
                                r0 = gl_r,
                                deadline = t + 2.5,
                            }
                            rl_policy.pursuing = true
                            rl_policy.pursuing_id = gl.GUID
                            rl_policy.pursuing_verb = 13
                            rl_policy.pursuing_target = gl
                            rl_policy.pursuing_deadline = t + 2.5
                            rl_policy.move_hold_req_id = rl_policy.req_id
                        end
                    end
                end
            end
        elseif verb == 14 and not busy and not active_item and t >= (rl_policy.verb_cd[14] or 0) then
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
                rl_verb_ready(14, 0.50)
                rl_commit_non_loco()
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, tx, tz, nil, nil, true, 0, nil, nil, nil, false)
                if rl_policy.restore_hands then
                    rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.25)
                end
            else
                local torch_item = rl_find_inv_item(player, "torch", false, false)
                if torch_item and G.ACTIONS.EQUIP then
                    local prev_prefab = (hands and hands.prefab) or (rl_policy.restore_hands and rl_policy.restore_hands.prefab) or nil
                    rl_verb_ready(14, 0.50)
                    rl_commit_non_loco()
                    rl_policy.restore_hands = nil
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, torch_item)
                    rl_policy.pending_toss = {x = tx, z = tz, expire = t + 0.9, prev_hands = prev_prefab}
                end
            end
        end
        if dispatched_non_loco then
            if rl_policy.restore_hands and verb ~= 7 and verb ~= 14 then
                rl_policy.restore_hands.after = math.max(rl_policy.restore_hands.after, t + 0.15)
            end
        else
            rl_try_restore_hands(false)
        end
    end
    local function rl_round2(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return nil end
        return math.floor(v * 100 + 0.5) / 100
    end
    local function rl_record_rtt(ms)
        if type(ms) ~= "number" or ms ~= ms or ms < 0 then return end
        local rounded = rl_round2(ms)
        if not rounded then return end
        local arr = rl_policy.rtt_samples
        local cap = 200
        local idx = (rl_policy.rtt_head or 0) % cap + 1
        arr[idx] = rounded
        rl_policy.rtt_head = idx
        rl_policy.rtt_count = (rl_policy.rtt_count or 0) + 1
        rl_policy.rtt_last_ms = rounded
        if rl_policy.rtt_max_ms == nil or rounded > rl_policy.rtt_max_ms then
            rl_policy.rtt_max_ms = rounded
        end
    end
    local function rl_rtt_summary()
        local arr = rl_policy.rtt_samples or {}
        local n = #arr
        if n == 0 then return {samples = 0, last_ms = nil, p50_ms = nil, max_ms = nil} end
        local sorted = {}
        for i = 1, n do sorted[i] = arr[i] end
        table.sort(sorted)
        local p50 = (n % 2 == 1) and sorted[(n + 1) / 2] or rl_round2((sorted[n / 2] + sorted[n / 2 + 1]) * 0.5)
        return {samples = rl_policy.rtt_count or n, last_ms = rl_policy.rtt_last_ms, p50_ms = p50, max_ms = rl_policy.rtt_max_ms}
    end
    local function rl_lookup_global(name, getter)
        if G.rawget then
            local gv = G.rawget(G, name)
            if gv ~= nil then return gv end
        end
        local ok_v, v = pcall(getter)
        if ok_v and v ~= nil then return v end
        return nil
    end
    local function rl_ensure_lua_engine()
        if rl_policy.lua_engine then return rl_policy.lua_engine, nil end
        if not rl_policy.lua_mod then
            local cand = rl_lookup_global("DST_MCP_AgLua", function() return DST_MCP_AgLua end)
            if type(cand) ~= "table" or type(cand.create_engine) ~= "function" then cand = nil end
            local last_err = nil
            if not cand and modimport then
                local ok_m, res_m = pcall(modimport, "scripts/dst_mcp/ag_lua_runtime.lua")
                if ok_m then
                    if type(res_m) == "table" and type(res_m.create_engine) == "function" then
                        cand = res_m
                    else
                        local g_c = rl_lookup_global("DST_MCP_AgLua", function() return DST_MCP_AgLua end)
                        if type(g_c) == "table" and type(g_c.create_engine) == "function" then cand = g_c end
                    end
                else
                    last_err = tostring(res_m)
                end
            end
            if not cand and G.require then
                local ok_r, res_r = pcall(G.require, "dst_mcp/ag_lua_runtime")
                if ok_r and type(res_r) == "table" and type(res_r.create_engine) == "function" then
                    cand = res_r
                elseif not ok_r and not last_err then
                    last_err = tostring(res_r)
                end
            end
            if not cand then
                rl_policy.lua_error = "ag_lua_runtime.lua unavailable" .. (last_err and (": " .. last_err) or "")
                return nil, rl_policy.lua_error
            end
            rl_policy.lua_mod = cand
        end
        local spec = rl_lookup_global("DST_MCP_AgLuaWeights", function() return DST_MCP_AgLuaWeights end)
        if type(spec) ~= "table" or type(spec.obs_schema_version) ~= "string" then spec = nil end
        local w_err = nil
        if not spec and modimport then
            local ok_wm, res_wm = pcall(modimport, "scripts/dst_mcp/ag_lua_weights.lua")
            if ok_wm then
                if type(res_wm) == "table" and type(res_wm.obs_schema_version) == "string" then
                    spec = res_wm
                else
                    local g_w = rl_lookup_global("DST_MCP_AgLuaWeights", function() return DST_MCP_AgLuaWeights end)
                    if type(g_w) == "table" and type(g_w.obs_schema_version) == "string" then spec = g_w end
                end
            else
                w_err = tostring(res_wm)
            end
        end
        if not spec and G.require then
            local ok_wr, res_wr = pcall(G.require, "dst_mcp/ag_lua_weights")
            if ok_wr and type(res_wr) == "table" and type(res_wr.obs_schema_version) == "string" then
                spec = res_wr
            elseif not ok_wr and not w_err then
                w_err = tostring(res_wr)
            end
        end
        if not spec then
            rl_policy.lua_error = "ag_lua_weights.lua unavailable" .. (w_err and (": " .. w_err) or "")
            return nil, rl_policy.lua_error
        end
        local ok_e, eng_or_err = pcall(rl_policy.lua_mod.create_engine, spec, G)
        if not ok_e or type(eng_or_err) ~= "table" or type(eng_or_err.step_frame) ~= "function" then
            rl_policy.lua_error = "ag_lua create_engine failed: " .. tostring(eng_or_err)
            return nil, rl_policy.lua_error
        end
        rl_policy.lua_engine = eng_or_err
        rl_policy.lua_info = eng_or_err.info
        rl_policy.lua_error = nil
        return eng_or_err, nil
    end
    function rl_policy.snapshot()
        local li = rl_policy.lua_info
        return {
            active = rl_policy.active == true,
            backend = rl_policy.backend,
            hz = rl_policy.hz,
            step = rl_policy.step or 0,
            last_move = rl_policy.last_move or 0,
            last_verb = rl_policy.last_verb or 0,
            activation_id = rl_policy.activation_id,
            revoked_activation_id = rl_policy.revoked_activation_id,
            revoked_reason = rl_policy.revoked_reason,
            rtt = rl_rtt_summary(),
            lua = {
                ready = rl_policy.lua_engine ~= nil,
                load_ms = li and li.load_ms and rl_round2(li.load_ms) or nil,
                error = rl_policy.lua_error,
                obs_schema_version = li and li.obs_schema_version or nil,
                obs_schema_hash = li and li.obs_schema_hash or nil,
                engine_fingerprint = li and li.engine_fingerprint or nil,
                policy_hz = li and li.policy_hz or nil,
                weights_sha256 = li and li.weights_sha256 or nil,
                arch_variant = li and li.arch_variant or nil,
                actor_params = li and li.actor_params or nil,
            },
        }
    end
    local function rl_tick()
        if not rl_policy.active then return end
        if (rl_policy.world and G.TheWorld ~= rl_policy.world) or (rl_policy.player and G.ThePlayer ~= rl_policy.player) then
            rl_policy.revoke("world_or_player_changed")
            return
        end
        local lc = lifecycle()
        if lc ~= "in_game" then
            rl_policy.revoke(lc == "ghost" and "player_died" or "left_world")
            return
        end
        if (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused()) then
            if rl_policy.last_move ~= 0 or rl_policy.pursuing then
                rl_release_movement(false)
            end
            return
        end
        if active or (combat and combat.encounter) then return end
        if G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        local t = now()
        -- Release RL-owned movement/pursuit if inference stops responding beyond a bounded deadline.
        if (rl_policy.last_move ~= 0 or rl_policy.pursuing or rl_policy.pending_toss ~= nil)
            and rl_policy.last_ok_at and (t - rl_policy.last_ok_at) >= 1.0 then
            rl_release_movement()
        end
        if rl_policy.backend ~= "lua" then
            if rl_policy.inflight_count >= 2 and rl_policy.inflight_at and (t - rl_policy.inflight_at) < 1.5 then return end
            if rl_policy.inflight_at and (t - rl_policy.inflight_at) >= 1.5 then rl_policy.inflight_count = 0 end
        end
        local rpcs = rl_policy.rpcs
        rl_policy.rpcs = {}
        rl_policy.step = rl_policy.step + 1
        local frame = build_arena_frame(lc, rpcs, rl_policy.step)
        if not frame then return end
        if rl_policy.backend == "lua" then
            local eng, lerr = rl_ensure_lua_engine()
            if not eng then
                rl_policy.revoke("ag_lua_unavailable: " .. tostring(lerr))
                return
            end
            rl_policy.req_id = rl_policy.req_id + 1
            local my_id = rl_policy.req_id
            local t0 = G.walltime and G.walltime() or t
            local ok_step, resp = pcall(eng.step_frame, frame)
            local t1 = G.walltime and G.walltime() or now()
            if not ok_step or type(resp) ~= "table" or resp.ok ~= true then
                local step_err = "ag_lua_step_failed: "
                    .. tostring((not ok_step and resp) or (type(resp) == "table" and resp.error) or "invalid_response")
                report_error(step_err)
                rl_policy.revoke(step_err)
                return
            end
            local lat_ms = (type(resp.latency_ms) == "number" and resp.latency_ms > 0)
                and resp.latency_ms or math.max(0, (t1 - t0) * 1000.0)
            rl_record_rtt(lat_ms)
            if resp.active == true then
                rl_policy.fail_streak = 0
                rl_policy.last_ok_at = now()
            end
            rl_policy.last_applied = my_id
            local ok_ex, ex_err = pcall(rl_execute, resp, my_id)
            if not ok_ex then
                local exec_msg = "ag_lua_execute_failed: " .. tostring(ex_err)
                report_error(exec_msg)
                rl_policy.revoke(exec_msg)
            end
            return
        end
-- [[MCP_BRIDGE_BEGIN]]
        local ok, payload = pcall(json.encode_compliant, frame)
        if not ok or not payload then return end
        rl_policy.req_id = rl_policy.req_id + 1
        local my_id = rl_policy.req_id
        local my_gen = rl_policy.gen
        local sent_at = t
        rl_policy.inflight_count = rl_policy.inflight_count + 1
        rl_policy.inflight_at = t
        G.TheSim:QueryServer(rl_policy.url, function(body, success, status)
            if my_gen ~= rl_policy.gen then return end
            rl_policy.inflight_count = math.max(0, rl_policy.inflight_count - 1)
            local reply_t = now()
            if success and status == 200 then
                rl_record_rtt((reply_t - sent_at) * 1000.0)
            end
            if not rl_policy.active or my_id <= rl_policy.last_applied then return end
            if (reply_t - sent_at) >= 1.0 then
                rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                rl_release_movement()
                return
            end
            if not success or status ~= 200 then
                rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                if rl_policy.fail_streak >= 2 or (rl_policy.last_ok_at and (reply_t - rl_policy.last_ok_at) >= 0.75) then
                    rl_release_movement()
                end
                return
            end
            local dok, resp = pcall(json.decode, body)
            if not dok or type(resp) ~= "table" then
                rl_policy.fail_streak = (rl_policy.fail_streak or 0) + 1
                if rl_policy.fail_streak >= 2 or (rl_policy.last_ok_at and (reply_t - rl_policy.last_ok_at) >= 0.75) then
                    rl_release_movement()
                end
                return
            end
            if resp.ok == true and resp.active == true then
                rl_policy.fail_streak = 0
                rl_policy.last_ok_at = reply_t
            end
            rl_policy.last_applied = my_id
            local ok_ex, ex_err = pcall(rl_execute, resp, my_id)
            if not ok_ex then
                local exec_msg = "rl_policy_execute_failed: " .. tostring(ex_err)
                report_error(exec_msg)
                rl_policy.revoke(exec_msg)
            end
        end, "POST", payload)
-- [[MCP_BRIDGE_END]]
    end
    function rl_policy.unload_lua_engine()
        rl_policy.lua_engine = nil
        rl_policy.lua_mod = nil
        rl_policy.lua_info = nil
    end
    function rl_policy.stop(reason)
        if rl_policy.task then rl_policy.task:Cancel(); rl_policy.task = nil end
        local was_active = rl_policy.active
        rl_policy.gen = (rl_policy.gen or 0) + 1
        rl_policy.active = false
        rl_policy.activation_id = nil
        rl_policy.world = nil
        rl_policy.player = nil
        rl_policy.inflight_count = 0
        rl_policy.fail_streak = 0
        rl_policy.refuel_completed_req_id = nil
        rl_policy.move_hold_req_id = nil
        rl_policy.action_hold_until = 0
        rl_policy.pending_refuel = nil
        rl_policy.rpcs = {}
        if was_active and reason ~= "disconnected" then
            pcall(rl_release_movement, true)
        else
            rl_policy.last_move = 0
            rl_clear_pursuit()
            rl_policy.pending_toss = nil
            rl_policy.restore_hands = nil
        end
        if was_active and cm.on_boss_stop then pcall(cm.on_boss_stop, reason) end
        if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
    end
    function rl_policy.revoke(reason)
        if not rl_policy.active then return end
        rl_policy.revoked_activation_id = rl_policy.activation_id or ("local:" .. tostring(rl_policy.gen))
        rl_policy.revoked_reason = reason or "Manual gameplay input took control"
        rl_policy.stop("manual_takeover")
    end
    function rl_policy.sync(cfg)
        if type(cfg) ~= "table" then return end
        local want_backend = (MCP_BRIDGE_INCLUDED and cfg.backend == "rl") and "rl" or "lua"
        local url_ok = false
-- [[MCP_BRIDGE_BEGIN]]
        url_ok = type(cfg.url) == "string" and cfg.url:find("^http://127%.0%.0%.1:%d+/act$") ~= nil
-- [[MCP_BRIDGE_END]]
        local want_active = cfg.active == true and (want_backend == "lua" or url_ok)
        local default_hz = (want_backend == "lua") and 15 or 10
        local want_hz = math.min(20, math.max(5, tonumber(cfg.hz) or default_hz))
        local want_act_id = type(cfg.activation_id) == "string" and #cfg.activation_id > 0 and cfg.activation_id or nil
        if MCP_BRIDGE_INCLUDED and want_backend == "lua" and not rl_policy.lua_engine and rl_policy.lua_error == nil then
            -- Pre-warm int8 RK AG engine once in dev-MCP mode so dst_observe reports provenance before arming.
            rl_ensure_lua_engine()
        end
        if not want_active then
            if rl_policy.active or rl_policy.task then rl_policy.stop("disabled") end
            rl_policy.backend = want_backend
            rl_policy.hz = want_hz
            if url_ok then rl_policy.url = cfg.url end
            rl_policy.revoked_activation_id = nil
            rl_policy.revoked_reason = nil
            return
        end
        -- Do not re-arm an activation already revoked locally by manual operator input.
        if rl_policy.revoked_activation_id ~= nil then
            if want_act_id == nil or want_act_id == rl_policy.revoked_activation_id then return end
        end
        local target_url = url_ok and cfg.url or rl_policy.url
        local changed = (not rl_policy.active) or (rl_policy.backend ~= want_backend) or (rl_policy.url ~= target_url) or (rl_policy.hz ~= want_hz) or (rl_policy.activation_id ~= want_act_id)
        if changed then
            if rl_policy.active then
                rl_release_movement(true)
            end
            if want_backend == "lua" then
                local eng, lerr = rl_ensure_lua_engine()
                if not eng then
                    report_error("ag_lua start failed: " .. tostring(lerr))
                    rl_policy.revoked_activation_id = want_act_id or ("local:" .. tostring((rl_policy.gen or 0) + 1))
                    rl_policy.revoked_reason = "ag_lua_unavailable: " .. tostring(lerr)
                    return
                end
                eng.reset()
            end
            rl_policy.gen = (rl_policy.gen or 0) + 1
            rl_policy.active = true
            rl_policy.backend = want_backend
            rl_policy.url = target_url
            rl_policy.hz = want_hz
            rl_policy.activation_id = want_act_id
            rl_policy.world = G.TheWorld
            rl_policy.player = G.ThePlayer
            rl_policy.revoked_activation_id = nil
            rl_policy.revoked_reason = nil
            rl_policy.inflight_count = 0
            rl_policy.req_id = 0
            rl_policy.last_applied = 0
            rl_policy.last_ok_at = now()
            rl_policy.fail_streak = 0
            rl_policy.step = 0
            rl_policy.last_move = 0
            rl_policy.last_verb = 0
            rl_policy.rtt_samples = {}
            rl_policy.rtt_head = 0
            rl_policy.rtt_count = 0
            rl_policy.rtt_last_ms = nil
            rl_policy.rtt_max_ms = nil
            rl_policy.pursuing = false
            rl_policy.pursuing_id = nil
            rl_policy.pursuing_verb = nil
            rl_policy.pursuing_target = nil
            rl_policy.pursuing_deadline = nil
            rl_policy.pending_refuel = nil
            rl_policy.refuel_completed_req_id = nil
            rl_policy.move_hold_req_id = nil
            rl_policy.pending_toss = nil
            rl_policy.restore_hands = nil
            rl_policy.action_hold_until = 0
            rl_policy.active_clear_cd = 0
            rl_policy.verb_cd = {}
            rl_policy.rpcs = {}
            install_rpc_hook()
            if rl_policy.task then rl_policy.task:Cancel(); rl_policy.task = nil end
            if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
                local frames = G.FRAMES or (1 / 30)
                local tick_period
                if want_hz == 15 then tick_period = 1.85 * frames
                elseif want_hz == 10 then tick_period = 2.85 * frames
                else tick_period = math.max(frames, (1 / want_hz) - 0.005) end
                rl_policy.task = G.TheGlobalInstance:DoStaticPeriodicTask(tick_period, function()
                    local ok_t, err_t = pcall(rl_tick)
                    if not ok_t then
                        local msg = "rl_policy_tick_failed: " .. tostring(err_t)
                        report_error(msg)
                        rl_policy.revoke(msg)
                    end
                end)
            end
        end
    end

    -- Pure-Lua 5.1.4 MobileUNet-64 client runtime wrapper (active shard only, <= 2.2ms/frame sliced).
    -- Wrapped in an IIFE inside a `do` block so it gets a fresh 200-local Lua 5.1 frame and avoids ambiguous call syntax.
    do
        (function()
        local function mu_lookup_global(name, getter)
            if G.rawget then
                local gv = G.rawget(G, name)
                if gv ~= nil then return gv end
            end
            local ok_v, v = pcall(getter)
            if ok_v and v ~= nil then return v end
            return nil
        end
        local function mu_wrap_bundle(bundle)
            if type(bundle) ~= "table" or type(bundle.load) ~= "function" then return nil end
            local orig_load = bundle.load
            return {
                shard = bundle.shard,
                taxonomy_hash = bundle.taxonomy_hash,
                weights_sha256 = bundle.weights_sha256,
                load = function(g)
                    local net = orig_load(g)
                    map_unet.active_net = net
                    return net
                end,
            }
        end
        local function mu_load_shard(shard)
            local gname = "DST_MCP_MapUNet_" .. tostring(shard)
            local path = "scripts/dst_mcp/map_unet_" .. tostring(shard) .. ".lua"
            local getter = function()
                if shard == "surface" then return DST_MCP_MapUNet_surface end
                if shard == "caves" then return DST_MCP_MapUNet_caves end
                return nil
            end
            if modimport then
                local ok_m, res_m = pcall(modimport, path)
                if ok_m and type(res_m) == "table" and type(res_m.load) == "function" then
                    return mu_wrap_bundle(res_m)
                end
            end
            local gv = mu_lookup_global(gname, getter)
            if type(gv) == "table" and type(gv.load) == "function" then return mu_wrap_bundle(gv) end
            if G.require then
                local ok_r, res_r = pcall(G.require, "dst_mcp/map_unet_" .. tostring(shard))
                if ok_r and type(res_r) == "table" and type(res_r.load) == "function" then return mu_wrap_bundle(res_r) end
            end
            return nil
        end
        local function mu_ensure_client()
            if map_unet.client then return map_unet.client, nil end
            if not map_unet.mod then
                local cand = mu_lookup_global("DST_MCP_MapUNetClient", function() return DST_MCP_MapUNetClient end)
                if type(cand) ~= "table" or type(cand.new) ~= "function" then cand = nil end
                local last_err = nil
                if not cand and modimport then
                    local ok_m, res_m = pcall(modimport, "scripts/dst_mcp/map_unet_client.lua")
                    if ok_m then
                        if type(res_m) == "table" and type(res_m.new) == "function" then
                            cand = res_m
                        else
                            local g_c = mu_lookup_global("DST_MCP_MapUNetClient", function() return DST_MCP_MapUNetClient end)
                            if type(g_c) == "table" and type(g_c.new) == "function" then cand = g_c end
                        end
                    else
                        last_err = tostring(res_m)
                    end
                end
                if not cand and G.require then
                    local ok_r, res_r = pcall(G.require, "dst_mcp/map_unet_client")
                    if ok_r and type(res_r) == "table" and type(res_r.new) == "function" then
                        cand = res_r
                    elseif not ok_r and not last_err then
                        last_err = tostring(res_r)
                    end
                end
                if not cand then
                    map_unet.error = "map_unet_client.lua unavailable" .. (last_err and (": " .. last_err) or "")
                    return nil, map_unet.error
                end
                map_unet.mod = cand
            end
            local mod_env = nil
            local ok_ge, ge = pcall(function() return G.getfenv and G.getfenv(1) end)
            if ok_ge and type(ge) == "table" then mod_env = ge end
            local ok_c, cli = pcall(map_unet.mod.new, G, {
                env = mod_env,
                load_shard = mu_load_shard,
                modimport = modimport,
                budget_ms = 2.0,
            })
            if not ok_c or type(cli) ~= "table" or type(cli.request) ~= "function" then
                map_unet.error = "map_unet_client.new failed: " .. tostring(cli)
                return nil, map_unet.error
            end
            map_unet.client = cli
            map_unet.error = nil
            return cli, nil
        end
        function map_unet.observe(world_id, shard, terrain, map_samples, structures, targets, watched_pois, player)
            if not map_unet.client and map_unet.error ~= nil then return end
            local cli = mu_ensure_client()
            if not cli then return end
            local prev_shard = map_unet.active_net and map_unet.active_net.shard or nil
            if prev_shard and shard and prev_shard ~= shard then
                map_unet.active_net = nil
                map_unet.latest_result = nil
            end
            cli.observe(world_id, shard, terrain, map_samples, structures, targets, watched_pois, {
                check_minimap = true,
                player = player,
            })
        end
        function map_unet.accept_query(req)
            if type(req) ~= "table" or type(req.id) ~= "string" then return end
            if req.id == map_unet.active_id or req.id == map_unet.last_completed_id
                or (map_unet.completed_result and map_unet.completed_result.id == req.id) then
                return
            end
            local cli, err = mu_ensure_client()
            if not cli then
                map_unet.completed_result = {id = req.id, error = tostring(err or "map_unet unavailable")}
                map_unet.active_id = nil
                return
            end
            local ok, rerr = cli.request(req)
            if not ok then
                map_unet.completed_result = {id = req.id, error = tostring(rerr or "MapUNet request rejected")}
                map_unet.active_id = nil
                return
            end
            map_unet.active_id = req.id
        end
        function map_unet.tick(budget_ms)
            if not map_unet.active_id or not map_unet.client then return nil end
            local res = map_unet.client.tick(budget_ms or 2.0)
            if res ~= nil then
                map_unet.completed_result = res
                if not res.error then
                    map_unet.latest_result = res
                    if cm.oracle and cm.oracle.on_prediction_result then
                        pcall(cm.oracle.on_prediction_result, res)
                    end
                end
                map_unet.active_id = nil
            end
            return res
        end
        function map_unet.cancel(reason)
            if map_unet.client and map_unet.client.cancel then pcall(map_unet.client.cancel) end
            if map_unet.active_id then
                map_unet.completed_result = {id = map_unet.active_id, error = tostring(reason or "MapUNet request cancelled")}
                map_unet.active_id = nil
            end
        end
        function map_unet.abandon()
            if map_unet.client and map_unet.client.cancel then pcall(map_unet.client.cancel) end
            map_unet.active_id = nil
        end
        function map_unet.disconnect()
            if map_unet.client then
                if map_unet.client.cancel then pcall(map_unet.client.cancel) end
                if map_unet.client.unload then pcall(map_unet.client.unload) end
                if map_unet.client.reset then pcall(map_unet.client.reset, nil, nil) end
            end
            map_unet.active_id = nil
            map_unet.active_net = nil
            map_unet.completed_result = nil
            map_unet.latest_result = nil
            map_unet.sent_result_id = nil
            map_unet.last_completed_id = nil
        end
        function map_unet.status()
            if map_unet.client and map_unet.client.status then
                local st = map_unet.client.status()
                st.backend = "lua"
                st.active_query_id = map_unet.active_id
                return st
            end
            return {
                backend = "lua",
                ready = false,
                loaded_shard = nil,
                taxonomy_hash = map_unet.mod and map_unet.mod.TAXONOMY_HASH or nil,
                revealed_tiles = 0,
                running = false,
                error = map_unet.error,
            }
        end
    end)()
    end

    -- General DST Neural Combat Module (`combat_v2`, embedded pure-Lua runtime).
    -- Wrapped in an IIFE so it gets its own fresh 200-local Lua 5.1 stack frame.
    (function()
    local function r3(v)
        if type(v) ~= "number" or v ~= v or v == math.huge or v == -math.huge then return nil end
        return math.floor(v * 1000 + 0.5) / 1000
    end
    local combat_player_anims = {
        "run_loop", "run_pre", "run_pst", "idle_loop", "atk", "atk_pre", "punch", "hit", "hit_darkness",
        "shock", "shock_pst", "electrocute", "frozen", "frozen_loop_pst",
        "quick_eat", "eat", "pickup", "doshortaction", "build_pre", "build_loop", "build_pst",
        "flute", "throw", "death", "ghost_idle",
    }
    local combat_mob_anims = {
        -- WINDUP
        "atk_walk_pre", "atk_pre", "were_atk_pre", "atk2_pre", "atk2_loop", "paw_loop",
        -- ATTACK_ACTIVE
        "warrior_atk", "were_atk", "headslurp", "spit", "throw", "bite", "attack", "atk",
        -- RECOVERY
        "were_atk_pst", "halloween_atk_pst", "atk_pst", "atk2_pst", "atk_collide", "atk_skid",
        "headslurpmiss", "taunt", "taunt_pre", "taunt_pst", "trans", "howl", "burp",
        "eat_pre", "eat_pst", "eat", "unhide", "emerge", "enter",
        "transform_pig_were", "transform_were_pig", "mating_taunt1", "mating_taunt2", "bellow",
        -- SHELL_HIDE
        "hide_loop", "hit_shield", "hide",
        -- HIT_FLINCH
        "hit_out", "stun_pre", "stun_loop", "stun_hit", "stun_pst", "shock_to_stun", "shock", "shock_pst",
        "stunned_pre", "stunned_loop", "stunned_pst", "hit",
        -- SLEEP
        "sleep_pre", "sleep_loop", "sleep_pst",
        -- BURROW_OR_TELEPORT
        "mound_out", "mound_idle", "mound", "lure_enter", "lure_exit", "idle_under", "disappear", "appear", "exit",
        -- MOVE
        "run_pre", "run_loop", "run_pst", "run2_pst", "walk_pre", "walk_loop", "walk_pst", "walk",
        "were_run_pre", "were_run_loop", "were_run_pst", "were_walk_pre", "were_walk_loop", "were_walk_pst",
        "halloween_run_pre", "halloween_walk_pre", "halloween_walk_loop", "halloween_walk_pst",
        "jump_pre", "jump_loop", "jump", "jump_pst", "fly_loop", "flight_cycle", "roll_pre", "roll_loop", "roll_pst",
        -- IDLE & OTHER
        "idle_angry", "were_idle_loop", "halloween_idle_loop", "idle_flight_loop", "idle_blink", "hungry", "idle_loop", "idle", "bleet",
        "pollinate", "land", "take_off", "death", "death_2", "action", "peek", "make_molehill", "ruinsrespawn",
        "pickup", "drop", "eat_none",
    }
    -- Quick-heal vs meat-heal preference tables (blue_cap_cooked is -3 HP and MUST be excluded!).
    local combat_quick_heals = {trailmix = 4, butterflymuffin = 3, blue_cap = 2, butterflywings = 1}
    local combat_meat_heals = {perogies = 3, meat_dried = 2, smallmeat_dried = 1}
    local combat_glow_foods = {wormlight_lesser = 2, wormlight = 1}
    local combat_wormlight_fx = {
        wormlight_light_lesser = {dur = 60.0, max_r = 3.0},
        wormlight_light = {dur = 240.0, max_r = 3.0},
        wormlight_light_greater = {dur = 480.0, max_r = 4.5},
    }
    local function detect_player_glow_rem(player, px, pz, nearby_ents)
        local best_rem = 0.0
        local function check_ent(e)
            if not (e and e:IsValid() and e.prefab) then return end
            local info = combat_wormlight_fx[e.prefab]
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
        if player.children then
            for ch in pairs(player.children) do check_ent(ch) end
        end
        if nearby_ents then
            for _, e in ipairs(nearby_ents) do check_ent(e) end
        end
        return best_rem
    end
    local combat_meat_prefabs = {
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
    local combat_fx_hazards = {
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
    local combat_fissures = {fissure = true, fissure_lower = true, nightmarefissure = true, nightmarelight = true}
    local combat_web_zones = {spiderden = 5.0, spiderden_2 = 9.0, spiderden_3 = 9.0, spiderhole = 5.0, dropperweb = 2.5}
    local combat_ambient_lights = {
        campfire = true, firepit = true, pigtorch = true,
        flower_cave = true, flower_cave_double = true, flower_cave_triple = true,
        mushtree_tall = true, mushtree_medium = true, mushtree_small = true,
        wormlight_plant = true, cavelight = true, cavelight_small = true, cavelight_tiny = true,
        lava_pond = true,
    }
    local combat_gear_prefabs = {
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
    -- Build 768999 weapon & armor attribute tables for combat_v2 abstract equipment & verbs.
    local combat_weapon_stats = {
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
    local combat_armor_stats = {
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
    local combat_supply_prefabs = {
        twigs = true, cutgrass = true, flint = true, log = true, rocks = true, nitre = true, goldnugget = true,
        silk = true, spidergland = true, monstermeat = true, smallmeat = true, meat = true, pigskin = true,
        gears = true, nightmarefuel = true, houndstooth = true, stinger = true, honey = true,
        beefalowool = true, horn = true, batwing = true, froglegs = true, slurtleslime = true, snurtleshell = true,
        redgem = true, bluegem = true, purplegem = true, yellowgem = true, orangegem = true, greengem = true,
        boards = true, cutstone = true, rope = true, lightbulb = true, wormlight_lesser = true, wormlight = true,
        carrot = true, berries = true, berries_juicy = true, blue_cap = true, green_cap = true, petals = true,
        charcoal = true, marble = true, livinglog = true, transistor = true,
    }
    local combat_permanent_barriers = {
        pillar_ruins = true, pillar_cave = true, pillar_cave_rock = true, pillar_cave_flintless = true,
        pillar_atrium = true, tentacle_pillar = true, tentacle_pillar_hole = true,
        pigking = true, ancient_altar = true, ancient_altar_broken = true, sacred_chest = true,
    }
    local combat_water_ponds = {
        pond = true, pond_mos = true, pond_cave = true, lava_pond = true, oasislake = true,
        grotto_pool_big = true, grotto_pool_small = true,
    }
    local combat_aggressive_prefabs = {
        spider = true, spider_warrior = true, spider_hider = true, spider_spitter = true, spider_dropper = true,
        tallbird = true, hound = true, firehound = true, icehound = true,
        merm = true, mermguard = true, killerbee = true, worm = true, bat = true, slurper = true,
        knight = true, knight_nightmare = true, bishop = true, bishop_nightmare = true, rook = true, rook_nightmare = true,
        crawlingnightmare = true, nightmarebeak = true, ruinsnightmare = true,
    }
    local combat_neutral_force = {
        beefalo = true, bunnyman = true, butterfly = true, mole = true, frog = true,
        snurtle = true, slurtle = true, catcoon = true, bee = true, lightninggoat = true, otter = true,
    }
    local combat_weapon_restore = {
        pocketwatch_weapon = true, nightsword = true, glasscutter = true, sword_lunarplant = true,
        ruins_bat = true, spear_wathgrithr_lightning_charged = true, hambat = true,
        tentaclespike = true, spear_wathgrithr_lightning = true, trident = true, shieldofterror = true,
        batbat = true, spear = true, whip = true, axe = true, goldenaxe = true, moonglassaxe = true,
        multitool_axe_pickaxe = true, pickaxe = true, goldenpickaxe = true,
        hammer = true, shovel = true, goldenshovel = true, cane = true, orangestaff = true, lantern = true,
    }

    local function combat_weapon_eval(prefab, pct)
        local st = prefab and combat_weapon_stats[prefab] or nil
        if not st then return 10.0, 50, nil end
        local p = math.max(0, math.min(1, tonumber(pct) or 1.0))
        if st.perishable_dmg then
            return st.min_dmg + (st.dmg - st.min_dmg) * p, 50, st
        end
        local hits = (st.hits_max >= 999) and 50 or math.max(0, math.floor(p * st.hits_max + 0.5))
        return st.dmg, hits, st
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
    function rl_policy.find_best_ranked(player, rank_tbl)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil end
        local best, best_rank, best_pct = nil, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local rk = rank_tbl[item.prefab]
            if not rk then return end
            local cl = item.replica and item.replica.inventoryitem and item.replica.inventoryitem.classified
            local pct = cl and cl.percentused and cl.percentused:value()
            local per = cl and cl.perish and cl.perish:value()
            local pval = 1.0
            if per and per ~= 63 then pval = per / 62
            elseif pct and pct ~= 255 then pval = pct / 100 end
            if pval <= 0 then return end
            if rk > best_rank or (rk == best_rank and pval > best_pct) then
                best, best_rank, best_pct = item, rk, pval
            end
        end
        if inv.GetItems then for _, it in pairs(inv:GetItems() or {}) do consider(it) end end
        local ov = inv.GetOverflowContainer and inv:GetOverflowContainer()
        if ov and ov.GetItems then for _, it in pairs(ov:GetItems() or {}) do consider(it) end end
        return best
    end

    local function combat_find_best_weapon(player)
        local inv = player.replica and player.replica.inventory
        if not inv then return nil, 0, 0, 0 end
        local best, best_dmg, best_hits, best_pct = nil, -1, -1, -1
        local function consider(item)
            if not item or not item:IsValid() then return end
            local st = combat_weapon_stats[item.prefab]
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
            local st = combat_weapon_stats[item.prefab]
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
            local as = combat_armor_stats[item.prefab]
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

    local combat_backpack_prefabs = {
        backpack = true, piggyback = true, krampus_sack = true, icepack = true, seedpouch = true, spicepack = true,
    }
    local combat_mob_edible_extra = {
        carrot = true, cave_banana = true, honey = true, berries = true, berries_juicy = true,
        red_cap = true, green_cap = true, blue_cap = true, trailmix = true,
    }
    local function combat_is_meat_item(item)
        if not item or not item:IsValid() then return false end
        if item.prefab == "hambat" then return false end
        if item.HasTag and (item:HasTag("smallcreature") or item:HasTag("hidesmeats")) then return false end
        if combat_meat_prefabs[item.prefab] then return true end
        return item.HasTag and (item:HasTag("edible_MEAT") == true or item:HasTag("meat") == true) or false
    end
    local function combat_is_mob_edible(item)
        if not item or not item:IsValid() then return false end
        if combat_mob_edible_extra[item.prefab] then return true end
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
        if builder and builder.KnowsRecipe then
            return builder:KnowsRecipe(name) == true
        end
        return true
    end

    -- 16-ray multi-channel clearance sensor aligned 1:1 with move_17 dirs 1..16.
    -- Channel 1: ground_obs_clr / 20 (strict proj > 0 escape hemisphere).
    -- Channel 2: web_clr / 20. Channel 3: light_cov [0,1]. Channel 4: road_ahead (0/1).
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
                            if map:IsPassableAtPoint(px + ux * mid, 0, pz + uz * mid, false, true) then
                                lo = mid
                            else
                                hi = mid
                            end
                        end
                        best = lo
                        break
                    end
                end
            end
            for _, ob in ipairs(solid_obs) do
                local rx, rz, r = ob[1] - px, ob[2] - pz, ob[3]
                local proj = rx * ux + rz * uz
                -- Escape-hemisphere invariant: proj > 1e-6 keeps backward and exact-tangent rays open!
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
            if on_web_now then
                web_clr = 0.0
            elseif can_creep then
                local wmax = math.floor(best)
                for step = 1, wmax do
                    if creep:OnCreep(px + ux * step, 0, pz + uz * step) then
                        web_clr = step
                        break
                    end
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
                        if (G.TheSim:GetLightAtPoint(px + ux * d, 0, pz + uz * d) or 0) > 0 then
                            lit_n = lit_n + 1
                        end
                    end
                    light_cov = lit_n / 8.0
                end
            end

            local road_ahead = 0
            if can_road and best >= 1.0 then
                local rmax = math.min(6, math.floor(best))
                for step = 1, rmax do
                    if road_mgr:IsOnRoad(px + ux * step, 0, pz + uz * step) then
                        road_ahead = 1
                        break
                    end
                end
            end

            out[i + 1] = {
                r3(best / 20.0),
                r3(web_clr / 20.0),
                r3(light_cov),
                road_ahead,
            }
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

        local iv = {
            hambat_pct = nil, hambat_cnt = 0,
            spear_pct = nil, spear_cnt = 0,
            axe_cnt = 0, best_axe = nil,
            pickaxe_cnt = 0, best_pickaxe = nil,
            hammer_cnt = 0,
            spare_hats = 0, hat_cnt = 0,
            spare_armorwood = 0, armorwood_cnt = 0,
            lantern_pct = nil, carried_lantern_id = nil, has_lantern_carried = false,
            torch_cnt = 0, glow_cnt = 0, bulb_cnt = 0,
            quick_heal_cnt = 0, meat_heal_cnt = 0, panflute_uses = 0,
            carrying_meat = false,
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
            local wst = combat_weapon_stats[pr]
            local ast = combat_armor_stats[pr]
            if not is_equipped and (wst or ast or pr == "lantern" or pr == "torch" or pr == "panflute" or combat_quick_heals[pr] or combat_meat_heals[pr] or combat_glow_foods[pr]) then
                if #iv.items < 48 then
                    iv.items[#iv.items + 1] = {prefab = pr, pct = r2(pct), count = st}
                end
            end
            if wst and not is_equipped then
                if (wst.speed_mult or 1.0) > 1.0 and (wst.hits_max >= 999 or pct > 0.001) then
                    iv.has_speed_item = true
                    local bonus = wst.speed_mult - 1.0
                    if bonus > iv.speed_item_bonus then iv.speed_item_bonus = bonus end
                end
                if not wst.is_light and not wst.is_speed_tool and (wst.perishable_dmg or pct > 0.001) then
                    iv.backup_melee_cnt = iv.backup_melee_cnt + st
                    local dmg, hits = combat_weapon_eval(pr, pct)
                    if dmg > iv.best_inv_dmg + 1e-6 or (math.abs(dmg - iv.best_inv_dmg) <= 1e-6 and hits > iv.best_inv_hits) then
                        iv.best_inv_dmg, iv.best_inv_hits = dmg, hits
                    end
                end
            elseif wst and is_equipped and (wst.speed_mult or 1.0) > 1.0 then
                iv.has_speed_item = true
                local bonus = wst.speed_mult - 1.0
                if bonus > iv.speed_item_bonus then iv.speed_item_bonus = bonus end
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
            elseif combat_glow_foods[pr] then
                if pct >= 0.20 then iv.glow_cnt = iv.glow_cnt + st end
            elseif pr == "lightbulb" then
                iv.bulb_cnt = iv.bulb_cnt + st
            elseif combat_quick_heals[pr] then
                -- blue_cap_cooked is NOT in combat_quick_heals; spoiled (<0.20) yields 0 HP.
                if pct >= 0.20 then iv.quick_heal_cnt = iv.quick_heal_cnt + st end
            elseif combat_meat_heals[pr] then
                if pct >= 0.20 then iv.meat_heal_cnt = iv.meat_heal_cnt + st end
            elseif pr == "panflute" then
                iv.panflute_uses = iv.panflute_uses + math.floor(pct * 10 + 0.5)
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
        -- Fallback count check from inv_data.items (for test harnesses with simplified inventory mocks).
        if not inv or not inv.GetItems then
            for _, item in ipairs(inv_data.items or {}) do
                local pr = item.prefab
                local st = item.count or 1
                local pct = item.perish_percent or item.percent or 1.0
                if combat_meat_prefabs[pr] then iv.carrying_meat = true end
                local wst = combat_weapon_stats[pr]
                local ast = combat_armor_stats[pr]
                if wst then
                    if (wst.speed_mult or 1.0) > 1.0 then
                        iv.has_speed_item = true
                        iv.speed_item_bonus = math.max(iv.speed_item_bonus, wst.speed_mult - 1.0)
                    end
                    if not wst.is_light and not wst.is_speed_tool and (wst.perishable_dmg or pct > 0.001) then
                        iv.backup_melee_cnt = iv.backup_melee_cnt + st
                        local dmg, hits = combat_weapon_eval(pr, pct)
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
                elseif pr == "torch" then iv.torch_cnt = iv.torch_cnt + st
                elseif combat_glow_foods[pr] and pct >= 0.20 then iv.glow_cnt = iv.glow_cnt + st
                elseif pr == "lightbulb" then iv.bulb_cnt = iv.bulb_cnt + st
                elseif combat_quick_heals[pr] and pct >= 0.20 then iv.quick_heal_cnt = iv.quick_heal_cnt + st
                elseif combat_meat_heals[pr] and pct >= 0.20 then iv.meat_heal_cnt = iv.meat_heal_cnt + st
                elseif pr == "panflute" then iv.panflute_uses = iv.panflute_uses + math.floor(pct * 10 + 0.5) end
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
        -- CX-M1: DST moisture_replica only exposes IsWet(); numeric moisture lives on player entity (player_common.lua:234-250).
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

        local panim, pframe = detect_anim(player, combat_player_anims)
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
        -- Abstract equipped hands & armor attributes + move_speed_mult + rev 13/14 insulation/magiluminescence (Build 768999).
        local eqs = {}
        eqs.head_insulated = (not head_slurper) and (head_prefab == "eyebrellahat")
        eqs.body_insulated = (not wearing_backpack) and (body_prefab == "raincoat")
        eqs.wearing_yellowamulet = (not wearing_backpack) and (not eqs.body_insulated) and (body_prefab == "yellowamulet")
        eqs.is_insulated = (inv and inv.IsInsulated and inv:IsInsulated() == true)
            or (player.HasTag and player:HasTag("electricdamageimmune") == true)
            or eqs.head_insulated or eqs.body_insulated
        -- Emit exact 0.0 armor durability when head holds a slurper/eyebrella (or empty) or body wears backpack/yellowamulet/raincoat (or empty),
        -- matching Rust obs.rs & verb_mask parity and preventing fuel decay from falsely triggering hit_this_frame!
        local head_pct = (head_slurper or eqs.head_insulated or not head_prefab) and 0
            or (head and head.percent)
            or (head_ent and combat_item_pct(head_ent))
            or 0
        local body_pct = (wearing_backpack or eqs.wearing_yellowamulet or eqs.body_insulated or not body_prefab) and 0
            or (body and body.percent)
            or (body_ent and combat_item_pct(body_ent))
            or 0
        if (combat_rl.last_head_pct ~= nil and head_prefab == combat_rl.last_head_prefab and head_pct < combat_rl.last_head_pct - 1e-4)
            or (combat_rl.last_body_pct ~= nil and body_prefab == combat_rl.last_body_prefab and body_pct < combat_rl.last_body_pct - 1e-4) then
            hit_this_frame = true
        end
        combat_rl.last_head_pct, combat_rl.last_head_prefab = head_pct, head_prefab
        combat_rl.last_body_pct, combat_rl.last_body_prefab = body_pct, body_prefab
        if hit_this_frame then combat_rl.hits_taken = (combat_rl.hits_taken or 0) + 1 end

        local h_dmg, h_hits, h_st = combat_weapon_eval(hands_prefab, hands_pct)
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
        local h_arm = (not head_slurper and not eqs.head_insulated and head_prefab) and combat_armor_stats[head_prefab] or nil
        local b_arm = (not wearing_backpack and not eqs.wearing_yellowamulet and not eqs.body_insulated and body_prefab) and combat_armor_stats[body_prefab] or nil
        eqs.head_absorb = (h_arm and head_pct > 0) and h_arm.absorb or 0.0
        eqs.body_absorb = (b_arm and body_pct > 0) and b_arm.absorb or 0.0
        local spd = 1.0
        if h_st and h_st.speed_mult then spd = spd * h_st.speed_mult end
        if eqs.wearing_yellowamulet then spd = spd * 1.20
        elseif b_arm and b_arm.speed_mult then spd = spd * b_arm.speed_mult end
        if body_prefab == "piggyback" then spd = spd * 0.90 end
        -- Build 768999 locomotor.lua:624-651 & player.rs:1516-1522: web overrides road (0.60, not 1.30 * 0.60).
        if is_on_web then spd = spd * 0.60
        elseif is_on_road then spd = spd * 1.30 end
        eqs.move_speed_mult = r3(spd)

        -- Confirm pending field craft only when replicated inventory/equipped count actually increases!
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

        -- Build 768999 freezable.lua:15-19: coldness decays -1 every 3.0s (not full wipe at 3.0s).
        if (combat_rl.coldness or 0) > 0 and combat_rl.cold_next_decay and t >= combat_rl.cold_next_decay then
            local steps = math.floor((t - combat_rl.cold_next_decay) / 3.0) + 1
            combat_rl.coldness = math.max(0, (combat_rl.coldness or 0) - steps)
            if combat_rl.coldness > 0 then
                combat_rl.cold_next_decay = combat_rl.cold_next_decay + steps * 3.0
            else
                combat_rl.cold_next_decay = nil
            end
        end

        -- Scan nearby entities: capture mobs (cap 16 within 30u), whitelisted FX/hazards/lights/obstacles (cap 12), and floor loot (cap 8).
        local combat_rep = player.replica and player.replica.combat
        local raw_mobs, raw_hazards, raw_loot, inv_item_cands, solid_obs = {}, {}, {}, {}, {}
        local vis_lan_ent, vis_lan_r, vis_lan_d2 = nil, nil, math.huge
        local any_lan_ent, any_lan_r, any_lan_d2 = nil, nil, math.huge
        local ground_torches, dropped_gear = {}, {}
        local seen_live_mobs, seen_loot_ids, cur_ground_ids = {}, {}, {}
        local nearby_ents = G.TheSim:FindEntities(px, 0, pz, 34)
        eqs.glow_rem = detect_player_glow_rem(player, px, pz, nearby_ents)

        -- P0-2: Correlate frog theft strictly with recent inventory loss (never blanket-tag arbitrary 12u ground items!).
        combat_rl.recent_inv_losses = combat_rl.recent_inv_losses or {}
        combat_rl.frog_stolen_ids = combat_rl.frog_stolen_ids or {}
        if combat_rl.prev_inv_counts then
            for pr, prev_c in pairs(combat_rl.prev_inv_counts) do
                if (counts[pr] or 0) < prev_c then
                    combat_rl.recent_inv_losses[pr] = t
                end
            end
        end
        for pr, lt in pairs(combat_rl.recent_inv_losses) do
            if (t - lt) > 2.0 then combat_rl.recent_inv_losses[pr] = nil end
        end

        local function record_kill(id_str, prefab, is_franken)
            if not combat_rl.kills_set[id_str] then
                combat_rl.kills_set[id_str] = true
                combat_rl.kills_observed[#combat_rl.kills_observed + 1] = {
                    target_id = id_str,
                    prefab = prefab,
                    frankenpig = is_franken == true and true or nil,
                }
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

                -- 1) Whitelisted projectile / AoE FX / fires MUST be checked BEFORE generic HasTag("FX") skip!
                -- Deduplicate child "fire" FX spawned by burnable.lua on houndfire so 3 houndfires emit exact 3 tokens (obs.rs:541).
                local fire_parent = (pr == "fire" and ent.entity and ent.entity.GetParent) and ent.entity:GetParent() or nil
                local is_houndfire_child = (pr == "fire" and fire_parent ~= nil and fire_parent.prefab == "houndfire")
                local fx_spec = not is_houndfire_child and combat_fx_hazards[pr] or nil
                if fx_spec and d2 <= 1024 then
                    local hvx, hvz = update_ent_vel(combat_rl.vel_cache, "h:" .. id_str, ex, ez, t)
                    local active_flag = fx_spec.active
                    if pr == "cavein_boulder" and (not ey or ey <= 0.3) then active_flag = false end
                    raw_hazards[#raw_hazards + 1] = {
                        tier = fx_spec.tier, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                            vx = r2(hvx), vz = r2(hvz), r = fx_spec.r,
                            is_damaging = fx_spec.damaging == true,
                            is_light_source = fx_spec.light == true,
                            is_active_or_landed = active_flag == true,
                            can_see = can_see_ent,
                        },
                    }
                elseif pr == "lantern" and d2 <= 1024 then
                    local raw_lr = lantern_light_radius(ent, nearby_ents)
                    if can_see_ent and is_closer_ent(d2, ent, vis_lan_d2, vis_lan_ent) then
                        vis_lan_d2, vis_lan_ent, vis_lan_r = d2, ent, raw_lr
                    end
                    if is_closer_ent(d2, ent, any_lan_d2, any_lan_ent) then
                        any_lan_d2, any_lan_ent, any_lan_r = d2, ent, raw_lr
                    end
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 2, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                            r = r2(raw_lr), is_damaging = false,
                            is_light_source = raw_lr > 0.5,
                            is_active_or_landed = raw_lr > 0.5,
                            is_interactable = (d2 <= 12.25 and can_see_ent),
                            can_see = can_see_ent, vis = can_see_ent,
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
                                id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                                r = r2(raw_lr > 0 and raw_lr or 2.0), is_damaging = false,
                                is_light_source = lit_torch,
                                is_active_or_landed = landed,
                                is_interactable = (landed and d2 <= 12.25 and can_see_ent),
                                can_see = can_see_ent, landed = landed,
                            },
                        }
                    end
                elseif combat_fissures[pr] and d2 <= 1024 then
                    local raw_lr = read_light_radius(ent.Light)
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 1, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                            r = 5.5, is_damaging = false,
                            is_light_source = raw_lr > 0.5,
                            is_active_or_landed = raw_lr > 0.5,
                            can_see = can_see_ent,
                        },
                    }
                    if pr == "nightmarelight" and d2 <= 600.25 then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(1.0) or 1.0
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif combat_web_zones[pr] and d2 <= 1024 then
                    local web_destructible = (pr:sub(1, 9) == "spiderden")
                    raw_hazards[#raw_hazards + 1] = {
                        tier = 3, d2 = d2, guid_num = guid_num,
                        rec = {
                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                            r = combat_web_zones[pr], is_damaging = false,
                            is_light_source = false, is_active_or_landed = true,
                            is_destructible = web_destructible, destructible = web_destructible, can_see = can_see_ent,
                        },
                    }
                    if d2 <= 600.25 and pr ~= "dropperweb" then
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(0.75) or 0.75
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif combat_ambient_lights[pr] and d2 <= 600.25 then
                    local raw_lr = read_light_radius(ent.Light)
                    if d2 <= 324 and (raw_lr > 0.5 or pr == "lava_pond") then
                        raw_hazards[#raw_hazards + 1] = {
                            tier = 3, d2 = d2, guid_num = guid_num,
                            rec = {
                                id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                                r = r2(raw_lr > 0 and raw_lr or 3.0), is_damaging = pr == "lava_pond",
                                is_light_source = raw_lr > 0.5, is_active_or_landed = true,
                                can_see = can_see_ent,
                            },
                        }
                    end
                    if pr == "lava_pond" or pr == "campfire" or pr == "firepit" or pr == "pigtorch" or pr:sub(1, 9) == "mushtree_" then
                        local def_r = (pr == "lava_pond") and 2.0 or (pr:sub(1, 9) == "mushtree_" and 0.5 or 0.4)
                        local rad = ent.GetPhysicsRadius and ent:GetPhysicsRadius(def_r) or def_r
                        if rad > 0.05 then solid_obs[#solid_obs + 1] = {ex, ez, rad + 0.5} end
                    end
                elseif combat_gear_prefabs[pr] and not ent:HasTag("animal") and not ent:HasTag("bird") and d2 <= 1024 then
                    -- P0-5: Dropped gear lives EXCLUSIVELY in frame.loot (Block 5) + receipt dropped_gear, never evicting frame.hazards[12]!
                    if d2 <= 144 then
                        dropped_gear[#dropped_gear + 1] = {target_id = id_str, prefab = pr, x = r2(ex), z = r2(ez)}
                    end
                    seen_loot_ids[id_str] = true
                    raw_loot[#raw_loot + 1] = {
                        tier = 0, kind = 0, d2 = d2, guid_num = guid_num,
                        id = id_str, prefab = pr, x = ex, z = ez,
                        dropped_gear = true, urgent = false, wanted = true,
                        edible = false, meat_edible = false, stackable = false, can_see = can_see_ent,
                    }
                elseif pr ~= "minotaur" and not ent:HasTag("player") and not ent:HasTag("FX") then
                    local mob_combat = ent.replica and ent.replica.combat
                    local is_goal = combat_rl.target_set[id_str] == true
                    local stance = crl_mob_stance(id_str, pr)
                    local targeting_now = (mob_combat and mob_combat.GetTarget and mob_combat:GetTarget() == player) == true
                    local is_charged_goat = (pr == "lightninggoat") and (
                        ent:HasTag("charged") == true
                        or ent:HasTag("electricdamageimmune") == true
                        or (ent.AnimState and ent.AnimState.GetBuild and ent.AnimState:GetBuild() == "lightning_goat_shocked_build")
                    )
                    local is_hostile_now = stance == "hostile" or ent:HasTag("hostile") == true or ent:HasTag("werepig") == true
                        or is_charged_goat
                        or (pr == "pigman" and ent:HasTag("monster") == true)
                        or (pr == "monkey" and ent:HasTag("nightmare") == true)
                        or combat_aggressive_prefabs[pr] == true
                    local is_structure = ent:HasTag("structure") == true or ent:HasTag("hive") == true or ent:HasTag("wall") == true
                    local is_ambient_passive = (pr == "butterfly" or pr == "mole" or (pr == "bee" and not ent:HasTag("scarytoprey")))
                        and not is_goal and not targeting_now and not is_hostile_now and not ent:HasTag("attack")
                    -- Live sim-to-real fix: exclude structures/hives, ambient birds/rabbits, and peaceful non-goal
                    -- butterflies/bees/moles from frame.mobs so meadow wildlife never hijacks pointer attacks.
                    local is_mob = (not is_structure or is_goal) and (not is_ambient_passive) and (
                        combat_rl_species[pr]
                        or (mob_combat ~= nil and (is_goal or targeting_now or is_hostile_now or ent:HasTag("monster")))
                    )
                    if is_mob then
                        local is_dead = ent:HasTag("isdead") == true
                        local is_franken = (pr == "pigman" and ent:HasTag("monster") == true)
                        if is_dead then
                            if combat_rl.tracked_mobs[id_str] then
                                record_kill(id_str, pr, is_franken)
                            end
                            -- Build 768999 freezable.lua:15-19: icehound death applies +2 coldness within 4.0u (-1 every 3.0s = 6.0s total).
                            if pr == "icehound" and d2 <= 16.0 and not combat_rl.icehound_deaths[id_str] then
                                combat_rl.icehound_deaths[id_str] = true
                                combat_rl.coldness = math.min(4, (combat_rl.coldness or 0) + 2)
                                combat_rl.cold_next_decay = t + 3.0
                            end
                        else
                            if d2 <= 1024 or is_goal then -- 32u unified scan cap (CX-M6); keep explicit goal targets visible up to FindEntities scan radius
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
                                if not is_normal_monkey and (targeting or is_werepig or is_franken or is_charged_goat or (pr == "monkey" and is_nightmare) or combat_aggressive_prefabs[pr]) then
                                    is_hostile = true
                                end
                                if stance == "hostile" then is_hostile = true
                                elseif stance == "ignore" then is_hostile = false end
                                local an, af = detect_anim(ent, combat_mob_anims)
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
                                -- Exact Rust mobs.rs (lines 246, 455, 1411, 1417) is_variant_special parity.
                                local is_variant = is_franken or is_beardlord or is_charged_goat
                                    or pr == "knight_nightmare" or pr == "bishop_nightmare" or pr == "rook_nightmare"
                                    or ((pr == "slurtle" or pr == "snurtle") and is_shell)
                                    or (pr == "bee" and is_scary)
                                    or (pr == "beefalo" and (is_scary or ent:HasTag("hostile") == true))

                                local prev_tr = combat_rl.tracked_mobs[id_str]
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
                                        shell = is_shell, scarytoprey = is_scary,
                                        variant = is_variant,
                                    },
                                }
                            end
                        end
                    elseif not combat_is_inv_item(ent) and d2 <= 600.25 then
                        -- General obstacles for both clr16 (<= 24.5u = 20u + 4.5u max_r) and Tier 4 hazard tokens (<= 14u).
                        local is_pond = combat_water_ponds[pr] == true
                        local is_perm = combat_permanent_barriers[pr] == true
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
                                if d2 <= 196 then -- <= 14u for hazard token
                                    raw_hazards[#raw_hazards + 1] = {
                                        tier = 4, d2 = d2, guid_num = guid_num,
                                        rec = {
                                            id = id_str, prefab = pr, x = r2(ex), z = r2(ez),
                                            r = r2(rad), is_damaging = false, is_light_source = false,
                                            is_active_or_landed = true,
                                            is_destructible = (not is_perm and not is_pond),
                                            destructible = (not is_perm and not is_pond),
                                            is_water = is_pond,
                                            can_see = can_see_ent,
                                        },
                                    }
                                end
                            end
                        end
                    elseif combat_is_inv_item(ent) and not ent:HasTag("animal") and not ent:HasTag("bird")
                        and not ent:HasTag("activeprojectile") and d2 <= 1024 then
                        cur_ground_ids[id_str] = true
                        inv_item_cands[#inv_item_cands + 1] = {
                            ent = ent, id = id_str, guid_num = guid_num, prefab = pr,
                            x = ex, z = ez, d2 = d2, can_see = can_see_ent,
                        }
                    end
                end
            end
        end

        -- CX-M3: Only credit kill on observed death (`isdead` or observed `death` anim), never raw vanish/head-latch/despawn!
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

        -- Classify loose ground inventory items AFTER frog_seen_at update so entity scan order never matters!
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
                -- P0-5: Capture frog-stolen inventory items within 12u exclusively in frame.loot (kind=0) + receipt dropped_gear!
                dropped_gear[#dropped_gear + 1] = {target_id = id_str, prefab = pr, x = r2(ex), z = r2(ez)}
            end
            local in_opt = (combat_rl.want_loot_optional_set and combat_rl.want_loot_optional_set[pr] == true) == true
            local is_urgent = lm_urgent and (combat_rl.want_loot_urgent_set and combat_rl.want_loot_urgent_set[pr] == true) == true
            local is_wanted = (frog_stolen == true) or is_urgent or (lm_wanted and in_opt) or (lmode == "all_drops")
            local is_supply = combat_supply_prefabs[pr] == true
            local l_tier, l_kind = nil, nil
            if frog_stolen then l_tier, l_kind = 0, 0
            elseif is_urgent then l_tier, l_kind = 1, 1
            elseif (lm_wanted and in_opt) or (lmode == "all_drops" and not is_supply) then l_tier, l_kind = 2, 2
            elseif is_supply and (lmode == "all_drops" or is_wanted) then l_tier, l_kind = 3, 3 end
            if l_tier ~= nil then
                seen_loot_ids[id_str] = true
                local is_stk = (ent.replica and ent.replica.stackable ~= nil)
                    or (ent.HasTag and ent:HasTag("stackable") == true)
                    or is_supply
                raw_loot[#raw_loot + 1] = {
                    tier = l_tier, kind = l_kind, d2 = d2, guid_num = guid_num,
                    id = id_str, prefab = pr, x = ex, z = ez,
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

        -- Sort mobs deterministically and cap to 16.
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

        -- Sort hazards by priority tier and cap to 12.
        table.sort(raw_hazards, function(a, b)
            if a.tier ~= b.tier then return a.tier < b.tier end
            if math.abs(a.d2 - b.d2) > 1e-6 then return a.d2 < b.d2 end
            return a.guid_num < b.guid_num
        end)
        local hazards = {}
        for i = 1, math.min(12, #raw_hazards) do
            hazards[i] = raw_hazards[i].rec
        end

        -- Detect loot items picked up into inventory since the previous frame, strictly capped by
        -- per-prefab positive inventory count delta (never double-credit when 2 meats vanish and 1 was eaten!).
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
                    combat_rl.loot_collected[#combat_rl.loot_collected + 1] = {
                        target_id = rec.id, prefab = rec.prefab, kind = rec.kind,
                    }
                    recent[rec.id] = nil
                end
            end
            combat_rl.recent_vanished_loot = recent
        end
        local next_counts = {}
        for k, v in pairs(counts) do next_counts[k] = v end
        combat_rl.prev_inv_counts = next_counts

        -- Prune loot_first_seen for vanished entities and stamp all visible raw_loot candidates.
        for lid in pairs(combat_rl.loot_first_seen or {}) do
            if not seen_loot_ids[lid] then combat_rl.loot_first_seen[lid] = nil end
        end
        for _, it in ipairs(raw_loot) do
            if not combat_rl.loot_first_seen[it.id] then combat_rl.loot_first_seen[it.id] = t end
        end

        -- Sort loot deterministically by (priority_tier, dist, guid) and cap to 8 (`loot[8x12]`).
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
                    -- P1-5 rev11: 3-way diet + contested-loot parity (obs.rs = dataset.py = modmain.lua):
                    -- monkey_normal unaggroed <=10u (incl. non-edible), werepig <=10u even aggroed (edible),
                    -- pigman unaggroed <=10u (edible), hound* unaggroed <=30u (meat_edible ONLY),
                    -- spider* unaggroed <=10u (meat_edible ONLY).
                    if m.prefab == "monkey" and m.nightmare ~= true and not_targeting and md2 <= 100.0 then
                        contested = true; break
                    elseif it.edible then
                        local is_hound = m.prefab and m.prefab:find("hound") ~= nil
                        local is_spider = m.prefab and m.prefab:sub(1, 6) == "spider"
                        if m.werepig == true and md2 <= 100.0 then
                            contested = true; break
                        elseif it.meat_edible and is_hound and not_targeting and md2 <= 900.0 then
                            contested = true; break
                        elseif not_targeting and md2 <= 100.0 and (m.prefab == "pigman" or (it.meat_edible and is_spider)) then
                            contested = true; break
                        end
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
            if combat_backpack_prefabs[it.prefab] then
                inv_room = (main_free > 0) or (not body_prefab)
            else
                inv_room = (free_slots > 0) or (it.stackable == true and iv.stackable_room[it.prefab] == true)
            end
            local can_pickup_now = (it.d2 <= 64.0) and (it.can_see == true) and inv_room
            loot_arr[i] = {
                id = it.id, prefab = it.prefab, x = r2(it.x), z = r2(it.z),
                kind = it.kind, kind_id = it.kind, dropped_gear = it.dropped_gear, urgent = it.urgent, wanted = it.wanted,
                can_pickup_now = can_pickup_now, contested_by_mob = contested,
                edible_by_mobs = it.edible, in_fire_danger = in_fire,
                can_see = it.can_see, age_s = r2(age_s),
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

        -- Ground lantern fuel estimate (same client-visible radius rule as build_arena_frame).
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

        if is_frozen then
            combat_rl.coldness = 0
            combat_rl.cold_next_decay = nil
        end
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

        local lmode = combat_rl.loot_mode or "urgent_only"
        local lm_urgent = (lmode == "urgent_only" or lmode == "wanted" or lmode == "all_drops")
        local lm_wanted = (lmode == "wanted" or lmode == "all_drops")
        local goal_ids, g_urgent, g_optional = {}, {}, {}
        for i, gid in ipairs(combat_rl.target_ids or {}) do goal_ids[i] = gid end
        if lm_urgent then
            for i, pr in ipairs(combat_rl.want_loot_urgent or {}) do g_urgent[i] = pr end
        end
        if lm_wanted then
            for i, pr in ipairs(combat_rl.want_loot_optional or {}) do g_optional[i] = pr end
        end

        local p_rec = {
            x = r2(px), z = r2(pz), vx = r2(pvx), vz = r2(pvz), rot = r2(player.Transform:GetRotation() or 0),
            move_speed_mult = eqs.move_speed_mult,
            hp = r2(hp_cur), max_hp = r2(hp_max), hun = r2(hun_cur), san = r2(san_cur),
            wetness = r2(wet_pct),
            busy = is_busy, moving = is_moving, mv = is_moving,
            attacking = is_attacking, atk = is_attacking,
            crafting = crafting_now, flinching = (panim == "hit" or panim == "hit_darkness"),
            electrocuted = is_electrocuted, frozen = is_frozen,
            coldness = r2(cold_val), in_cold_chill = cold_val > 0,
            in_light = is_in_light, lit = is_in_light,
            light_val = r2(lval), lval = r2(lval),
            glow_rem = (eqs.glow_rem and eqs.glow_rem > 0) and r2(eqs.glow_rem) or nil,
            fire_dmg = is_fire_dmg, on_road = is_on_road, on_web = is_on_web,
            carrying_meat = iv.carrying_meat,
            head_slurper = head_slurper, slurper_head = head_slurper,
            wearing_backpack = wearing_backpack,
            is_insulated = eqs.is_insulated,
            head_insulated = eqs.head_insulated,
            body_insulated = eqs.body_insulated,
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
            inv = {
                free_slots = free_slots,
                items = iv.items,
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
                bulb_cnt = iv.bulb_cnt, torch_cnt = iv.torch_cnt, glow_cnt = iv.glow_cnt,
                quick_heal_cnt = iv.quick_heal_cnt, meat_heal_cnt = iv.meat_heal_cnt, slow_heal_cnt = iv.meat_heal_cnt,
                panflute_uses = iv.panflute_uses,
                can_craft_torch = cr.torch,
                can_craft_footballhat = cr.hat, can_craft_hat = cr.hat,
                can_craft_armorwood = cr.armorwood, can_craft_armorgrass = cr.armorgrass,
                can_craft_head_armor = cr.head_armor, can_craft_body_armor = cr.body_armor,
                can_craft_weapon = cr.weapon, can_craft_hambat = cr.hambat, can_craft_spear = cr.spear,
                can_craft_axe = cr.axe, can_craft_pickaxe = cr.pickaxe, best_craft_weapon_dmg = r2(cr.best_weapon_dmg),
                torch_skill = has_torch_toss,
                grass_cnt = counts.cutgrass or 0, twigs_cnt = counts.twigs or 0,
                rope_cnt = counts.rope or 0, skin_cnt = counts.pigskin or 0, log_cnt = counts.log or 0,
                flint_cnt = counts.flint or 0, meat_cnt = counts.meat or 0, marble_cnt = counts.marble or 0,
            },
            clr16 = rays16,
            rays16 = rays16,
        }

        return {
            schema_version = "combat_v2",
            session = session, combat_gen = combat_rl.gen or 0, t = G.walltime(), sim_t = r2(t), seq = frame_seq, lc = lc,
            world = {
                shard = w_shard, phase = w_phase, full_moon = w_full_moon,
                nightmare_phase = ws.nightmare_phase, day = ws.day, season = ws.season,
            },
            goal = {
                mode = combat_rl.mode or "defend_only",
                target_ids = goal_ids,
                flee_dx = r3(combat_rl.flee_dx or 0),
                flee_dz = r3(combat_rl.flee_dz or 0),
                flee_bearing = combat_rl.has_flee_bearing and {x = r3(combat_rl.flee_dx or 0), z = r3(combat_rl.flee_dz or 0)} or nil,
                has_flee_bearing = combat_rl.has_flee_bearing == true,
                allow_heal = combat_rl.allow_heal == true,
                heal_allowed = combat_rl.allow_heal == true,
                allow_craft = combat_rl.allow_craft == true,
                allow_incombat_craft = combat_rl.allow_craft == true,
                allow_panflute = combat_rl.allow_panflute == true,
                preserve_backpack = combat_rl.preserve_backpack == true,
                loot_mode = lmode,
                loot_mode_urgent = lm_urgent,
                loot_mode_wanted = lm_wanted,
                want_loot_urgent = g_urgent,
                want_loot_optional = g_optional,
                max_hits_abort = combat_rl.max_hits_abort,
                time_budget_rem = r2(rem_s),
            },
            p = p_rec,
            mobs = mobs,
            hazards = hazards,
            loot = loot_arr,
            rpcs = rpcs,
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
            if prev_h and combat_weapon_restore[prev_h] then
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
            if combat_rl.last_move ~= move or combat_rl.pursuing or not player:HasTag("moving") then
                G.SendRPCToServer(G.RPC.DirectWalking, dx, dz)
            end
            combat_rl.last_move = move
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
        if not combat_rl.rtt_max_ms or ms_r > combat_rl.rtt_max_ms then
            combat_rl.rtt_max_ms = ms_r
        end
        combat_rl.rtt_count = (combat_rl.rtt_count or 0) + 1
        local idx = ((combat_rl.rtt_head or 0) % 64) + 1
        combat_rl.rtt_head = idx
        combat_rl.rtt_samples = combat_rl.rtt_samples or {}
        combat_rl.rtt_samples[idx] = ms_r
    end
    local function crl_rtt_stats()
        local arr = combat_rl.rtt_samples or {}
        local n = #arr
        if n == 0 then
            return {samples = 0, last_ms = nil, p50_ms = nil, max_ms = nil}
        end
        local sorted = {}
        for i = 1, n do sorted[i] = arr[i] end
        table.sort(sorted)
        local p50
        if (n % 2) == 1 then
            p50 = sorted[(n + 1) / 2]
        else
            p50 = r2((sorted[n / 2] + sorted[n / 2 + 1]) * 0.5)
        end
        return {
            samples = combat_rl.rtt_count or n,
            last_ms = combat_rl.rtt_last_ms,
            p50_ms = p50,
            max_ms = combat_rl.rtt_max_ms,
        }
    end

    local function crl_is_neural_backend(b)
        return b == "rl" or b == "lua"
    end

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
        if combat_rl.lua_engine and combat_rl.lua_shard == want_shard then
            return combat_rl.lua_engine, nil
        end
        if combat_rl.lua_engine and combat_rl.lua_shard ~= want_shard then
            crl_unload_lua_engine()
        end
        if not combat_rl.lua_mod then
            local cand = crl_lookup_global("DST_MCP_CombatLua", function() return DST_MCP_CombatLua end)
            if type(cand) ~= "table" or type(cand.create_engine) ~= "function" then cand = nil end
            local last_err = nil
            if not cand and modimport then
                local ok_m, res_m = pcall(modimport, "scripts/dst_mcp/combat_lua_runtime.lua")
                if ok_m then
                    if type(res_m) == "table" and type(res_m.create_engine) == "function" then
                        cand = res_m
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
                if ok_r and type(res_r) == "table" and type(res_r.create_engine) == "function" then
                    cand = res_r
                elseif not ok_r and not last_err then
                    last_err = tostring(res_r)
                end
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
                if type(res_wm) == "table" and type(res_wm.obs_schema_version) == "string" then
                    spec = res_wm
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
                if type(res_w) == "table" and type(res_w.obs_schema_version) == "string" then
                    spec = res_w
                else
                    local g_w = crl_lookup_global("DST_MCP_CombatLuaWeights", function() return DST_MCP_CombatLuaWeights end)
                    if type(g_w) == "table" and type(g_w.obs_schema_version) == "string" then spec = g_w end
                end
            elseif not w_err then
                w_err = tostring(res_w)
            end
            crl_clear_weight_global()
            if G.package and type(G.package.loaded) == "table" then
                G.package.loaded["dst_mcp/" .. file_base] = nil
            end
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
                ready = true,
                shard = combat_rl.lua_shard,
                arch_variant = inf.arch_variant,
                actor_params = inf.actor_params,
                weights_sha256 = inf.weights_sha256,
                policy_hz = inf.policy_hz,
                load_ms = r2(inf.load_ms),
                obs_schema_version = inf.obs_schema_version,
                obs_schema_hash = inf.obs_schema_hash,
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
        local loot_collected, rem_wanted, crafts = {}, {}, {}
        for i, l in ipairs(combat_rl.loot_collected or {}) do loot_collected[i] = l end
        for i, l in ipairs(combat_rl.last_remaining_wanted_loot or {}) do rem_wanted[i] = l end
        for i, c in ipairs(combat_rl.crafts_performed or {}) do crafts[i] = c end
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
            displaced_backpack_id = combat_rl.displaced_backpack_id,
            suspended_command_id = combat_rl.suspended_command_id,
            backend = combat_rl.backend,
            rtt = crl_rtt_stats(),
            lua = combat_rl.backend == "lua" and crl_lua_status() or nil,
        }
    end

    local function crl_outcome_from_reason(reason, explicit_outcome)
        if type(explicit_outcome) == "string" and #explicit_outcome > 0 then
            return explicit_outcome
        end
        local r = tostring(reason or "")
        if r == "player_dead" or r == "player_died" or r == "death" or r == "lifecycle=ghost" then
            return "death"
        end
        if r == "time_budget_expired" or r == "timeout" then
            return "timeout"
        end
        if r == "max_hits_abort" or r == "aborted" then
            return "aborted"
        end
        if r == "targets_lost" then
            return "targets_lost"
        end
        if r == "escaped_pursuit" or r == "pursuit_dropped" or r == "escaped" then
            return "escaped"
        end
        if r == "targets_cleared" or r == "targets_eliminated" or r == "hostiles_cleared"
            or r == "threat_cleared" or r == "threats_cleared" or r == "cleared" then
            return "cleared"
        end
        if r:sub(1, 10) == "lifecycle=" or r == "cancelled" or r == "manual_takeover" or r == "stopped_by_agent" then
            return "cancelled"
        end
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
        local released = combat and (combat.orphaned or combat.release_requested) and not combat.encounter
        pcall(combat_rl.stop, reason, true)
        if released then
            combat.owner_id, combat.orphaned, combat.release_requested = nil, false, nil
            sync_combat_loop()
        end
        if job_id and active and active.id == job_id then
            local ok_status = (outcome == "cleared" or outcome == "escaped" or outcome == "policy_handoff") and "succeeded"
                or (outcome == "cancelled" and "cancelled" or "failed")
            local err_msg = ok_status == "succeeded" and nil or (reason or outcome)
            finish(job_id, ok_status, receipt, err_msg)
        elseif suspended_id and active and active.id == suspended_id then
            if released then
                finish(active.id, "cancelled", nil, "Owner released after local defense")
            elseif outcome ~= "death" and outcome ~= "timeout" and outcome ~= "cancelled" then
                resume_after_combat = {encounter = {suspended_at = now()}, deadline = now() + 4, next_try = now()}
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
                    local spec = combat_fx_hazards[ent.prefab]
                    if spec then
                        local ex, ey, ez = ent.Transform:GetWorldPosition()
                        local act = spec.active
                        if ent.prefab == "cavein_boulder" and (not ey or ey <= 0.3) then act = false end
                        if hazard_threatens(ent.prefab, ex - px, ez - pz, spec.r, act) then
                            return true
                        end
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
            -- Fatal / timeout / explicit abort or cancellation replies terminate immediately.
            if h_outcome == "death" or h_outcome == "timeout" or h_outcome == "cancelled" or h_outcome == "aborted" then
                crl_finish_encounter(h_outcome, h_reason)
                return true
            end
            -- P0-B: Non-fatal async handoff_ready MUST pass the exact same live-frame clearance,
            -- hazard/slurper/impairment vetoes, min active time, and 0.4s continuous clear_since gate!
            async_reason = h_reason
        end
        if not frame then return false end
        if slurper_latched or imminent_hazard then
            combat_rl.clear_since = nil
            return false
        end
        local mobs = frame.mobs or {}
        local px, pz = frame.p.x or 0, frame.p.z or 0
        local cleared, outcome, reason = false, "cleared", "threats_cleared"

        local function is_normal_monkey_rec(m)
            return m.prefab == "monkey" and m.nightmare ~= true
        end

        if mode == "engage_target" then
            local target_alive, close_pursuer = false, false
            for _, m in ipairs(mobs) do
                if not m.dead then
                    if combat_rl.target_set[m.id] then target_alive = true end
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    if not is_normal_monkey_rec(m) and (m.targeting or m.atk) and d2 <= 144 then close_pursuer = true end
                end
            end
            -- Never declare targets_eliminated if a goal target entity is still alive beyond the 32u frame cap!
            if not target_alive then
                for _, gid in ipairs(combat_rl.target_ids or {}) do
                    if not combat_rl.kills_set[gid] then
                        local gent = G.Ents and G.Ents[tonumber(gid)]
                        if gent and gent:IsValid() and not gent:HasTag("isdead") and not gent:HasTag("INLIMBO") then
                            target_alive = true
                            break
                        end
                    end
                end
            end
            if not target_alive and not close_pursuer then
                local all_killed = true
                for _, gid in ipairs(combat_rl.target_ids or {}) do
                    if not combat_rl.kills_set[gid] then all_killed = false; break end
                end
                if all_killed then
                    cleared, outcome, reason = true, "cleared", "targets_eliminated"
                else
                    cleared, outcome, reason = true, "targets_lost", "targets_lost"
                end
            end
        elseif mode == "clear_hostiles" then
            local any_hostile = false
            for _, m in ipairs(mobs) do
                if not m.dead and not is_normal_monkey_rec(m) and (m.hostile or m.targeting) then
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    if d2 <= 1296 then any_hostile = true; break end -- 0.22.5: 36u cap so kiting Bishops/Knights/Rooks to 28-34u never disengages early
                end
            end
            -- Also check live entities in 32..36u beyond build_combat_frame's 32u non-goal scan radius,
            -- mirroring build_combat_frame's exact structure / mob_policy / harmless sanity-shadow exclusions.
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
                                        or combat_aggressive_prefabs[ent.prefab] == true then
                                        hostile_now = true
                                    end
                                    if (hostile_now or targeting_now) and (not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, ent) == true) then
                                        any_hostile = true
                                        break
                                    end
                                end
                            end
                        end
                    end
                end
            end
            if not any_hostile then
                cleared, outcome, reason = true, "cleared", "hostiles_cleared"
            end
        elseif mode == "defend_only" then
            -- P1-11: Unified 3-way DefendOnly clear predicate (lib.rs = serve.py = modmain.lua):
            -- no awake non-ordinary-monkey targeting <= 22.0u (484) and no awake hostile <= 14.0u (196).
            local any_threat = false
            for _, m in ipairs(mobs) do
                if not m.dead and not m.sleeping and not is_normal_monkey_rec(m) then
                    local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                    if (m.targeting and d2 <= 484) or (m.hostile and d2 <= 196) then
                        any_threat = true; break
                    end
                end
            end
            if not any_threat then
                cleared, outcome, reason = true, "cleared", "threats_cleared"
            end
        elseif mode == "evade_and_escape" then
            -- SIM_SEMANTICS_REV=8 unified escape (matches lib.rs & serve.py 1:1):
            -- !elec_or_frozen, !slurper, !imminent_hazard, active_s >= 1.0 BEFORE clear_since accumulates,
            -- escaped_proj >= 6.0 along (flee_dx, flee_dz) when has_flee_bearing,
            -- no awake non-ordinary-monkey targeting <= 22.0u (484) and no awake hostile <= 14.0u (196),
            -- then >= 0.4s continuous clearance.
            if combat_rl.start_x == nil then combat_rl.start_x, combat_rl.start_z = px, pz end
            local active_s = t - (combat_rl.started_at or t)
            local bearing_ok = true
            if combat_rl.has_flee_bearing then
                local fdx, fdz = combat_rl.flee_dx or 0, combat_rl.flee_dz or 0
                local fmag = math.sqrt(fdx * fdx + fdz * fdz)
                if fmag > 1e-6 then
                    local proj = (px - (combat_rl.start_x or px)) * (fdx / fmag)
                        + (pz - (combat_rl.start_z or pz)) * (fdz / fmag)
                    bearing_ok = (proj >= 6.0)
                end
            end
            local pursuing_or_close = elec_or_frozen or (not bearing_ok) or (active_s < 1.0)
            if not pursuing_or_close then
                for _, m in ipairs(mobs) do
                    if not m.dead and not m.sleeping and not is_normal_monkey_rec(m) then
                        local d2 = ((m.x or 0) - px)^2 + ((m.z or 0) - pz)^2
                        if (m.targeting and d2 <= 484) or (m.hostile and d2 <= 196) then
                            pursuing_or_close = true; break
                        end
                    end
                end
            end
            if not pursuing_or_close then
                cleared, outcome, reason = true, "escaped", "pursuit_dropped"
            end
        end

        -- combat_v2: hold handoff while reachable urgent/wanted loot or dropped gear remains.
        -- Non-restartable 6.0s loot_hold_since latch: never resets on range/mob flicker;
        -- only refreshes on an actual new kill or confirmed loot pickup (hard capped at 15.0s total).
        local kills_n = #(combat_rl.kills_observed or {})
        local loot_n = #(combat_rl.loot_collected or {})
        if combat_rl.loot_hold_since ~= nil then
            if kills_n > (combat_rl.loot_hold_kills_n or 0) or loot_n > (combat_rl.loot_hold_loot_n or 0) then
                combat_rl.loot_hold_kills_n = kills_n
                combat_rl.loot_hold_loot_n = loot_n
                if not combat_rl.loot_hold_first_at or (t - combat_rl.loot_hold_first_at) < 15.0 then
                    combat_rl.loot_hold_since = nil
                end
            end
        end
        if cleared and mode ~= "evade_and_escape" then
            local has_pending_loot = false
            local free_s = (frame.p and frame.p.inv and frame.p.inv.free_slots) or 0
            local lmode = combat_rl.loot_mode or "urgent_only"
            if type(frame.loot) == "table" and #frame.loot > 0 then
                for _, it in ipairs(frame.loot) do
                    local high_prio = (it.dropped_gear == true)
                        or (lmode ~= "none" and it.urgent == true)
                        or ((lmode == "wanted" or lmode == "all_drops") and it.wanted == true)
                    if high_prio and it.can_see == true and not it.in_fire_danger then
                        local ld2 = ((it.x or 0) - px)^2 + ((it.z or 0) - pz)^2
                        if it.can_pickup_now == true or (ld2 <= 144.0 and free_s > 0) then
                            has_pending_loot = true; break
                        end
                    end
                end
            end
            -- rev 15 (#613/#649): hold handoff post-clear while Wilson's recoverable dropped lantern stays on the ground.
            local carrying_lantern = (frame.p and frame.p.inv and frame.p.inv.has_lantern == true) or false
            local wanted_lantern_id = combat_rl.dropped_lantern_id or ((not carrying_lantern) and combat_rl.ground_lantern_id or nil)
            if not has_pending_loot and free_s > 0 and wanted_lantern_id ~= nil and type(frame.hazards) == "table" then
                local gl_h = nil
                for _, h in ipairs(frame.hazards) do
                    if h.prefab == "lantern" and h.id == wanted_lantern_id then
                        gl_h = h; break
                    end
                end
                if gl_h and gl_h.can_see == true then
                    local ld2 = ((gl_h.x or 0) - px)^2 + ((gl_h.z or 0) - pz)^2
                    if ld2 <= 144.0 then
                        local gl_in_fire = false
                        for _, fh in ipairs(frame.hazards) do
                            if fh.prefab == "houndfire" or fh.prefab == "fire" then
                                if (((fh.x or 0) - (gl_h.x or 0))^2 + ((fh.z or 0) - (gl_h.z or 0))^2) <= 12.25 then
                                    gl_in_fire = true; break
                                end
                            end
                        end
                        if not gl_in_fire then has_pending_loot = true end
                    end
                end
            end
            if has_pending_loot then
                if not combat_rl.loot_hold_since then
                    combat_rl.loot_hold_since = t
                    combat_rl.loot_hold_first_at = combat_rl.loot_hold_first_at or t
                    combat_rl.loot_hold_kills_n = kills_n
                    combat_rl.loot_hold_loot_n = loot_n
                end
                local total_ok = (t - (combat_rl.loot_hold_first_at or t)) < 15.0
                if (t - combat_rl.loot_hold_since) < 6.0 and total_ok then
                    combat_rl.clear_since = nil
                    return false
                end
            end
        end

        local min_active_s = (mode == "evade_and_escape") and 1.0 or 0.3
        local clear_debounce_s = (mode == "clear_hostiles" and kills_n == 0) and 1.5 or 0.4
        if cleared then
            if not combat_rl.clear_since then combat_rl.clear_since = t end
            -- Require continuous clearance (0.4s normal; 1.5s for clear_hostiles with 0 kills so mid-kite range dips never exit early).
            if (t - combat_rl.clear_since) >= clear_debounce_s and (t - (combat_rl.started_at or 0)) >= min_active_s then
                local final_reason = (outcome == "targets_lost") and "targets_lost" or (async_reason or reason)
                crl_finish_encounter(outcome, final_reason)
                return true
            end
        else
            combat_rl.clear_since = nil
        end
        return false
    end

    -- Execute all 44 combat_v2 verbs (0..43) + move_17 purely via native SendRPCToServer.
    local function combat_rl_execute(resp, req_id)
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
        local panim = detect_anim(player, combat_player_anims)
        local busy = (ctrl and ctrl.IsBusy and ctrl:IsBusy() == true) or panim == "build_pre" or panim == "build_loop"
        local hands = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local head = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local body = inv.GetEquippedItem and inv:GetEquippedItem(G.EQUIPSLOTS.BODY)
        local active_item = inv.GetActiveItem and inv:GetActiveItem()

        -- Reconcile in-flight lantern refuel (verb 12) strictly from replicated evidence.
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

        -- Auto-clear cursor overflow (`active_item`) from full-inventory crafting.
        if active_item then
            if t >= (combat_rl.active_clear_cd or 0) then
                local a_arm = combat_armor_stats[active_item.prefab]
                local a_wpn = combat_weapon_stats[active_item.prefab]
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

        -- Finish 2-step TOSS_TORCH once torch equips into HANDS.
        if combat_rl.pending_toss then
            local pt = combat_rl.pending_toss
            if t > pt.expire then
                if pt.prev_hands and combat_weapon_restore[pt.prev_hands] and (not hands or hands.prefab == "torch") then
                    combat_rl.restore_hands = {prefab = pt.prev_hands, after = t, toss_confirm_by = t, attempts = 0}
                end
                combat_rl.pending_toss = nil
            elseif hands and hands.prefab == "torch" and not busy and G.ACTIONS.TOSS then
                if combat_rl.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); combat_rl.last_move = 0 end
                G.SendRPCToServer(G.RPC.RightClick, G.ACTIONS.TOSS.code, pt.x, pt.z, nil, nil, true, 0, nil, nil, nil, false)
                if pt.prev_hands and combat_weapon_restore[pt.prev_hands] then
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
        combat_rl.last_verb = verb

        -- Clear completed ground pickup pursuit (verbs 9=LANTERN, 11=TORCH, 36..43=PICKUP_LOOT).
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
                            target_id = pid_str,
                            prefab = pr_name,
                            kind = meta and meta.kind or nil,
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

        -- Restore previous weapon/lantern into HANDS after 2-step TOSS_TORCH; gate ATTACK until confirmed!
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
            local ground_pursuit = combat_rl.pursuing
                and (pv == 9 or pv == 11 or pv == 12 or (pv and pv >= 36 and pv <= 43))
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

        -- Drop stale pre-dispatch pipelined replies.
        if req_id and combat_rl.move_hold_req_id and req_id <= combat_rl.move_hold_req_id then return end

        if verb == 0 or (verb >= 20 and verb <= 35) then
            if crl_try_restore_hands(true) then return end
        end

        local function can_see(e) return not G.CanEntitySeeTarget or G.CanEntitySeeTarget(player, e) == true end

        if verb == 0 then
            if move == 0 then
                -- P1-8 + P1-E: Keep active in-flight ground pickup, refuel, or progressing melee attack approach
                -- alive across neutral (move=0, verb=0) steps until explicit move > 0, invalid target, or stall!
                if combat_rl.pursuing then
                    local pv = combat_rl.pursuing_verb
                    if pv == 12 then return end
                    if pv == 9 or pv == 11 or (pv and pv >= 36 and pv <= 43) then
                        local ptgt = combat_rl.pursuing_target
                        if ptgt and ptgt:IsValid() and not ptgt:HasTag("INLIMBO")
                            and (not combat_rl.pursuing_deadline or t < combat_rl.pursuing_deadline) then
                            return
                        end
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
                            if player:HasTag("attack")
                                or (combat_rl.pursuing_deadline and t < combat_rl.pursuing_deadline)
                                or progressing then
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

        -- Instant 0-tick abstract equip/detach verbs (1..7) execute alongside movement.
        if verb >= 1 and verb <= 7 then
            crl_apply_move(player, px, pz, move, dx, dz, req_id)
            if active_item or busy then return end
            if verb == 1 and crl_verb_ready(1, 0.25) then
                -- EQUIP_BEST_WEAPON: highest effective damage melee weapon (tie-break hits_rem, pct).
                local it, best_dmg, best_hits = combat_find_best_weapon(player)
                if it and G.ACTIONS.EQUIP then
                    local cur_st = hands and combat_weapon_stats[hands.prefab] or nil
                    local cur_is_melee = cur_st ~= nil and not cur_st.is_light and not cur_st.is_speed_tool
                    local cur_dmg, cur_hits = 0, 0
                    if cur_is_melee then cur_dmg, cur_hits = combat_weapon_eval(hands.prefab, combat_item_pct(hands)) end
                    if (not cur_is_melee) or (best_dmg > cur_dmg + 1e-6) or (math.abs(best_dmg - cur_dmg) <= 1e-6 and best_hits > cur_hits) then
                        combat_rl.restore_hands = nil
                        G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                    end
                end
            elseif verb == 2 and crl_verb_ready(2, 0.25) then
                -- P0-3 EQUIP_SPEED_ITEM: cane (1.25x) or ruins_bat (1.10x) when walk_speed_mult > current + 0.01.
                local it, best_mult = combat_find_speed_item(player)
                local cur_st = hands and combat_weapon_stats[hands.prefab] or nil
                local cur_mult = (cur_st and cur_st.speed_mult) or 1.0
                if it and best_mult > cur_mult + 0.01 and G.ACTIONS.EQUIP then
                    combat_rl.restore_hands = nil
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                end
            elseif verb == 3 and (not head or (head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow")) and crl_verb_ready(3, 0.25) then
                -- P0-3 + rev 13/14 EQUIP_BEST_HEAD_ARMOR: protect eyebrellahat while live body armor is equipped!
                local it, best_abs, best_pct = combat_find_best_armor(player, "head")
                if it and G.ACTIONS.EQUIP then
                    local head_ins = head and head.prefab == "eyebrellahat"
                    local body_as = (body and not combat_backpack_prefabs[body.prefab] and body.prefab ~= "yellowamulet" and body.prefab ~= "raincoat") and combat_armor_stats[body.prefab] or nil
                    local body_ok = (body_as ~= nil) and (combat_item_pct(body) > 0.0)
                    if not (head_ins and body_ok) then
                        local cur_as = (not head_ins and head) and combat_armor_stats[head.prefab] or nil
                        local cur_abs = cur_as and cur_as.absorb or 0
                        local cur_pct = (cur_as and head) and combat_item_pct(head) or 0
                        local should_swap = (not cur_as) or cur_pct <= 0.0
                            or (best_abs > cur_abs + 0.01)
                            or (best_abs >= cur_abs - 0.01 and cur_pct < 0.25 and best_pct > cur_pct + 0.15)
                        if should_swap then
                            G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it)
                        end
                    end
                end
            elseif verb == 4 and crl_verb_ready(4, 0.25) then
                -- P0-3 + rev 13/14 EQUIP_BEST_BODY_ARMOR: protect backpack, yellowamulet, and raincoat while live head armor is equipped!
                local it, best_abs, best_pct = combat_find_best_armor(player, "body")
                if it and G.ACTIONS.EQUIP then
                    local is_pack = body and combat_backpack_prefabs[body.prefab] == true
                    local is_special_body = body and (body.prefab == "yellowamulet" or body.prefab == "raincoat")
                    local head_as = (head and head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow" and head.prefab ~= "eyebrellahat") and combat_armor_stats[head.prefab] or nil
                    local head_ok = (head_as ~= nil) and (combat_item_pct(head) > 0.0)
                    local blocked_by_pack = (combat_rl.preserve_backpack == true) and is_pack and head_ok
                    local blocked_by_special = is_special_body and head_ok
                    if not blocked_by_pack and not blocked_by_special then
                        local cur_as = (not is_pack and not is_special_body and body) and combat_armor_stats[body.prefab] or nil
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
                -- DETACH_HEAD: Build 768999 Slurper UNEQUIP is 0-tick instant!
                if G.ACTIONS.UNEQUIP then
                    G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.UNEQUIP.code, head)
                elseif G.RPC.DropItemFromInvTile then
                    G.SendRPCToServer(G.RPC.DropItemFromInvTile, head, false)
                end
            elseif verb == 6 and (not hands or hands.prefab ~= "lantern") and crl_verb_ready(6, 0.25) then
                local it = combat_find_inv_best(player, {lantern = 1}, false, 0.001)
                if it and G.ACTIONS.EQUIP then combat_rl.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            elseif verb == 7 and (not hands or hands.prefab ~= "torch") and crl_verb_ready(7, 0.25) then
                local it = combat_find_inv_best(player, {torch = 1}, false, 0.001)
                if it and G.ACTIONS.EQUIP then combat_rl.restore_hands = nil; G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EQUIP.code, it) end
            end
            return
        end

        -- Pointer ATTACK(mob_slot_0..15): verbs 20..35 -> exact GUID from resp.target_id (or cached slot GUID).
        if verb >= 20 and verb <= 35 then
            if combat_rl.mode == "evade_and_escape" then
                crl_apply_move(player, px, pz, move, dx, dz, req_id)
                return
            end
            local slot_idx = verb - 19 -- 1..16
            local tid = (type(resp.target_id) == "string" or type(resp.target_id) == "number") and tostring(resp.target_id) or combat_rl.last_slot_guids[slot_idx]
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
                local can_chain = player:HasTag("attack") and dist2 <= melee_r * melee_r
                if busy and not can_chain then return end
                local is_neutral = combat_neutral_force[pr]
                    or (pr == "pigman" and not target:HasTag("werepig") and not target:HasTag("monster"))
                    or (pr == "monkey" and not target:HasTag("nightmare"))
                local force_atk = is_neutral == true
                if combat_rl.last_move ~= 0 then G.SendRPCToServer(G.RPC.StopWalking); combat_rl.last_move = 0 end
                if can_chain then
                    G.SendRPCToServer(G.RPC.AttackButton, target, force_atk, nil, false, true)
                elseif combat_rl.pursuing_id ~= target.GUID or not player:HasTag("moving") or t >= (combat_rl.atk_retry or 0) then
                    -- CX-M2: Pass noforce=true always (keeping controlmods=2 for neutral targets) so playercontroller approaches instead of swinging in place!
                    G.SendRPCToServer(G.RPC.LeftClick, G.ACTIONS.ATTACK.code, tx, tz, target, true, force_atk and 2 or 0, true, nil, nil, false)
                    combat_rl.atk_retry = t + 0.35
                end
                if combat_rl.tracked_mobs[tostring(target.GUID)] then
                    combat_rl.tracked_mobs[tostring(target.GUID)].was_attacked = true
                end
                crl_clear_pursuit()
                combat_rl.pursuing = true
                combat_rl.pursuing_id = target.GUID
                combat_rl.pursuing_verb = verb
                combat_rl.pursuing_target = target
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

        -- Pointer PICKUP_LOOT(loot_slot_0..7): verbs 36..43 -> exact GUID from resp.loot_target_id / last_loot_guids (<= 8.0u, 6t doshortaction).
        if verb >= 36 and verb <= 43 and not busy and not player:HasTag("attack") and t >= (combat_rl.verb_cd[verb] or 0) then
            local loot_idx = verb - 35 -- 1..8
            local lid = (type(resp.loot_target_id) == "string" or type(resp.loot_target_id) == "number") and tostring(resp.loot_target_id)
                or ((type(resp.target_id) == "string" or type(resp.target_id) == "number") and tostring(resp.target_id))
                or combat_rl.last_loot_guids[loot_idx]
            local l_ent = lid and G.Ents[tonumber(lid)] or nil
            local l_meta = lid and combat_rl.last_loot_meta and combat_rl.last_loot_meta[lid] or nil
            local lmode = combat_rl.loot_mode or "urgent_only"
            local lm_urgent = (lmode == "urgent_only" or lmode == "wanted" or lmode == "all_drops")
            local lm_wanted = (lmode == "wanted" or lmode == "all_drops")
            -- P0-2: Fail CLOSED when l_meta == nil and enforce exact <= 8.0u (64.0) + live inventory capacity!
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
                if combat_backpack_prefabs[pr_i] then return m_free > 0 or (body == nil) end
                local is_stk = (item_ent.replica and item_ent.replica.stackable ~= nil)
                    or (item_ent.HasTag and item_ent:HasTag("stackable") == true)
                    or (combat_supply_prefabs[pr_i] == true)
                return (m_free + ov_free_l) > 0 or (is_stk and has_stk_room)
            end
            if loot_allowed and l_ent and l_ent:IsValid() and l_ent.Transform and not l_ent:HasTag("INLIMBO")
                and not l_ent:HasTag("animal") and not l_ent:HasTag("bird")
                and can_see(l_ent) and has_live_room(l_ent) and G.ACTIONS.PICKUP then
                local ex, _, ez = l_ent.Transform:GetWorldPosition()
                if ((ex - px)^2 + (ez - pz)^2) <= 64.0 then -- exact <= 8.0u matching LOOT_INTERACT_RANGE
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
            -- DROP_LANTERN (#558 guard: >=1.0s cooldown after pickup + require >=1 visible mob so Wilson never drops lantern in empty clearings)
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
            -- PICKUP_LANTERN (#558 guard: >=1.0s cooldown after drop to break drop/pickup thrash; still allowed with 0 mobs for post-fight recovery)
            if t >= ((combat_rl.last_lantern_drop_t or -99) + 1.0) then
                local gl = rl_find_nearest(px, pz, 3.5, function(e) return e.prefab == "lantern" and can_see(e) end)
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
                    combat_rl.pursuing_deadline = prev_dl or (t + 2.5)
                    combat_rl.move_hold_req_id = combat_rl.req_id
                end
            end
        elseif verb == 10 and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[10] or 0) then
            -- TOSS_TORCH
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
                if combat_rl.restore_hands then
                    combat_rl.restore_hands.after = math.max(combat_rl.restore_hands.after, t + 0.25)
                end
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
            -- PICKUP_TORCH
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
            -- REFUEL_LANTERN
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
            -- EAT_GLOWBERRY: hard live guard against stack spam (never eat in daylight, while already glowing >22s,
            -- or while hands-free in stationary ground-lantern / ambient light outside evade_and_escape).
            local ws = world_state()
            local needs_light = (ws.shard == "caves") or (ws.phase == "night" and not ws.isfullmoon)
            local glow_rem_now = detect_player_glow_rem(player, px, pz, G.TheSim and G.TheSim:FindEntities(px, 0, pz, 4) or nil)
            local in_light_now = (player.IsInLight and player:IsInLight() == true)
                or (player.LightWatcher and player.LightWatcher.IsInLight and player.LightWatcher:IsInLight() == true)
            local hands_pf = hands and hands.prefab or nil
            local hands_free_lit = in_light_now and hands_pf ~= "lantern" and hands_pf ~= "torch" and combat_rl.mode ~= "evade_and_escape"
            local it = (needs_light and glow_rem_now <= 22.0 and not hands_free_lit)
                and combat_find_inv_best(player, combat_glow_foods, false, 0.20) or nil
            if it and G.ACTIONS.EAT then
                crl_verb_ready(13, 2.0)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.30
            end
        elseif verb == 14 and combat_rl.allow_heal and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[14] or 0) then
            -- EAT_HEAL_QUICK: strictly excludes blue_cap_cooked (-3 HP)!
            local it = combat_find_inv_best(player, combat_quick_heals, false, 0.20)
            if it and G.ACTIONS.EAT then
                crl_verb_ready(14, 0.45)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.30
            end
        elseif verb == 15 and combat_rl.allow_heal and not busy and not player:HasTag("attack") and not active_item and t >= (combat_rl.verb_cd[15] or 0) then
            -- EAT_HEAL_MEAT
            local it = combat_find_inv_best(player, combat_meat_heals, false, 0.20)
            if it and G.ACTIONS.EAT then
                crl_verb_ready(15, 0.65)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.EAT.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.45
            end
        elseif verb == 16 and combat_rl.allow_panflute and not busy and not active_item and t >= (combat_rl.verb_cd[16] or 0) then
            -- PLAY_PANFLUTE (allowed mid-attack!)
            local it = combat_find_inv_best(player, {panflute = 1}, false, 0.05)
            if it and G.ACTIONS.PLAY then
                crl_verb_ready(16, 1.2)
                crl_commit_non_loco(false)
                G.SendRPCToServer(G.RPC.UseItemFromInvTile, G.ACTIONS.PLAY.code, it)
                combat_rl.move_hold_req_id = combat_rl.req_id
                combat_rl.action_hold_until = t + 0.60
            end
        elseif (verb == 17 or verb == 18 or verb == 19) and combat_rl.allow_craft and not busy and not player:HasTag("attack") and t >= (combat_rl.verb_cd[verb] or 0) then
            -- Abstract field crafting: 17=CRAFT_TORCH, 18=CRAFT_ARMOR (footballhat>armorwood>armorgrass), 19=CRAFT_WEAPON (hambat>spear>axe>pickaxe).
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
                    -- P0-3 & #471: Field-craftable footballhat > armorwood > armorgrass ONLY (exclude armormarble,
                    -- recheck preserve_backpack, and NEVER craft when already wearing >=35% armor or carrying >=25% spare!).
                    local is_pack = body and combat_backpack_prefabs[body.prefab] == true
                    local is_special_body = body and (body.prefab == "yellowamulet" or body.prefab == "raincoat")
                    local head_as = (head and head.prefab ~= "slurper" and head.prefab ~= "bat_boss" and head.prefab ~= "bat_boss_shadow" and head.prefab ~= "eyebrellahat") and combat_armor_stats[head.prefab] or nil
                    local body_as = (not is_pack and not is_special_body and body) and combat_armor_stats[body.prefab] or nil
                    local head_pct_now = head_as and combat_item_pct(head) or 0.0
                    local body_pct_now = body_as and combat_item_pct(body) or 0.0
                    local has_usable_spare = false
                    local function chk_arm_spare(it)
                        if it and it:IsValid() and combat_armor_stats[it.prefab] and combat_item_pct(it) >= 0.25 then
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
                    -- #471: Never craft a weapon when Wilson already holds or carries a solid melee weapon (>=27 dmg, >15 hits).
                    local has_good_wpn = false
                    if hands and hands:IsValid() then
                        local hd, hh, hst = combat_weapon_eval(hands.prefab, combat_item_pct(hands))
                        if hst and not hst.is_light and not hst.is_speed_tool and hd >= 27.0 and hh > 15 then
                            has_good_wpn = true
                        end
                    end
                    if not has_good_wpn then
                        local function chk_wpn_spare(it)
                            if not (it and it:IsValid()) then return end
                            local wd, wh, wst = combat_weapon_eval(it.prefab, combat_item_pct(it))
                            if wst and not wst.is_light and not wst.is_speed_tool and wd >= 27.0 and wh > 15 then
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
                    -- Confirm crafts_performed strictly on actual inventory gain (not pre-RPC!).
                    combat_rl.pending_craft = {
                        recipe = rec_name, prev_count = counts[rec_name] or 0,
                        step = combat_rl.step or 0, started_at = t, deadline = t + 3.0,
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

    local function combat_rl_tick()
        if not combat_rl.active then return end
        local lc = lifecycle()
        if lc ~= "in_game" then
            if lc == "ghost" then
                crl_finish_encounter("death", "player_died")
            else
                crl_finish_encounter("cancelled", "left_world")
            end
            return
        end
        if (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused()) then
            if combat_rl.last_move ~= 0 or combat_rl.pursuing then
                crl_release_movement(false)
            end
            return
        end
        if rl_policy.active or (combat and combat.encounter) then return end
        if active and active.id ~= combat_rl.job_id and active.id ~= combat_rl.suspended_command_id then return end
        if G.SendRPCToServer ~= demo_rec.wrapped_fn then install_rpc_hook() end
        local t = now()
        if (combat_rl.last_move ~= 0 or combat_rl.pursuing or combat_rl.pending_toss ~= nil)
            and combat_rl.last_ok_at and (t - combat_rl.last_ok_at) >= 1.0 then
            crl_release_movement()
        end
        if combat_rl.backend ~= "lua" then
-- [[MCP_BRIDGE_BEGIN]]
            -- 0.20.5: Raise inflight_count cap 2 -> 4 so async tail latency never drops ticks.
            if combat_rl.inflight_count >= 4 and combat_rl.inflight_at and (t - combat_rl.inflight_at) < 1.5 then return end
            if combat_rl.inflight_at and (t - combat_rl.inflight_at) >= 1.5 then combat_rl.inflight_count = 0 end
-- [[MCP_BRIDGE_END]]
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

        -- Synchronous in-frame pure-Lua 5.1.4 int8 inference (zero external network calls).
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
            combat_rl.fail_streak = 0
            combat_rl.last_ok_at = now()
            combat_rl.last_applied = my_id
            local ok_exec, exec_err = pcall(combat_rl_execute, resp, my_id)
            if not ok_exec then
                local exec_msg = "combat_lua_execute_failed: " .. tostring(exec_err)
                report_error(exec_msg)
                crl_finish_encounter("cancelled", exec_msg)
            end
            return
        end
-- [[MCP_BRIDGE_BEGIN]]
        local ok, payload = pcall(json.encode_compliant, frame)
        if not ok or not payload then return end
        combat_rl.req_id = combat_rl.req_id + 1
        local my_id = combat_rl.req_id
        local my_gen = combat_rl.gen
        local sent_at = t
        combat_rl.inflight_count = combat_rl.inflight_count + 1
        combat_rl.inflight_at = t
        G.TheSim:QueryServer(combat_rl.url, function(body, success, status)
            if my_gen ~= combat_rl.gen then return end
            combat_rl.inflight_count = math.max(0, combat_rl.inflight_count - 1)
            local reply_t = now()
            if success and status == 200 then
                crl_record_rtt((reply_t - sent_at) * 1000.0)
            end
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
                    -- P0-B: Defer non-fatal async handoff to the next fresh 10Hz sampled frame
                    -- so callback delay can never satisfy 0.4s clear_since against cached last_frame.
                    combat_rl.pending_async_handoff = resp
                end
            end
            pcall(combat_rl_execute, resp, my_id)
        end, "POST", payload)
-- [[MCP_BRIDGE_END]]
    end

    local function crl_reset_encounter_stats()
        combat_rl.step = 0
        combat_rl.kills_observed = {}
        combat_rl.kills_set = {}
        combat_rl.loot_collected = {}
        combat_rl.loot_collected_set = {}
        combat_rl.crafts_performed = {}
        combat_rl.last_remaining_wanted_loot = {}
        combat_rl.ground_lantern_id = nil
        combat_rl.dropped_lantern_id = nil
        combat_rl.ground_torch_ids = {}
        combat_rl.dropped_gear = {}
        combat_rl.displaced_backpack_id = nil
        combat_rl.suspended_command_id = nil
        combat_rl.ambush_triggered = false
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
        if combat_rl.active or combat_rl.task then
            combat_rl.stop("superseded", true)
        end
        crl_reset_encounter_stats()
        if combat_rl.backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then
                report_error("combat_lua start failed: " .. tostring(lerr))
                combat_rl.activation_id = cfg.activation_id
                combat_rl.mode = cfg.mode or "defend_only"
                combat_rl.ambush_triggered = cfg.ambush_triggered == true
                combat_rl.last_receipt = crl_build_receipt("cancelled", "lua_policy_unavailable: " .. tostring(lerr))
                combat_rl.activation_id = nil
                combat_rl.ambush_triggered = false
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
        combat_rl.allow_heal = cfg.allow_heal ~= false
        combat_rl.allow_craft = cfg.allow_craft ~= false
        combat_rl.allow_panflute = cfg.allow_panflute ~= false
        combat_rl.preserve_backpack = cfg.preserve_backpack ~= false
        combat_rl.loot_mode = "urgent_only"
        combat_rl.max_hits_abort = nil
        crl_set_loot_cfg(cfg)
        combat_rl.timeout_seconds = tonumber(cfg.timeout_seconds) or 180
        combat_rl.url = cfg.url or combat_rl.url
-- [[MCP_BRIDGE_BEGIN]]
        combat_rl.url = combat_rl.url or "http://127.0.0.1:8769/act"
-- [[MCP_BRIDGE_END]]
        local def_hz = (combat_rl.backend == "lua")
            and ((combat_rl.lua_info and combat_rl.lua_info.policy_hz) or 15)
            or 10
        combat_rl.hz = math.min(20, math.max(5, tonumber(cfg.hz) or def_hz))
        combat_rl.activation_id = cfg.activation_id
        combat_rl.ambush_triggered = cfg.ambush_triggered == true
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
        combat_rl.refuel_completed_req_id = nil
        combat_rl.move_hold_req_id = nil
        combat_rl.pending_toss = nil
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
        install_rpc_hook()
        if combat_rl.task then combat_rl.task:Cancel(); combat_rl.task = nil end
        if G.TheGlobalInstance and G.TheGlobalInstance.DoStaticPeriodicTask then
            -- Exact 15.0 Hz (2 ticks = 1.85*FRAMES) or 10.0 Hz (3 ticks = 2.85*FRAMES) on DST's 30 Hz sim clock:
            -- avoids floating-point tick slip onto 3/4 ticks!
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
                    if combat_rl.active then
                        pcall(crl_finish_encounter, "cancelled", msg)
                    end
                end
            end)
        end
        sync_combat_loop()
        return true, nil
    end

    -- Thin client-side ambush trigger: engages defend_only locally when armed in neural ("rl"|"lua") mode
    -- and an attacking mob targets Wilson while MCP is idle or briefly disconnected.
    function combat_rl.check_ambush()
        if not crl_is_neural_backend(combat_rl.backend) or not combat_rl.ambush_armed or combat_rl.active then return false end
        if combat_rl.backend == "lua" and combat_rl.lua_error ~= nil and combat_rl.lua_shard == crl_current_shard() then return false end
        if rl_policy.active or (combat and combat.encounter) or lifecycle() ~= "in_game" then return false end
        if combat_rl.revoked_activation_id ~= nil then return false end
        local player = G.ThePlayer
        if not player or not player:IsValid() or not player.Transform then return false end
        local ctrl = player.components and player.components.playercontroller
        if ctrl and ctrl.IsEnabled and not ctrl:IsEnabled() then return false end
        local px, _, pz = player.Transform:GetWorldPosition()
        local ambush_target = nil
        for _, ent in ipairs(G.TheSim:FindEntities(px, 0, pz, 10.5)) do
            if ent and ent:IsValid() and ent ~= player and ent.Transform and ent.prefab ~= "minotaur"
                and ent.prefab ~= "butterfly" and ent.prefab ~= "mole"
                and (ent.prefab ~= "monkey" or ent:HasTag("nightmare"))
                and not ent:HasTag("INLIMBO") and not ent:HasTag("player") and not ent:HasTag("isdead")
                and not ent:HasTag("invisible") and not ent:HasTag("sleeping") then
                local mc = ent.replica and ent.replica.combat
                local targeting = mc and mc.GetTarget and mc:GetTarget() == player
                local stance = crl_mob_stance(tostring(ent.GUID), ent.prefab)
                if targeting and stance ~= "ignore" and stance ~= "safe"
                    and (ent:HasTag("attack") or ent:HasTag("hostile") or stance == "hostile" or combat_aggressive_prefabs[ent.prefab] or ent:HasTag("werepig") or ent:HasTag("monster")) then
                    ambush_target = ent
                    break
                end
            end
        end
        if not ambush_target then return false end
        if combat_rl.backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then
                combat_rl.ambush_armed = false
                report_error("combat_lua ambush disarmed: " .. tostring(lerr))
                sync_combat_loop()
                return false
            end
        end
        local suspended_id = nil
        if active and active.verb ~= "attack" then
            suspended_id = active.id
            pcall(stop_player)
        end
        local ok_s, serr = crl_start_loop({
            mode = "defend_only",
            target_ids = {},
            allow_heal = combat_rl.allow_heal,
            allow_craft = combat_rl.allow_craft,
            allow_panflute = combat_rl.allow_panflute,
            preserve_backpack = combat_rl.preserve_backpack,
            loot_mode = combat_rl.loot_mode,
            want_loot_urgent = combat_rl.want_loot_urgent,
            want_loot_optional = combat_rl.want_loot_optional,
            timeout_seconds = 90,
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
        local job_backend = (MCP_BRIDGE_INCLUDED and args and (args.backend == "lua" or args.backend == "rl")) and args.backend
            or ((MCP_BRIDGE_INCLUDED and crl_is_neural_backend(combat_rl.backend)) and combat_rl.backend or "lua")
        local url = nil
-- [[MCP_BRIDGE_BEGIN]]
        local port = tonumber(args and args.port) or 8769
        url = "http://127.0.0.1:" .. tostring(math.floor(port)) .. "/act"
-- [[MCP_BRIDGE_END]]
        combat_rl.backend = job_backend
        if job_backend == "lua" then
            local eng, lerr = crl_ensure_lua_engine()
            if not eng then error("combat_lua unavailable: " .. tostring(lerr)) end
        end
        local job_mode = (args and (args.mode == "engage_target" or args.mode == "clear_hostiles" or args.mode == "defend_only"))
            and args.mode or "engage_target"
        local job_targets = {}
        if args and type(args.target_ids) == "table" and #args.target_ids > 0 then
            for _, tid in ipairs(args.target_ids) do
                job_targets[#job_targets + 1] = tostring(tid)
            end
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
        combat_rl.inflight_count = 0
        combat_rl.fail_streak = 0
        combat_rl.refuel_completed_req_id = nil
        combat_rl.move_hold_req_id = nil
        combat_rl.action_hold_until = 0
        combat_rl.pending_refuel = nil
        combat_rl.pending_craft = nil
        combat_rl.frog_seen_at = nil
        combat_rl.frog_stolen_ids = {}
        combat_rl.recent_inv_losses = {}
        combat_rl.seen_ground_loot = {}
        combat_rl.disengaged_activation_id = nil
        combat_rl.loot_hold_since = nil
        combat_rl.loot_hold_first_at = nil
        combat_rl.rpcs = {}
        combat_rl.clear_since = nil
        combat_rl.pending_async_handoff = nil
        if was_active and reason ~= "disconnected" then
            crl_release_movement(true)
        else
            combat_rl.last_move = 0
            crl_clear_pursuit()
            combat_rl.pending_toss = nil
            combat_rl.restore_hands = nil
        end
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
            if job_id and active and active.id == job_id then
                finish(job_id, "cancelled", combat_rl.last_receipt, combat_rl.revoked_reason)
            end
        end
    end

    function combat_rl.sync(cfg)
        if type(cfg) ~= "table" then return end
        local disarm_act_id = type(cfg.disarm_activation_id) == "string" and #cfg.disarm_activation_id > 0 and cfg.disarm_activation_id or nil
        -- P0-D: Check scoped disarm BEFORE mutating backend/url/hz/flags so a stale scoped disarm
        -- can never corrupt or stop a newer/replacement combat_rl activation!
        if cfg.active ~= true and disarm_act_id ~= nil and combat_rl.active
            and combat_rl.activation_id ~= nil and combat_rl.activation_id ~= disarm_act_id then
            return
        end
        -- P0-4 + P1-2: Persistent bridge polling MUST NEVER clobber flags/backend/url/hz or stop an active
        -- job-owned (`dst_attack(backend="rl")`) or locally-triggered ambush encounter!
        -- Matching scoped disarm cleanly finishes active job_id and clears ambush_armed so it cannot re-trigger.
        if combat_rl.active and (combat_rl.job_id ~= nil or combat_rl.ambush_triggered == true) then
            if cfg.active ~= true and disarm_act_id ~= nil and disarm_act_id == combat_rl.activation_id then
                local job_id = combat_rl.job_id
                if combat_rl.ambush_triggered or cfg.ambush_armed == false then
                    combat_rl.ambush_armed = false
                end
                combat_rl.stop("disabled")
                if job_id and active and active.id == job_id then
                    finish(job_id, "cancelled", combat_rl.last_receipt, "Combat RL activation disarmed")
                end
            end
            return
        end
        -- Preserve `control.intent = "disengage"` across bridge sync polls for the same activation_id!
        local want_act_id = type(cfg.activation_id) == "string" and #cfg.activation_id > 0 and cfg.activation_id or nil
        if combat_rl.active and combat_rl.disengaged_activation_id ~= nil then
            if cfg.active == true and (want_act_id == nil or want_act_id == combat_rl.disengaged_activation_id) then
                return
            end
        end
        local prev_backend = combat_rl.backend
        if not MCP_BRIDGE_INCLUDED then
            combat_rl.backend = "lua"
        elseif cfg.backend == "rl" or cfg.backend == "lua" then
            combat_rl.backend = cfg.backend
        end
        if combat_rl.backend == "lua" then
            -- Pre-warm int8 RK engine once on backend="lua" sync so snapshot().lua reports weights provenance
            -- before arming and ambush triggers have 0 ms cold-start stall.
            crl_ensure_lua_engine()
        end
        local url_ok = false
-- [[MCP_BRIDGE_BEGIN]]
        if type(cfg.url) == "string" and cfg.url:find("^http://127%.0%.0%.1:%d+/act$") ~= nil then
            combat_rl.url = cfg.url
        end
        url_ok = type(combat_rl.url) == "string" and combat_rl.url:find("^http://127%.0%.0%.1:%d+/act$") ~= nil
-- [[MCP_BRIDGE_END]]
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
        if cfg.preserve_backpack ~= nil then combat_rl.preserve_backpack = cfg.preserve_backpack == true end
        crl_set_loot_cfg(cfg)

        local want_active = cfg.active == true and (combat_rl.backend == "lua" or url_ok)
        if not want_active then
            -- Do not kill a locally-triggered ambush or job-owned combat_rl encounter when bridge has active=false.
            if combat_rl.active and not combat_rl.ambush_triggered and not combat_rl.job_id then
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
        -- Never re-arm an activation_id that already completed and emitted its handoff receipt!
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
            mode = combat_rl.mode,
            hz = combat_rl.hz,
            activation_id = combat_rl.activation_id,
            revoked_activation_id = combat_rl.revoked_activation_id,
            revoked_reason = combat_rl.revoked_reason,
            suspended_command_id = combat_rl.suspended_command_id,
            step = combat_rl.step or 0,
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

    -- Expose internal combat frame builder for unit tests in sandbox if needed via combat_rl table.
    combat_rl.build_frame = build_combat_frame
    end)()
end

-- [[MCP_BRIDGE_BEGIN]]
local function exchange()
    local updated, update_error = pcall(update_action)
    if not updated then
        report_error(update_error)
        if active then
            if active.verb == "work" or active.verb == "attack" then prepare_emergency_light() end
            stop_player(); finish(active.id, "failed", nil, tostring(update_error))
        end
    end
    local t = now()
    if transport.inflight_since then
        if t - transport.inflight_since < 8 then return end
        transport.inflight_since = nil
        request_generation = request_generation + 1
        transport.failed("Local bridge response timed out; waiting to retry")
        return
    end
    if transport.retry_at and t < transport.retry_at then return end
    -- An actual crossing during a dodge counts for an intermediate waypoint.
    -- Leave movement with defense. The next click still needs its own command.
    if combat.encounter and active and active.verb=="move_to" and active.next_waypoint and not active.avoid_webs
        and combat:allows(active.owner_id) and not combat.release_requested and not combat.paused and lifecycle()=="in_game" then
        local x,_,z=G.ThePlayer.Transform:GetWorldPosition()
        if (x-active.x)^2+(z-active.z)^2<=1 and not visible_web(G.ThePlayer,x,z) then
            combat.encounter.next_waypoint=active.next_waypoint
            combat.route=nil
            finish(active.id,"succeeded",{x=x,z=z,during_defense=true})
        end
    end
    seq = seq + 1
    request_generation = request_generation + 1
    local generation = request_generation
    local sent_seq = seq
    local sent_results = #results
    local sample = {seq = sent_seq, watchdog_ms = watchdog_ms}
    local started = G.walltime()
    local observed, observation = pcall(observe)
    sample.observe_ms = (G.walltime() - started) * 1000
    if not observed then
        report_error(observation)
        observation = {lifecycle = lifecycle(), last_error = last_error, observation_failed = true}
    end
    viewer.safe = observed and observation.lifecycle == "in_game" and observation.player ~= nil
        and #observation.threats == 0 and observation.player.in_light == true
    if viewer.safe then
        local hands = observation.inventory.equipped[G.EQUIPSLOTS.HANDS]
        viewer.travel_light = observation.world and observation.world.shard == "caves" and
            (hands and portable_lights[hands.prefab] and (hands.percent or 0) > 0.10
            or stationary_light_at(observation.player.x, observation.player.z) ~= nil)
    end
    if not viewer.safe then viewer.close("unsafe") end
    local projected, projection = pcall(viewer.capture_projection)
    if not projected then
        viewer.close("projection_error")
        report_error("Viewer map projection: " .. tostring(projection))
        projection = nil
    end
    observation.viewer_map = {visible = viewer.widget ~= nil, count = viewer.count, last_close_reason = viewer.last_reason,
        last_duration = viewer.last_duration, travel_distance = viewer.travelled, capture = projection}
    started = G.walltime()
    local payload = json.encode_compliant({session = session, seq = seq, lifecycle = lifecycle(), observation = observation, results = results})
    sample.encode_ms = (G.walltime() - started) * 1000
    transport.inflight_since = now()
    local function handle_response(body, success, status)
        if generation ~= request_generation then return end
        transport.inflight_since = nil
        if not success or status ~= 200 then
            transport.failed("Local bridge unavailable")
            return
        end
        local ok, response = pcall(json.decode, body)
        if not ok or type(response) ~= "table" then transport.failed("Bridge returned invalid JSON"); return end
        if response.ack_seq ~= sent_seq then transport.failed("Bridge response did not acknowledge this observation"); return end
        if last_error == transport.error then last_error = nil end
        transport.error, transport.delay, transport.retry_at = nil, nil, nil
        last_ack = now()
        if map_unet.completed_result ~= nil and map_unet.sent_result_id == map_unet.completed_result.id then
            map_unet.last_completed_id = map_unet.completed_result.id
            map_unet.completed_result = nil
            map_unet.sent_result_id = nil
        end
        catalog.query = response.recipe_query
        catalog.watch = response.recipe_watch or {}
        if type(response.map_predict_query) == "table" and map_unet.accept_query then
            pcall(map_unet.accept_query, response.map_predict_query)
        elseif map_unet.active_id ~= nil and not tostring(map_unet.active_id):find("^cm%-map%-") and map_unet.abandon then
            pcall(map_unet.abandon)
        end
        if type(response.poi_watch) == "table" then
            local watch_list, watch_set = {}, {}
            for _, prefab in ipairs(response.poi_watch) do
                if type(prefab) == "string" and prefab ~= "" and not watch_set[prefab] then
                    watch_set[prefab] = true
                    watch_list[#watch_list + 1] = prefab
                    if #watch_list >= 64 then break end
                end
            end
            poi_watch.list, poi_watch.set = watch_list, watch_set
        end
        viewer.permitted = response.viewer_map_enabled == true
        viewer.capture_request = response.map_capture_id
        if viewer.capture_view and viewer.capture_view.id ~= viewer.capture_request then viewer.close("capture_ended") end
        if not viewer.permitted and not viewer.capture_request then viewer.close("permission_ended") end
        travel_camera.permitted = response.viewer_camera_enabled == true
        if not travel_camera.permitted then travel_camera.run = nil end
        if response.demo_record ~= nil then pcall(demo_rec.sync, response.demo_record) end
        if response.rl_policy ~= nil then pcall(rl_policy.sync, response.rl_policy) end
        if response.combat_mode ~= nil then
            local ok_cm, err_cm = pcall(combat_rl.sync, response.combat_mode)
            if not ok_cm then report_error("combat_rl sync failed: " .. tostring(err_cm)) end
        end
        if combat_rl.apply_control then pcall(combat_rl.apply_control, response.control) end
        combat:control(response.control)
        for _ = 1, sent_results do table.remove(results, 1) end
        if pending_join and sent_results > 0 then
            local joining = pending_join
            pending_join = nil
            G.TheGlobalInstance:DoStaticTaskInTime(0.05, function()
                local connected, result = pcall(G.c_connect, joining.host, joining.port, joining.password)
                if not connected or not result then
                    report_error("DST rejected the join request; authenticate in the main menu and check the local server")
                    finish(joining.id, "failed", nil, last_error)
                end
            end)
            return
        end
        if response.command and response.command ~= json.null then
            local executed, message = pcall(execute, response.command)
            if not executed then
                report_error(message)
                if not combat.encounter and not combat_rl.active then
                    stop_player()
                    if active and active.id ~= response.command.id then finish(active.id, "failed", nil, tostring(message)) end
                end
                finish(response.command.id or "invalid", "failed", nil, tostring(message))
            elseif message == true then
                -- Deliver the provisional MIGRATE receipt before the native shard reset.
                exchange()
            end
        end
    end
    local submitted = G.walltime()
    sample.watchdog_ticks_at_submit = watchdog_ticks
    G.TheSim:QueryServer(endpoint, function(body, success, status)
        local callback_started = G.walltime()
        -- This includes transport and scheduling delay, not just HTTP time.
        sample.response_ms = (callback_started - submitted) * 1000
        sample.watchdog_ticks_at_response = watchdog_ticks
        local processed, message = pcall(handle_response, body, success, status)
        sample.callback_ms = (G.walltime() - callback_started) * 1000
        if generation == request_generation then performance = sample end
        if not processed then
            report_error("Bridge response handling failed: " .. tostring(message))
            if active and not combat.encounter and not combat_rl.active then stop_player(); finish(active.id, "failed", nil, tostring(message)) end
        end
    end, "POST", payload)
    -- A long response with a short submit time means the server call returned
    -- promptly. A long submit time is evidence of a blocking native call.
    sample.query_submit_ms = (G.walltime() - submitted) * 1000
end
-- [[MCP_BRIDGE_END]]

-- Constant Mind — Standalone Pure-Lua Workshop UI & Unified Boss Router Wiring.
-- Runs cleanly in both dev-MCP and zero-HTTP standalone Workshop builds.
do
    (function()
        local function cm_load_mod(path, gname, getter)
            local cand = nil
            if G.rawget then
                local gv = G.rawget(G, gname)
                if type(gv) == "table" and type(gv.new) == "function" then cand = gv end
            end
            if not cand then
                local ok_v, v = pcall(getter)
                if ok_v and type(v) == "table" and type(v.new) == "function" then cand = v end
            end
            if not cand and modimport then
                local ok_m, res_m = pcall(modimport, path)
                if ok_m then
                    if type(res_m) == "table" and type(res_m.new) == "function" then
                        cand = res_m
                    else
                        local ok_g, gv = pcall(getter)
                        if ok_g and type(gv) == "table" and type(gv.new) == "function" then cand = gv end
                    end
                end
            end
            return cand
        end

        local function cm_get_mod_config(name)
            local ok_f, fn = pcall(function() return GetModConfigData end)
            if ok_f and type(fn) == "function" then
                local ok_v, v = pcall(fn, name)
                if ok_v then return v end
            end
            return nil
        end

        local function cm_add_class_post(cls, fn)
            local ok_f, add_fn = pcall(function() return AddClassPostConstruct end)
            if ok_f and type(add_fn) == "function" then
                pcall(add_fn, cls, fn)
                return true
            end
            return false
        end

        local cm_act_seq = 0
        local function next_act_id(prefix)
            cm_act_seq = cm_act_seq + 1
            return prefix .. "-" .. tostring(cm_act_seq)
        end

        local function cm_local_survey()
            if lifecycle() ~= "in_game" then return nil end
            local player = G.ThePlayer
            local map = G.TheWorld and G.TheWorld.Map
            if not (player and player:IsValid() and player.Transform and map) then return nil end
            local ws = world_state()
            if not ws or not ws.shard then return nil end
            local x, _, z = player.Transform:GetWorldPosition()
            local terrain = nil
            if player.CanSeePointOnMiniMap and player:CanSeePointOnMiniMap(x, 0, z) then
                local passable, overhang = land_passability(map, x, z)
                terrain = terrain_at(map, x, z, passable, overhang)
                if map.GetTileCenterPoint then
                    local cx, _, cz = map:GetTileCenterPoint(x, 0, z)
                    terrain.tile_center = {x = cx, z = cz}
                end
            end
            local samples, frontiers = survey_map(player, map, x, z, ws.id)
            local pois = {}
            if G.TheSim and G.TheSim.FindEntities then
                for _, ent in ipairs(G.TheSim:FindEntities(x, 0, z, 36) or {}) do
                    if ent and ent ~= player and ent:IsValid() and ent.Transform and ent.prefab
                        and not ent:HasTag("INLIMBO") and not ent:HasTag("isdead") and visible(ent) then
                        local ex, _, ez = ent.Transform:GetWorldPosition()
                        pois[#pois + 1] = {prefab = ent.prefab, x = ex, z = ez}
                    end
                end
            end
            if map_unet.observe then
                pcall(map_unet.observe, ws.id, ws.shard, terrain, samples, pois, {}, {}, player)
            end
            return {
                world_id = ws.id,
                shard = ws.shard,
                terrain = terrain,
                map_samples = samples,
                frontiers = frontiers,
                structures = pois,
                targets = {},
                watched_pois = {},
                player = player,
            }
        end

        function cm.init()
            if cm.initialized then return end
            cm.initialized = true
            local br_mod = cm_load_mod("scripts/dst_mcp/boss_router.lua", "DST_MCP_BossRouter", function() return DST_MCP_BossRouter end)
            local mo_mod = cm_load_mod("scripts/dst_mcp/ui_map_oracle.lua", "DST_MCP_UiMapOracle", function() return DST_MCP_UiMapOracle end)
            local ch_mod = cm_load_mod("scripts/dst_mcp/ui_combat_hud.lua", "DST_MCP_UiCombatHud", function() return DST_MCP_UiCombatHud end)
            if not (br_mod and mo_mod and ch_mod) then return end

            local mod_env = nil
            local ok_ge, ge = pcall(function() return G.getfenv and G.getfenv(1) end)
            if ok_ge and type(ge) == "table" then mod_env = ge end

            cm.boss_router = br_mod.new(G, {
                env = mod_env,
                visible = visible,
                is_boss_active = function() return rl_policy.active == true end,
                should_lazy_unload = function() return not MCP_BRIDGE_INCLUDED end,
                unload_boss_engine = function()
                    if rl_policy.unload_lua_engine then pcall(rl_policy.unload_lua_engine) end
                end,
                start_boss = function(boss_ent, boss_spec, opts)
                    if combat_rl.active and combat_rl.stop then pcall(combat_rl.stop, "switched_to_boss") end
                    rl_policy.revoked_activation_id = nil
                    rl_policy.revoked_reason = nil
                    rl_policy.sync({
                        active = true,
                        backend = "lua",
                        hz = 15,
                        activation_id = next_act_id("cm-boss"),
                    })
                    return rl_policy.active == true, rl_policy.revoked_reason
                end,
                start_general = function(target_ent, opts)
                    if rl_policy.active and rl_policy.stop then pcall(rl_policy.stop, "switched_to_general") end
                    combat_rl.revoked_activation_id = nil
                    combat_rl.revoked_reason = nil
                    local tids = target_ent and {tostring(target_ent.GUID)} or {}
                    combat_rl.sync({
                        active = true,
                        backend = "lua",
                        mode = (#tids > 0) and "engage_target" or "clear_hostiles",
                        target_ids = tids,
                        allow_heal = opts and opts.allow_heal ~= false,
                        allow_craft = opts and opts.allow_craft ~= false,
                        allow_panflute = opts and opts.allow_panflute ~= false,
                        activation_id = next_act_id("cm-fight"),
                    })
                    return combat_rl.active == true, combat_rl.revoked_reason
                end,
            })

            cm.hud = ch_mod.new(G, {
                get_mod_config = cm_get_mod_config,
                get_combat_ui_state = function()
                    return {
                        miniboss_active = rl_policy.active == true,
                        combat_active = combat_rl.active == true,
                        mode = combat_rl.mode,
                        passive_guard = combat_rl.ambush_armed == true,
                    }
                end,
                dispatch_fight = function(hovered, opts)
                    local player = G.ThePlayer
                    if not (player and player:IsValid()) then return end
                    cm.boss_router.dispatch_fight(player, hovered, opts)
                end,
                start_combat_mode = function(mode, opts)
                    local player = G.ThePlayer
                    if not (player and player:IsValid()) then return end
                    if mode == "clear_hostiles" and opts and opts.auto_switch ~= false then
                        local b_ent, b_spec = cm.boss_router.find_boss_for_fight(player, nil, true)
                        if b_ent and b_spec then
                            cm.boss_router.dispatch_fight(player, b_ent, opts)
                            return
                        end
                    end
                    if rl_policy.active and rl_policy.stop then pcall(rl_policy.stop, "switched_to_general") end
                    combat_rl.revoked_activation_id = nil
                    combat_rl.revoked_reason = nil
                    combat_rl.sync({
                        active = true,
                        backend = "lua",
                        mode = mode,
                        target_ids = {},
                        allow_heal = opts and opts.allow_heal ~= false,
                        allow_craft = opts and opts.allow_craft ~= false,
                        allow_panflute = opts and opts.allow_panflute ~= false,
                        activation_id = next_act_id("cm-" .. tostring(mode)),
                    })
                end,
                toggle_passive_guard = function(opts)
                    local want = not (combat_rl.ambush_armed == true)
                    combat_rl.backend = "lua"
                    combat_rl.revoked_activation_id = nil
                    combat_rl.revoked_reason = nil
                    if opts then
                        combat_rl.allow_heal = opts.allow_heal ~= false
                        combat_rl.allow_craft = opts.allow_craft ~= false
                        combat_rl.allow_panflute = opts.allow_panflute ~= false
                    end
                    combat_rl.ambush_armed = want
                    if not want and combat_rl.active and combat_rl.ambush_triggered and combat_rl.stop then
                        pcall(combat_rl.stop, "passive_guard_off")
                    end
                    sync_combat_loop()
                end,
                stop_all_combat = function(reason)
                    if rl_policy.active and rl_policy.stop then pcall(rl_policy.stop, reason or "stopped_by_hud") end
                    if combat_rl.active and combat_rl.stop then pcall(combat_rl.stop, reason or "stopped_by_hud") end
                    if reason == "stopped_by_hud" then
                        combat_rl.ambush_armed = false
                    end
                    if cm.boss_router and cm.boss_router.on_disengage then
                        pcall(cm.boss_router.on_disengage, reason or "stopped_by_hud")
                    end
                end,
                toggle_map_overlay = function()
                    if cm.oracle and cm.oracle.toggle_overlay then cm.oracle.toggle_overlay() end
                end,
                get_active_target_entity = function()
                    if rl_policy.active then
                        local ab = cm.boss_router and cm.boss_router.active_boss()
                        if ab and ab.entity and ab.entity:IsValid() then return ab.entity, true end
                        if rl_policy.pursuing_target and rl_policy.pursuing_target:IsValid() then
                            return rl_policy.pursuing_target, true
                        end
                    end
                    if combat_rl.active then
                        if combat_rl.pursuing_target and combat_rl.pursuing_target:IsValid() then
                            return combat_rl.pursuing_target, false
                        end
                        for _, tid in ipairs(combat_rl.target_ids or {}) do
                            local ent = G.Ents and G.Ents[tonumber(tid)]
                            if ent and ent:IsValid() and not ent:HasTag("isdead") then return ent, false end
                        end
                    end
                    return nil, false
                end,
                on_prefs_changed = function(k, v)
                    if cm.oracle and cm.oracle.sync_prefs then pcall(cm.oracle.sync_prefs) end
                    if k == "map_overlay_default" and cm.oracle and cm.oracle.set_overlay_visible then
                        pcall(cm.oracle.set_overlay_visible, v == true)
                    end
                end,
            })

            cm.oracle = mo_mod.new(G, {
                now = now,
                lifecycle = lifecycle,
                get_shard = function()
                    local ws = world_state()
                    return ws and ws.shard or nil
                end,
                pref_get = function(k) return cm.hud and cm.hud.pref_get(k) end,
                pref_set = function(k, v) if cm.hud then cm.hud.pref_set(k, v) end end,
                register_ui_root = function(w) if cm.hud then cm.hud.register_ui_root(w) end end,
                unregister_ui_root = function(w) if cm.hud then cm.hud.unregister_ui_root(w) end end,
                is_combat_active = function() return combat_rl.active == true or rl_policy.active == true end,
                map_unet_status = function() return map_unet.status and map_unet.status() or {} end,
                map_unet_accept = function(req) if map_unet.accept_query then map_unet.accept_query(req) end end,
                get_active_net = function() return map_unet.active_net end,
                tick_map_slice = function(budget_ms)
                    if map_unet.active_id ~= nil and map_unet.tick then pcall(map_unet.tick, budget_ms or 2.0) end
                end,
                run_local_survey = cm_local_survey,
            })

            cm.hud.load_prefs(function()
                if cm.oracle and cm.oracle.sync_prefs then pcall(cm.oracle.sync_prefs) end
                if not MCP_BRIDGE_INCLUDED and cm.hud.pref_get("mod_profile") ~= "map_only"
                    and cm.hud.pref_get("combat_passive_guard_default") == true then
                    combat_rl.backend = "lua"
                    combat_rl.ambush_armed = true
                    sync_combat_loop()
                end
                if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
            end)
            cm.hud.install_key_handler()

            cm_add_class_post("screens/playerhud", function(self)
                if cm.hud and cm.hud.attach_hud then
                    local ok_h, err_h = pcall(cm.hud.attach_hud, self)
                    if not ok_h then report_error("HUD attach error: " .. tostring(err_h)) end
                end
                if cm.oracle and cm.oracle.attach_hud then
                    local ok_o, err_o = pcall(cm.oracle.attach_hud, self)
                    if not ok_o then report_error("Oracle HUD attach error: " .. tostring(err_o)) end
                end
                -- PlayerHud:SetMainCharacter creates `self.controls` AFTER PlayerHud._ctor!
                local orig_set_char = self.SetMainCharacter
                self.SetMainCharacter = function(hud_self, ...)
                    local ret = orig_set_char and orig_set_char(hud_self, ...) or nil
                    if hud_self.controls then
                        if cm.hud and cm.hud.attach_controls then
                            local ok_hc, err_hc = pcall(cm.hud.attach_controls, hud_self.controls, hud_self)
                            if not ok_hc then report_error("HUD controls attach error: " .. tostring(err_hc)) end
                        end
                        if cm.oracle and cm.oracle.attach_controls then
                            local ok_oc, err_oc = pcall(cm.oracle.attach_controls, hud_self.controls, hud_self)
                            if not ok_oc then report_error("Oracle controls attach error: " .. tostring(err_oc)) end
                        end
                    end
                    return ret
                end
            end)
            cm_add_class_post("screens/mapscreen", function(self)
                if cm.oracle and cm.oracle.attach_mapscreen then
                    local ok_m, err_m = pcall(cm.oracle.attach_mapscreen, self)
                    if not ok_m then report_error("MapScreen attach error: " .. tostring(err_m)) end
                end
            end)
        end

        function cm.on_boss_stop(reason)
            if cm.boss_router and cm.boss_router.on_disengage then
                pcall(cm.boss_router.on_disengage, reason)
            end
        end

        function cm.on_disconnect()
            if cm.oracle and cm.oracle.on_disconnect then pcall(cm.oracle.on_disconnect) end
            if cm.hud and cm.hud.on_disconnect then pcall(cm.hud.on_disconnect)
            elseif cm.hud and cm.hud.close_settings then pcall(cm.hud.close_settings) end
            if cm.boss_router and cm.boss_router.on_disengage then pcall(cm.boss_router.on_disengage, "disconnected") end
        end

        function cm.watchdog_tick()
            if not cm.initialized then return end
            if cm.oracle and cm.oracle.tick_standalone_survey then
                pcall(cm.oracle.tick_standalone_survey)
            end
            local player = G.ThePlayer
            local hud = player and player.HUD
            if hud then
                if cm.hud and cm.hud.update_hud then pcall(cm.hud.update_hud) end
                if cm.oracle and cm.oracle.update_hud then pcall(cm.oracle.update_hud, hud) end
            end
        end
    end)()
end

AddGamePostInit(function()
    if task or work_watchdog or G.TheNet:IsDedicated() then return end
    print("[Constant Mind] Starting client adapter " .. adapter_version)
    if not G.TheGlobalInstance.components.updatelooper then G.TheGlobalInstance:AddComponent("updatelooper") end
    combat_loop = G.TheGlobalInstance.components.updatelooper
    install_manual_takeover()
    sync_combat_loop()
    if cm.init then pcall(cm.init) end
    G.TheGlobalInstance:DoStaticPeriodicTask(0.001, function()
        local current = G.walltime()
        if last_frame_time then
            local ms = (current - last_frame_time) * 1000
            frame_timing.samples = frame_timing.samples + 1
            frame_timing.total_ms = frame_timing.total_ms + ms
            frame_timing.max_ms = math.max(frame_timing.max_ms, ms)
            if ms > 33.333 then frame_timing.over_33_ms = frame_timing.over_33_ms + 1 end
            if ms > 50 then frame_timing.over_50_ms = frame_timing.over_50_ms + 1 end
            if ms > 100 then frame_timing.over_100_ms = frame_timing.over_100_ms + 1 end
        end
        last_frame_time = current
        local player = G.ThePlayer
        if player and player.Transform and player:HasTag("moving") then
            local x, _, z = player.Transform:GetWorldPosition()
            if previous_position and previous_position.player == player then
                local dx, dz = x - previous_position.x, z - previous_position.z
                local step = math.sqrt(dx * dx + dz * dz)
                position_timing.samples = position_timing.samples + 1
                position_timing.distance = position_timing.distance + step
                position_timing.max_step = math.max(position_timing.max_step, step)
                if step < 0.01 then position_timing.stationary = position_timing.stationary + 1 end
                if step > 0.25 then position_timing.over_025 = position_timing.over_025 + 1 end
                if step > 0.5 then position_timing.over_050 = position_timing.over_050 + 1 end
            end
            previous_position = {player = player, x = x, z = z}
        else
            previous_position = nil
        end
        if map_unet.active_id ~= nil then
            if lifecycle() ~= "in_game" then
                if map_unet.cancel then pcall(map_unet.cancel, "left_in_game") end
            else
                local cur_scr = screen()
                local map_screen_open = cur_scr ~= nil and cur_scr.name == "MapScreen"
                local paused_ui = (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused())
                if not combat_rl.active and not rl_policy.active and (map_screen_open or not paused_ui) and map_unet.tick then
                    pcall(map_unet.tick, 2.0)
                end
            end
        end
    end, 0.001)
    -- Held work advances in the native game stategraph. A local watchdog
    -- releases it promptly even while an HTTP response is outstanding.
    work_watchdog = G.TheGlobalInstance:DoStaticPeriodicTask(0.1, function()
        watchdog_ticks = watchdog_ticks + 1
        local started = G.walltime()
-- [[MCP_BRIDGE_BEGIN]]
        if not transport.marker_failed and transport.update_marker then
            local marker_ok, marker_error = pcall(transport.update_marker)
            if not marker_ok then
                transport.marker_failed = true
                report_error("Connection marker: " .. tostring(marker_error))
            end
        end
-- [[MCP_BRIDGE_END]]
        if cm.watchdog_tick then pcall(cm.watchdog_tick) end
        if combat.owner_id then cave_light.protect_map() end
        if travel_camera.permitted then
            local ok, message = pcall(travel_camera.tick)
            if not ok then
                travel_camera.run = nil
                report_error("Travel camera update: " .. tostring(message))
            end
        end
        if viewer.permitted or viewer.capture_request then
            local checked, message = pcall(viewer.tick)
            if not checked then
                viewer.close("render_error")
                viewer.cooldown = now() + 90
                report_error("Viewer map update: " .. tostring(message))
            end
        end
        if (combat_rl.backend == "rl" or combat_rl.backend == "lua") and combat_rl.ambush_armed and not combat_rl.active and combat_rl.check_ambush then
            pcall(combat_rl.check_ambush)
        end
        local in_guardian = (combat and combat.encounter and combat.encounter.prefab == "minotaur") or combat_rl.active == true
        if not in_guardian and (combat.owner_id or combat.armed) and (not active or combat.encounter) and not emergency_light
            and lifecycle() == "in_game" and combat_world_phase() == "night" then
            local player = G.ThePlayer
            local _, fuel = held_combat_light()
            local x, _, z = player.Transform:GetWorldPosition()
            if (fuel or 0) <= emergency_fuel_floor
                and (player.IsInLight and not player:IsInLight() or not stationary_light_at(x,z)) then prepare_emergency_light(true) end
        end
        if in_guardian and emergency_light then emergency_light = nil end
        if emergency_light then
            local restored, message = pcall(restore_emergency_light)
            if not restored then emergency_light = nil; report_error("Emergency light failed: " .. tostring(message)) end
        end
-- [[MCP_BRIDGE_BEGIN]]
        if MCP_BRIDGE_INCLUDED and not in_guardian then
            local armor_ok, armor_error = pcall(armor.watchdog)
            if not armor_ok then report_error("Native helmet update: " .. tostring(armor_error)) end
        end
        if MCP_BRIDGE_INCLUDED then
            local gifts_ok, gifts_error = pcall(update_gifts)
            if not gifts_ok then report_error("Native present update: " .. tostring(gifts_error)) end
        end
-- [[MCP_BRIDGE_END]]
        if not active or active.verb ~= "work" and active.verb ~= "ignite" and active.verb ~= "attack"
            and active.verb ~= "cook_meat" and active.verb ~= "cook_green_cap" and active.verb ~= "cook_blue_cap" and active.verb ~= "follow_cave_edge" then
            watchdog_ms = (G.walltime() - started) * 1000
            return
        end
        local ok, message = pcall(update_action)
        if not ok then
            report_error(message)
            if active then prepare_emergency_light(); stop_player(); finish(active.id, "failed", nil, tostring(message)) end
        end
        watchdog_ms = (G.walltime() - started) * 1000
    end, 0.1)
-- [[MCP_BRIDGE_BEGIN]]
    task = G.TheGlobalInstance:DoStaticPeriodicTask(0.25, function()
        local ok, message = pcall(exchange)
        if not ok then
            report_error(message)
            if active and not combat.encounter and not combat_rl.active then stop_player(); finish(active.id, "failed", nil, tostring(message)) end
        end
    end, 0.25)
-- [[MCP_BRIDGE_END]]
end)
