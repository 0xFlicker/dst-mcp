local G = GLOBAL
local pcall, error, tonumber = G.pcall, G.error, G.tonumber
local pairs, ipairs, print = G.pairs, G.ipairs, G.print
local math, table, tostring, type = G.math, G.table, G.tostring, G.type
local json = G.json
local MCP_BRIDGE_INCLUDED = true
local cm = {}
-- [[MCP_BRIDGE_BEGIN]]
local endpoint = "http://127.0.0.1:8766/exchange"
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
local adapter_version = "0.30.0"
local poi_watch = {list = {}, set = {}}
local armor = {}
local beard = {}
local viewer = {permitted = false, count = 0}
local travel_camera = {permitted = false, turns = 0}
local demo_rec = {active = false, run_id = nil, source = "human", hz = 20, seq = 0, buffer = {}, rpcs = {}, ghost_frames = 0}
local map_unet = {
    mod = nil, client = nil, active_net = nil, error = nil,
    active_id = nil, completed_result = nil, latest_result = nil, sent_result_id = nil, last_completed_id = nil,
}
local native_rl = {
    active = false, backend = "lua", specialist = nil, ambush_armed = false, ambush_triggered = false,
    pursuing_target = nil, job_id = nil, hz = 10, task_mode = 0,
    -- [[MCP_BRIDGE_BEGIN]]
    url = "http://127.0.0.1:8771/act",
    -- [[MCP_BRIDGE_END]]
    waypoint = nil, target_ids = {}, timeout_seconds = 180,
    inflight_count = 0, req_id = 0, last_applied = 0, gen = 0,
    activation_id = nil, revoked_activation_id = nil, revoked_reason = nil,
    started_at = 0, last_ok_at = 0, fail_streak = 0, step = 0, last_move = 0,
    actions_dispatched = 0, hits_taken = 0, damage_taken = 0, charlie_hits = 0,
    last_hp = nil, darkness_ticks = 0, vel_cache = {},
    rtt_last_ms = nil, rtt_max_ms = nil, last_error = nil,
    last_telemetry = nil, last_rl_policy = nil, last_receipt = nil, receipt_seq = 0,
}
local cave_light = {}
local field_station = nil
local cooking
local combat = nil
local combat_update = nil
local combat_loop = nil
local combat_attached = false
local resume_after_combat = nil
local function load_mod_module(path, global_name, getter, validate)
    local cand = nil
    local ok_m, ret = pcall(modimport, path)
    if ok_m and type(ret) == "table" and (not validate or validate(ret)) then
        cand = ret
    end
    if not cand and G.rawget then
        local gv = G.rawget(G, global_name)
        if type(gv) == "table" and (not validate or validate(gv)) then cand = gv end
    end
    if not cand and getter then
        local ok_g, gv = pcall(getter)
        if ok_g and type(gv) == "table" and (not validate or validate(gv)) then cand = gv end
    end
    if not cand then
        error("Mod module (" .. tostring(path) .. ") could not be loaded; reinstall the client mod")
    end
    return cand
end
local control_mod = load_mod_module("scripts/dst_mcp/control.lua", "DST_MCP_Control", function() return DST_MCP_Control end,
    function(t) return type(t.new) == "function" end)
pcall(function() DST_MCP_Control = nil end)
local CAT = load_mod_module("scripts/dst_mcp/catalog_data.lua", "DST_MCP_CatalogData", function() return DST_MCP_CatalogData end,
    function(t) return type(t.products) == "table" end)
local RA = load_mod_module("scripts/dst_mcp/ruins_actions.lua", "DST_MCP_RuinsActions", function() return DST_MCP_RuinsActions end,
    function(t) return type(t.start_loot_container) == "function" end)
local disconnected = false
do
    local on_network_disconnect = G.OnNetworkDisconnect
    G.OnNetworkDisconnect = function(...)
        disconnected = true
        viewer.permitted = false
        travel_camera.permitted, travel_camera.run = false, nil
        viewer.close("disconnected")
        if native_rl.stop then pcall(native_rl.stop, "disconnected") end
        if native_rl.unload_lua_engine then pcall(native_rl.unload_lua_engine) end
        if map_unet.disconnect then pcall(map_unet.disconnect) end
        if cm.on_disconnect then pcall(cm.on_disconnect) end
        native_rl.ambush_armed = false
        if demo_rec.flush then pcall(demo_rec.flush, true) end
        return on_network_disconnect(...)
    end
end
-- Scheduler callback intervals are a proxy for client frame gaps, not GPU
-- presentation timestamps. Cumulative counters let a caller compare windows.
local perf = {
    performance = nil,
    watchdog_ms = 0,
    watchdog_ticks = 0,
    observation_count = 0,
    frame_timing = {samples = 0, total_ms = 0, max_ms = 0, over_33_ms = 0, over_50_ms = 0, over_100_ms = 0},
    last_frame_time = nil,
    position_timing = {samples = 0, stationary = 0, over_025 = 0, over_050 = 0, distance = 0, max_step = 0},
    previous_position = nil,
}
local catalog = {watch = {}, witnessed = {}}
local nav, lit, cbt = {}, {}, {}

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
    local status = connected and "DST MCP: connected" or ((combat and combat.encounter) or native_rl.active)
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

function beard.container(player, allow_closed)
    return RA.beard_container(G, player, allow_closed)
end


local function inventory()
    local data = {items = {}, equipped = {}, counts = {twigs = 0, cutgrass = 0, carrot = 0}}
    local player = G.ThePlayer
    local inv = player and player.replica and player.replica.inventory
    if not inv then return data end
    local sack, beard_container = beard.container(player, true)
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
            record.weapon_damage = CAT.weapon_damage(G, item.prefab, record.perish_percent)
            local food_hunger, food_health, food_sanity, shelf_life = CAT.food_values(G, item.prefab)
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
        data.beard = {sack_id = tostring(sack.GUID), sack_prefab = sack.prefab, slots = beard_container:GetNumSlots(), counts = {}, items = {}}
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
function nav.obstacle_clearance(player, entity)
    local physics = entity.Physics
    if not physics or not entity:HasTag("blocker") or physics:GetMass() ~= 0
        or G.bit.band(physics:GetCollisionMask(), G.COLLISION.CHARACTERS) == 0 then return nil end
    local radius = physics:GetRadius()
    if radius > 0 then return radius + player:GetPhysicsRadius(0.5) end
end

function nav.obstructs_leg(x, z, tx, tz, ox, oz, clearance, pickup)
    local dx, dz, ax, az = tx - x, tz - z, ox - x, oz - z
    local length_sq, dot = dx*dx + dz*dz, ax*dx + az*dz
    if dot <= 0 or length_sq == 0 then return false end -- moving out of contact
    -- Drops touching a bush can replicate just inside the contact radius.
    -- Allow rounding at the pickup endpoint only, never on a crossing leg.
    if pickup and dot >= length_sq then clearance = clearance - 0.001 end
    local along = math.min(1, dot / length_sq)
    return (ax - along*dx)^2 + (az - along*dz)^2 < clearance^2
end

function nav.obstacle_on_approach(x, z, tx, tz, target_id, obstacles, pickup)
    for _, obstacle in ipairs(obstacles) do
        if obstacle.target_id ~= target_id and nav.obstructs_leg(x, z, tx, tz, obstacle.x, obstacle.z, obstacle.clearance, pickup) then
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

function lit.stationary_source(source)
    return CAT.tree_products[source.prefab] or CAT.portable_lights[source.prefab] or CAT.bulb_plants[source.prefab]
        or source.prefab == "campfire" or source.prefab == "firepit"
end

function lit.stationary_lights()
    local player = G.ThePlayer
    if not player then return {} end
    local px, _, pz = player.Transform:GetWorldPosition()
    local by_source = {}
    for _, entity in ipairs(G.TheSim:FindEntities(px, 0, pz, 35)) do
        local light = entity.Light
        if light and light.IsEnabled and light:IsEnabled() and light.GetCalculatedRadius then
            local source = entity
            for _ = 1, 4 do
                if lit.stationary_source(source) then break end
                source = source.entity and source.entity.GetParent and source.entity:GetParent()
                if not source then break end
            end
            if source and source ~= player and visible(source)
                and not source:HasTag("activeprojectile") and not source:HasTag("FX")
                and lit.stationary_source(source) and not (CAT.portable_lights[source.prefab] and source.entity.GetParent and source.entity:GetParent()) then
                -- Rendered light is observable; fuel duration and server fire
                -- propagation are not. Leave a margin before the dim fringe.
                local radius = math.max(0, light:GetCalculatedRadius() * 0.75 - 0.5)
                if radius > 0 then
                    local id = tostring(source.GUID)
                    local x, _, z = source.Transform:GetWorldPosition()
                    if not by_source[id] or radius > by_source[id].radius then
                        local spring = G.TheWorld and G.TheWorld.state and G.TheWorld.state.season == "spring"
                        local minimum = CAT.tree_products[source.prefab] and 3.5 * (spring and G.TUNING.SPRING_FIRE_RANGE_MOD or 1) or 0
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

function lit.stationary_light_at(x, z)
    for _, light in ipairs(lit.stationary_lights()) do
        local distance = (light.x - x)^2 + (light.z - z)^2
        if distance <= light.radius^2 and distance >= light.min_radius^2 then return light end
    end
end

function lit.light_covers_segment(light, x, z, tx, tz)
    local start = (x - light.x)^2 + (z - light.z)^2
    local finish = (tx - light.x)^2 + (tz - light.z)^2
    if start > light.radius^2 or finish > light.radius^2 then return false end
    local dx, dz = tx - x, tz - z
    local length = dx * dx + dz * dz
    local t = length > 0 and math.max(0, math.min(1, ((light.x - x) * dx + (light.z - z) * dz) / length)) or 0
    return (x + t * dx - light.x)^2 + (z + t * dz - light.z)^2 >= light.min_radius^2
end

function lit.lit_segment(x, z, tx, tz)
    for _, light in ipairs(lit.stationary_lights()) do
        if lit.light_covers_segment(light, x, z, tx, tz) then return true end
    end
    return false
end

local function isolated_tree(target)
    if not CAT.tree_products[target.prefab] or CAT.tree_products[target.prefab][1] == "livinglog" or not target:HasTag("canlight")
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
                or entity:HasTag("structure") or CAT.structure_names[entity.prefab]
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
        if CAT.charcoal_trees[target.prefab] and target:HasTag("CHOP_workable") then return "CHOP", "axe", {"charcoal"} end
        return nil
    end
    if CAT.tree_products[target.prefab] then
        if target:HasTag("stump") and target:HasTag("DIG_workable") then return "DIG", "shovel", {CAT.tree_products[target.prefab][1]} end
        if target:HasTag("CHOP_workable") then return "CHOP", "axe", CAT.tree_products[target.prefab] end
    elseif CAT.rock_products[target.prefab] and target:HasTag("MINE_workable") then
        return "MINE", "pickaxe", CAT.rock_products[target.prefab]
    elseif CAT.hammer_products[target.prefab] and target:HasTag("HAMMER_workable") then
        return "HAMMER", "hammer", CAT.hammer_products[target.prefab]
    elseif CAT.mushroom_caps[target.prefab] and target:HasTag("DIG_workable") then
        return "DIG", "shovel", {CAT.mushroom_caps[target.prefab]}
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

nav.map_survey = nil

-- The caller must establish minimap visibility before reading any map field.
function nav.land_passability(map, x, z)
    -- Native land movement includes the visible shoreline overhang, but must
    -- not borrow walkability from a boat or permit open water.
    local passable, overhang = map:IsPassableAtPoint(x, 0, z, false, true)
    return not not passable, not not overhang
end

function nav.visible_web(player, x, z)
    local creep = G.TheWorld and G.TheWorld.GroundCreep
    if creep and player and player.player_classified and player.CanSeePointOnMiniMap and player:CanSeePointOnMiniMap(x, 0, z)
        and G.CanEntitySeePoint and G.CanEntitySeePoint(player, x, 0, z) then return not not creep:OnCreep(x, 0, z) end
end

function nav.terrain_at(map, x, z, passable, overhang)
    local tile = map.GetTileAtPoint and map:GetTileAtPoint(x, 0, z)
    local name = tile ~= nil and G.INVERTED_WORLD_TILES and G.INVERTED_WORLD_TILES[tile]
        or tile ~= nil and G.GROUND_NAMES and G.GROUND_NAMES[tile] or nil
    if type(name) ~= "string" then name = nil end
    local road = G.RoadManager and G.RoadManager.IsOnRoad and G.RoadManager:IsOnRoad(x, 0, z)
        or tile ~= nil and G.GROUND_ROADWAYS and G.GROUND_ROADWAYS[tile] or false
    local terrain_class = overhang and "shore" or name and name:sub(1, 6) == "OCEAN_" and "water"
        or name and CAT.terrain_classes[name:upper()] or "other"
    return {x = x, z = z, tile = tile, terrain_type = name, terrain_class = terrain_class,
        road = not not road, passable = passable, overhang = not not overhang, web = nav.visible_web(G.ThePlayer, x, z)}
end

function nav.resource_approach(player, x, z, avoid_webs, solid_ground)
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
        local passable, overhang = nav.land_passability(map, sx, sz)
        if not passable or solid_ground and overhang then
            local reason = map:IsOceanAtPoint(sx, 0, sz, true) and "water" or "blocked"
            return {reachable = false, reason = reason, x = last_x, z = last_z}
        end
        local web = nav.visible_web(player, sx, sz)
        if web and (step > 0 or avoid_webs) then return {reachable = false, reason = "webbed ground"} end
        if avoid_webs and web == nil then return {reachable = false, reason = "outside current light"} end
        last_x, last_z = sx, sz
    end
    return {reachable = true, reason = "clear", x = x, z = z}
end

function nav.require_web_free_leg(player, x, z)
    local approach = nav.resource_approach(player, x, z, true)
    if not approach.reachable then error("Choose another bridge-edge step: " .. approach.reason) end
end

-- Only inspect the destination on the revealed map. DST owns the route around
-- water and cave voids, including detours through unseen ground.
function nav.route_landing(player, x, z)
    local map = G.TheWorld and G.TheWorld.Map
    if map and player.player_classified and player.CanSeePointOnMiniMap and player:CanSeePointOnMiniMap(x, 0, z)
        and nav.land_passability(map, x, z) and not nav.visible_web(player, x, z) then return {x = x, z = z} end
end

-- A ground click beside a solid work target must land on the target's bank.
-- Check only the last two units here. The game's locomotor owns the approach.
function nav.target_landing(player, target, solid)
    local x, z = target.x, target.z
    if not nav.route_landing(player, x, z) then return nil end
    if solid then
        local px, _, pz = player.Transform:GetWorldPosition()
        local gap = math.sqrt((px-x)^2 + (pz-z)^2)
        if gap > 2 then
            local dx, dz = (px-x)/gap, (pz-z)/gap
            for _, turn in ipairs({0, 1, -1, 2, -2, 3, -3, 4}) do
                local a = turn*math.pi/4
                local sx, sz = dx*math.cos(a)-dz*math.sin(a), dx*math.sin(a)+dz*math.cos(a)
                local foot = nav.route_landing(player, x+2*sx, z+2*sz)
                if foot and nav.route_landing(player, x+sx, z+sz) then return foot end
            end
        end
    end
    return {x=x, z=z}
end

-- Validate a place to stand within prototyping range. The station's own
-- collision shape makes its center an unsuitable movement destination.
function nav.station_approach(player, x, z)
    local px, _, pz = player.Transform:GetWorldPosition()
    local distance = math.sqrt((px - x)^2 + (pz - z)^2)
    if distance <= 2 then return nav.resource_approach(player, px, pz) end
    local dx, dz = (px - x) / distance, (pz - z) / distance
    local first
    for _, turn in ipairs({0, 1, -1, 2, -2}) do
        local a = turn * math.pi / 4
        local sx, sz = x + 2 * (dx * math.cos(a) - dz * math.sin(a)), z + 2 * (dx * math.sin(a) + dz * math.cos(a))
        local approach = nav.resource_approach(player, sx, sz)
        if approach.reachable then return approach end
        first = first or approach
    end
    return first
end

function nav.require_resource_approach(player, x, z, target, station, pickup)
    local approach = station and nav.station_approach(player, x, z) or nav.resource_approach(player, x, z)
    if not approach.reachable and (approach.reason == "water" or approach.reason == "blocked" or approach.reason == "unrevealed")
        and nav.route_landing(player, x, z) then return end
    if not approach.reachable then error("Resource direct land approach is " .. approach.reason .. "; choose a reachable target or landward route") end
    local px, _, pz = player.Transform:GetWorldPosition()
    for _, entity in ipairs(G.TheSim:FindEntities(px, 0, pz, 35, {"blocker"})) do
        if entity ~= target and visible(entity) then
            local clearance = nav.obstacle_clearance(player, entity)
            local ox, _, oz = entity.Transform:GetWorldPosition()
            if clearance and nav.obstructs_leg(px, pz, approach.x, approach.z, ox, oz, clearance, pickup) then
                error("Resource direct land approach is blocked by " .. entity.prefab .. "; choose a different lookout")
            end
        end
    end
end

function nav.survey_corridors(player, map, x, z)
    local gx, gz = math.floor(x / 4 + 0.5) * 4, math.floor(z / 4 + 0.5) * 4
    if not nav.resource_approach(player, gx, gz).reachable then return {}, {} end
    local rays = {}
    for _, direction in ipairs({{1, 0}, {-1, 0}, {0, 1}, {0, -1}}) do
        local dx, dz = direction[1], direction[2]
        local length = 0
        for step = 1, 24 do
            local sx, sz = gx + step * dx, gz + step * dz
            if not player:CanSeePointOnMiniMap(sx, 0, sz) or not nav.land_passability(map, sx, sz) then break end
            if step % 4 == 0 then length = step end
        end
        if length > 0 then rays[#rays + 1] = {x = gx, z = gz, to_x = gx + length * dx, to_z = gz + length * dz} end
    end
    if x == gx and z == gz then return rays, rays end
    local connected = {{x = x, z = z, to_x = gx, to_z = gz}}
    for _, ray in ipairs(rays) do connected[#connected + 1] = ray end
    return rays, connected
end

function nav.survey_map(player, map, x, z, world_id)
    local time = now()
    if nav.map_survey and nav.map_survey.player == player and nav.map_survey.world == G.TheWorld
        and nav.map_survey.map == map and nav.map_survey.world_id == world_id
        and time >= nav.map_survey.time and time - nav.map_survey.time < 1
        and (x - nav.map_survey.x)^2 + (z - nav.map_survey.z)^2 < 16 then
        local at_origin = x == nav.map_survey.x and z == nav.map_survey.z
        return nav.map_survey.samples, nav.map_survey.frontiers, at_origin and nav.map_survey.connected or nav.map_survey.rays
    end
    local samples, frontiers, sampled = {}, {}, {}
    local function sample(px, pz, passable, overhang)
        local key = tostring(math.floor(px * 100 + 0.5)) .. ":" .. tostring(math.floor(pz * 100 + 0.5))
        local record = sampled[key]
        if not record then
            record = nav.terrain_at(map, px, pz, passable, overhang)
            sampled[key], samples[#samples + 1] = record, record
        end
        return record
    end
    if player:CanSeePointOnMiniMap(x, 0, z) then
        local origin_passable, origin_overhang = nav.land_passability(map, x, z)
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
                        local passable, overhang = nav.land_passability(map, px, pz)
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
    local rays, connected = nav.survey_corridors(player, map, x, z)
    nav.map_survey = {player = player, world = G.TheWorld, map = map, world_id = world_id,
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
        for _, name in ipairs(CAT.recipe_names) do include(name, false) end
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
    if CAT.is_sanity_shadow(prefab) then return "hostile", "targetable sanity nightmare" end
    return "ignore", "ordinary passage"
end

function catalog.routine(prefab) return combat:routine(prefab) end

function catalog.mob_page(query)
    if not catalog.identities then
        local ids = {}
        for _, entry in pairs(G.require("screens/redux/scrapbookdata")) do
            if entry.type == "creature" or entry.type == "giant" then ids[entry.prefab] = entry.type end
        end
        for prefab in pairs(CAT.combat_species) do ids[prefab] = ids[prefab] or "variant" end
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
    perf.observation_count = perf.observation_count + 1
    local current = screen()
    local state = {
        screen = current and current.name or nil,
        lifecycle = lifecycle(),
        migrating = migrating(),
        connection = migration_connection(),
        inventory = inventory(),
        targets = {},
        structures = {}, watched_pois = {}, poi_watch = {}, threats = {}, mobs = {}, lights = {}, obstacles = {}, exploration_points = {}, map_samples = {}, fog_frontiers = {}, map_corridors = {},
        adapter = {version = adapter_version, capabilities = {"held_work", "stationary_light", "toss_torch", "isolated_ignition", "observed_map", "skills", "unequip", "portable_station", "viewer_map", "viewer_camera", "demo_record", "native_rl", "native_rl_lua", "map_lua", "poi_watch", "drop_light", "drop_item", "cook_meatballs", "cook_meat", "cook_green_cap", "cook_blue_cap", "refuel_lantern", "feed_beefalo", "play_pan_flute", "loot_container"}},
        active_command = active and {id = active.id, verb = active.verb} or nil,
        local_control = combat and combat:snapshot() or nil,
        native_rl = native_rl.snapshot and native_rl.snapshot() or {
            active = native_rl.active == true,
            ambush_armed = native_rl.ambush_armed == true,
            hz = native_rl.hz,
            task_mode = native_rl.task_mode,
            activation_id = native_rl.activation_id,
            revoked_activation_id = native_rl.revoked_activation_id,
            revoked_reason = native_rl.revoked_reason,
            guard_stop_seq = native_rl.guard_stop_seq,
            guard_stop_reason = native_rl.guard_stop_reason,
        },
        map_unet = map_unet.status and map_unet.status() or {ready = false},
        map_predict_result = map_unet.completed_result,
        last_error = last_error,
        available_characters = {"wilson"},
    }
    if map_unet.completed_result ~= nil then
        map_unet.sent_result_id = map_unet.completed_result.id
    end
-- [[MCP_BRIDGE_BEGIN]]
    if demo_rec.active or demo_rec.failure then
        state.recording = {run_id = demo_rec.run_id, frame_seq = demo_rec.seq, failure = demo_rec.failure, t = G.walltime(), sim_t = now()}
    end
-- [[MCP_BRIDGE_END]]
    state.adapter.performance = perf.performance
    if combat and combat.encounter and combat.encounter.trial_recovery then state.adapter.client_clock = now() end
    state.adapter.frame_timing = perf.frame_timing
    state.adapter.position_timing = perf.position_timing
    if active and active.verb == "attack" then
        local encounter = combat and combat.encounter
        state.active_command.combat = encounter and {target_id = tostring(encounter.target_id), prefab = encounter.prefab,
            phase = encounter.phase, attempts = encounter.attempts, observed_swings = encounter.observed_swings,
            dodges = encounter.dodges, dodge_resumes = encounter.dodge_resumes} or {
            target_id = tostring(active.target_id), prefab = active.prefab, phase = active.phase or "approach",
            attempts = active.attempts or 0, observed_swings = active.observed_swings or 0}
    end
    state.adapter.counters = {watchdog_ticks = perf.watchdog_ticks, observations = perf.observation_count}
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
    state.lights = lit.stationary_lights()
    local scorch_marks, visible_pois = {}, {}
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 35)) do
        if visible(entity) then
            local tx, _, tz = entity.Transform:GetWorldPosition()
            if entity ~= player and entity.prefab and not entity:HasTag("INLIMBO") and not entity:HasTag("isdead") then
                visible_pois[#visible_pois + 1] = {prefab = entity.prefab, x = tx, z = tz}
            end
            local record = {target_id = tostring(entity.GUID), prefab = entity.prefab, x = tx, z = tz, distance = math.sqrt((tx - x)^2 + (tz - z)^2)}
            local clearance = nav.obstacle_clearance(player, entity)
            if clearance then
                state.obstacles[#state.obstacles + 1] = {target_id = record.target_id, prefab = entity.prefab,
                    x = tx, z = tz, clearance = clearance}
            end
            local kind, tool, yields = work_kind(entity)
            local picked = CAT.products[entity.prefab] and action_for(entity)
            if CAT.mushroom_caps[entity.prefab] and kind == "DIG" then record.work_actions = {"DIG"} end
            if picked then
                record.product, record.action = CAT.products[entity.prefab], picked.action.id
                if CAT.bulb_plants[entity.prefab] then record.count = CAT.bulb_plants[entity.prefab] end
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
            if CAT.charcoal_trees[entity.prefab] and entity:HasTag("fire") then
                record.burning = true
                state.targets[#state.targets + 1] = record
            end
            if entity.prefab == "burntground" then scorch_marks[#scorch_marks + 1] = record end
            if CAT.structure_names[entity.prefab] or CAT.site_landmarks[entity.prefab] then
                record.route_landing = nav.target_landing(player, record, true)
                if CAT.cave_destinations[entity.prefab] or entity.prefab == "wormhole" then
                    record.travel_available = action_for(entity, entity.prefab == "wormhole" and "JUMPIN" or "MIGRATE") ~= nil
                    record.map_visible = player.CanSeePointOnMiniMap ~= nil and player.player_classified ~= nil
                        and player:CanSeePointOnMiniMap(tx, 0, tz)
                    if entity.prefab == "wormhole" then record.approach = nav.resource_approach(player, tx, tz, true) end
                end
                if entity.prefab == "researchlab" or entity.prefab == "researchlab2" then
                    record.approach = nav.station_approach(player, tx, tz)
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
            if hostile and CAT.is_sanity_shadow(entity.prefab) then
                -- These sanity shadows always carry the hostile tag, including
                -- harmless hallucinations. Their native client predicate uses
                -- replicated sanity/target state and is also used by the native
                -- controller. Do not infer danger from our attack whitelist.
                hostile = entity:HostileToPlayerTest(player)
            end
            local aggressive = werepig or CAT.hazard_species[entity.prefab] == true
            local mob_entity = entity ~= player and not entity:HasTag("player") and (combat or entity:HasTag("animal") or entity:HasTag("monster"))
            local flag, policy_reason = catalog.disposition(entity.prefab, entity.GUID, entity:HasTag("epic"))
            record.disposition, record.policy_reason = flag, policy_reason
            local fightable = mob_entity and (CAT.combat_species[entity.prefab] or combat) and not entity:HasTag("noattack") and not entity:HasTag("isdead")
                and (entity.prefab ~= "monkey" or entity:HasTag("nightmare"))
                and (not CAT.is_sanity_shadow(entity.prefab) or hostile or targeting_player)
            if fightable then
                record.attackable = action_for(entity, "ATTACK") ~= nil
                if not kind and not picked and not CAT.structure_names[entity.prefab] and not CAT.site_landmarks[entity.prefab] then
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
                    guardian_approach = nav.resource_approach(player, tx, tz, false, true).reachable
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
        if CAT.is_sanity_shadow(m.prefab) and m.attackable and m.hostile and m.distance<=18 then engaged_sanity=engaged_sanity+1 end
    end
    for _,group in ipairs({state.mobs,state.threats,state.targets}) do
        for _,m in ipairs(group) do
            if CAT.is_sanity_shadow(m.prefab) then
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
            if player:CanSeePointOnMiniMap(mark.x, 0, mark.z) and nav.terrain_at(map, mark.x, mark.z).terrain_type == "DIRT" then
                local rocks = 0
                for _, target in ipairs(state.targets) do
                    if (target.prefab == "rock1" or target.prefab == "rock2")
                        and (target.x-mark.x)^2 + (target.z-mark.z)^2 <= 24^2 then rocks = rocks + 1 end
                end
                if rocks >= 2 then state.structures[#state.structures + 1] = mark end
            end
        end
        if player:CanSeePointOnMiniMap(x, 0, z) then
            local passable, overhang = nav.land_passability(map, x, z)
            state.terrain = nav.terrain_at(map, x, z, passable, overhang)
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
                    local landed = nav.route_landing(player, sx, sz)
                    if landed and nav.terrain_at(map, sx, sz, true).terrain_class == "mud" then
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
                if not player:CanSeePointOnMiniMap(px, 0, pz) or not nav.land_passability(map, px, pz) or nav.visible_web(player, px, pz) then passable = false; break end
            end
            if passable then
                local tx, tz = x + 12 * math.cos(angle), z + 12 * math.sin(angle)
                passable = not nav.obstacle_on_approach(x, z, tx, tz, nil, state.obstacles)
            end
            if passable then
                local px, pz = x + 12 * math.cos(angle), z + 12 * math.sin(angle)
                local _, overhang = nav.land_passability(map, px, pz)
                state.exploration_points[#state.exploration_points + 1] = nav.terrain_at(map, px, pz, true, overhang)
            end
        end
        state.map_samples, state.fog_frontiers, state.map_corridors = nav.survey_map(player, map, x, z, state.world and state.world.id)
        if state.lifecycle == "in_game" and map_unet.observe then
            pcall(map_unet.observe, state.world and state.world.id, state.world and state.world.shard,
                state.terrain, state.map_samples, visible_pois, state.targets, state.watched_pois, player)
            if map_unet.status then state.map_unet = map_unet.status() end
        end
        if state.lifecycle == "in_game" and cm.oracle and cm.oracle.ingest_local_survey then
            pcall(cm.oracle.ingest_local_survey, state.world and state.world.id, state.world and state.world.shard,
                state.terrain, state.map_samples, state.fog_frontiers, visible_pois, state.targets, state.watched_pois, player,
                state.mobs, state.threats)
-- [[MCP_BRIDGE_BEGIN]]
            if cm.oracle.get_state then state.map_oracle = cm.oracle.get_state() end
-- [[MCP_BRIDGE_END]]
        end
        for _, records in ipairs({state.targets, state.threats}) do
            for _, target in ipairs(records) do
                if not target.approach and (target.product or target.products
                    or target.prefab == "tallbird" or target.prefab == "beefalo" or target.prefab == "catcoon") then
                    target.approach = nav.resource_approach(player, target.x, target.z)
                    if target.approach.reachable and (target.product or target.products) then
                        local blocker = nav.obstacle_on_approach(x, z, target.x, target.z, target.target_id,
                            state.obstacles, target.action == "PICKUP")
                        if blocker then target.approach = {reachable = false, reason = "collider", blocked_by = blocker.target_id} end
                    end
                end
                if (target.product or target.products) and not target.route_landing and target.approach and not target.approach.reachable
                    and (target.approach.reason == "water" or target.approach.reason == "blocked"
                        or target.approach.reason == "unrevealed" or target.approach.reason == "collider") then
                    target.route_landing = nav.target_landing(player, target, target.required_tool ~= nil)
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
cbt.combat_attack_held = false
function cbt.release_combat_attack()
    if not cbt.combat_attack_held then return end
    cbt.combat_attack_held=false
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
    cbt.release_combat_attack()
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
    cbt.release_combat_attack()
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
    return nav.terrain_at(G.TheWorld.Map,x,z,nav.land_passability(G.TheWorld.Map,x,z))
end

function cave_edge.revealed(player, x, z)
    return player:CanSeePointOnMiniMap(x, 0, z) and G.CanEntitySeePoint(player, x, 0, z)
end

function cave_edge.boundary(player, x, z, dx, dz, limit)
    for step = 1, limit do
        local sx, sz = x + dx * step / 8, z + dz * step / 8
        if not cave_edge.revealed(player, sx, sz) then return end
        if not nav.land_passability(G.TheWorld.Map, sx, sz) then return step / 8 end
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
        finish(job.id, "succeeded", {x = x, z = z, directional = true, on_web = nav.visible_web(player, x, z)})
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
    if not cave_edge.revealed(player, args.x, args.z) or not nav.land_passability(G.TheWorld.Map, args.x, args.z)
        or not cave_edge.revealed(player, args.void_x, args.void_z)
        or nav.land_passability(G.TheWorld.Map, args.void_x, args.void_z)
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

function lit.request_lantern_refuel(player, lamp, bulb)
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

function lit.lantern_refuel_result(data, job)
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

function lit.toss_held_torch(player, x, z)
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

function lit.held_combat_light()
    local item = G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
    if not item or not CAT.portable_lights[item.prefab] then return nil end
    local replica = item.replica.inventoryitem
    local fuel = replica and replica.classified and replica.classified.percentused
    local percent = fuel and fuel:value()
    if percent and percent > 0 and percent ~= 255 then return item, percent / 100 end
end
cave_edge.held_light = lit.held_combat_light

function lit.best_portable_light(data, minimum_fuel)
    local best
    for _, item in ipairs(data.items) do
        if CAT.portable_lights[item.prefab] and (item.percent or 0) > (minimum_fuel or 0) and
            (not best or item.prefab == "lantern" and best.prefab ~= "lantern"
                or item.prefab == best.prefab and item.percent > best.percent) then best = item end
    end
    return best
end

function lit.equip_combat_light()
    local best = lit.best_portable_light(inventory())
    if not best then return false end
    native_item_action(G.Ents[tonumber(best.item_id)], "EQUIP")
    return true
end

function lit.recover_combat_light(encounter, px, pz, range, id)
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
    if range and not nav.resource_approach(G.ThePlayer,x,z,true).reachable then return false end
    perform(action, light, x, z)
    return true
end

function lit.needs_work_light(world)
    local player = G.ThePlayer
    return world and (world.shard == "caves" or world.phase == "night"
        and not (world.full_moon and player and player.IsInLight and player:IsInLight()))
end

function lit.prepare_emergency_light(allow_craft)
    local world = world_state()
    if lifecycle() == "in_game" and lit.needs_work_light(world) then
        emergency_light = {deadline = now() + (allow_craft and 7 or 4), allow_craft = allow_craft}
    end
end

lit.emergency_fuel_floor = 0.12

function lit.restore_emergency_light()
    if not emergency_light then return end
    if lifecycle() ~= "in_game" then emergency_light = nil; return end
    local world = world_state()
    if not lit.needs_work_light(world) then emergency_light = nil; return end
    local player = G.ThePlayer
    local current = screen()
    if not current or current.name ~= "HUD" or not player.components.playercontroller:IsEnabled() then return end
    local data = inventory()
    local hands = data.equipped[G.EQUIPSLOTS.HANDS]
    local fuel = hands and CAT.portable_lights[hands.prefab] and hands.percent or 0
    local minimum_fuel = emergency_light.allow_craft and lit.emergency_fuel_floor or 0
    if fuel > minimum_fuel or fuel > 0 and hands.item_id == emergency_light.item_id then emergency_light = nil; return end
    if now() >= emergency_light.deadline then
        emergency_light = nil
        report_error("Emergency light could not be equipped after work stopped; immediate attention required")
        return
    end
    if emergency_light.item_id or G.ThePlayer.components.playercontroller:IsBusy() or inventory_busy(G.ThePlayer) then return end
    local best = lit.best_portable_light(data, minimum_fuel)
    if not best and fuel == 0 and player.IsInLight and not player:IsInLight() then
        best = lit.best_portable_light(data)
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
        best = lit.best_portable_light(data)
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
    if not lit.needs_work_light(world_state()) then return end
    local player = G.ThePlayer
    local x, _, z = player.Transform:GetWorldPosition()
    local hands = inventory().equipped[G.EQUIPSLOTS.HANDS]
    if player:IsInLight() and (hands and CAT.portable_lights[hands.prefab] and (hands.percent or 0) > 0.08 or lit.stationary_light_at(x,z)) then return end
    G.TheFrontEnd:PopScreen()
    lit.prepare_emergency_light(true)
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
    local lights = lit.stationary_lights()
    local function covered(step, margin)
        local sx, sz = x + step*dx/length, z + step*dz/length
        for _, light in ipairs(lights) do
            if CAT.bulb_plants[light.prefab] and light.radius > margin
                and (sx-light.x)^2+(sz-light.z)^2 <= (light.radius-margin)^2 then return true end
        end
        return false
    end
    local held = lit.held_combat_light()
    local horizon = math.min(6, math.sqrt((job.x-x)^2+(job.z-z)^2))
    if held and viewer.safe and covered(0,1) and covered(horizon/2,1) and covered(horizon,1) then
        if inventory().full then return end
        native_item_action(held,"UNEQUIP")
        job.bulb_travel, job.light_resume = true, true
    elseif not held and (not player:IsInLight() or not covered(0,0) or not covered(math.min(3,horizon),0)) then
        if lit.equip_combat_light() then job.light_resume = true
        elseif job.bulb_travel and not emergency_light then
            stop_player()
            lit.prepare_emergency_light(true)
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
    if CAT.mushroom_caps[job.prefab] or job.products[1] == "livinglog" then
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
        if lit.needs_work_light(world) then
            local tx, tz = job.x, job.z
            local target = job.verb == "attack" and G.Ents[job.target_id]
            if target and target:IsValid() then tx, _, tz = target.Transform:GetWorldPosition() end
            local hand = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            local lit_mole = target and target.prefab == "mole" and hand and hand.prefab == "lantern" and G.CanEntitySeePoint(player,tx,0,tz)
            if not lit_mole and not lit.lit_segment(x, z, tx, tz) then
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
        if lit.needs_work_light(world) and not lit.lit_segment(px, pz, tx, tz) then return false end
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

function cbt.combat_world_phase()
    local state = G.TheWorld and G.TheWorld.state
    if G.TheWorld and G.TheWorld.HasTag and G.TheWorld:HasTag("cave") then return "night" end
    local player = G.ThePlayer
    if state and state.phase == "night" and (state.isfullmoon == true or state.moonphase == "full")
        and player and player.IsInLight and player:IsInLight() then return "full_moon" end
    return state and state.phase
end

function cbt.combat_terrain(px, pz, x, z)
    local player, map = G.ThePlayer, G.TheWorld and G.TheWorld.Map
    if not map or not player.CanSeePointOnMiniMap then return false end
    local steps = math.max(1, math.ceil(math.sqrt((x - px)^2 + (z - pz)^2)))
    for i = 1, steps do
        local sx, sz = px + (x - px) * i / steps, pz + (z - pz) * i / steps
        if not player:CanSeePointOnMiniMap(sx, 0, sz) or not map:IsPassableAtPoint(sx, 0, sz) then return false end
    end
    return true
end

function cbt.combat_ground(px, pz, x, z, lights, carried_light)
    if not cbt.combat_terrain(px, pz, x, z) then return false end
    if carried_light or cbt.combat_world_phase() ~= "night" then return true end
    for _, light in ipairs(lights) do
        if lit.light_covers_segment(light, px, pz, x, z) then return true end
    end
    return false
end

function cbt.combat_room(x, z)
    -- This score ranks destinations. The actual leg still uses the exact
    -- coordinates, live light and creature clearances before moving.
    local e = combat.encounter or combat.route or {}
    x, z = math.floor(x + 0.5), math.floor(z + 0.5)
    local key = tostring(x) .. "," .. tostring(z)
    e.terrain_room = e.terrain_room or {}
    local known = e.terrain_room[key]
    if known and now() < known.expires then return known.count end
    local count = 0
    if cbt.combat_terrain(x, z, x, z) then
        for direction = 0, 7 do
            local angle = direction * math.pi / 4
            if cbt.combat_terrain(x, z, x + 3*math.cos(angle), z + 3*math.sin(angle)) then count = count + 1 end
        end
    end
    e.terrain_room[key] = {count = count, expires = now() + 2}
    return count
end

function cbt.combat_clearance(mobs, px, pz, x, z)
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
        or native_rl.active == true or native_rl.ambush_armed == true
    if needed and not combat_attached then
        combat_loop:AddOnUpdateFn(combat_update)
        combat_attached = true
    elseif not needed and combat_attached then
        combat_loop:RemoveOnUpdateFn(combat_update)
        combat_attached = false
    end
end

function cbt.combat_result(e, outcome)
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

function cbt.resume_suspended(e)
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
        if active.avoid_webs then nav.require_web_free_leg(player, active.x, active.z) end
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
        nav.require_resource_approach(player, x, z, target, active.pack_station)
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
    local _, fuel = lit.held_combat_light()
    if (fuel or 0) <= lit.emergency_fuel_floor and not lit.stationary_light_at(px,pz) then return end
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
    if not action or action.action ~= G.ACTIONS.PICKUP or not nav.resource_approach(player, x, z, true).reachable
        or not cbt.combat_ground(px, pz, x, z, lit.stationary_lights(), lit.held_combat_light()) then return false end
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
            and cbt.combat_ground(px,pz,x,z,lit.stationary_lights(),lit.held_combat_light())
            and nav.resource_approach(player,x,z,true).reachable then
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
    rl_active = function() return native_rl.active == true end,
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
        local light, fuel = lit.held_combat_light()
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
            if lit.needs_work_light(world_state()) and not lit.held_combat_light() and not lit.stationary_light_at(x,z) then lit.prepare_emergency_light(true) end
        end
        -- Encounter resumption accounts for its whole suspended interval. Do
        -- not count a map pause twice against the interrupted job's deadline.
        if combat.encounter then return end
        if native_rl.active then
            if native_rl.started_at then native_rl.started_at = native_rl.started_at + seconds end
            if native_rl.last_ok_at then native_rl.last_ok_at = native_rl.last_ok_at + seconds end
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
        if cbt.combat_world_phase() ~= "night" then return {} end
        local e = combat.encounter
        if e and e.herd_lights and now() < e.herd_light_scan then return e.herd_lights end
        return lit.stationary_lights()
    end,
    resume_walk = function()
        if active then cbt.resume_suspended({suspended_at=now()}) end
    end,
    blocked_walk = stop_player,
    ready_attack = function(mob)
        local hand=G.ThePlayer.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        local mole = mob.prefab == "mole" and (not hand or hand.prefab == "lantern")
        return (mole or hand and CAT.weapons[hand.prefab] and (mob.prefab~="mole" or hand.prefab~="hammer")) and action_for(mob,"ATTACK")~=nil
    end,
    ready_shadows = function(weapon)
        local p=G.ThePlayer
        local x,_,z=p.Transform:GetWorldPosition()
        local inv=p.replica.inventory
        local head=inv:GetEquippedItem(G.EQUIPSLOTS.HEAD)
        local body=inv:GetEquippedItem(G.EQUIPSLOTS.BODY)
        return weapon and (head and head.prefab=="footballhat" or body and body.prefab=="armorwood")
            and (p.LightWatcher and p.LightWatcher:IsInLight() or p.IsInLight and p:IsInLight())
            and cbt.combat_room(x, z) >= 4
    end,
    disposition = function(mob) return catalog.disposition(mob.prefab, mob.GUID, mob:HasTag("epic")) end,
    supported = function(prefab) return CAT.combat_species[prefab] and prefab ~= "butterfly" end,
    ground = function(px,pz,x,z,lights,escaping)
        return cbt.combat_ground(px,pz,x,z,lights,escaping and lit.held_combat_light())
    end,
    safety = function()
        local player = G.ThePlayer
        local health = player.replica.health
        if health.IsTakingFireDamage and health:IsTakingFireDamage() then return "fire damage" end
        if player.IsInLight and not player:IsInLight() then return "darkness" end
    end,
    light = function()
        if cbt.combat_world_phase() ~= "night" then return end
        if lit.held_combat_light() then return end
        if not lit.equip_combat_light() then error("Dark encounter has no usable owned light; retain control and seek lit terrain") end
    end,
    escape_refuel = function(e, t, clear)
        local pending = e.escape_refuel_pending
        if pending then
            local result = lit.lantern_refuel_result(inventory(), pending)
            if result or t >= pending.deadline then e.escape_refuel_pending = nil end
            if result then
                result.status = "confirmed"
                return result
            end
            return
        end
        if not clear or t < (e.escape_refuel_retry or 0)
            or not G.TheWorld.HasTag or not G.TheWorld:HasTag("cave") then return end
        local lamp, fuel = lit.held_combat_light()
        if not lamp or lamp.prefab ~= "lantern" or fuel > 0.27 then return end
        local data = inventory()
        local before = data.counts.lightbulb or 0
        if before == 0 then return end
        for _, item in ipairs(data.items) do
            if item.prefab == "lightbulb" then
                e.escape_refuel_retry = t + 2
                local bulb = G.Ents[tonumber(item.item_id)]
                if not bulb or not lit.request_lantern_refuel(G.ThePlayer, lamp, bulb) then return end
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
    world_phase = cbt.combat_world_phase,
    room = cbt.combat_room,
    herd_light_ready = function(escaping, target)
        if cbt.combat_world_phase() ~= "night" then return true end
        local player, e, t = G.ThePlayer, combat.encounter, now()
        local holding, held_fuel = lit.held_combat_light()
        if escaping and holding then return true end
        local px, _, pz = player.Transform:GetWorldPosition()
        if t >= (e.herd_light_scan or 0) then
            e.herd_lights, e.herd_light_scan = lit.stationary_lights(), t + 0.2
        end
        local lit, nearest, gap = false, nil, math.huge
        for _, light in ipairs(e.herd_lights) do
            if lit.light_covers_segment(light, px, pz, px, pz) then lit = true; break end
            if holding and not escaping and light.min_radius == 0 then
                local edge = math.sqrt((px-light.x)^2 + (pz-light.z)^2) - light.radius
                if edge < gap and edge <= 4 and cbt.combat_ground(px,pz,light.x,light.z,{},true) then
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
            local ok, equipped = pcall(lit.equip_combat_light)
            if not ok then e.last_error = tostring(equipped); return lit_escape, "light_pending" end
            if equipped then return lit_escape, "light_pending" end
            if lit_escape and lit.recover_combat_light(e, px, pz) then return false, "light_pending" end
            return lit, "no_work_light"
        end
        local skills = player.components.skilltreeupdater
        local can_toss = skills and skills:IsActivated("wilson_torch_7")
        if holding.prefab == "lantern" and target and G.TheWorld.HasTag and G.TheWorld:HasTag("cave")
            and (CAT.is_sanity_shadow(target.prefab) or target.prefab == "crawlingnightmare" or target.prefab == "nightmarebeak"
                or target.prefab == "monkey" and target:HasTag("nightmare")) then
            local inv = player.replica.inventory
            local spare, data = nil, inventory()
            -- The emergency watchdog replaces a light at 12%. Allow a
            -- further two fuel ticks for the equip and toss to replicate.
            for _, item in ipairs(data.items) do
                if item.prefab == "torch" and (item.percent or 0) > (spare and spare.percent or lit.emergency_fuel_floor + 0.02) then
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
                    if cbt.combat_terrain(cx, cz, cx + 2 * math.cos(angle), cz + 2 * math.sin(angle)) then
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
                if (sx - tx)^2 + (sz - tz)^2 >= separation and nav.resource_approach(player, sx, sz, true).reachable then
                    local candidate = footprint(sx, sz)
                    if candidate > room then x, z, room = sx, sz, candidate end
                end
            end
        end
        local ok, reason = pcall(lit.toss_held_torch, player, x, z)
        if not ok then e.last_error = tostring(reason); return false, "no_work_light" end
        e.herd_torch, e.herd_toss_at = holding.GUID, t
        return false, "light_pending"
    end,
    clearance = cbt.combat_clearance,
    escape_obstruction = function(px, pz, vicinity)
        -- Sample stationary blockers once for the whole set of candidate legs.
        -- WALKTO can stall in a gap between two props on passable cave tiles.
        local obstacles = {}
        for _, entity in ipairs(vicinity) do
            if entity:HasTag("blocker") and visible(entity) then
                local clearance = nav.obstacle_clearance(G.ThePlayer, entity)
                if clearance then
                    local x, _, z = entity.Transform:GetWorldPosition()
                    obstacles[#obstacles+1] = {target_id=entity.GUID, x=x, z=z, clearance=clearance}
                end
            end
        end
        return function(x, z)
            return nav.obstacle_on_approach(px, pz, x, z, nil, obstacles)
        end
    end,
    web_at = function(x, z) return nav.visible_web(G.ThePlayer, x, z) end,
    escape_webbed = function(x, z, require_lit)
        local world = G.TheWorld
        if require_lit then return not nav.resource_approach(G.ThePlayer, x, z, true).reachable end
        return world.GroundCreep
            and nav.resource_approach(G.ThePlayer, x, z, false).reason == "webbed ground" or false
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
        cbt.combat_attack_held=true
        controller.remote_controls[G.CONTROL_PRIMARY]=0
    end,
    release_attack = cbt.release_combat_attack,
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
            if cbt.combat_world_phase() == "night" and not lit.held_combat_light() then
                local portable = lit.best_portable_light(data)
                if portable and portable.location == "backpack" then lit.equip_combat_light(); return end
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
            if not item or not item:IsValid() or not CAT.weapons[item.prefab] then return 0 end
            local replica = item.replica and item.replica.inventoryitem
            local classified = replica and replica.classified
            local durability = classified and classified.percentused
            if durability and durability:value() == 0 then return 0 end
            if item.prefab == "hambat" then
                local perish = classified and classified.perish and classified.perish:value()
                local damage = perish and perish ~= 63 and CAT.weapon_damage(G, "hambat", perish / 62)
                local spear_damage = CAT.weapon_damage(G, "spear")
                if damage and spear_damage and damage < spear_damage then return CAT.weapons.spear - 0.5 end
            end
            return CAT.weapons[item.prefab]
        end
        local held = inv:GetEquippedItem(G.EQUIPSLOTS.HANDS)
        if target_prefab == "mole" and (not held or held.prefab == "lantern") then return held, true end
        local priority = rank(held)
        local weak_bat = priority > 0 and held.prefab == "hambat" and priority < CAT.weapons.spear
        if priority > 0 and (not defending or not weak_bat and priority >= CAT.weapons.axe) then return held, true end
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
        cbt.release_combat_attack()
        controller:ClearActionHold()
        -- Native F/Ctrl+F ATTACK via OnRemoteAttackButton(target, force_attack=true, noforce=true, isleftmouse=false, isreleased=true):
        -- Bypasses DoGetMouseActions (never hijacked by ground rocks/flowers/lantern!) and directly buffers BufferedAction(ATTACK)
        -- which walks Wilson cleanly into melee range (<=8.6u) and swings on Frame 1!
        G.SendRPCToServer(G.RPC.AttackButton, target, true, true, false, true)
        cbt.combat_attack_held = false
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
            local ok, res = pcall(lit.request_lantern_refuel, player, lamp, bulb)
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
            local ok, tossed = pcall(lit.toss_held_torch, player, px, pz)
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
        if not held or not CAT.weapons[held.prefab] then return end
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
                if (item.percent or 0) > 0 and not item.equipped and lit.needs_work_light(world_state())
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
                if cbt.combat_ground(x,z,lx,lz,lit.stationary_lights(),lit.held_combat_light()) then
                    lit.recover_combat_light(e,x,z,22,id)
                else
                    lit.equip_combat_light()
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
        local lights, held = lit.stationary_lights(), lit.held_combat_light()
        e.skipped_fuel = e.skipped_fuel or {}
        local nearest, action, nx, nz, gap = nil,nil,nil,nil,math.huge
        for _, drop in ipairs(G.TheSim:FindEntities(x,0,z,9)) do
            if drop.prefab == "nightmarefuel" and not e.skipped_fuel[drop.GUID] and visible(drop,9) then
                local dx, _, dz = drop.Transform:GetWorldPosition()
                local distance = (dx-x)^2+(dz-z)^2
                if distance < gap and nav.resource_approach(player,dx,dz,true).reachable and cbt.combat_ground(x,z,dx,dz,lights,held) then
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
        local nrl_was_active = native_rl.active == true
        local nrl_job_id = native_rl.job_id
        native_rl.ambush_armed = false
        if nrl_was_active and native_rl.stop then
            pcall(native_rl.stop, reason or "cancelled")
        end
        if active then
            local res_payload = e and cbt.combat_result(e, status == "cancelled" and "cancelled" or "fault")
                or (nrl_was_active and nrl_job_id == active.id and native_rl.last_receipt or nil)
            finish(active.id, status, res_payload, reason)
        end
    end,
    complete = function(e,outcome,released)
        if outcome=="passage" or e.passage_only and not e.job then last_passage_at=now() end
        local _,fuel=lit.held_combat_light()
        if e.disengaging then
            if not fuel then lit.prepare_emergency_light() end
        elseif (fuel or 0)<=lit.emergency_fuel_floor and G.TheWorld and G.TheWorld.HasTag and G.TheWorld:HasTag("cave") then
            local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
            local source = lit.stationary_light_at(x, z)
            if not source or CAT.bulb_plants[source.prefab] then lit.prepare_emergency_light(true) end
        end
        if e.job then
            finish(e.job.id,"succeeded",cbt.combat_result(e,outcome))
        elseif active then
            if e.avoidance and active.verb ~= "move_to" and active.verb ~= "follow_cave_edge" then finish(active.id,"cancelled",cbt.combat_result(e,outcome),"Avoidance escape cleared; replan the useful objective")
            elseif released then finish(active.id,"cancelled",nil,"Owner released after local defense")
            elseif e.lost_passage then
                finish(active.id,"failed",cbt.combat_result(e,outcome),"Bishop pinned the route. Cleared pursuit, choose another approach")
            else
                resume_after_combat = {encounter = e, deadline = now() + 4, next_try = now()}
            end
        end
    end,
}
combat = control_mod.new(combat_api)
combat_update = function()
    local ok, reason = pcall(function()
        if control_mod.update_non_combat(combat, combat_api, {skip_debris = native_rl.active}) then
            return
        end
        if native_rl.active then return end
        if native_rl.ambush_armed then
            if native_rl.check_ambush then pcall(native_rl.check_ambush) end
            if native_rl.active then return end
        end
        local pending = resume_after_combat
        if not pending or combat.encounter or combat.floor_escape or combat.paused or emergency_light or native_rl.active then return end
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
        cbt.resume_suspended(pending.encounter)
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
    local function gameplay_input_active()
        if lifecycle() ~= "in_game" then return false end
        local player = G.ThePlayer
        local hud = player and player.HUD
        if hud then
            if hud.HasInputFocus and hud:HasInputFocus() then return false end
            local fe = G.TheFrontEnd
            if fe and fe.textProcessorWidget ~= nil then return false end
            if fe and fe.GetActiveScreen and fe:GetActiveScreen() and fe:GetActiveScreen() ~= hud then
                return false
            end
        end
        return true
    end
    local function bump_manual_guard_stop()
        local cur_seq = tonumber(native_rl.guard_stop_seq) or 0
        local sent_seq = tonumber(native_rl.last_sent_guard_stop_seq) or 0
        if native_rl.guard_suppressed_seq ~= nil and cur_seq > sent_seq then return end
        if native_rl.disarm_guard then
            pcall(native_rl.disarm_guard, "revoked")
        else
            native_rl.ambush_armed = false
            native_rl.guard_stop_seq = cur_seq + 1
            native_rl.guard_stop_reason = "revoked"
            native_rl.guard_suppressed_seq = native_rl.guard_stop_seq
        end
    end
    local function handle_manual_takeover(reason)
        local had_auto = combat.owner_id or combat.armed or combat.encounter or native_rl.active or native_rl.ambush_armed
        if had_auto then
            if (native_rl.active or native_rl.ambush_armed) and native_rl.revoke then
                pcall(native_rl.revoke, reason)
            else
                bump_manual_guard_stop()
            end
            if combat.owner_id or combat.armed or combat.encounter then combat:cancel(reason) end
            if cm.hud and cm.hud.refresh_hud then pcall(cm.hud.refresh_hud) end
        elseif gameplay_input_active() then
            bump_manual_guard_stop()
        end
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
        if down and not inspecting_map() and not ((control == G.CONTROL_PRIMARY or control == G.CONTROL_SECONDARY) and over_mod_ui()) then
            for _,name in ipairs(controls) do
                if G[name] and control == G[name] then
                    handle_manual_takeover("Manual gameplay input took control")
                    break
                end
            end
        end
        return on_control(this,control,down,...)
    end
    input.OnMouseButton = function(this,button,down,...)
        if down and not inspecting_map() and not over_mod_ui() and (button == G.MOUSEBUTTON_LEFT or button == G.MOUSEBUTTON_RIGHT) then
            handle_manual_takeover("Manual mouse input took control")
        end
        return on_mouse(this,button,down,...)
    end
    input.OnRawKey = function(this,key,down,...)
        if down and not inspecting_map() then
            for _,name in ipairs({"KEY_1","KEY_2","KEY_3","KEY_4","KEY_5","KEY_6","KEY_7","KEY_8","KEY_9","KEY_0"}) do
                if G[name] and key == G[name] then
                    handle_manual_takeover("Manual inventory input took control")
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
            if visible(entity) and nav.obstacle_clearance(player, entity) then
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
                local clearance = nav.obstacle_clearance(player, entity)
                local ox, _, oz = entity.Transform:GetWorldPosition()
                if clearance and (ox-x)^2 + (oz-z)^2 <= (clearance+0.5)^2
                    and nav.obstructs_leg(x, z, job.x, job.z, ox, oz, clearance) then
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
            perform = perform, require_resource_approach = nav.require_resource_approach})
        DST_MCP_Cooking = nil
    end
    return cooking.start(command)
end

-- [[MCP_BRIDGE_BEGIN]]
local update_gifts
do
    local gift_request, gift_popup
    update_gifts = function()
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
                    or CAT.is_sanity_shadow(entity.prefab) and entity:HostileToPlayerTest(player) then return end
                if (entity.prefab == "researchlab" or entity.prefab == "researchlab2") and visible(entity, 5) then station = true end
            end
        end
        if station then
            gift_request = {player = player, at = now()}
            toast:DoOpenGift()
        end
    end
end
-- [[MCP_BRIDGE_END]]

local ruins_ctx = {
    G = G, now = now, require_player = require_player, owned_item = owned_item,
    visible = visible, action_for = action_for, perform = perform,
    native_item_action = native_item_action, inventory = inventory,
    inventory_busy = inventory_busy, finish = finish,
}

local function update_action()
    if combat.encounter or combat.lantern_hit or combat.floor_escape or combat.paused or resume_after_combat or native_rl.active or not active then return end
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
        local on_web = nav.visible_web(G.ThePlayer, x, z)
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
                    if nav.visible_web(G.ThePlayer, x+dx*step, z+dz*step) then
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
                local approach = nav.resource_approach(G.ThePlayer, job.x, job.z, true)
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
            if lit.needs_work_light(world) and not (hands and CAT.portable_lights[hands.prefab] and (hands.percent or 0) > 0) then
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
                            nav.require_resource_approach(G.ThePlayer, x, z, fruit)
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
        local result = lit.lantern_refuel_result(inventory(), job)
        if result then finish(job.id, "succeeded", result) end
    elseif job.verb == "play_pan_flute" then
        RA.update_play_pan_flute(ruins_ctx, job)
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
            for _, source in ipairs(lit.stationary_lights()) do
                if source.target_id == tostring(job.target_id) then light = source; break end
            end
            if (job.product == "lantern" and light) or (job.product == "torch" and not light) then
                finish(job.id, "succeeded", {target_id = tostring(job.target_id), prefab = job.product, x = x, z = z,
                    dropped = true, lit = light ~= nil, radius = light and light.radius, min_radius = light and light.min_radius})
            end
        end
    elseif job.verb == "loot_container" then
        RA.update_loot_container(ruins_ctx, job)
    elseif job.verb == "toss_torch" or job.verb == "ignite" then
        local target = G.Ents[job.target_id]
        if not target or not target:IsValid() then error("Light source disappeared before ignition was verified") end
        local source_lit = false
        for _, light in ipairs(lit.stationary_lights()) do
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
                if CAT.portable_lights[job.product] and world and not lit.needs_work_light(world) and hands and hands.prefab == job.product then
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
                    local held_for_night = lit.needs_work_light(world) and hands and hands.item_id == job.stow_id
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

local function execute(command, pre_control_owner)
    if type(command) ~= "table" or type(command.id) ~= "string" then error("Malformed bridge command") end
    if seen[command.id] then return end
    -- The bridge repeats deferred commands after the encounter clears.
    if command.verb ~= "stop" and (combat.encounter or combat.lantern_hit or combat.floor_escape or emergency_light or native_rl.active)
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
                if native_rl.active and native_rl.job_id == active.id and native_rl.stop then
                    pcall(native_rl.stop, "interrupted_by_planner")
                elseif not combat.encounter and not combat.floor_escape then stop_player() end
                resume_after_combat = nil
                finish(active.id, "cancelled", nil, "Interrupted by the survival planner")
            end
            finish(command.id, "succeeded", {stopped = true, owner_retained = true})
            return
        end
        local scoped_owner = (command.owner_id and command.owner_id ~= json.null) and command.owner_id or nil
        if scoped_owner then
            if scoped_owner == combat.revoked_owner_id then
                finish(command.id, "cancelled", {stopped = false}, "Automatic stop belongs to a revoked owner")
                return
            end
            if (combat.owner_id and combat.owner_id ~= scoped_owner)
                or (active and active.owner_id and active.owner_id ~= scoped_owner)
                or (not combat.owner_id and pre_control_owner and pre_control_owner ~= scoped_owner) then
                finish(command.id, "cancelled", {stopped = false}, "Automatic stop belongs to an inactive owner")
                return
            end
        end
        if scoped_owner and native_rl.active and native_rl.origin == "hud" then
            -- Preserve an unrelated user-started HUD encounter while still releasing the failed owner's armed state.
            combat.owner_id, combat.encounter, combat.orphaned, combat.paused, combat.paused_at = nil, nil, false, false, nil
            combat.armed, combat.floor_escape, combat.floor_sample, combat.policy, combat.route = false, nil, nil, nil, nil
            combat.keep_defense, combat.release_requested = false, nil
            resume_after_combat = nil
            if active and (active.owner_id == nil or active.owner_id == scoped_owner) then
                finish(active.id, "cancelled", nil, "Stopped by agent")
            end
            native_rl.ambush_armed = false
            emergency_light = nil
            finish(command.id, "succeeded", {stopped = true})
            return
        end
        combat:cancel("Stopped by agent", "cancelled", false)
        if native_rl.stop then pcall(native_rl.stop, "stopped_by_agent") end
        native_rl.ambush_armed = false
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
        if nav.visible_web(player, args.x, args.z) then error("Destination is webbed ground; choose a clear side") end
        if not nav.route_landing(player, args.x, args.z) then error("Choose a revealed, passable land destination clear of visible webs") end
        if args.avoid_webs then nav.require_web_free_leg(player, args.x, args.z) end
        local action = G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(args.x, 0, args.z))
        perform(action, nil, args.x, args.z)
        active = {id = command.id, owner_id = command.owner_id, verb = command.verb, x = args.x, z = args.z,
            walk_x = px, walk_z = pz, on_web = nav.visible_web(player, px, pz), started_at = now(),
            next_waypoint = command.next_waypoint,
            avoid_webs = args.avoid_webs, native_detour = args.native_route or not nav.resource_approach(player, args.x, args.z).reachable,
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
        nav.require_resource_approach(player, x, z, target)
        local px, _, pz = player.Transform:GetWorldPosition()
        perform(action, target, x, z, right)
        active = {id = command.id, owner_id = command.owner_id, verb = command.verb, target_id = target.GUID, x = x, z = z,
            last_x = px, last_z = pz, deadline = now() + 18}
    elseif command.verb == "cave_travel" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        local world = world_state()
        local destination = target and CAT.cave_destinations[target.prefab]
        if not destination or not visible(target) or not world or destination == world.shard then
            error("Cave travel requires a visible open entrance or cave stairs on the current shard")
        end
        local action = action_for(target, "MIGRATE")
        if not action then error("The native migration action is unavailable at this cave passage") end
        local x, _, z = target.Transform:GetWorldPosition()
        nav.require_resource_approach(player, x, z, target)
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
        nav.require_resource_approach(player, x, z, target)
        local px, _, pz = player.Transform:GetWorldPosition()
        local job = {id=command.id, owner_id=command.owner_id, verb=command.verb, target_id=target.GUID, x=x, z=z,
            before=tumbleweed_drops(px, pz, 35), deadline=now()+12}
        perform(pick, target, x, z)
        active = job
    elseif command.verb == "harvest" then
        local player = require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() or not CAT.products[target.prefab] then error("Harvest target is no longer present") end
        local x, _, z = target.Transform:GetWorldPosition()
        if not visible(target) then
            error("Harvest target is outside the observed area")
        end
        local action = action_for(target)
        if not action then error("Target cannot currently be harvested or picked up") end
        nav.require_resource_approach(player, x, z, target, false, action.action == G.ACTIONS.PICKUP)
        local product = CAT.products[target.prefab]
        local before = inventory().counts[product] or 0
        local job = {id = command.id, owner_id = command.owner_id, verb = command.verb, target_id = target.GUID, x = x, z = z,
            product = product, before = before, deadline = now() + 30}
        if CAT.mushroom_caps[target.prefab] or CAT.bulb_plants[target.prefab] then job.renewable = true end
        if CAT.portable_lights[product] then
            for _, light in ipairs(lit.stationary_lights()) do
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
        active = RA.start_play_pan_flute(ruins_ctx, command)
    elseif command.verb == "refuel_lantern" then
        local player = require_player()
        local lamp, item = owned_item(args.item_id)
        local bulb = owned_item(args.fuel_id)
        if lamp.prefab ~= "lantern" or bulb.prefab ~= "lightbulb" or not item.percent or item.percent >= 1 then
            error("Choose a carried lantern below full fuel and a carried light bulb")
        end
        local job = {id = command.id, verb = command.verb, item_id = item.item_id, before = inventory().counts.lightbulb,
            fuel_before = item.percent, deadline = now() + 8}
        local requested, reason = lit.request_lantern_refuel(player, lamp, bulb)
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
            if CAT.is_sanity_shadow(mob.prefab) and visible(mob, 12) and not mob:HasTag("isdead") then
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
        nav.require_resource_approach(player, x, z, target)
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
            if not CAT.portable_lights[item.prefab] or record.location == "active" then error("Choose a carried torch or lantern to drop") end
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
        local torch = lit.toss_held_torch(player, args.x, args.z)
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
        if not CAT.portable_lights[args.recipe] and args.recipe ~= "campfire" and args.recipe ~= "firepit"
            and args.recipe ~= "coldfire" and args.recipe ~= "coldfirepit" and lit.needs_work_light(world) then
            local px, _, pz = player.Transform:GetWorldPosition()
            local eq_now = inventory().equipped or {}
            local eq_h = eq_now[G.EQUIPSLOTS.HANDS]
            local eq_hd = eq_now[G.EQUIPSLOTS.HEAD]
            local eq_bd = eq_now[G.EQUIPSLOTS.BODY]
            local active_carried_light = (player.IsInLight and player:IsInLight() == true) and (
                (eq_h and CAT.portable_lights[eq_h.prefab] and (eq_h.percent or 0) > 0.08)
                or (eq_hd and eq_hd.prefab == "molehat" and (eq_hd.percent or 0) > 0.05)
                or (eq_bd and eq_bd.prefab == "yellowamulet" and (eq_bd.percent or 0) > 0.05)
            )
            if not lit.stationary_light_at(px, pz) and not active_carried_light then
                error("Night crafting requires observed stationary light or active carried light")
            end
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
            error("Legacy combat has been retired; use native_rl ('lua' or 'http')")
        end
        local req_neural = (args.backend == "http" or args.backend == "cuda") and "http"
            or (args.backend == "lua" and "lua")
            or (native_rl.backend == "http" and "http" or "lua")
        local use_native_rl = command.verb == "attack" and target.prefab ~= "butterfly"
        if command.verb == "attack" then
            if target:HasTag("player") or target:HasTag("noattack") then
                error("The target is unavailable for this expedition")
            end
            local allowed_species = CAT.combat_species[target.prefab]
                or (use_native_rl and CAT.combat_rl_species[target.prefab] and (target.prefab ~= "monkey" or target:HasTag("nightmare")))
                or target.prefab == "minotaur"
            if not allowed_species and catalog.disposition(target.prefab, target.GUID, target:HasTag("epic")) ~= "hostile" then
                error("Mark this observed creature hostile before generic combat")
            end
            if CAT.is_sanity_shadow(target.prefab) and not target:HostileToPlayerTest(player)
                and not (target.replica.combat and target.replica.combat:GetTarget() == player) then
                error("The observed sanity shadow is harmless to this survivor")
            end
            if target:HasTag("isdead") then error("Target is already dead") end
            if not health or health:GetCurrent() <= 0 then error("Combat requires a living survivor") end
            local hands = inventory().equipped.hands
            if not use_native_rl and (not hands or not CAT.weapons[hands.prefab]) then
                error("Equip an axe, pickaxe, spear, hammer, or hambat before combat")
            end
            kind, yields = "ATTACK", {}
        elseif CAT.mushroom_caps[target.prefab] and args.action ~= "DIG" then
            error("Digging destroys the mushroom patch; request DIG explicitly")
        elseif not kind then error("Target has no supported work action")
        elseif args.action and args.action ~= kind then error("Observed work action changed; inspect the target again") end
        local x, _, z = target.Transform:GetWorldPosition()
        if command.verb == "work" then nav.require_resource_approach(player, x, z, target, args.pack_station) end
        local job = {id = command.id, verb = command.verb, backend = use_native_rl and req_neural or nil, target_id = target.GUID, prefab = target.prefab,
            kind = kind, products = yields, pack_station = args.pack_station, x = x, z = z, loot_before = visible_loot(x, z, yields),
            health_before = health and health:GetCurrent(), next_attempt = now(),
            deadline = now() + (command.verb == "attack" and (target.prefab == "minotaur" and 960 or 180) or 40)}
        if command.verb == "work" then
            job.owner_id = command.owner_id
            local tool = player.replica.inventory:GetEquippedItem(G.EQUIPSLOTS.HANDS)
            job.tool_id = tool and tool.GUID
            local world = world_state()
            local px, _, pz = player.Transform:GetWorldPosition()
            if lit.needs_work_light(world) then
                if not lit.lit_segment(px, pz, x, z) then
                    error("Night work requires stationary light covering both survivor and work target")
                end
            end
        end
        local unsafe = repeat_safety(job)
        if unsafe then error(unsafe) end
        local action, right
        if not use_native_rl then
            action, right = action_for(target, kind)
            if not action then error("Native " .. kind .. " action unavailable; equip the required tool") end
        end
        active = job
        if command.verb == "attack" and target.prefab == "butterfly" then
            job.deadline = now() + 5
            hunt_butterfly(job, target, action)
        elseif command.verb == "attack" then
            if native_rl.start_for_job then
                native_rl.start_for_job(job, target, args)
            else
                error("native_rl runtime is not initialized")
            end
        else
            -- HAMMER's native repeat checks SECONDARY, including when a mod's
            -- picker exposes the action in its primary list.
            perform(action, target, x, z, kind == "HAMMER" or right, true)
        end
    elseif command.verb == "loot_container" then
        active = RA.start_loot_container(ruins_ctx, command)
    else
        error("Unsupported command: " .. tostring(command.verb))
    end
    if active and active.owner_id == nil and command.owner_id and command.owner_id ~= json.null then
        active.owner_id = command.owner_id
    end
    last_error = nil
end

do
    local rl_http_url_valid = nil
    local rl_http_default_url = nil
    local rl_http_post_act = nil
-- [[MCP_BRIDGE_BEGIN]]
    rl_http_url_valid = function(url)
        return type(url) == "string" and url:find("^http://127%.0%.0%.1:%d+/act$") ~= nil
    end
-- [[MCP_BRIDGE_END]]
-- [[MCP_BRIDGE_BEGIN]]
    rl_http_default_url = function(port)
        local p_num = tonumber(port) or 8771
        return "http://127.0.0.1:" .. tostring(math.floor(p_num)) .. "/act"
    end
-- [[MCP_BRIDGE_END]]
-- [[MCP_BRIDGE_BEGIN]]
    rl_http_post_act = function(url, payload, cb)
        G.TheSim:QueryServer(url, cb, "POST", payload)
    end
-- [[MCP_BRIDGE_END]]
-- [[MCP_BRIDGE_BEGIN]]
    function demo_rec.configure(cfg)
        if not demo_rec.sync then
            if not cfg.active then return end
            modimport("scripts/dst_mcp/recorder.lua")
            DST_MCP_Recorder(demo_rec, session, now, lifecycle, inventory,
                function() return combat end, CAT, report_error, RA.summarize_beard, native_rl)
            DST_MCP_Recorder = nil
        end
        demo_rec.sync(cfg)
    end
-- [[MCP_BRIDGE_END]]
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

    local native_rl_default_url = nil
-- [[MCP_BRIDGE_BEGIN]]
    native_rl_default_url = function(port) return rl_http_default_url and rl_http_default_url(port or 8771) or nil end
-- [[MCP_BRIDGE_END]]
    local function load_native_rl_lua_engine()
        local ok_rt, rt = pcall(load_mod_module, "scripts/dst_mcp/native_rl_lua_runtime.lua", "DST_MCP_NativeRlLua",
            function() return DST_MCP_NativeRlLua end, function(t) return type(t.create_engine) == "function" end)
        if not ok_rt or not rt then return nil, "native_rl_lua_runtime not available" end
        local specs = {}
        local loaders = {
            { "overworld", "scripts/dst_mcp/native_rl_overworld_weights.lua", "DST_MCP_NativeRlOverworldWeights", function() return DST_MCP_NativeRlOverworldWeights end },
            { "caves",     "scripts/dst_mcp/native_rl_caves_weights.lua",     "DST_MCP_NativeRlCavesWeights",     function() return DST_MCP_NativeRlCavesWeights end },
            { "ag",        "scripts/dst_mcp/native_rl_ag_weights.lua",        "DST_MCP_NativeRlAgWeights",        function() return DST_MCP_NativeRlAgWeights end },
        }
        local loaded_count = 0
        for _, entry in ipairs(loaders) do
            local ok_w, w = pcall(load_mod_module, entry[2], entry[3], entry[4], function(t) return type(t.qchunks) == "table" end)
            if ok_w and type(w) == "table" then specs[entry[1]] = w; loaded_count = loaded_count + 1 end
        end
        if loaded_count == 0 then return nil, "no native_rl lua weights loaded" end
        return rt.create_engine(specs, G)
    end
    local ok_nrl, native_rl_mod = pcall(load_mod_module, "scripts/dst_mcp/native_rl_host.lua", "DST_MCP_NativeRlHost",
        function() return DST_MCP_NativeRlHost end, function(t) return type(t.bind) == "function" end)
    if ok_nrl and native_rl_mod then
        native_rl_mod.bind({
            G = G, session = session, now = now, lifecycle = lifecycle,
            report_error = report_error, stop_player = stop_player,
            finish = finish, get_active = function() return active end,
            get_mob_policy = function() return combat and combat.policy or nil end,
            native_rl = native_rl,
            catalog = CAT,
            http_url_valid = rl_http_url_valid,
            native_rl_default_url = native_rl_default_url,
            http_post_act = rl_http_post_act,
            load_native_rl_lua_engine = load_native_rl_lua_engine,
        })
    else
        report_error("native_rl_host failed to load: " .. tostring(native_rl_mod))
    end
end
-- [[MCP_BRIDGE_BEGIN]]
local function exchange()
    local updated, update_error = pcall(update_action)
    if not updated then
        report_error(update_error)
        if active then
            if active.verb == "work" or active.verb == "attack" then lit.prepare_emergency_light() end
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
        if (x-active.x)^2+(z-active.z)^2<=1 and not nav.visible_web(G.ThePlayer,x,z) then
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
    local sample = {seq = sent_seq, watchdog_ms = perf.watchdog_ms}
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
            (hands and CAT.portable_lights[hands.prefab] and (hands.percent or 0) > 0.10
            or lit.stationary_light_at(observation.player.x, observation.player.z) ~= nil)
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
    native_rl.last_sent_guard_stop_seq = tonumber(observation.native_rl and observation.native_rl.guard_stop_seq) or 0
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
        local overlay = response.map_oracle_result
        if overlay and cm.oracle and cm.oracle.on_prediction_result then
            cm.oracle.on_prediction_result({full_id = overlay.id, shard = overlay.shard,
                predictions = {[overlay.selected] = overlay.prediction}})
        end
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
        if response.demo_record ~= nil then
            local ok, err = pcall(demo_rec.configure, response.demo_record)
            if not ok then
                demo_rec.failure = tostring(err)
                report_error("Recorder setup failed: " .. demo_rec.failure)
            end
        end
        if response.native_rl_mode ~= nil then
            if native_rl.sync then
                local ok_n, err_n = pcall(native_rl.sync, response.native_rl_mode)
                if not ok_n then report_error("native_rl sync failed: " .. tostring(err_n)) end
            elseif type(response.native_rl_mode) == "table" and native_rl.guard_suppressed_seq ~= nil then
                local ack = tonumber(response.native_rl_mode.ack_guard_stop_seq)
                if ack and ack >= native_rl.guard_suppressed_seq then
                    native_rl.guard_suppressed_seq = nil
                end
            end
        end
        local unacked_hud_stop = native_rl.guard_suppressed_seq ~= nil
        local skip_release_for_stale_stop = false
        local cmd = response.command
        if type(cmd) == "table" and cmd ~= json.null and cmd.verb == "stop" then
            local cmd_args = type(cmd.args) == "table" and cmd.args or {}
            local scoped_owner = (cmd.owner_id and cmd.owner_id ~= json.null) and cmd.owner_id or nil
            if scoped_owner and not cmd_args.action_id then
                local stale_owner = (scoped_owner == combat.revoked_owner_id)
                    or (combat.owner_id and combat.owner_id ~= scoped_owner)
                    or (active and active.owner_id and active.owner_id ~= scoped_owner)
                if stale_owner and type(response.control) == "table" and response.control.intent == "release" then
                    skip_release_for_stale_stop = true
                end
            end
        end
        local pre_control_owner = combat.owner_id
        if not skip_release_for_stale_stop then
            if unacked_hud_stop then
                -- While an explicit HUD Stop has not yet been acknowledged via ack_guard_stop_seq,
                -- reject stale ownership/keep_defense grants (intent ~= "release").
                if type(response.control) == "table" and response.control.intent == "release" then
                    combat:control(response.control)
                end
            else
                combat:control(response.control)
            end
        end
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
            local cmd_verb = type(response.command) == "table" and response.command.verb or nil
            if unacked_hud_stop and cmd_verb ~= "stop" and cmd_verb ~= "join" and cmd_verb ~= "select_character" then
                if type(response.command) == "table" and type(response.command.id) == "string" and not seen[response.command.id] then
                    seen[response.command.id] = true
                    local stop_msg = native_rl.guard_stop_reason == "revoked"
                        and "Manual gameplay input took control"
                        or "User stopped combat from the HUD"
                    finish(response.command.id, "cancelled", nil, stop_msg)
                end
            else
                local executed, message = pcall(execute, response.command, pre_control_owner)
                if not executed then
                    report_error(message)
                    if not combat.encounter and not native_rl.active then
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
    end
    local submitted = G.walltime()
    sample.watchdog_ticks_at_submit = perf.watchdog_ticks
    G.TheSim:QueryServer(endpoint, function(body, success, status)
        local callback_started = G.walltime()
        -- This includes transport and scheduling delay, not just HTTP time.
        sample.response_ms = (callback_started - submitted) * 1000
        sample.watchdog_ticks_at_response = perf.watchdog_ticks
        local processed, message = pcall(handle_response, body, success, status)
        sample.callback_ms = (G.walltime() - callback_started) * 1000
        if generation == request_generation then perf.performance = sample end
        if not processed then
            report_error("Bridge response handling failed: " .. tostring(message))
            if active and not combat.encounter and not native_rl.active then stop_player(); finish(active.id, "failed", nil, tostring(message)) end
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
                local passable, overhang = nav.land_passability(map, x, z)
                terrain = nav.terrain_at(map, x, z, passable, overhang)
                if map.GetTileCenterPoint then
                    local cx, _, cz = map:GetTileCenterPoint(x, 0, z)
                    terrain.tile_center = {x = cx, z = cz}
                end
            end
            local samples, frontiers = nav.survey_map(player, map, x, z, ws.id)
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

        local function cm_preferred_backend()
            local b = "lua"
-- [[MCP_BRIDGE_BEGIN]]
            if MCP_BRIDGE_INCLUDED and native_rl.cuda_server_ready == true then
                b = "http"
            end
-- [[MCP_BRIDGE_END]]
            return b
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
                is_boss_active = function()
                    if not native_rl.active then return false end
                    local sp = native_rl.last_rl_policy and native_rl.last_rl_policy.specialist or native_rl.specialist
                    return sp == "ag"
                end,
                should_lazy_unload = function() return not MCP_BRIDGE_INCLUDED end,
                unload_boss_engine = function()
                    if native_rl.unload_lua_engine then pcall(native_rl.unload_lua_engine) end
                end,
                start_boss = function(boss_ent, boss_spec, opts)
                    native_rl.revoked_activation_id = nil
                    native_rl.revoked_reason = nil
                    native_rl.sync({
                        active = true,
                        origin = "hud",
                        backend = cm_preferred_backend(),
                        specialist = (boss_spec and boss_spec.specialist) or "ag",
                        task_mode = 4,
                        target_ids = boss_ent and boss_ent.GUID and { tostring(boss_ent.GUID) } or {},
                        hz = 10,
                        activation_id = next_act_id("cm-boss"),
                    })
                    return native_rl.active == true, native_rl.last_error or native_rl.revoked_reason
                end,
                start_general = function(target_ent, opts)
                    native_rl.revoked_activation_id = nil
                    native_rl.revoked_reason = nil
                    local tids = target_ent and { tostring(target_ent.GUID) } or {}
                    native_rl.sync({
                        active = true,
                        origin = "hud",
                        backend = cm_preferred_backend(),
                        specialist = nil,
                        task_mode = (#tids > 0) and 4 or 0,
                        target_ids = tids,
                        hz = 10,
                        auto_disengage_when_clear = (#tids == 0),
                        activation_id = next_act_id("cm-fight"),
                    })
                    return native_rl.active == true, native_rl.last_error or native_rl.revoked_reason
                end,
            })

            cm.hud = ch_mod.new(G, {
-- [[MCP_BRIDGE_BEGIN]]
                manual_recording = function()
                    return demo_rec.active and demo_rec.schema == "expedition" and demo_rec.source == "human"
                end,
-- [[MCP_BRIDGE_END]]
                get_mod_config = cm_get_mod_config,
                get_combat_ui_state = function()
                    local sp = native_rl.last_rl_policy and native_rl.last_rl_policy.specialist or native_rl.specialist
                    local is_boss = native_rl.active == true and sp == "ag"
                    local mode = "clear_hostiles"
                    if native_rl.task_mode == 2 then mode = "evade_and_escape"
                    elseif native_rl.task_mode == 1 then mode = "defend_only"
                    elseif native_rl.task_mode == 4 then mode = "engage_target" end
                    return {
                        miniboss_active = is_boss,
                        combat_active = native_rl.active == true and not is_boss,
                        mode = mode,
                        passive_guard = native_rl.ambush_armed == true,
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
                    native_rl.revoked_activation_id = nil
                    native_rl.revoked_reason = nil
                    local task_mode = (mode == "evade_and_escape") and 2
                        or (mode == "defend_only" and 1 or 0)
                    native_rl.sync({
                        active = true,
                        origin = "hud",
                        backend = cm_preferred_backend(),
                        specialist = nil,
                        task_mode = task_mode,
                        target_ids = {},
                        hz = 10,
                        auto_disengage_when_clear = (mode == "clear_hostiles"),
                        activation_id = next_act_id("cm-" .. tostring(mode)),
                    })
                end,
                toggle_passive_guard = function(opts)
                    local want = not (native_rl.ambush_armed == true)
                    local pref = cm_preferred_backend()
                    native_rl.guard_backend = pref
                    native_rl.backend = pref
                    native_rl.revoked_activation_id = nil
                    native_rl.revoked_reason = nil
                    if want then
                        native_rl.ambush_armed = true
                    else
                        native_rl.ambush_armed = false
                        if native_rl.active and native_rl.ambush_triggered and native_rl.stop then
                            pcall(native_rl.stop, "passive_guard_off")
                        end
                    end
                    sync_combat_loop()
                end,
                stop_all_combat = function(reason)
                    local effective_reason = reason or "stopped_by_hud"
                    local was_active = native_rl.active == true
                    if was_active and native_rl.stop then pcall(native_rl.stop, effective_reason) end
                    if effective_reason == "stopped_by_hud" then
                        if native_rl.disarm_guard then
                            pcall(native_rl.disarm_guard, effective_reason)
                        else
                            native_rl.ambush_armed = false
                            native_rl.guard_stop_seq = (native_rl.guard_stop_seq or 0) + 1
                            native_rl.guard_stop_reason = effective_reason
                            native_rl.guard_suppressed_seq = native_rl.guard_stop_seq
                        end
                        if combat.owner_id or combat.armed or active or resume_after_combat or emergency_light then
                            combat:cancel("User stopped combat from the HUD", "cancelled", true)
                        elseif was_active then
                            stop_player()
                        end
                    elseif was_active then
                        stop_player()
                    end
                    if cm.boss_router and cm.boss_router.on_disengage then
                        pcall(cm.boss_router.on_disengage, effective_reason)
                    end
                    sync_combat_loop()
                end,
                toggle_map_overlay = function()
                    if cm.oracle and cm.oracle.toggle_overlay then cm.oracle.toggle_overlay() end
                end,
                get_active_target_entity = function()
                    if native_rl.active then
                        local sp = native_rl.last_rl_policy and native_rl.last_rl_policy.specialist or native_rl.specialist
                        local is_boss = (sp == "ag")
                        if is_boss then
                            local ab = cm.boss_router and cm.boss_router.active_boss()
                            if ab and ab.entity and ab.entity:IsValid() then return ab.entity, true end
                        end
                        if native_rl.pursuing_target and native_rl.pursuing_target:IsValid()
                            and not native_rl.pursuing_target:HasTag("isdead") then
                            return native_rl.pursuing_target, is_boss
                        end
                        for _, tid in ipairs(native_rl.target_ids or {}) do
                            local ent = G.Ents and G.Ents[tonumber(tid)]
                            if ent and ent:IsValid() and not ent:HasTag("isdead") then return ent, is_boss end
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
                is_combat_active = function() return native_rl.active == true end,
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
                    native_rl.backend = "lua"
                    native_rl.ambush_armed = true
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
        if perf.last_frame_time then
            local ms = (current - perf.last_frame_time) * 1000
            perf.frame_timing.samples = perf.frame_timing.samples + 1
            perf.frame_timing.total_ms = perf.frame_timing.total_ms + ms
            perf.frame_timing.max_ms = math.max(perf.frame_timing.max_ms, ms)
            if ms > 33.333 then perf.frame_timing.over_33_ms = perf.frame_timing.over_33_ms + 1 end
            if ms > 50 then perf.frame_timing.over_50_ms = perf.frame_timing.over_50_ms + 1 end
            if ms > 100 then perf.frame_timing.over_100_ms = perf.frame_timing.over_100_ms + 1 end
        end
        perf.last_frame_time = current
        local player = G.ThePlayer
        if player and player.Transform and player:HasTag("moving") then
            local x, _, z = player.Transform:GetWorldPosition()
            if perf.previous_position and perf.previous_position.player == player then
                local dx, dz = x - perf.previous_position.x, z - perf.previous_position.z
                local step = math.sqrt(dx * dx + dz * dz)
                perf.position_timing.samples = perf.position_timing.samples + 1
                perf.position_timing.distance = perf.position_timing.distance + step
                perf.position_timing.max_step = math.max(perf.position_timing.max_step, step)
                if step < 0.01 then perf.position_timing.stationary = perf.position_timing.stationary + 1 end
                if step > 0.25 then perf.position_timing.over_025 = perf.position_timing.over_025 + 1 end
                if step > 0.5 then perf.position_timing.over_050 = perf.position_timing.over_050 + 1 end
            end
            perf.previous_position = {player = player, x = x, z = z}
        else
            perf.previous_position = nil
        end
        if map_unet.active_id ~= nil then
            if lifecycle() ~= "in_game" then
                if map_unet.cancel then pcall(map_unet.cancel, "left_in_game") end
            else
                local cur_scr = screen()
                local map_screen_open = cur_scr ~= nil and cur_scr.name == "MapScreen"
                local paused_ui = (combat and combat.paused) or (combat_api and combat_api.paused and combat_api.paused())
                if not native_rl.active and (map_screen_open or not paused_ui) and map_unet.tick then
                    pcall(map_unet.tick, 2.0)
                end
            end
        end
    end, 0.001)
    -- Held work advances in the native game stategraph. A local watchdog
    -- releases it promptly even while an HTTP response is outstanding.
    work_watchdog = G.TheGlobalInstance:DoStaticPeriodicTask(0.1, function()
        perf.watchdog_ticks = perf.watchdog_ticks + 1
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
-- [[MCP_BRIDGE_BEGIN]]
        if MCP_BRIDGE_INCLUDED and not native_rl.cuda_probe_in_flight
            and (native_rl.last_cuda_probe == nil or now() - native_rl.last_cuda_probe >= 5.0)
            and G.TheSim and G.TheSim.QueryServer then
            native_rl.last_cuda_probe = now()
            native_rl.cuda_probe_in_flight = true
            local health_url = tostring(native_rl.url or "http://127.0.0.1:8771/act"):gsub("/act$", "/health")
            G.TheSim:QueryServer(health_url, function(body, ok, code)
                native_rl.cuda_probe_in_flight = false
                if ok and code == 200 and type(body) == "string" and body:find('"ok"%s*:%s*true') then
                    native_rl.cuda_server_ready = true
                else
                    native_rl.cuda_server_ready = false
                end
            end, "GET")
        end
-- [[MCP_BRIDGE_END]]
        if native_rl.ambush_armed and not native_rl.active and native_rl.check_ambush then
            pcall(native_rl.check_ambush)
        end
        local in_guardian = (combat and combat.encounter and combat.encounter.prefab == "minotaur")
            or native_rl.active == true
        if not in_guardian and (combat.owner_id or combat.armed) and (not active or combat.encounter) and not emergency_light
            and lifecycle() == "in_game" and cbt.combat_world_phase() == "night" then
            local player = G.ThePlayer
            local _, fuel = lit.held_combat_light()
            local x, _, z = player.Transform:GetWorldPosition()
            if (fuel or 0) <= lit.emergency_fuel_floor
                and (player.IsInLight and not player:IsInLight() or not lit.stationary_light_at(x,z)) then lit.prepare_emergency_light(true) end
        end
        if in_guardian and emergency_light then emergency_light = nil end
        if emergency_light then
            local restored, message = pcall(lit.restore_emergency_light)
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
            perf.watchdog_ms = (G.walltime() - started) * 1000
            return
        end
        local ok, message = pcall(update_action)
        if not ok then
            report_error(message)
            if active then lit.prepare_emergency_light(); stop_player(); finish(active.id, "failed", nil, tostring(message)) end
        end
        perf.watchdog_ms = (G.walltime() - started) * 1000
    end, 0.1)
-- [[MCP_BRIDGE_BEGIN]]
    task = G.TheGlobalInstance:DoStaticPeriodicTask(0.25, function()
        local ok, message = pcall(exchange)
        if not ok then
            report_error(message)
            if active and not combat.encounter and not native_rl.active then stop_player(); finish(active.id, "failed", nil, tostring(message)) end
        end
    end, 0.25)
-- [[MCP_BRIDGE_END]]
end)
