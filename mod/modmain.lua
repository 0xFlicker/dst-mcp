local G = GLOBAL
local pcall, error, tonumber = G.pcall, G.error, G.tonumber
local pairs, ipairs, print = G.pairs, G.ipairs, G.print
local math, table, tostring, type = G.math, G.table, G.tostring, G.type
local json = G.json
local endpoint = "http://127.0.0.1:8766/exchange"
local session = "dst-" .. tostring({}):gsub("table: ", "")
local seq = 0
local request_generation = 0
local inflight_since = nil
local results = {}
local seen = {}
local active = nil
local pending_join = nil
local last_error = nil
local task = nil

local products = {
    sapling = "twigs", grass = "cutgrass", carrot_planted = "carrot",
    twigs = "twigs", cutgrass = "cutgrass", carrot = "carrot",
}

local function now()
    return G.GetStaticTime()
end

local function report_error(message)
    message = tostring(message)
    if last_error ~= message then print("[DST MCP] " .. message) end
    last_error = message
end

local function finish(id, status, result, message)
    results[#results + 1] = {id = id, status = status, result = result, error = message}
    if active and active.id == id then active = nil end
end

local function screen()
    return G.TheFrontEnd and G.TheFrontEnd:GetActiveScreen() or nil
end

local function lifecycle()
    if G.ThePlayer and G.ThePlayer:IsValid() then
        return G.ThePlayer:HasTag("playerghost") and "ghost" or "in_game"
    end
    local current = screen()
    if current and current.name == "LobbyScreen" and current.cb then return "character_select" end
    if G.TheWorld then return "loading" end
    return "frontend"
end

local function inventory()
    local data = {items = {}, counts = {twigs = 0, cutgrass = 0, carrot = 0}}
    local player = G.ThePlayer
    local inv = player and player.replica and player.replica.inventory
    if not inv then return data end
    for slot, item in pairs(inv:GetItems()) do
        if item and item:IsValid() then
            local stack = item.replica and item.replica.stackable
            local count = stack and stack:StackSize() or 1
            data.items[#data.items + 1] = {slot = slot, prefab = item.prefab, count = count}
            data.counts[item.prefab] = (data.counts[item.prefab] or 0) + count
        end
    end
    local item = inv:GetActiveItem()
    if item and item:IsValid() then
        local stack = item.replica and item.replica.stackable
        local count = stack and stack:StackSize() or 1
        data.active_item = {prefab = item.prefab, count = count}
        data.counts[item.prefab] = (data.counts[item.prefab] or 0) + count
    end
    data.full = inv:IsFull()
    return data
end

local function action_for(target)
    local player = G.ThePlayer
    local picker = player and player.components.playeractionpicker
    if not picker or not target:IsValid() then return nil end
    local actions = picker:GetLeftClickActions(target:GetPosition(), target)
    for _, action in ipairs(actions) do
        if action.action == G.ACTIONS.PICK or action.action == G.ACTIONS.PICKUP then return action end
    end
    return nil
end

local function observe()
    local current = screen()
    local state = {
        screen = current and current.name or nil,
        lifecycle = lifecycle(),
        inventory = inventory(),
        targets = {},
        active_command = active and {id = active.id, verb = active.verb} or nil,
        last_error = last_error,
        available_characters = {"wilson"},
    }
    if state.lifecycle == "character_select" then
        state.character_selection = {character = "wilson", name = "Wilson", owned = G.IsCharacterOwned("wilson")}
    end
    local player = G.ThePlayer
    if not player or not player:IsValid() then return state end
    local x, _, z = player.Transform:GetWorldPosition()
    state.player = {prefab = player.prefab, name = player:GetDisplayName(), x = x, z = z}
    local controller = player.components.playercontroller
    state.player.busy = controller and controller:IsBusy() or false
    state.player.controls_enabled = controller and controller:IsEnabled() or false
    for _, key in ipairs({"health", "hunger", "sanity"}) do
        local replica = player.replica[key]
        if replica then state.player[key] = {current = replica:GetCurrent(), percent = replica:GetPercent()} end
    end
    if G.TheWorld then
        state.world = {day = G.TheWorld.state.cycles + 1, phase = G.TheWorld.state.phase, season = G.TheWorld.state.season}
    end
    for _, entity in ipairs(G.TheSim:FindEntities(x, 0, z, 35)) do
        if products[entity.prefab] and entity:IsValid() and entity.entity:IsVisible()
            and not entity:HasTag("INLIMBO") and G.CanEntitySeeTarget(player, entity) then
            local action = action_for(entity)
            if action then
                local tx, _, tz = entity.Transform:GetWorldPosition()
                state.targets[#state.targets + 1] = {
                    target_id = tostring(entity.GUID), prefab = entity.prefab, product = products[entity.prefab],
                    x = tx, z = tz, action = action.action.id,
                    distance = math.sqrt((tx - x)^2 + (tz - z)^2),
                }
            end
        end
    end
    table.sort(state.targets, function(a, b) return a.distance < b.distance end)
    while #state.targets > 40 do table.remove(state.targets) end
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
local function perform(action, target, x, z)
    local _, controller = require_player()
    if controller:IsBusy() then error("Player is busy; wait for the current animation") end
    controller:ClearActionHold()
    if not controller.ismastersim then
        local platform, px, pz = controller:GetPlatformRelativePosition(x, z)
        local controlmods = controller:EncodeControlMods()
        local function send(noforce)
            controller.remote_controls[G.CONTROL_PRIMARY] = nil
            G.SendRPCToServer(G.RPC.LeftClick, action.action.code, px, pz, target,
                true, controlmods, noforce, action.action.mod_name, platform, platform ~= nil)
        end
        if controller.locomotor == nil then
            action.non_preview_cb = function() send(action.action.canforce) end
        else
            if controller.remote_controls[G.CONTROL_PRIMARY] == nil then
                controller.remote_controls[G.CONTROL_PRIMARY] = 0
                G.SendRPCToServer(G.RPC.LeftClick)
            end
            if action.action ~= G.ACTIONS.WALKTO and controller:CanLocomote() then
                action.preview_cb = function() send(nil) end
            end
        end
    end
    controller:DoAction(action)
    controller:OnLeftUp()
end

local function stop_player()
    local player = G.ThePlayer
    local controller = player and player.components.playercontroller
    if not controller then return end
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

local function update_action()
    if not active then return end
    local job = active
    if job.verb == "select_character" then
        if lifecycle() == "in_game" then
            if G.ThePlayer.prefab == job.character then
                finish(job.id, "succeeded", {character = G.ThePlayer.prefab})
            else
                finish(job.id, "failed", nil, "Spawned as unexpected character: " .. tostring(G.ThePlayer.prefab))
            end
        end
    elseif lifecycle() ~= "in_game" then
        finish(job.id, "failed", nil, "Player left the active world")
    elseif job.verb == "move_to" then
        local x, _, z = G.ThePlayer.Transform:GetWorldPosition()
        if (x - job.x)^2 + (z - job.z)^2 <= 1 then
            finish(job.id, "succeeded", {x = x, z = z})
        end
    elseif job.verb == "harvest" then
        local count = inventory().counts[job.product] or 0
        if count > job.before then
            finish(job.id, "succeeded", {product = job.product, gained = count - job.before, count = count})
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
    seen[command.id] = true
    local args = command.args or {}
    if command.verb == "stop" then
        if active then finish(active.id, "cancelled", nil, "Stopped by agent") end
        stop_player()
        finish(command.id, "succeeded", {stopped = true})
        return
    end
    if active or pending_join then error("Another command is active") end
    if command.verb == "join" then
        if lifecycle() ~= "frontend" then error("Join requires the authenticated frontend") end
        if args.host ~= "127.0.0.1" and args.host ~= "localhost" then error("This development mod only joins localhost") end
        if type(args.port) ~= "number" or args.port < 1 or args.port > 65535 then error("Invalid game server port") end
        pending_join = {id = command.id, host = args.host, port = args.port, password = args.password or ""}
        finish(command.id, "succeeded", {connection_started = true, completion_requires_lifecycle = "character_select or in_game"})
    elseif command.verb == "select_character" then
        if lifecycle() ~= "character_select" then error("Character selection is not open") end
        if args.character ~= "wilson" then error("The first milestone supports Wilson") end
        if not G.IsCharacterOwned("wilson") then error("Wilson is not available for this account") end
        active = {id = command.id, verb = command.verb, character = "wilson", deadline = now() + 30}
        screen().cb("wilson", "wilson_none", "", "", "", "")
    elseif command.verb == "move_to" then
        local player = require_player()
        if type(args.x) ~= "number" or type(args.z) ~= "number" or args.x ~= args.x or args.z ~= args.z
            or math.abs(args.x) > 10000 or math.abs(args.z) > 10000 then error("Invalid destination coordinates") end
        local px, _, pz = player.Transform:GetWorldPosition()
        if (args.x - px)^2 + (args.z - pz)^2 > 64^2 then error("Destination is more than 64 world units away; use shorter waypoints") end
        local action = G.BufferedAction(player, nil, G.ACTIONS.WALKTO, nil, G.Vector3(args.x, 0, args.z))
        perform(action, nil, args.x, args.z)
        active = {id = command.id, verb = command.verb, x = args.x, z = args.z, deadline = now() + 30}
    elseif command.verb == "harvest" then
        require_player()
        local target = G.Ents[tonumber(args.target_id)]
        if not target or not target:IsValid() or not products[target.prefab] then error("Harvest target is no longer present") end
        local x, _, z = target.Transform:GetWorldPosition()
        if G.ThePlayer:GetDistanceSqToInst(target) > 35^2 or not G.CanEntitySeeTarget(G.ThePlayer, target) then
            error("Harvest target is outside the observed area")
        end
        local action = action_for(target)
        if not action then error("Target cannot currently be harvested or picked up") end
        local product = products[target.prefab]
        local before = inventory().counts[product] or 0
        perform(action, target, x, z)
        active = {id = command.id, verb = command.verb, product = product, before = before, deadline = now() + 30}
    else
        error("Unsupported command: " .. tostring(command.verb))
    end
    last_error = nil
end

local function exchange()
    local updated, update_error = pcall(update_action)
    if not updated then
        report_error(update_error)
        if active then finish(active.id, "failed", nil, tostring(update_error)) end
    end
    if inflight_since and now() - inflight_since < 8 then return end
    if inflight_since then report_error("Local bridge response timed out; reconnecting") end
    seq = seq + 1
    request_generation = request_generation + 1
    local generation = request_generation
    local sent_seq = seq
    local sent_results = #results
    local observed, observation = pcall(observe)
    if not observed then
        report_error(observation)
        observation = {lifecycle = lifecycle(), last_error = last_error, observation_failed = true}
    end
    local payload = json.encode_compliant({session = session, seq = seq, lifecycle = lifecycle(), observation = observation, results = results})
    inflight_since = now()
    G.TheSim:QueryServer(endpoint, function(body, success, status)
        if generation ~= request_generation then return end
        inflight_since = nil
        if not success or status ~= 200 then
            if last_error ~= "Local bridge unavailable" then report_error("Local bridge unavailable") end
            return
        end
        local ok, response = pcall(json.decode, body)
        if not ok or type(response) ~= "table" then report_error("Bridge returned invalid JSON"); return end
        if response.ack_seq ~= sent_seq then report_error("Bridge response did not acknowledge this observation"); return end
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
                finish(response.command.id or "invalid", "failed", nil, tostring(message))
            end
        end
    end, "POST", payload)
end

AddGamePostInit(function()
    if task or G.TheNet:IsDedicated() then return end
    print("[DST MCP] Starting client bridge " .. session)
    task = G.TheGlobalInstance:DoStaticPeriodicTask(0.25, function()
        local ok, message = pcall(exchange)
        if not ok then
            report_error(message)
            if active then finish(active.id, "failed", nil, tostring(message)) end
        end
    end, 0.25)
end)
