-- Local integration harness. JavaScript injects the current installed game's
-- JSON source and this project's mod source; neither is duplicated here.
-- Fengari implements Lua 5.3, so expose the name used by DST's Lua 5.1 decoder.
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()
assert(jsonenv.encode_compliant({}) == "[]", "DST empty tables must encode as arrays")

local clock, tick, watchdog, frame_tick, postinit, callback, body = 0, nil, nil, nil, nil, nil, nil
local real_clock = 0
local disconnect_args = nil
local current_screen = {name = "MultiplayerMainScreen"}
local payloads = {}
local update_fn = nil
local bridge_control = {bridge_id = "test-bridge", owner_id = nil, intent = "release"}
local native_world_id = "test-world-save-a"
local viewer_map_enabled = false
local viewer_camera_enabled = false
local marker_text
local function noop() end
local G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = function() end,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    GetStaticTime = function() return clock end,
    -- Simulation and frame-cached real time cannot measure Lua work inside
    -- one tick. Native walltime (also used by DST's profiler) can.
    GetTimeRealSeconds = function() return clock end,
    walltime = function() real_clock = real_clock + 0.001; return real_clock end,
    OnNetworkDisconnect = function(...) disconnect_args = {...}; return "native-disconnect" end,
    TheFrontEnd = {GetActiveScreen = function() return current_screen end, overlayroot = {
        AddChild = function(_, child) return child end,
    }},
    require = function(path)
        if path == "screens/redux/scrapbookdata" then return assert(load(DST_SCRAPBOOK_SOURCE))() end
        assert(path == "widgets/text")
        return function()
            return {SetHAnchor = noop, SetVAnchor = noop, SetScaleMode = noop, SetPosition = noop,
                SetClickable = noop, SetColour = noop, SetString = function(_, value) marker_text = value end}
        end
    end,
    TheNet = {IsDedicated = function() return false end, GetSessionIdentifier = function() return native_world_id end},
    TheInput = {OnControl = function() end, OnMouseButton = function() end, OnRawKey = function() end},
    TheGlobalInstance = {
        components = {},
        AddComponent = function(self,name)
            assert(name == "updatelooper")
            self.components[name] = {
                AddOnUpdateFn = function(_,fn) update_fn = fn end,
                RemoveOnUpdateFn = function(_,fn) assert(fn == update_fn); update_fn = nil end,
            }
        end,
        DoStaticPeriodicTask = function(_, period, fn)
            assert(period > 0, "Polling must be bounded")
            if period == 0.001 then frame_tick = fn elseif period == 0.1 then watchdog = fn else tick = fn end
            return {}
        end,
    },
    TheSim = {
        QueryServer = function(_, url, cb, method, payload)
            if url == "http://127.0.0.1:8771/health" and method == "GET" then
                if cb then cb('{"ok":false}', false, 0) end
                return
            end
            assert(url == "http://127.0.0.1:8766/exchange")
            assert(method == "POST")
            callback, body = cb, payload
            payloads[#payloads + 1] = payload
        end,
    },
}

-- Deliberately provide no standard-library globals directly. The production
-- startup crash was an unqualified pcall; error and tonumber were also absent
-- from DST's CreateEnvironment. All such calls must resolve through GLOBAL.
local env = {GLOBAL = G, AddGamePostInit = function(fn) postinit = fn end}
env.modimport = function(path)
    local modules = {
        ["scripts/dst_mcp/control.lua"] = DST_CONTROL_SOURCE,
        ["scripts/dst_mcp/catalog_data.lua"] = DST_CATALOG_DATA_SOURCE,
        ["scripts/dst_mcp/ruins_actions.lua"] = DST_RUINS_ACTIONS_SOURCE,
        ["scripts/dst_mcp/native_rl_host.lua"] = DST_NATIVE_RL_HOST_SOURCE,
        ["scripts/dst_mcp/cooking.lua"] = DST_COOKING_SOURCE,
    }
    return assert(load(assert(modules[path], path), "@mod/"..path, "t", env))()
end
assert(load(DST_MOD_SOURCE, "@mod/modmain.lua", "t", env))()
assert(postinit, "Mod did not register a startup hook")
postinit()
assert(tick, "Mod did not start a static scheduler")
assert(frame_tick, "Frame timing probe was not registered")
frame_tick()
real_clock = real_clock + 0.06
frame_tick()
local test_x = 0
G.ThePlayer = {Transform = {GetWorldPosition = function() return test_x, 0, 0 end}, HasTag = function(_, tag) return tag == "moving" end}
frame_tick()
frame_tick()
test_x = 0.6
frame_tick()
G.ThePlayer = nil

local immediate_request = false
local function exchange(command, fields)
    clock = clock + 0.25
    if not immediate_request then body = nil end
    if update_fn then update_fn() end
    tick()
    assert(body, "Startup or observation error prevented the bridge heartbeat")
    local request = jsonenv.decode(body)
    if command and command.verb ~= "stop" and command.verb ~= "join" and command.verb ~= "select_character" then
        command.owner_id = command.owner_id or "owner:" .. command.id
        bridge_control = {bridge_id = bridge_control.bridge_id, owner_id = command.owner_id, intent = "run",
            mob_policy=command.policy or (bridge_control.owner_id==command.owner_id and bridge_control.mob_policy or nil)}
    elseif command and command.verb == "stop" and not (command.args and command.args.action_id) then
        bridge_control = {bridge_id = bridge_control.bridge_id, owner_id = nil, intent = "release"}
    end
    if not command then
        for _,entry in ipairs(request.results) do
            if bridge_control.owner_id == "owner:" .. entry.id then
                bridge_control = {bridge_id = bridge_control.bridge_id, intent = "release"}
            end
        end
    end
    local sent = #payloads
    local response = {ack_seq = request.seq, command = command, control = bridge_control,
        viewer_map_enabled = viewer_map_enabled, viewer_camera_enabled = viewer_camera_enabled}
    for key, value in pairs(fields or {}) do response[key] = value end
    callback(jsonenv.encode_compliant(response), true, 200)
    immediate_request = #payloads > sent
    return request
end

local request = exchange({id = "stop1", verb = "stop", args = {}})
assert(request.lifecycle == "frontend" and #request.results == 0)
assert(request.observation.adapter.frame_timing.samples == 4)
assert(request.observation.adapter.frame_timing.over_33_ms == 1 and request.observation.adapter.frame_timing.over_50_ms == 1)
local position = request.observation.adapter.position_timing
assert(position.samples == 2 and position.stationary == 1 and position.over_025 == 1 and position.over_050 == 1)
assert(body:find('"results":%[%]'), "Empty results must be an array")
request = exchange(nil)
assert(request.results[1].status == "succeeded")
local perf = request.observation.adapter.performance
assert(perf and perf.seq == 1, "Performance diagnostics must identify the completed earlier exchange")
assert(perf.observe_ms > 0 and perf.encode_ms > 0 and perf.query_submit_ms > 0 and perf.response_ms > perf.query_submit_ms,
    "Performance diagnostics must use real-time deltas and distinguish native call return from callback latency")
assert(perf.callback_ms > 0 and perf.watchdog_ms >= 0)

-- Hold an HTTP response for two seconds while the independent watchdog runs.
-- This proves Lua progress during inflight HTTP without pretending the normal
-- observation heartbeat can run past its one-request-at-a-time gate.
clock = clock + 0.25
tick()
local delayed_request = jsonenv.decode(body)
local delayed_callback = callback
local sent_count = #payloads
for _ = 1, 20 do
    clock, real_clock = clock + 0.1, real_clock + 0.1
    watchdog()
    tick()
end
assert(#payloads == sent_count, "Delayed HTTP response bypassed the inflight request gate")
delayed_callback(jsonenv.encode_compliant({ack_seq = delayed_request.seq}), true, 200)
request = exchange(nil)
local delayed_perf = request.observation.adapter.performance
assert(delayed_perf.seq == delayed_request.seq and delayed_perf.response_ms >= 2000)
assert(delayed_perf.query_submit_ms < 10, "Asynchronous response delay was misreported as blocking submit time")
assert(delayed_perf.watchdog_ticks_at_response - delayed_perf.watchdog_ticks_at_submit == 20,
    "Independent Lua watchdog did not advance during the delayed response")
assert(request.observation.adapter.counters.observations == delayed_request.observation.adapter.counters.observations + 1)
assert(request.observation.adapter.counters.watchdog_ticks == delayed_request.observation.adapter.counters.watchdog_ticks + 20)

do
    watchdog()
    assert(marker_text == "DST MCP: connected")
    clock = clock + 0.25
    tick()
    callback("", false, 0)
    watchdog()
    assert(marker_text == "DST MCP: waiting for bridge")
    local requests = #payloads
    clock = clock + 1
    tick()
    assert(#payloads == requests, "A refused connection should back off instead of polling each frame")
    clock = clock + 1.1
    tick()
    assert(#payloads == requests + 1)
    local timed_out, old_callback = jsonenv.decode(body), callback
    clock = clock + 8.1
    tick()
    old_callback(jsonenv.encode_compliant({ack_seq = timed_out.seq}), true, 200)
    watchdog()
    assert(marker_text == "DST MCP: waiting for bridge" and #payloads == requests + 1,
        "A stale callback cannot restore the connection or bypass backoff")
    clock = clock + 4.1
    request = exchange(nil)
    watchdog()
    assert(marker_text == "DST MCP: connected", "A fresh acknowledgement must recover the existing adapter session")
    assert(exchange(nil).session == request.session, "The client resumes normal polling after the bridge returns")
end

exchange({id = "unsupported", verb = "unknown", args = {}})
request = exchange(nil)
assert(request.results[1].status == "failed")
assert(request.results[1].error:find("Unsupported command"))

-- Native shard bootstraps have a fresh Lua session and no world. The
-- connecting popup or an empty screen stack is still a loading transition.
do
    local saved = current_screen
    G.RESET_ACTION = {JOIN_SERVER = 3}
    G.Settings = {reset_action = 3, serverIp = "::1", serverPort = "12014", serverPassword = "secret-fixture"}
    G.IsMigrating = function() return not current_screen or current_screen.name == "ConnectingToGamePopup" end
    current_screen = nil
    local loading = exchange(nil)
    assert(loading.lifecycle == "loading" and loading.observation.migrating)
    current_screen = {name = "ConnectingToGamePopup"}
    loading = exchange(nil)
    local endpoint = loading.observation.connection
    assert(loading.lifecycle == "loading" and loading.observation.migrating)
    assert(endpoint.host == "127.0.0.1" and endpoint.port == 12014 and not body:find("secret%-fixture"))
    current_screen = {name = "LoadingScreen"}
    G.Settings.serverIp = "private.example"
    loading = exchange(nil)
    assert(loading.lifecycle == "loading" and loading.observation.connection.loopback == false)
    assert(not body:find("private%.example") and not loading.observation.connection.port)
    G.IsMigrating, G.Settings, G.RESET_ACTION, current_screen = nil, nil, nil, saved
    local lobby = exchange(nil)
    assert(lobby.lifecycle == "frontend" and not lobby.observation.connection)
end

G.IsCharacterOwned = function() return true end
current_screen = {
    name = "LobbyScreen",
    cb = function(character)
        assert(character == "wilson")
        current_screen = {name = "LoadingScreen"}
    end,
}
exchange({id = "choose", verb = "select_character", args = {character = "wilson"}})

local inventory = {
    GetItems = function() return {} end,
    GetActiveItem = function() return nil end,
    IsFull = function() return false end,
}
local controls_enabled = false
G.ThePlayer = {
    prefab = "wilson",
    components = {playercontroller = {
        IsBusy = function() return false end,
        IsEnabled = function() return controls_enabled end,
        ismastersim = true,
        ClearActionHold = function() end,
        RemoteStopAllControls = function() end,
    }},
    replica = {inventory = inventory},
    IsValid = function() return true end,
    HasTag = function() return false end,
    Transform = {GetWorldPosition = function() return 0, 0, 0 end},
    GetDisplayName = function() return "Wilson's \"survivor\"\n第二" end,
}
G.TheSim.FindEntities = function() return {} end
request = exchange(nil)
assert(#request.results == 0, "Character selection completed before spawn controls became ready")
assert(request.lifecycle == "in_game", "Disabled controls must not disguise the world lifecycle")
assert(request.observation.player.controls_enabled == false)
controls_enabled = true
current_screen = {name = "HUD"}
request = exchange(nil)
assert(request.results[1].id == "choose" and request.results[1].status == "succeeded")
assert(not request.observation.observation_failed)
assert(request.observation.player.prefab == "wilson")

G.Ents = {}
exchange({id = "missing", verb = "harvest", args = {target_id = "123"}})
request = exchange(nil)
assert(request.results[1].status == "failed")
assert(request.results[1].error:find("no longer present"))

-- A missing cooking module fails the requested operation while leaving earlier
-- layers online. A subsequent command can load the newly installed module.
local cooking_source = DST_COOKING_SOURCE
DST_COOKING_SOURCE = nil
exchange({id = "missing-cooker-module", verb = "cook_meatballs", args = {target_id = "123"}})
request = exchange(nil)
assert(request.results[1].status == "failed" and request.results[1].error:find("dst_mcp/cooking.lua", 1, true))
DST_COOKING_SOURCE = cooking_source
exchange({id = "missing-cookpot", verb = "cook_meatballs", args = {target_id = "123"}})
request = exchange(nil)
assert(request.results[1].status == "failed" and request.results[1].error:find("visible intact crock pot", 1, true))

-- Dynamic poi_watch emits only visible watched prefabs into observation.watched_pois
-- without adding them to observation.structures, and echoes observation.poi_watch.
do
    local saved_see = G.CanEntitySeeTarget
    local saved_dist = G.ThePlayer.GetDistanceSqToInst
    G.CanEntitySeeTarget = function() return true end
    G.ThePlayer.GetDistanceSqToInst = function(_, target)
        local tx, _, tz = target.Transform:GetWorldPosition()
        return tx * tx + tz * tz
    end
    local glommer_ent = {
        GUID = 9901, prefab = "statueglommer",
        IsValid = function() return true end,
        HasTag = function() return false end,
        Transform = {GetWorldPosition = function() return 10, 0, -4 end},
        entity = {IsVisible = function() return true end},
    }
    local hidden_ent = {
        GUID = 9902, prefab = "moonbase",
        IsValid = function() return true end,
        HasTag = function() return false end,
        Transform = {GetWorldPosition = function() return 18, 0, 6 end},
        entity = {IsVisible = function() return false end},
    }
    G.TheSim.FindEntities = function() return {glommer_ent, hidden_ent} end
    exchange(nil, {poi_watch = {"statueglommer", "moonbase"}})
    local watched = exchange(nil)
    assert(type(watched.observation.poi_watch) == "table" and #watched.observation.poi_watch == 2)
    assert(#watched.observation.watched_pois == 1, "Only visible watched POIs should be emitted")
    assert(watched.observation.watched_pois[1].prefab == "statueglommer")
    assert(#watched.observation.structures == 0, "Dynamic poi_watch must stay isolated from structures")
    exchange(nil, {poi_watch = {}})
    local cleared = exchange(nil)
    assert(#cleared.observation.watched_pois == 0 and #cleared.observation.poi_watch == 0)
    G.TheSim.FindEntities = function() return {} end
    G.CanEntitySeeTarget = saved_see
    G.ThePlayer.GetDistanceSqToInst = saved_dist
end

-- JavaScript validates every emitted byte string with the real JSON.parse,
-- catching the game's nonstandard json.encode even if its own decoder accepts it.
TEST_PAYLOADS = payloads
TEST_CONTEXT = {
    G = G, exchange = exchange,
    advance = function(seconds) clock = clock + seconds end,
    watchdog = function() assert(watchdog); watchdog(); if update_fn then update_fn() end end,
    frame = function() if update_fn then update_fn() end end,
    screen = function(name) current_screen = {name = name} end,
    viewer_map = function(enabled) viewer_map_enabled = enabled end,
    viewer_camera = function(enabled) viewer_camera_enabled = enabled end,
    control = function(control) bridge_control = control end,
    disconnect_args = function() return disconnect_args end,
    world_id = function(id) native_world_id = id end,
}
