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
    TheFrontEnd = {GetActiveScreen = function() return current_screen end},
    TheNet = {IsDedicated = function() return false end},
    TheGlobalInstance = {
        DoStaticPeriodicTask = function(_, period, fn)
            assert(period > 0, "Polling must be bounded")
            if period == 0.001 then frame_tick = fn elseif period == 0.1 then watchdog = fn else tick = fn end
            return {}
        end,
    },
    TheSim = {
        QueryServer = function(_, url, cb, method, payload)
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

local function exchange(command)
    clock = clock + 0.25
    body = nil
    tick()
    assert(body, "Startup or observation error prevented the bridge heartbeat")
    local request = jsonenv.decode(body)
    callback(jsonenv.encode_compliant({ack_seq = request.seq, command = command}), true, 200)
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

exchange({id = "unsupported", verb = "unknown", args = {}})
request = exchange(nil)
assert(request.results[1].status == "failed")
assert(request.results[1].error:find("Unsupported command"))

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
request = exchange(nil)
assert(request.results[1].id == "choose" and request.results[1].status == "succeeded")
assert(not request.observation.observation_failed)
assert(request.observation.player.prefab == "wilson")

G.Ents = {}
exchange({id = "missing", verb = "harvest", args = {target_id = "123"}})
request = exchange(nil)
assert(request.results[1].status == "failed")
assert(request.results[1].error:find("no longer present"))

-- JavaScript validates every emitted byte string with the real JSON.parse,
-- catching the game's nonstandard json.encode even if its own decoder accepts it.
TEST_PAYLOADS = payloads
TEST_CONTEXT = {
    G = G, exchange = exchange,
    advance = function(seconds) clock = clock + seconds end,
    watchdog = function() assert(watchdog); watchdog() end,
    disconnect_args = function() return disconnect_args end,
}
