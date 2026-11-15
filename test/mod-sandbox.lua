-- Local integration harness. JavaScript injects the current installed game's
-- JSON source and this project's mod source; neither is duplicated here.
-- Fengari implements Lua 5.3, so expose the name used by DST's Lua 5.1 decoder.
_G.loadstring = load
local jsonenv = {_G = _G, require = require, module = function() end}
assert(load(DST_JSON_SOURCE, "@installed-dst/json.lua", "t", jsonenv))()
assert(jsonenv.encode_compliant({}) == "[]", "DST empty tables must encode as arrays")

local clock, tick, postinit, callback, body = 0, nil, nil, nil, nil
local current_screen = {name = "MultiplayerMainScreen"}
local payloads = {}
local G = {
    pcall = pcall, error = error, tonumber = tonumber,
    pairs = pairs, ipairs = ipairs, print = function() end,
    math = math, table = table, tostring = tostring, type = type, json = jsonenv,
    GetStaticTime = function() return clock end,
    TheFrontEnd = {GetActiveScreen = function() return current_screen end},
    TheNet = {IsDedicated = function() return false end},
    TheGlobalInstance = {
        DoStaticPeriodicTask = function(_, period, fn)
            assert(period > 0, "Polling must be bounded")
            tick = fn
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
assert(body:find('"results":%[%]'), "Empty results must be an array")
request = exchange(nil)
assert(request.results[1].status == "succeeded")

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
}
