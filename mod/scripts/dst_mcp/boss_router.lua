-- Unified Boss / Miniboss Specialist Registry & Lazy Loader (`DST_MCP_BossRouter`).
-- Routes supported minibosses to their dedicated pure-Lua specialist models and
-- lazily loads/unloads specialist weights to keep client RAM lean.
-- 100% DST Client Mod Sandbox & `strict.lua` safe (all stdlib bound from GLOBAL).

local _RG = rawget
local _G0 = _RG and (_RG(_G, "GLOBAL") or _G) or GLOBAL
local _rawget = _RG or (_G0 and _G0.rawget)
local _rawset = _G0 and _G0.rawset
local _pcall = _G0 and _G0.pcall
local _type = _G0 and _G0.type
local _getfenv = _G0 and _G0.getfenv

local MODULE_ENV = nil
if _getfenv and _pcall then
    local ok_fe, fe = _pcall(function() return _getfenv(1) end)
    if ok_fe and _type(fe) == "table" then MODULE_ENV = fe end
end

local M = {}

-- Declarative Boss / Miniboss Registry. Adding a future specialist boss only
-- requires adding an entry here plus its pure-Lua runtime/weights modules.
M.BOSS_REGISTRY = {
    minotaur = {
        prefab = "minotaur",
        display_name = "Miniboss Specialist",
        short_label = "MINIBOSS",
        runtime_module = "scripts/dst_mcp/ag_lua_runtime.lua",
        runtime_require = "dst_mcp/ag_lua_runtime",
        runtime_global = "DST_MCP_AgLua",
        weights_module = "scripts/dst_mcp/ag_lua_weights.lua",
        weights_require = "dst_mcp/ag_lua_weights",
        weights_global = "DST_MCP_AgLuaWeights",
        engine_kind = "rl_policy",
        detect_radius = 32,
    },
}

local function resolve_env(G)
    if G == nil then G = _G0 end
    local rg = (G and G.rawget) or _rawget
    local rs = (G and G.rawset) or _rawset
    local function getg(k)
        if rg and G then return rg(G, k) end
        return G and G[k] or nil
    end
    return {
        G = G,
        rawget = rg,
        rawset = rs,
        pairs = getg("pairs"),
        ipairs = getg("ipairs"),
        type = getg("type"),
        tostring = getg("tostring"),
        pcall = getg("pcall"),
        math = getg("math"),
        table = getg("table"),
        package = getg("package"),
        collectgarbage = getg("collectgarbage"),
    }
end

function M.new(G, hooks)
    local env = resolve_env(G)
    hooks = hooks or {}

    local st = {
        active_spec = nil,
        active_target_id = nil,
        active_target_ent = nil,
        loaded_kind = nil,
        lazy_unloads = 0,
    }

    local function is_valid_living_entity(ent)
        if not ent or not ent.IsValid or not ent:IsValid() then return false end
        if not ent.Transform then return false end
        if ent.HasTag then
            if ent:HasTag("INLIMBO") or ent:HasTag("isdead") or ent:HasTag("player") or ent:HasTag("invisible") then
                return false
            end
        end
        if hooks.visible and not hooks.visible(ent) then return false end
        return true
    end

    local function is_targeting_player(ent, player)
        local mc = ent and ent.replica and ent.replica.combat
        return mc ~= nil and mc.GetTarget ~= nil and mc:GetTarget() == player
    end

    local function entity_dist2(a, b)
        if not (a and b and a.Transform and b.Transform) then return env.math.huge end
        local ax, _, az = a.Transform:GetWorldPosition()
        local bx, _, bz = b.Transform:GetWorldPosition()
        local dx, dz = ax - bx, az - bz
        return dx * dx + dz * dz
    end

    local router = {}
    router.BOSS_REGISTRY = M.BOSS_REGISTRY

    function router.is_registered_boss(prefab)
        if env.type(prefab) ~= "string" then return nil end
        return M.BOSS_REGISTRY[prefab]
    end

    function router.list_bosses()
        local list = {}
        for prefab, spec in env.pairs(M.BOSS_REGISTRY) do
            list[#list + 1] = {
                prefab = prefab,
                display_name = spec.display_name,
                detect_radius = spec.detect_radius,
            }
        end
        env.table.sort(list, function(a, b) return a.prefab < b.prefab end)
        return list
    end

    function router.active_boss()
        if not st.active_spec then return nil end
        if hooks.is_boss_active and not hooks.is_boss_active(st.active_spec) then
            return nil
        end
        return {
            prefab = st.active_spec.prefab,
            display_name = st.active_spec.display_name,
            short_label = st.active_spec.short_label,
            target_id = st.active_target_id,
            entity = st.active_target_ent,
        }
    end

    function router.find_boss_for_fight(player, hovered_ent, auto_switch)
        if not player or not player.IsValid or not player:IsValid() or not player.Transform then
            return nil, nil
        end
        if auto_switch == false then
            return nil, nil
        end
        -- 1. Explicitly hovered registered boss always wins.
        if hovered_ent and is_valid_living_entity(hovered_ent) then
            local hspec = M.BOSS_REGISTRY[hovered_ent.prefab]
            if hspec then
                local r = hspec.detect_radius or 32
                if entity_dist2(player, hovered_ent) <= (r + 16) * (r + 16) then
                    return hovered_ent, hspec
                end
            end
        end
        -- 2. Scan within detect_radius for an aggroed or nearest visible registered boss.
        local sim = env.G and env.G.TheSim
        if not sim or not sim.FindEntities then return nil, nil end
        local px, _, pz = player.Transform:GetWorldPosition()
        local max_r = 32
        for _, spec in env.pairs(M.BOSS_REGISTRY) do
            if spec.detect_radius and spec.detect_radius > max_r then max_r = spec.detect_radius end
        end
        local best_ent, best_spec, best_score = nil, nil, env.math.huge
        local ents = sim:FindEntities(px, 0, pz, max_r) or {}
        for _, ent in env.ipairs(ents) do
            if ent ~= player and is_valid_living_entity(ent) then
                local spec = M.BOSS_REGISTRY[ent.prefab]
                if spec then
                    local r = spec.detect_radius or 32
                    local d2 = entity_dist2(player, ent)
                    if d2 <= r * r then
                        local aggro = is_targeting_player(ent, player)
                        local score = d2 + (aggro and 0 or 10000)
                        if score < best_score then
                            best_score = score
                            best_ent = ent
                            best_spec = spec
                        end
                    end
                end
            end
        end
        return best_ent, best_spec
    end

    function router.find_general_target(player, hovered_ent)
        if not player or not player.IsValid or not player:IsValid() or not player.Transform then
            return nil
        end
        if hovered_ent and hovered_ent ~= player and is_valid_living_entity(hovered_ent)
            and not M.BOSS_REGISTRY[hovered_ent.prefab] then
            if hovered_ent.HasTag then
                if hovered_ent:HasTag("companion") or hovered_ent:HasTag("abigail")
                    or hovered_ent:HasTag("critter") or hovered_ent:HasTag("wall")
                    or hovered_ent:HasTag("structure") or hovered_ent:HasTag("ally")
                    or hovered_ent:HasTag("noattack") or hovered_ent:HasTag("FX") then
                    return nil
                end
            end
            local pc = player.replica and player.replica.combat
            if pc then
                if pc.IsAlly and pc:IsAlly(hovered_ent) then return nil end
                if pc.CanTarget and not pc:CanTarget(hovered_ent) then return nil end
            end
            local has_combat = (hovered_ent.replica and hovered_ent.replica.combat ~= nil)
                or (hovered_ent.HasTag and (hovered_ent:HasTag("hostile") or hovered_ent:HasTag("monster") or hovered_ent:HasTag("_combat")))
            if has_combat then return hovered_ent end
        end
        return nil
    end

    function router.dispatch_fight(player, hovered_ent, opts)
        opts = opts or {}
        local auto_switch = opts.auto_switch ~= false
        local boss_ent, boss_spec = router.find_boss_for_fight(player, hovered_ent, auto_switch)
        if boss_ent and boss_spec and hooks.start_boss then
            local ok, err = hooks.start_boss(boss_ent, boss_spec, opts)
            if ok then
                st.active_spec = boss_spec
                st.active_target_id = boss_ent.GUID and env.tostring(boss_ent.GUID) or nil
                st.active_target_ent = boss_ent
                st.loaded_kind = boss_spec.engine_kind
                return "miniboss", boss_ent, boss_spec, nil
            end
            return nil, nil, nil, err or "Boss Specialist failed to start"
        end
        local gen_target = router.find_general_target(player, hovered_ent)
        if hooks.start_general then
            local ok, err = hooks.start_general(gen_target, opts)
            if ok then
                st.active_spec = nil
                st.active_target_id = nil
                st.active_target_ent = nil
                return "fight", gen_target, nil, nil
            end
            return nil, nil, nil, err or "Combat AI failed to start"
        end
        return nil, nil, nil, "No combat handler wired"
    end

    function router.unload_engine(reason, force_unload)
        local spec = st.active_spec
        st.active_spec = nil
        st.active_target_id = nil
        st.active_target_ent = nil
        local should_unload = force_unload == true or (hooks.should_lazy_unload and hooks.should_lazy_unload() == true)
        if not should_unload then return false end
        if hooks.unload_boss_engine then
            env.pcall(hooks.unload_boss_engine, spec, reason)
        end
        local targets = spec and {spec} or {}
        if not spec then
            for _, s in env.pairs(M.BOSS_REGISTRY) do targets[#targets + 1] = s end
        end
        local pkg = env.package
        local rg, rs = env.rawget, env.rawset
        local caller_env = hooks.env
        for _, s in env.ipairs(targets) do
            if env.type(pkg) == "table" and env.type(pkg.loaded) == "table" and env.pcall and rs then
                if s.weights_require then env.pcall(rs, pkg.loaded, s.weights_require, nil) end
                if s.runtime_require then env.pcall(rs, pkg.loaded, s.runtime_require, nil) end
            end
            if rg and rs then
                local scopes = {caller_env, MODULE_ENV, env.G}
                for i = 1, 3 do
                    local scope = scopes[i]
                    if env.type(scope) == "table" then
                        if s.weights_global and rg(scope, s.weights_global) ~= nil then
                            env.pcall(rs, scope, s.weights_global, nil)
                        end
                        if s.runtime_global and rg(scope, s.runtime_global) ~= nil then
                            env.pcall(rs, scope, s.runtime_global, nil)
                        end
                    end
                end
            end
        end
        st.loaded_kind = nil
        st.lazy_unloads = st.lazy_unloads + 1
        if env.collectgarbage and env.pcall then
            env.pcall(env.collectgarbage, "collect")
        end
        return true
    end

    function router.on_disengage(reason)
        return router.unload_engine(reason or "disengage", false)
    end

    function router.stats()
        return {
            registered_count = #router.list_bosses(),
            active_boss = st.active_spec and st.active_spec.prefab or nil,
            lazy_unloads = st.lazy_unloads,
        }
    end

    return router
end

-- Safe export for DST `CreateEnvironment` (`{GLOBAL=G}`), `strict.lua`, `modimport`, & Lua 5.3.
if _getfenv and _rawset and _pcall then
    local ok_e, cur_env = _pcall(function() return _getfenv(1) end)
    if ok_e and _type(cur_env) == "table" then _rawset(cur_env, "DST_MCP_BossRouter", M) end
else
    local ok_w = _pcall and _pcall(function() DST_MCP_BossRouter = M end)
    if not ok_w and _rawset and _type(_G0) == "table" then _rawset(_G0, "DST_MCP_BossRouter", M) end
end
return M
