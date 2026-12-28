-- Pure-Lua 5.1.4 `int8 RK` Ancient Guardian (`ag_v2`, `OBS_DIM=196`) Policy Runtime & Encoder.
-- 100% DST Client Mod Sandbox Legal: uses ONLY `GLOBAL` standard libraries (no `io`, `os`, `ffi`).
-- Zero per-step inference & encoding allocations (`0.000000 KB`/step GC), zero `math.exp` calls,
-- strictly <= 15 upvalues per closure (stock Lua 5.1 hard cap = 60), 100% `strict.lua`-safe,
-- exact `sim/train/dataset.py` (`FrameObsTracker`) + `sim/train/live_policy.py` (`LivePolicyEngine`)
-- + `sim/train/lua_ag_student.py` (`fake_int8=True`) 1:1 obs, mask, logit, & argmax parity.
--
-- Public API (exported as both `DST_MCP_AgLua` in mod env and returned table):
--   M.load(spec, G, opts)          -> low-level `int8 RK` policy `{reset, step(obs, mm, vm), ...}`
--   M.create_encoder(G)            -> stateful 1:1 `ag_v2` encoder `{reset, observe_rpcs, extract_frame}`
--   M.create_engine(spec, G, opts) -> drop-in synchronous `live_policy.py`-compatible engine `{reset, step_frame, policy, encoder, info}`

local RAWGET_DEFAULT = rawget
local G_DEFAULT = RAWGET_DEFAULT and (RAWGET_DEFAULT(_G, "GLOBAL") or _G) or GLOBAL

local M = {}
M.OBS_SCHEMA_VERSION = "ag_v2"
M.EXPECTED_OBS_SCHEMA_HASH = "0x14506574103c945d"
M.EXPECTED_ENGINE_FINGERPRINT = "0xc3d98e4764b013f8"
M.OBS_DIM = 196
M.MOVE_ACTIONS = 17
M.VERB_ACTIONS = 18

-- 0-indexed verb table matching `sim/train/__init__.py::VERB_NAMES`
M.VERB_NAMES = {
    [0] = "NONE",
    [1] = "ATTACK_AG",
    [2] = "ATTACK_NEAREST_BEAK",
    [3] = "ATTACK_NEAREST_CRAWLER",
    [4] = "EQUIP_HAMBAT",
    [5] = "EQUIP_LANTERN",
    [6] = "EQUIP_TORCH",
    [7] = "DROP_LANTERN",
    [8] = "PICKUP_LANTERN",
    [9] = "EAT_GLOWBERRY",
    [10] = "EAT_BLUECAP",
    [11] = "CRAFT_FOOTBALLHAT",
    [12] = "CRAFT_TORCH",
    [13] = "REFUEL_LANTERN",
    [14] = "TOSS_TORCH",
    [15] = "PICKUP_TORCH",
    [16] = "ATTACK_NEAREST_SPIDER",
    [17] = "OPEN_CHEST",
}

-- ---------------------------------------------------------------------------
-- 0. Environment Resolution (`strict.lua`-safe + DST `CreateEnvironment`-safe)
-- ---------------------------------------------------------------------------

local function resolve_env(G)
    G = G or G_DEFAULT
    local rawget_fn = RAWGET_DEFAULT or G.rawget
    local function getg(k)
        if rawget_fn then return rawget_fn(G, k) end
        return G[k]
    end
    local err_fn = getg("error")
    local pcall_fn = getg("pcall")
    local ls = getg("loadstring")
    local ld = getg("load")
    local load_fn
    if ls then
        load_fn = ls
    elseif ld then
        -- Lua 5.3 accepts a string directly; stock Lua 5.1 `load` expects a 1-shot reader function.
        load_fn = function(src)
            if pcall_fn then
                local ok, fn, lerr = pcall_fn(ld, src)
                if ok then return fn, lerr end
            end
            local sent = false
            return ld(function()
                if sent then return nil end
                sent = true
                return src
            end)
        end
    else
        err_fn("ag_lua_runtime requires GLOBAL.loadstring or GLOBAL.load")
    end
    local mlib = getg("math")
    local slib = getg("string")
    local tlib = getg("table")
    return {
        G = G,
        load_fn = load_fn,
        math = mlib,
        string = slib,
        table = tlib,
        sqrt = mlib.sqrt,
        cos = mlib.cos,
        sin = mlib.sin,
        floor = mlib.floor,
        abs = mlib.abs,
        huge = mlib.huge,
        pi = mlib.pi,
        atan2 = mlib.atan2 or mlib.atan,
        sbyte = slib.byte,
        sformat = slib.format,
        error = err_fn,
        pairs = getg("pairs"),
        ipairs = getg("ipairs"),
        type = getg("type"),
        tonumber = getg("tonumber"),
        tostring = getg("tostring"),
        walltime = getg("walltime"),
    }
end

-- ---------------------------------------------------------------------------
-- 1. Shared Constants & Pure Helpers (grouped into `C` & `H` for <= 7 upvalues)
-- ---------------------------------------------------------------------------

local C = {
    ARENA_CENTER_X = -632.6,
    ARENA_CENTER_Z = 562.7,
    PILLAR_PERM_PLAYER_CLEAR = 2.85,
    PILLAR_FALLEN_PLAYER_CLEAR = 1.50,
    ENTITY_OBS_RANGE = 30.0,
    FLOWER_OBS_RANGE = 18.0,
    AG_OBS_RANGE = 48.0,
    CHEST_INTERACT_RANGE = 2.8,
    CHEST_TENTACLE_CLEAR_RADIUS = 4.0,
    LANTERN_MIN_RADIUS = 3.0,
    LANTERN_MAX_RADIUS = 5.0,
    TORCH_SKILL_LIGHT_RADIUS = 5.0,
    GLOWBERRY_DURATION_SECS = 60.0,
    WORMLIGHT_GREATER_DURATION_SECS = 240.0,
    GLOWBERRY_MAX_RADIUS = 3.0,
    AG_BURN_LIGHT_RADIUS = 4.0,
    OBS_DIM = 196,
    MOVE_ACTIONS = 17,
    VERB_ACTIONS = 18,
    V_NONE = 0,
    V_ATTACK_AG = 1,
    V_ATTACK_BEAK = 2,
    V_ATTACK_CRAWLER = 3,
    V_EQUIP_HAMBAT = 4,
    V_EQUIP_LANTERN = 5,
    V_EQUIP_TORCH = 6,
    V_DROP_LANTERN = 7,
    V_PICKUP_LANTERN = 8,
    V_EAT_GLOWBERRY = 9,
    V_EAT_BLUECAP = 10,
    V_CRAFT_HAT = 11,
    V_CRAFT_TORCH = 12,
    V_REFUEL_LANTERN = 13,
    V_TOSS_TORCH = 14,
    V_PICKUP_TORCH = 15,
    V_ATTACK_SPIDER = 16,
    V_OPEN_CHEST = 17,
    AG_ANIM_MAP = {
        idle = 0,
        walk_loop = 1,
        hit = 1,
        paw_loop = 2,
        atk_pre = 2,
        atk = 3,
        bite = 4,
        gore = 4,
        stun_pre = 5,
        stun_jump_pre = 5,
        stun_loop = 6,
        stun_hit = 6,
        stun_pst = 7,
        jump_atk_pst = 7,
        taunt = 7,
        jump_atk_pre = 8,
        jump_atk_loop = 9,
        death = 10,
    },
    MELEE_WEAPONS = {
        hambat = true,
        ruins_bat = true,
        nightsword = true,
        glasscutter = true,
        tentaclespike = true,
        spear = true,
        spear_wathgrithr = true,
        spear_wathgrithr_lightning = true,
        spear_wathgrithr_lightning_charged = true,
        sword_lunarplant = true,
        batbat = true,
        trident = true,
        whip = true,
        shieldofterror = true,
        pocketwatch_weapon = true,
        axe = true,
        goldenaxe = true,
        moonglassaxe = true,
        pickaxe = true,
        goldenpickaxe = true,
        multitool_axe_pickaxe = true,
    },
    ARMOR_HEAD = {
        footballhat = true,
        ruinshat = true,
        dreadstonehat = true,
        voidclothhat = true,
        lunarplanthat = true,
        slurtlehat = true,
        wathgrithrhat = true,
        wathgrithr_improvedhat = true,
        hivehat = true,
        eyemaskhat = true,
        cookiecutterhat = true,
        skeletonhat = true,
    },
    ARMOR_BODY = {
        armorruins = true,
        armorwood = true,
        armordreadstone = true,
        armor_voidcloth = true,
        armor_lunarplant = true,
        armorgrass = true,
        armormarble = true,
        armorsnurtleshell = true,
        armordragonfly = true,
        armor_bramble = true,
        armorskeleton = true,
        armor_sanity = true,
    },
    VERB_NAMES = M.VERB_NAMES,
    LC_REASONS = {
        ghost = "lifecycle=ghost",
        lobby = "lifecycle=lobby",
        menu = "lifecycle=menu",
        loading = "lifecycle=loading",
        disconnected = "lifecycle=disconnected",
    },
    EMPTY_TBL = {},
    -- Precomputed 16-compass unit vectors rounded to 4 decimals (matching `live_policy.py::move_dir_to_vec`)
    MOVE_DX = {
        [0] = 0.0,
        [1] = 1.0,
        [2] = 0.9239,
        [3] = 0.7071,
        [4] = 0.3827,
        [5] = 0.0,
        [6] = -0.3827,
        [7] = -0.7071,
        [8] = -0.9239,
        [9] = -1.0,
        [10] = -0.9239,
        [11] = -0.7071,
        [12] = -0.3827,
        [13] = 0.0,
        [14] = 0.3827,
        [15] = 0.7071,
        [16] = 0.9239,
    },
    MOVE_DZ = {
        [0] = 0.0,
        [1] = 0.0,
        [2] = 0.3827,
        [3] = 0.7071,
        [4] = 0.9239,
        [5] = 1.0,
        [6] = 0.9239,
        [7] = 0.7071,
        [8] = 0.3827,
        [9] = 0.0,
        [10] = -0.3827,
        [11] = -0.7071,
        [12] = -0.9239,
        [13] = -1.0,
        [14] = -0.9239,
        [15] = -0.7071,
        [16] = -0.3827,
    },
    -- Precomputed 8-direction ray unit vectors (0, 45, 90, ..., 315 deg)
    COS8 = {
        1.0,
        0.7071067811865476,
        0.0,
        -0.7071067811865475,
        -1.0,
        -0.7071067811865477,
        0.0,
        0.7071067811865474,
    },
    SIN8 = {
        0.0,
        0.7071067811865475,
        1.0,
        0.7071067811865476,
        0.0,
        -0.7071067811865475,
        -1.0,
        -0.7071067811865477,
    },
    DEG2RAD = 3.14159265358979323846 / 180.0,
}

function M.move_dir_to_vec(move_dir)
    if move_dir == nil or move_dir <= 0 or move_dir >= C.MOVE_ACTIONS then
        return 0.0, 0.0
    end
    return C.MOVE_DX[move_dir] or 0.0, C.MOVE_DZ[move_dir] or 0.0
end

local H = {}

function H.py_bool(v, default)
    if v == nil then return default end
    if v == false or v == 0 or v == "" then return false end
    return true
end

function H.to_str(v, env)
    if v == nil then return "" end
    if env.type(v) == "string" then return v end
    return env.tostring(v)
end

function H.starts_with(s, pre, sbyte)
    local n = #pre
    if #s < n then return false end
    for i = 1, n do
        if sbyte(s, i) ~= sbyte(pre, i) then return false end
    end
    return true
end

function H.is_digits(s, sbyte)
    local n = #s
    if n == 0 then return false end
    for i = 1, n do
        local b = sbyte(s, i)
        if b < 48 or b > 57 then return false end
    end
    return true
end

function H.in_excl(excl, n_excl, tid)
    if tid == nil or n_excl <= 0 then return false end
    for i = 1, n_excl do
        if excl[i] == tid then return true end
    end
    return false
end

function H.is_valid_torch_toss_confirm(raw_busy, p_anim)
    return raw_busy
        and p_anim ~= "hit"
        and p_anim ~= "build_pre"
        and p_anim ~= "build_loop"
        and p_anim ~= "quick_eat"
end

function H.world7_passable(x, z)
    if z < 538.5 or z > 595.5 then return false end
    if z < 541.5 then return x >= -638.5 and x <= -621.2 end
    if z < 552.0 then return x >= -654.5 and x <= -613.5 end
    if z < 556.0 then return x >= -658.0 and x <= -609.5 end
    if z < 580.0 then return x >= -662.5 and x <= -607.6 end
    if z < 586.0 then return x >= -654.5 and x <= -609.5 end
    if z < 591.0 then return x >= -653.5 and x <= -614.5 end
    return x >= -644.5 and x <= -621.2
end

function H.fill_clearance_8dir(obs, px, pz, sp_x, sp_z, sp_r, n_sp, sqrt)
    local cos8, sin8 = C.COS8, C.SIN8
    local passable = H.world7_passable
    for i = 1, 8 do
        local ux, uz = cos8[i], sin8[i]
        local best = 20.0
        for step = 1, 40 do
            local d = step * 0.5
            if not passable(px + ux * d, pz + uz * d) then
                local lo, hi = d - 0.5, d
                for _ = 1, 2 do
                    local mid = 0.5 * (lo + hi)
                    if passable(px + ux * mid, pz + uz * mid) then
                        lo = mid
                    else
                        hi = mid
                    end
                end
                best = lo
                break
            end
        end
        for k = 1, n_sp do
            local rx = sp_x[k] - px
            local rz = sp_z[k] - pz
            local r = sp_r[k]
            local proj = rx * ux + rz * uz
            if proj > 0.0 and proj - r < best then
                local perp2 = (rx * rx + rz * rz) - proj * proj
                local r2 = r * r
                if perp2 < r2 then
                    local hit = proj - sqrt(r2 - perp2)
                    if hit < 0.0 then hit = 0.0 end
                    if hit < best then best = hit end
                end
            end
        end
        if best < 0.0 then best = 0.0 elseif best > 20.0 then best = 20.0 end
        obs[28 + i] = best / 20.0
    end
end

function H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, glow_rem, glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, tx, tz, sqrt)
    local lantern_r = (lantern_pct > 0.0)
        and (C.LANTERN_MIN_RADIUS + (C.LANTERN_MAX_RADIUS - C.LANTERN_MIN_RADIUS) * lantern_pct)
        or 0.0
    local dxp, dzp = tx - px, tz - pz
    local dp = sqrt(dxp * dxp + dzp * dzp)
    if hands == "lantern" and lantern_pct > 0.0 and dp <= lantern_r + 10.0 then
        return true
    end
    if hands == "torch" and torch_cnt > 0 and dp <= C.TORCH_SKILL_LIGHT_RADIUS + 8.0 then
        return true
    end
    local glow_r = 0.0
    if glow_rem > 0.0 then
        local denom = (glow_max_secs ~= nil and glow_max_secs > 1.0) and glow_max_secs or C.GLOWBERRY_DURATION_SECS
        local frac = glow_rem / denom
        if frac > 1.0 then frac = 1.0 elseif frac < 0.0 then frac = 0.0 end
        glow_r = C.GLOWBERRY_MAX_RADIUS * frac
    end
    if glow_r >= 1.95 then
        return true
    end
    if has_ag_fire then
        local dxf, dzf = tx - ag_fx, tz - ag_fz
        if sqrt(dxf * dxf + dzf * dzf) <= C.AG_BURN_LIGHT_RADIUS + 0.5 then
            return true
        end
    end
    local gll_x, gll_z, gll_r, n_gll = W.gll_x, W.gll_z, W.gll_r, W.n_gll
    for i = 1, n_gll do
        local gr = gll_r[i]
        if gr > 0.0 then
            local dxg, dzg = tx - gll_x[i], tz - gll_z[i]
            if sqrt(dxg * dxg + dzg * dzg) <= gr + 0.5 then
                return true
            end
        end
    end
    local amb_x, amb_z, amb_r, n_amb = W.amb_x, W.amb_z, W.amb_r, W.n_amb
    local best_amb = 0.0
    for i = 1, n_amb do
        local lr = amb_r[i]
        if lr > 0.0 then
            local dxa, dza = tx - amb_x[i], tz - amb_z[i]
            local d = sqrt(dxa * dxa + dza * dza)
            if d <= lr then
                local cov = lr - d
                if cov > best_amb then best_amb = cov end
            end
        end
    end
    if best_amb > 0.25 then
        return true
    end
    return glow_r > 0.2 and dp <= glow_r
end

function H.resolve_melee(p, is_holding_melee, tonumber_fn)
    local has_melee = false
    local melee_pct = 0.0
    local raw_hm = p.has_melee
    local raw_mp = p.melee_pct
    local raw_hb = p.hambat_pct
    local raw_hp = p.hands_pct
    if raw_hm ~= nil then
        has_melee = H.py_bool(raw_hm, false)
        if not has_melee then
            melee_pct = 0.0
        elseif raw_mp ~= nil then
            melee_pct = tonumber_fn(raw_mp) or 0.0
        elseif raw_hb ~= nil then
            melee_pct = tonumber_fn(raw_hb) or 0.0
        elseif is_holding_melee and raw_hp ~= nil then
            melee_pct = tonumber_fn(raw_hp) or 0.0
        else
            melee_pct = 1.0
        end
    elseif raw_mp ~= nil then
        melee_pct = tonumber_fn(raw_mp) or 0.0
        has_melee = (melee_pct > 0.0) or is_holding_melee
    elseif raw_hb ~= nil then
        melee_pct = tonumber_fn(raw_hb) or 0.0
        has_melee = (melee_pct > 0.0)
    elseif is_holding_melee then
        melee_pct = (raw_hp ~= nil) and (tonumber_fn(raw_hp) or 0.0) or 1.0
        has_melee = true
    end
    if melee_pct < 0.0 then melee_pct = 0.0 elseif melee_pct > 1.0 then melee_pct = 1.0 end
    return has_melee, melee_pct
end

function H.resolve_armor(p, tonumber_fn, floor_fn)
    local head_pref = p.head
    local body_pref = p.body
    local head_is_armor = (head_pref == nil) or (C.ARMOR_HEAD[head_pref] == true)
    local head_pct = head_is_armor and ((p.head_pct ~= nil) and (tonumber_fn(p.head_pct) or 0.0) or 0.0) or 0.0
    local body_is_armor = (body_pref ~= nil and C.ARMOR_BODY[body_pref] == true)
    local body_pct = 0.0
    if body_is_armor then
        body_pct = (p.body_pct ~= nil) and (tonumber_fn(p.body_pct) or 0.0) or 1.0
    end
    local armor_pct = (body_pct > head_pct) and body_pct or head_pct
    if armor_pct < 0.0 then armor_pct = 0.0 elseif armor_pct > 1.0 then armor_pct = 1.0 end
    local armor_cnt
    if p.armor_cnt ~= nil then
        armor_cnt = floor_fn(tonumber_fn(p.armor_cnt) or 0)
    else
        armor_cnt = (p.hats ~= nil) and floor_fn(tonumber_fn(p.hats) or 0) or 0
        if head_pref ~= nil and head_pref ~= "footballhat" and C.ARMOR_HEAD[head_pref] == true then
            armor_cnt = armor_cnt + 1
        end
        if body_is_armor then
            armor_cnt = armor_cnt + 1
        end
    end
    return armor_pct, armor_cnt
end

function H.nearest_dropperweb_dist(fr, px, pz, tonumber_fn, sqrt_fn, type_fn)
    local best = 2.0
    local dwebs = fr.dropperwebs
    if type_fn(dwebs) == "table" then
        local nd = #dwebs
        for i = 1, nd do
            local dw = dwebs[i]
            if type_fn(dw) == "table" and dw.x ~= nil and dw.z ~= nil then
                local dx = (tonumber_fn(dw.x) or 0.0) - px
                local dz = (tonumber_fn(dw.z) or 0.0) - pz
                local d = sqrt_fn(dx * dx + dz * dz) / 25.0
                if d < best then best = d end
            end
        end
    end
    return best
end

function H.map_rpc_to_verb(rpc, env)
    if env.type(rpc) ~= "table" then return C.V_NONE end
    local name = rpc.rpc
    local act = rpc.action
    local tgt = rpc.target
    local tgt_prefab = (env.type(tgt) == "table") and tgt.prefab or nil
    local item = rpc.item
    local item_prefab = (env.type(item) == "table") and item.prefab or nil
    local recipe = rpc.recipe

    if name == "AttackButton" then
        if H.py_bool(rpc.released, false) then return C.V_NONE end
        if tgt_prefab == "minotaur" then return C.V_ATTACK_AG end
        if tgt_prefab == "terrorbeak" or tgt_prefab == "ruinsnightmare" then return C.V_ATTACK_BEAK end
        if tgt_prefab == "crawlinghorror" then return C.V_ATTACK_CRAWLER end
        if tgt_prefab == "spider_dropper" then return C.V_ATTACK_SPIDER end
        return C.V_NONE
    end

    if name == "UseItemFromInvTile" then
        if act == "EQUIP" then
            if item_prefab ~= nil and C.MELEE_WEAPONS[item_prefab] == true then return C.V_EQUIP_HAMBAT end
            if item_prefab == "lantern" then return C.V_EQUIP_LANTERN end
            if item_prefab == "torch" then return C.V_EQUIP_TORCH end
        elseif act == "EAT" then
            if item_prefab == "wormlight_lesser" or item_prefab == "wormlight" then return C.V_EAT_GLOWBERRY end
            if item_prefab == "blue_cap" or item_prefab == "perogies" or item_prefab == "pierogi" then return C.V_EAT_BLUECAP end
        elseif (act == "ADDFUEL" or act == "ADDWETFUEL") and item_prefab == "lantern" then
            return C.V_REFUEL_LANTERN
        end
        return C.V_NONE
    end

    if name == "ControllerUseItemOnItemFromInvTile" and (act == "ADDFUEL" or act == "ADDWETFUEL") then
        local args = rpc.args
        local c_tgt = (env.type(args) == "table" and env.type(args[2]) == "table") and args[2] or nil
        if (c_tgt and c_tgt.prefab == "lantern") or tgt_prefab == "lantern" or item_prefab == "lantern" then
            return C.V_REFUEL_LANTERN
        end
        return C.V_NONE
    end

    if name == "ControllerUseItemOnSceneFromInvTile" and (act == "ADDFUEL" or act == "ADDWETFUEL") then
        local args = rpc.args
        local c_tgt = (env.type(args) == "table" and env.type(args[3]) == "table") and args[3] or nil
        if (c_tgt and c_tgt.prefab == "lantern") or tgt_prefab == "lantern" or item_prefab == "lantern" then
            return C.V_REFUEL_LANTERN
        end
        return C.V_NONE
    end

    if name == "LeftClick" and (act == "ADDFUEL" or act == "ADDWETFUEL") and tgt_prefab == "lantern" then
        return C.V_REFUEL_LANTERN
    end

    if name == "DropItemFromInvTile" then
        if item_prefab == "lantern" then return C.V_DROP_LANTERN end
        return C.V_NONE
    end

    if name == "MakeRecipeFromMenu" then
        if recipe == "footballhat" then return C.V_CRAFT_HAT end
        if recipe == "torch" then return C.V_CRAFT_TORCH end
        return C.V_NONE
    end

    if name == "RightClick" and act == "TOSS" then
        return C.V_TOSS_TORCH
    end

    if (name == "ActionButton" or name == "LeftClick") and act == "PICKUP" then
        if tgt_prefab == "lantern" then return C.V_PICKUP_LANTERN end
        if tgt_prefab == "torch" then return C.V_PICKUP_TORCH end
        return C.V_NONE
    end

    if name == "LeftClick" and act == "RUMMAGE" and tgt_prefab == "minotaurchest" then
        return C.V_OPEN_CHEST
    end

    return C.V_NONE
end

-- ---------------------------------------------------------------------------
-- 2. Base64 Decoder & Lua 5.1.4 `int8 RK` Bytecode Compiler
-- ---------------------------------------------------------------------------

local function decode_b64_to_bytes(b64_str, env)
    local sbyte = env.sbyte
    local floor = env.floor
    local lut = {}
    local alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
    for i = 1, 64 do
        lut[sbyte(alpha, i)] = i - 1
    end
    local out = {}
    local n = 0
    local len = #b64_str
    local i = 1
    while i <= len do
        local c1, c2, c3, c4 = sbyte(b64_str, i, i + 3)
        i = i + 4
        local v1 = lut[c1]
        local v2 = lut[c2]
        if v1 and v2 then
            local v3 = c3 and lut[c3] or nil
            local v4 = c4 and lut[c4] or nil
            local triple = v1 * 262144 + v2 * 4096 + (v3 or 0) * 64 + (v4 or 0)
            local b1 = floor(triple / 65536)
            local rem = triple - b1 * 65536
            local b2 = floor(rem / 256)
            local b3 = rem - b2 * 256
            n = n + 1; out[n] = b1
            if v3 then n = n + 1; out[n] = b2 end
            if v4 then n = n + 1; out[n] = b3 end
        end
    end
    return out
end

local function compile_int8_rk_linear(bytes, offset, M_rows, K_cols, scales, biases, env)
    local tconcat = env.table.concat
    local srep = env.string.rep
    local load_fn = env.load_fn
    local errfn = env.error
    local tostring_fn = env.tostring

    local has_bias = biases ~= nil
    local sub_fns = {}
    -- Using closure-bound upvalues `(b, sc)`, `function(x, y)` has 2 params + 1 `a` + K locals:
    -- K <= 196 uses 199 <= 200 locals (single-pass 100% RK immediate hits, even for OBS_DIM=196!).
    -- For K > 196 (e.g. dense HardGRU-256 `gru_hh` K=256), use `k_step = 128`, `block_rows = 48`
    -- (2 + 48 + 128 = 178 <= 200 locals, 2 passes instead of 3, 16 sub_fns instead of 24).
    local single_pass = (K_cols <= 196)
    local block_rows = single_pass and ((M_rows > 384) and 192 or 128) or 48
    local ptr = offset

    for r0 = 0, M_rows - 1, block_rows do
        local r1 = r0 + block_rows
        if r1 > M_rows then r1 = M_rows end
        local buf = {}
        local nb = 0
        local function emit(s) nb = nb + 1; buf[nb] = s end

        emit("return function(b, sc)")
        emit("return function(x, y)")
        if single_pass then
            emit("local a")
            for j0 = 1, K_cols, 16 do
                local j1 = j0 + 15
                if j1 > K_cols then j1 = K_cols end
                local lhs, rhs = {}, {}
                for j = j0, j1 do
                    lhs[#lhs + 1] = "x" .. j
                    rhs[#rhs + 1] = "x[" .. j .. "]"
                end
                emit("local " .. tconcat(lhs, ",") .. "=" .. tconcat(rhs, ","))
            end
            for i = r0 + 1, r1 do
                local first = true
                local terms = {}
                local nt = 0
                local row_base = ptr + (i - 1) * K_cols - 1
                for j = 1, K_cols do
                    local q = bytes[row_base + j] - 128
                    if q ~= 0 then
                        nt = nt + 1
                        if q == 1 then
                            terms[nt] = (nt == 1 and first) and ("x" .. j) or ("+x" .. j)
                        elseif q == -1 then
                            terms[nt] = "-x" .. j
                        elseif q > 0 then
                            terms[nt] = (nt == 1 and first) and (q .. "*x" .. j) or ("+" .. q .. "*x" .. j)
                        else
                            terms[nt] = "-" .. (-q) .. "*x" .. j
                        end
                        if nt == 16 then
                            if first then emit("a=" .. tconcat(terms)); first = false
                            else emit("a=a" .. tconcat(terms)) end
                            terms = {}; nt = 0
                        end
                    end
                end
                if nt > 0 then
                    if first then emit("a=" .. tconcat(terms)); first = false
                    else emit("a=a" .. tconcat(terms)) end
                elseif first then
                    emit("a=0")
                end
                if has_bias then
                    emit("y[" .. i .. "]=b[" .. i .. "]+a*sc[" .. i .. "]")
                else
                    emit("y[" .. i .. "]=a*sc[" .. i .. "]")
                end
            end
        else
            local nr = r1 - r0
            local names = {}
            for r = 1, nr do names[r] = "a" .. r end
            emit("local " .. tconcat(names, ",") .. "=" .. srep("0,", nr - 1) .. "0")
            for k0 = 1, K_cols, 128 do
                local k1 = k0 + 127
                if k1 > K_cols then k1 = K_cols end
                emit("do")
                for j0 = k0, k1, 16 do
                    local j1 = j0 + 15
                    if j1 > k1 then j1 = k1 end
                    local lhs, rhs = {}, {}
                    for j = j0, j1 do
                        lhs[#lhs + 1] = "x" .. (j - k0 + 1)
                        rhs[#rhs + 1] = "x[" .. j .. "]"
                    end
                    emit("local " .. tconcat(lhs, ",") .. "=" .. tconcat(rhs, ","))
                end
                for r = 1, nr do
                    local i = r0 + r
                    local an = "a" .. r
                    local terms = {}
                    local nt = 0
                    local row_base = ptr + (i - 1) * K_cols - 1
                    for j = k0, k1 do
                        local q = bytes[row_base + j] - 128
                        if q ~= 0 then
                            local xn = "x" .. (j - k0 + 1)
                            nt = nt + 1
                            if q == 1 then terms[nt] = "+" .. xn
                            elseif q == -1 then terms[nt] = "-" .. xn
                            elseif q > 0 then terms[nt] = "+" .. q .. "*" .. xn
                            else terms[nt] = "-" .. (-q) .. "*" .. xn end
                            if nt == 16 then
                                emit(an .. "=" .. an .. tconcat(terms))
                                terms = {}; nt = 0
                            end
                        end
                    end
                    if nt > 0 then
                        emit(an .. "=" .. an .. tconcat(terms))
                    end
                end
                emit("end")
            end
            for r = 1, nr do
                local i = r0 + r
                if has_bias then
                    emit("y[" .. i .. "]=b[" .. i .. "]+a" .. r .. "*sc[" .. i .. "]")
                else
                    emit("y[" .. i .. "]=a" .. r .. "*sc[" .. i .. "]")
                end
            end
        end
        emit("end")
        emit("end")
        local chunk, lerr = load_fn(tconcat(buf, "\n"))
        if not chunk then
            errfn("AG int8 RK compile failed (" .. M_rows .. "x" .. K_cols .. "): " .. tostring_fn(lerr))
        end
        sub_fns[#sub_fns + 1] = chunk()(biases, scales)
    end

    local nsub = #sub_fns
    local call_fn
    if nsub == 1 then
        call_fn = sub_fns[1]
    elseif nsub == 2 then
        local f1, f2 = sub_fns[1], sub_fns[2]
        call_fn = function(x, y) f1(x, y); f2(x, y) end
    elseif nsub == 3 then
        local f1, f2, f3 = sub_fns[1], sub_fns[2], sub_fns[3]
        call_fn = function(x, y) f1(x, y); f2(x, y); f3(x, y) end
    else
        call_fn = function(x, y)
            for idx = 1, nsub do sub_fns[idx](x, y) end
        end
    end
    return call_fn, ptr + M_rows * K_cols
end

local function make_vec(n)
    local t = {}
    for i = 1, n do t[i] = 0.0 end
    return t
end

-- ---------------------------------------------------------------------------
-- 3. Low-Level `int8 RK` Policy Runtime (`M.load`)
-- ---------------------------------------------------------------------------

function M.load(spec, G, opts)
    local env = resolve_env(G)
    local sqrt = env.sqrt

    if env.type(spec) ~= "table" or env.type(spec.config) ~= "table" then
        env.error("ag_lua_runtime.load requires a valid exported AG weights table")
    end
    if spec.obs_schema_version ~= M.OBS_SCHEMA_VERSION then
        env.error("AG weight bundle obs_schema_version mismatch: " .. env.tostring(spec.obs_schema_version))
    end
    if spec.obs_schema_hash ~= M.EXPECTED_OBS_SCHEMA_HASH then
        env.error("AG weight bundle obs_schema_hash mismatch: " .. env.tostring(spec.obs_schema_hash)
            .. " != " .. M.EXPECTED_OBS_SCHEMA_HASH)
    end
    local allow_fp = (env.type(opts) == "table" and opts.allow_engine_fingerprint_mismatch == true)
    if (not allow_fp) and spec.engine_fingerprint ~= M.EXPECTED_ENGINE_FINGERPRINT then
        env.error("AG weight bundle engine_fingerprint mismatch: " .. env.tostring(spec.engine_fingerprint)
            .. " != " .. M.EXPECTED_ENGINE_FINGERPRINT)
    end
    if env.type(spec.qweights_b64) ~= "string" or #spec.qweights_b64 == 0 then
        env.error("AG weight bundle missing qweights_b64 payload")
    end
    if env.type(spec.qweight_bytes) ~= "number" or spec.qweight_bytes <= 0 then
        env.error("AG weight bundle missing valid qweight_bytes")
    end

    local t0 = env.walltime and (env.walltime() * 1000.0) or 0.0
    local bytes = decode_b64_to_bytes(spec.qweights_b64, env)
    if #bytes ~= spec.qweight_bytes then
        env.error("AG weight bundle decoded byte count mismatch: got " .. #bytes .. " expected " .. env.tostring(spec.qweight_bytes))
    end

    local cfg = spec.config
    local enc_dim = cfg.enc_dim
    local hidden_dim = cfg.hidden_dim
    local gru_rank = cfg.gru_rank or 0
    local arch_variant = cfg.arch_variant
        or ((gru_rank > 0) and ("mlp_lr_hard_gru_r" .. gru_rank) or "mlp_hard_gru")
    local L = spec.layers
    local N = spec.norms

    local ptr = 1
    local function build_lin(name)
        local l = L[name]
        if not l then env.error("Missing AG layer: " .. name) end
        local fn
        fn, ptr = compile_int8_rk_linear(bytes, ptr, l.M, l.K, l.sc, l.b, env)
        return fn
    end

    local K = {
        enc1 = build_lin("enc1"),
        enc2 = build_lin("enc2"),
        ln1_g = N.ln1.g,
        ln1_b = N.ln1.b,
        ln2_g = N.ln2.g,
        ln2_b = N.ln2.b,
    }
    if gru_rank == 0 then
        K.gru_ih = build_lin("gru_ih")
        K.gru_hh = build_lin("gru_hh")
    else
        K.gru_ih_v = build_lin("gru_ih_v")
        K.gru_ih_u = build_lin("gru_ih_u")
        K.gru_hh_v = build_lin("gru_hh_v")
        K.gru_hh_u = build_lin("gru_hh_u")
    end
    K.move_head = build_lin("move_head")
    K.verb_head = build_lin("verb_head")

    if ptr - 1 ~= #bytes then
        env.error("AG weight stream cursor mismatch: consumed " .. (ptr - 1) .. " of " .. #bytes)
    end

    -- Preallocated zero-GC scratch tables
    local S = {
        z1 = make_vec(enc_dim),
        z2 = make_vec(enc_dim),
        gi = make_vec(3 * hidden_dim),
        gh = make_vec(3 * hidden_dim),
        tmp_r = (gru_rank > 0) and make_vec(gru_rank) or nil,
        h = make_vec(hidden_dim),
        move_logits = make_vec(M.MOVE_ACTIONS),
        verb_logits = make_vec(M.VERB_ACTIONS),
    }
    local C_pol = {
        enc_dim = enc_dim,
        inv_enc = 1.0 / enc_dim,
        hidden_dim = hidden_dim,
        h2 = 2 * hidden_dim,
        gru_rank = gru_rank,
        move_n = M.MOVE_ACTIONS,
        verb_n = M.VERB_ACTIONS,
    }

    local load_ms = env.walltime and (env.walltime() * 1000.0 - t0) or 0.0

    -- Strictly 2 upvalues (S, C_pol)
    local function reset()
        local h = S.h
        for i = 1, C_pol.hidden_dim do h[i] = 0.0 end
    end

    -- Strictly 4 upvalues (K, S, C_pol, sqrt)! Zero allocations per step!
    local function step(obs, move_mask, verb_mask)
        local ed = C_pol.enc_dim
        local inv_e = C_pol.inv_enc
        local z1 = S.z1
        local z2 = S.z2

        -- 1. enc1 -> LayerNorm -> hard_silu
        K.enc1(obs, z1)
        local sum1 = 0.0
        for i = 1, ed do sum1 = sum1 + z1[i] end
        local mean1 = sum1 * inv_e
        local var1 = 0.0
        for i = 1, ed do
            local d = z1[i] - mean1
            var1 = var1 + d * d
        end
        local istd1 = 1.0 / sqrt(var1 * inv_e + 1e-5)
        local g1, b1 = K.ln1_g, K.ln1_b
        for i = 1, ed do
            local v = (z1[i] - mean1) * istd1 * g1[i] + b1[i]
            local s = 0.2 * v + 0.5
            if s < 0.0 then s = 0.0 elseif s > 1.0 then s = 1.0 end
            z1[i] = v * s
        end

        -- 2. enc2 -> LayerNorm -> hard_silu
        K.enc2(z1, z2)
        local sum2 = 0.0
        for i = 1, ed do sum2 = sum2 + z2[i] end
        local mean2 = sum2 * inv_e
        local var2 = 0.0
        for i = 1, ed do
            local d = z2[i] - mean2
            var2 = var2 + d * d
        end
        local istd2 = 1.0 / sqrt(var2 * inv_e + 1e-5)
        local g2, b2 = K.ln2_g, K.ln2_b
        for i = 1, ed do
            local v = (z2[i] - mean2) * istd2 * g2[i] + b2[i]
            local s = 0.2 * v + 0.5
            if s < 0.0 then s = 0.0 elseif s > 1.0 then s = 1.0 end
            z2[i] = v * s
        end

        -- 3. HardGRUCellQ (dense or low-rank)
        local h = S.h
        local gi = S.gi
        local gh = S.gh
        if C_pol.gru_rank == 0 then
            K.gru_ih(z2, gi)
            K.gru_hh(h, gh)
        else
            local tr = S.tmp_r
            K.gru_ih_v(z2, tr)
            K.gru_ih_u(tr, gi)
            K.gru_hh_v(h, tr)
            K.gru_hh_u(tr, gh)
        end
        local H_dim = C_pol.hidden_dim
        local H2 = C_pol.h2
        for i = 1, H_dim do
            local r = 0.2 * (gi[i] + gh[i]) + 0.5
            if r < 0.0 then r = 0.0 elseif r > 1.0 then r = 1.0 end
            local z = 0.2 * (gi[H_dim + i] + gh[H_dim + i]) + 0.5
            if z < 0.0 then z = 0.0 elseif z > 1.0 then z = 1.0 end
            local n = gi[H2 + i] + r * gh[H2 + i]
            if n < -1.0 then n = -1.0 elseif n > 1.0 then n = 1.0 end
            h[i] = (1.0 - z) * n + z * h[i]
        end

        -- 4. Factored Move (17) & Verb (18) heads + masked argmax (0-indexed actions)
        local ml = S.move_logits
        local vl = S.verb_logits
        K.move_head(h, ml)
        K.verb_head(h, vl)

        local best_m = 0
        local best_mv = -1e30
        local any_m = false
        for i = 1, C_pol.move_n do
            local ok = (move_mask == nil) or (move_mask[i] == true)
                or (move_mask[i] ~= false and move_mask[i] ~= nil and move_mask[i] > 0)
            if ok then
                any_m = true
                local v = ml[i]
                if v > best_mv then best_mv = v; best_m = i - 1 end
            end
        end
        if not any_m then best_m = 0 end

        local best_v = 0
        local best_vv = -1e30
        local any_v = false
        for i = 1, C_pol.verb_n do
            local ok = (verb_mask == nil) or (verb_mask[i] == true)
                or (verb_mask[i] ~= false and verb_mask[i] ~= nil and verb_mask[i] > 0)
            if ok then
                any_v = true
                local v = vl[i]
                if v > best_vv then best_vv = v; best_v = i - 1 end
            end
        end
        if not any_v then best_v = 0 end

        return best_m, best_v, ml, vl
    end

    local info = {
        obs_schema_version = spec.obs_schema_version,
        obs_schema_hash = spec.obs_schema_hash,
        engine_fingerprint = spec.engine_fingerprint,
        weights_sha256 = spec.weights_sha256,
        policy_hz = spec.policy_hz,
        arch_variant = arch_variant,
        actor_params = spec.actor_params,
        load_ms = load_ms,
        enc_dim = enc_dim,
        hidden_dim = hidden_dim,
        gru_rank = gru_rank,
    }

    return {
        reset = reset,
        step = step,
        move_logits = S.move_logits,
        verb_logits = S.verb_logits,
        hidden = S.h,
        load_ms = load_ms,
        arch_variant = arch_variant,
        actor_params = spec.actor_params,
        weights_sha256 = spec.weights_sha256,
        policy_hz = spec.policy_hz,
        info = info,
    }
end

-- ---------------------------------------------------------------------------
-- 4. Zero-GC Stateful `ag_v2` Frame Encoder (`M.create_encoder`)
--    Exact 1:1 port of `sim/train/dataset.py::FrameObsTracker`
-- ---------------------------------------------------------------------------

local function create_encoder_impl(env)
    local MAX_GT = 16
    local MAX_RT = 16

    local gt_pool = {}
    for i = 1, MAX_GT do
        gt_pool[i] = {
            id = nil, x = 0.0, z = 0.0, rem = 0.0, land_t = 0.0,
            n_excl = 0, excl = {},
        }
    end

    local rt_pool = {}
    for i = 1, MAX_RT do
        rt_pool[i] = { id = nil, x = 0.0, z = 0.0, r = 0.0, landed = true }
    end

    -- All persistent tracker state in ONE table (`st`)
    local st = {
        glow_rem = 0.0,
        glow_max_secs = C.GLOWBERRY_DURATION_SECS,
        pending_glow_eat_until_t = -99.0,
        pending_glow_dur = C.GLOWBERRY_DURATION_SECS,
        pt_active = false,
        pt_x = 0.0,
        pt_z = 0.0,
        pt_until_t = -99.0,
        pt_n_excl = 0,
        pt_excl = {},
        pp_active = false,
        pp_has_pos = false,
        pp_x = 0.0,
        pp_z = 0.0,
        pp_tgt_id = nil,
        pp_until_t = -99.0,
        pending_craft_torch_until_t = -99.0,
        prev_glow_cnt = nil,
        prev_torch_cnt = nil,
        gt = gt_pool,
        n_gt = 0,
        prev_px = nil,
        prev_pz = nil,
        prev_t = nil,
        prev_ag_x = nil,
        prev_ag_z = nil,
        prev_ag_anim = "",
        ag_anim_start_t = nil,
        leap_locked = false,
        leap_tx = 0.0,
        leap_tz = 0.0,
        sa_id = {},
        sa_t = {},
        sa_seen = {},
        n_sa = 0,
        bf_id = {},
        bf_t = {},
        bf_seen = {},
        n_bf = 0,
    }

    -- All preallocated zero-GC scratch buffers in ONE table (`W`)
    local obs = make_vec(C.OBS_DIM)
    local mmask = {}
    for i = 1, C.MOVE_ACTIONS do mmask[i] = 1 end
    local vmask = {}
    for i = 1, C.VERB_ACTIONS do vmask[i] = 0 end
    local rt_view = {}

    local W = {
        obs = obs,
        mmask = mmask,
        vmask = vmask,
        -- Solid pillars (for fallback clearance_8dir)
        sp_x = {}, sp_z = {}, sp_r = {},
        -- Pillar obs candidates
        pe_fall = {}, pe_d = {}, pe_pl = {},
        -- Shadow & spider candidates
        sh_d = {}, sh_ent = {},
        spdr_d = {}, spdr_ent = {},
        -- Tentacles
        at_x = {}, at_z = {},
        te_d = {}, te_tn = {},
        -- Lights: lanterns, flowers, ground lantern lights, ambient lights, recorded torches
        le_d = {}, le_d6 = {}, le_x = {}, le_z = {}, le_r = {},
        le_rexp = {}, le_vis = {}, le_idnum = {}, le_idval = {}, le_idstr = {},
        vis_le = {},
        gll_x = {}, gll_z = {}, gll_r = {}, n_gll = 0,
        fl_d = {}, fl_x = {}, fl_z = {}, fl_r = {},
        amb_x = {}, amb_z = {}, amb_r = {}, n_amb = 0,
        rt_pool = rt_pool,
        rt_view = rt_view,
        prev_n_rt = 0,
        -- Ground torch binding & combined torch sorting
        bound_ids = {},
        bc_d = {}, bc_tid = {}, bc_gi = {}, bc_x = {}, bc_z = {},
        used_tids = {},
        used_gis = {},
        ct_d = {}, ct_x = {}, ct_z = {}, ct_landed = {},
        -- Single reusable result table
        res = {
            obs = obs,
            move_mask = mmask,
            verb_mask = vmask,
            px = 0.0,
            pz = 0.0,
            ag_p2 = false,
            unrecorded_light_present = false,
            recorded_torches = rt_view,
            n_recorded_torches = 0,
        },
    }

    -- Strictly 1 upvalue (`st`)
    local function reset()
        st.glow_rem = 0.0
        st.glow_max_secs = 60.0
        st.pending_glow_eat_until_t = -99.0
        st.pending_glow_dur = 60.0
        st.pt_active = false
        st.pt_until_t = -99.0
        st.pt_n_excl = 0
        st.pp_active = false
        st.pp_has_pos = false
        st.pp_tgt_id = nil
        st.pp_until_t = -99.0
        st.pending_craft_torch_until_t = -99.0
        st.prev_glow_cnt = nil
        st.prev_torch_cnt = nil
        st.n_gt = 0
        st.prev_px = nil
        st.prev_pz = nil
        st.prev_t = nil
        st.prev_ag_x = nil
        st.prev_ag_z = nil
        st.prev_ag_anim = ""
        st.ag_anim_start_t = nil
        st.leap_locked = false
        st.leap_tx = 0.0
        st.leap_tz = 0.0
        st.n_sa = 0
        st.n_bf = 0
    end

    -- Strictly 1 upvalue (`st`)
    local function add_ground_torch(x, z, rem, land_t, excl_src, n_excl_src)
        local n_gt = st.n_gt
        local slot
        if n_gt < MAX_GT then
            n_gt = n_gt + 1
            st.n_gt = n_gt
            slot = st.gt[n_gt]
        else
            -- Recycle oldest slot in-place if >16 simultaneous ground torches ever occur
            local first = st.gt[1]
            for i = 1, MAX_GT - 1 do st.gt[i] = st.gt[i + 1] end
            st.gt[MAX_GT] = first
            slot = first
        end
        slot.id = nil
        slot.x = x
        slot.z = z
        slot.rem = rem
        slot.land_t = land_t
        local ne = n_excl_src or 0
        slot.n_excl = ne
        local dest = slot.excl
        for i = 1, ne do dest[i] = excl_src[i] end
    end

    -- Strictly 4 upvalues (`st`, `C`, `H`, `env`)
    local function observe_verb_intent(v_id, rpc, t, px, pz, recorded_torches)
        if v_id == C.V_EAT_GLOWBERRY then
            st.pending_glow_eat_until_t = t + 1.5
            local item_obj = rpc.item
            local item_pref = (env.type(item_obj) == "table") and item_obj.prefab or nil
            st.pending_glow_dur = (item_pref == "wormlight") and C.WORMLIGHT_GREATER_DURATION_SECS or C.GLOWBERRY_DURATION_SECS
        elseif v_id == C.V_TOSS_TORCH then
            st.pt_active = true
            st.pt_x = (rpc.x ~= nil) and (env.tonumber(rpc.x) or px) or px
            st.pt_z = (rpc.z ~= nil) and (env.tonumber(rpc.z) or pz) or pz
            st.pt_until_t = t + 1.2
            local ne = 0
            local excl = st.pt_excl
            if recorded_torches then
                local nrt = #recorded_torches
                for i = 1, nrt do
                    local rt = recorded_torches[i]
                    if rt and rt.id ~= nil then
                        ne = ne + 1
                        excl[ne] = H.to_str(rt.id, env)
                    end
                end
            end
            st.pt_n_excl = ne
        elseif v_id == C.V_PICKUP_TORCH then
            st.pp_active = true
            if rpc.x ~= nil and rpc.z ~= nil then
                st.pp_has_pos = true
                st.pp_x = env.tonumber(rpc.x) or px
                st.pp_z = env.tonumber(rpc.z) or pz
            else
                st.pp_has_pos = false
                st.pp_x = 0.0
                st.pp_z = 0.0
            end
            local tgt_obj = rpc.target
            if env.type(tgt_obj) == "table" and tgt_obj.id ~= nil then
                st.pp_tgt_id = H.to_str(tgt_obj.id, env)
            else
                st.pp_tgt_id = nil
            end
            st.pp_until_t = t + 2.5
            st.pending_craft_torch_until_t = -99.0
        elseif v_id == C.V_CRAFT_TORCH then
            st.pending_craft_torch_until_t = t + 2.0
            st.pp_active = false
        end
    end

    -- Strictly 4 upvalues (`observe_verb_intent`, `C`, `H`, `env`)
    local function observe_rpcs(rpcs, t, px, pz, recorded_torches)
        if not rpcs then return end
        local nr = #rpcs
        for i = 1, nr do
            local rpc = rpcs[i]
            local v_id = H.map_rpc_to_verb(rpc, env)
            if v_id ~= C.V_NONE then
                observe_verb_intent(v_id, rpc, t, px, pz, recorded_torches)
            end
        end
    end

    -- Strictly 6 upvalues (`st`, `W`, `C`, `H`, `env`, `add_ground_torch`)! Zero steady-state GC!
    local function extract_frame(fr)
        local sqrt = env.sqrt
        local cos = env.cos
        local sin = env.sin
        local floor = env.floor
        local sbyte = env.sbyte
        local tonumber_fn = env.tonumber
        local type_fn = env.type
        local huge = env.huge
        local empty = C.EMPTY_TBL

        local t = (fr.sim_t ~= nil) and (tonumber_fn(fr.sim_t) or 0.0) or 0.0
        if st.ag_anim_start_t == nil then st.ag_anim_start_t = t end
        local dt = (st.prev_t ~= nil) and (t - st.prev_t) or 0.05
        if dt < 0.0 then dt = 0.0 end

        local p = (type_fn(fr.p) == "table") and fr.p or empty
        local px = (p.x ~= nil) and (tonumber_fn(p.x) or C.ARENA_CENTER_X) or C.ARENA_CENTER_X
        local pz = (p.z ~= nil) and (tonumber_fn(p.z) or C.ARENA_CENTER_Z) or C.ARENA_CENTER_Z
        local ag = (type_fn(fr.ag) == "table") and fr.ag or empty

        -- Advance tracked glowberry & tossed ground torch timers (in-place compaction, 0 GC)
        if st.glow_rem > 0.0 then
            local gr = st.glow_rem - dt
            st.glow_rem = (gr > 0.0) and gr or 0.0
        end
        do
            local gt_arr = st.gt
            local n_gt = st.n_gt
            local w = 0
            for i = 1, n_gt do
                local g = gt_arr[i]
                g.rem = g.rem - dt
                if g.rem > 0.0 then
                    w = w + 1
                    if w ~= i then
                        local tmp = gt_arr[w]
                        gt_arr[w] = g
                        gt_arr[i] = tmp
                    end
                end
            end
            st.n_gt = w
        end

        -- Track player & AG velocities
        local pvx, pvz = 0.0, 0.0
        if st.prev_px ~= nil and st.prev_pz ~= nil and dt > 1e-3 then
            pvx = (px - st.prev_px) / dt
            if pvx > 6.0 then pvx = 6.0 elseif pvx < -6.0 then pvx = -6.0 end
            pvz = (pz - st.prev_pz) / dt
            if pvz > 6.0 then pvz = 6.0 elseif pvz < -6.0 then pvz = -6.0 end
        end

        local ag_x = (ag.x ~= nil) and tonumber_fn(ag.x) or nil
        local ag_z = (ag.z ~= nil) and tonumber_fn(ag.z) or nil
        local ag_vx, ag_vz = 0.0, 0.0
        if ag_x ~= nil and ag_z ~= nil and st.prev_ag_x ~= nil and st.prev_ag_z ~= nil and dt > 1e-3 then
            ag_vx = (ag_x - st.prev_ag_x) / dt
            if ag_vx > 18.0 then ag_vx = 18.0 elseif ag_vx < -18.0 then ag_vx = -18.0 end
            ag_vz = (ag_z - st.prev_ag_z) / dt
            if ag_vz > 18.0 then ag_vz = 18.0 elseif ag_vz < -18.0 then ag_vz = -18.0 end
        end

        -- Track AG anim elapsed & Phase 2 leap lock at 1.00s
        local ag_anim = H.to_str(ag.anim, env)
        local prev_aa = st.prev_ag_anim
        local same_unified = (
            ((ag_anim == "stun_loop" or ag_anim == "stun_hit") and (prev_aa == "stun_loop" or prev_aa == "stun_hit"))
            or ((ag_anim == "atk_pre" or ag_anim == "paw_loop") and (prev_aa == "atk_pre" or prev_aa == "paw_loop"))
        )
        if ag_anim ~= prev_aa then
            if not same_unified then st.ag_anim_start_t = t end
            if ag_anim ~= "jump_atk_loop" then st.leap_locked = false end
            st.prev_ag_anim = ag_anim
        end
        local ag_el = t - st.ag_anim_start_t
        if ag_el < 0.0 then ag_el = 0.0 end
        if ag_anim == "jump_atk_pre" and ag_el >= 1.00 and (not st.leap_locked) and ag_x ~= nil and ag_z ~= nil then
            st.leap_locked = true
            local dx_l = px - ag_x
            local dz_l = pz - ag_z
            local dl = sqrt(dx_l * dx_l + dz_l * dz_l)
            if dl < 0.1 then dl = 0.1 end
            -- Pure relative 2.0u overshoot matching Klei `SGminotaur.lua` (world-coordinate agnostic;
            -- never clamp to World 7 bounds so fresh Ruins worlds never suffer OOD explosions).
            st.leap_tx = px + (dx_l / dl) * 2.0
            st.leap_tz = pz + (dz_l / dl) * 2.0
        elseif ag_anim ~= "jump_atk_pre" and ag_anim ~= "jump_atk_loop" then
            st.leap_locked = false
        end

        -- Zero preallocated 196-float obs vector
        local o = W.obs
        for i = 1, 196 do o[i] = 0.0 end

        -- 1. Wilson ego features (obs[1..36] == Python obs[0..35])
        local hp = (p.hp ~= nil) and (tonumber_fn(p.hp) or 150.0) or 150.0
        local hun = (p.hun ~= nil) and (tonumber_fn(p.hun) or 148.0) or 148.0
        local san = (p.san ~= nil) and (tonumber_fn(p.san) or 36.0) or 36.0
        local hands = p.hands
        local p_anim = H.to_str(p.anim, env)
        local raw_busy = H.py_bool(p.busy, false)
        local p_busy = raw_busy or (p_anim == "build_pre" or p_anim == "build_loop")
        local p_atk = H.py_bool(p.atk, false)
        local p_mv = H.py_bool(p.mv, false)
        local p_lit = H.py_bool(p.lit, true)
        local p_lval = (p.lval ~= nil) and (tonumber_fn(p.lval) or 0.0) or (p_lit and 1.0 or 0.0)
        if p_lval > 1.0 then p_lval = 1.0 elseif p_lval < 0.0 then p_lval = 0.0 end
        local is_holding_melee = (hands ~= nil and C.MELEE_WEAPONS[hands] == true)
        local has_melee_flag, melee_pct = H.resolve_melee(p, is_holding_melee, tonumber_fn)
        local raw_lp = p.lantern_pct
        local lantern_pct = (raw_lp ~= nil) and (tonumber_fn(raw_lp) or 0.0) or 0.0
        local head_pct, hats = H.resolve_armor(p, tonumber_fn, floor)
        local torch_cnt = (p.torch_cnt ~= nil) and floor(tonumber_fn(p.torch_cnt) or 0) or 0
        local glow_cnt = (p.glow_cnt ~= nil) and floor(tonumber_fn(p.glow_cnt) or 0) or 0
        local blue_cnt = (p.blue_cnt ~= nil) and floor(tonumber_fn(p.blue_cnt) or 0) or 0
        local bulb_cnt = (p.bulb_cnt ~= nil) and floor(tonumber_fn(p.bulb_cnt) or 0) or 0
        local grass_cnt = (p.grass_cnt ~= nil) and floor(tonumber_fn(p.grass_cnt) or 0) or 0
        local twigs_cnt = (p.twigs_cnt ~= nil) and floor(tonumber_fn(p.twigs_cnt) or 0) or 0
        local skin_cnt = (p.skin_cnt ~= nil) and floor(tonumber_fn(p.skin_cnt) or 0) or 0
        local rope_cnt = (p.rope_cnt ~= nil) and floor(tonumber_fn(p.rope_cnt) or 0) or 0

        -- Confirm glowberry eat, torch toss, and torch pickup from inventory deltas
        if st.prev_glow_cnt ~= nil and glow_cnt < st.prev_glow_cnt and t <= st.pending_glow_eat_until_t then
            st.glow_max_secs = st.pending_glow_dur
            st.glow_rem = st.pending_glow_dur
            st.pending_glow_eat_until_t = -99.0
        elseif t > st.pending_glow_eat_until_t then
            st.pending_glow_eat_until_t = -99.0
        end
        if p.glow_rem ~= nil then
            local raw_gr = tonumber_fn(p.glow_rem) or 0.0
            if raw_gr < 0.0 then raw_gr = 0.0 elseif raw_gr > C.WORMLIGHT_GREATER_DURATION_SECS then raw_gr = C.WORMLIGHT_GREATER_DURATION_SECS end
            st.glow_rem = raw_gr
            if p.glow_max ~= nil then
                local gm = tonumber_fn(p.glow_max) or C.GLOWBERRY_DURATION_SECS
                st.glow_max_secs = (gm > 1.0) and gm or 1.0
            elseif raw_gr > C.GLOWBERRY_DURATION_SECS + 0.5 then
                st.glow_max_secs = C.WORMLIGHT_GREATER_DURATION_SECS
            end
        end

        if st.prev_torch_cnt ~= nil and torch_cnt < st.prev_torch_cnt then
            if st.pt_active and t <= st.pt_until_t then
                if H.is_valid_torch_toss_confirm(raw_busy, p_anim) then
                    add_ground_torch(st.pt_x, st.pt_z, 150.0, t + 0.35, st.pt_excl, st.pt_n_excl)
                end
                st.pt_active = false
            end
        elseif st.pt_active and t > st.pt_until_t then
            st.pt_active = false
        end

        if st.prev_torch_cnt ~= nil and torch_cnt > st.prev_torch_cnt then
            if t <= st.pending_craft_torch_until_t then
                st.pending_craft_torch_until_t = -99.0
            elseif st.pp_active and t <= st.pp_until_t and st.n_gt > 0 then
                local sx = st.pp_has_pos and st.pp_x or px
                local sz = st.pp_has_pos and st.pp_z or pz
                local ptgt_id = st.pp_tgt_id
                local gt_arr = st.gt
                local n_gt = st.n_gt
                local matched_i = nil
                if ptgt_id ~= nil then
                    for gi = 1, n_gt do
                        if gt_arr[gi].id == ptgt_id then matched_i = gi; break end
                    end
                end
                if matched_i == nil then
                    local best_i, best_d = nil, huge
                    for gi = 1, n_gt do
                        local g = gt_arr[gi]
                        if ptgt_id == nil or (g.id == nil and not H.in_excl(g.excl, g.n_excl, ptgt_id)) then
                            local dx = g.x - sx
                            local dz = g.z - sz
                            local d = sqrt(dx * dx + dz * dz)
                            if d < best_d then best_d = d; best_i = gi end
                        end
                    end
                    if best_i ~= nil and best_d <= 4.5 then matched_i = best_i end
                end
                if matched_i ~= nil then
                    local rem_slot = gt_arr[matched_i]
                    for gi = matched_i, n_gt - 1 do gt_arr[gi] = gt_arr[gi + 1] end
                    gt_arr[n_gt] = rem_slot
                    st.n_gt = n_gt - 1
                end
                st.pp_active = false
            end
        end
        if st.pp_active and t > st.pp_until_t then st.pp_active = false end
        if t > st.pending_craft_torch_until_t then st.pending_craft_torch_until_t = -99.0 end

        -- Collect pillars (for fallback clearance_8dir + obs[60..95])
        local pillars_raw = fr.pillars
        local sp_x, sp_z, sp_r = W.sp_x, W.sp_z, W.sp_r
        local pe_fall, pe_d, pe_pl = W.pe_fall, W.pe_d, W.pe_pl
        local n_sp, n_pe = 0, 0
        if pillars_raw then
            local n_raw_p = #pillars_raw
            for i = 1, n_raw_p do
                local pl = pillars_raw[i]
                local anim_s = H.to_str(pl.anim, env)
                if not H.starts_with(anim_s, "break", sbyte) then
                    local plx = (pl.x ~= nil) and (tonumber_fn(pl.x) or 0.0) or 0.0
                    local plz = (pl.z ~= nil) and (tonumber_fn(pl.z) or 0.0) or 0.0
                    local ply = (pl.y ~= nil) and (tonumber_fn(pl.y) or 0.0) or 0.0
                    local pref = H.to_str(pl.prefab, env)
                    local perm = (pref == "pillar_ruins")
                    local falling = (ply > 0.3) or H.starts_with(anim_s, "fall", sbyte)
                    if not falling then
                        n_sp = n_sp + 1
                        sp_x[n_sp] = plx
                        sp_z[n_sp] = plz
                        sp_r[n_sp] = perm and C.PILLAR_PERM_PLAYER_CLEAR or C.PILLAR_FALLEN_PLAYER_CLEAR
                    end
                    local dx = plx - px
                    local dz = plz - pz
                    n_pe = n_pe + 1
                    pe_fall[n_pe] = falling and 0 or 1
                    pe_d[n_pe] = sqrt(dx * dx + dz * dz)
                    pe_pl[n_pe] = pl
                end
            end
        end

        o[1] = hp / 150.0
        o[2] = hun / 150.0
        o[3] = san / 200.0
        o[4] = pvx / 6.0
        o[5] = pvz / 6.0
        o[6] = p_mv and 1.0 or 0.0
        o[7] = p_busy and 1.0 or 0.0
        o[8] = p_atk and 1.0 or 0.0
        o[9] = p_lit and 1.0 or 0.0
        o[10] = p_lval
        local g_norm = st.glow_rem / 60.0
        if g_norm < 0.0 then g_norm = 0.0 elseif g_norm > 4.0 then g_norm = 4.0 end
        o[11] = g_norm
        o[12] = is_holding_melee and 1.0 or 0.0
        o[13] = (hands == "lantern") and 1.0 or 0.0
        o[14] = (hands == "torch") and 1.0 or 0.0
        o[15] = melee_pct
        o[16] = lantern_pct
        o[17] = head_pct
        o[18] = hats / 4.0
        o[19] = torch_cnt / 3.0
        o[20] = glow_cnt / 3.0
        o[21] = blue_cnt / 5.0
        o[22] = bulb_cnt / 20.0
        o[23] = grass_cnt / 40.0
        o[24] = twigs_cnt / 40.0
        o[25] = skin_cnt / 10.0
        o[26] = 0.0
        o[27] = (p_anim == "hit") and 0.5 or 0.0
        o[28] = (p_anim == "build_pre" or p_anim == "build_loop") and 0.5 or 0.0

        local clr8 = p.clr8
        local clr8_ok = false
        if type_fn(clr8) == "table" and #clr8 == 8 and clr8[9] == nil then
            clr8_ok = true
            for i = 1, 8 do
                local v = clr8[i]
                if type_fn(v) ~= "number" or v ~= v or v == huge or v == -huge then
                    clr8_ok = false
                    break
                end
            end
            if clr8_ok then
                for i = 1, 8 do
                    local v = clr8[i]
                    if v < 0.0 then v = 0.0 elseif v > 1.0 then v = 1.0 end
                    o[28 + i] = v
                end
            end
        end
        if not clr8_ok then
            H.fill_clearance_8dir(o, px, pz, sp_x, sp_z, sp_r, n_sp, sqrt)
        end

        -- 2. Ancient Guardian (obs[37..59] == Python obs[36..58])
        local ag_dead = H.py_bool(ag.dead, false)
        local ag_p2 = H.py_bool(ag.p2, false)
        local ag_visible = false
        local has_ag_fire = H.py_bool(ag.burning, false) and (ag_x ~= nil) and (ag_z ~= nil)
        local ag_fx = has_ag_fire and ag_x or 0.0
        local ag_fz = has_ag_fire and ag_z or 0.0
        if ag_x ~= nil and ag_z ~= nil then
            local dx = ag_x - px
            local dz = ag_z - pz
            local gd = sqrt(dx * dx + dz * dz)
            if gd <= C.AG_OBS_RANGE then
                ag_visible = true
                local ag_rot_deg = (ag.rot ~= nil) and (tonumber_fn(ag.rot) or 0.0) or 0.0
                local ag_rot_rad = -ag_rot_deg * C.DEG2RAD
                o[37] = 1.0
                o[38] = dx / 25.0
                o[39] = dz / 25.0
                o[40] = gd / 25.0
                o[41] = cos(ag_rot_rad)
                o[42] = sin(ag_rot_rad)
                o[43] = ag_vx / 18.0
                o[44] = ag_vz / 18.0
                o[45] = ag_p2 and 1.0 or 0.0
                local oh = ag_dead and 10 or (C.AG_ANIM_MAP[ag_anim] or 0)
                o[46 + oh] = 1.0
                local el_s = ag_el / 10.0
                if el_s > 2.0 then el_s = 2.0 end
                o[57] = el_s
                if st.leap_locked and (not ag_dead) then
                    o[58] = (st.leap_tx - px) / 25.0
                    o[59] = (st.leap_tz - pz) / 25.0
                end
            end
        end

        -- 3. Pillars K=6 * 6 (obs[60..95] == Python obs[59..94])
        for i = 2, n_pe do
            local kf, kd, kpl = pe_fall[i], pe_d[i], pe_pl[i]
            local j = i - 1
            while j >= 1 and (pe_fall[j] > kf or (pe_fall[j] == kf and pe_d[j] > kd)) do
                pe_fall[j + 1] = pe_fall[j]
                pe_d[j + 1] = pe_d[j]
                pe_pl[j + 1] = pe_pl[j]
                j = j - 1
            end
            pe_fall[j + 1] = kf
            pe_d[j + 1] = kd
            pe_pl[j + 1] = kpl
        end
        local n_p_slot = (n_pe < 6) and n_pe or 6
        for slot = 1, n_p_slot do
            local pl = pe_pl[slot]
            local base = 59 + (slot - 1) * 6
            local plx = (pl.x ~= nil) and (tonumber_fn(pl.x) or 0.0) or 0.0
            local plz = (pl.z ~= nil) and (tonumber_fn(pl.z) or 0.0) or 0.0
            local ply = (pl.y ~= nil) and (tonumber_fn(pl.y) or 0.0) or 0.0
            local perm = (H.to_str(pl.prefab, env) == "pillar_ruins")
            local falling = (ply > 0.3) or H.starts_with(H.to_str(pl.anim, env), "fall", sbyte)
            local barrier
            if pl.barrier ~= nil then barrier = H.py_bool(pl.barrier, false) else barrier = perm end
            o[base + 1] = 1.0
            o[base + 2] = (plx - px) / 25.0
            o[base + 3] = (plz - pz) / 25.0
            o[base + 4] = perm and 1.0 or 0.0
            o[base + 5] = falling and 1.0 or 0.0
            o[base + 6] = ((not falling) and barrier) and 1.0 or 0.0
        end

        -- 4. Shadows (obs[96..131]) & 8. Spiders (obs[173..190])
        local raw_shadows = fr.shadows
        local sh_d, sh_ent = W.sh_d, W.sh_ent
        local spdr_d, spdr_ent = W.spdr_d, W.spdr_ent
        local n_sh, n_spdr = 0, 0
        local sa_id, sa_t, sa_seen = st.sa_id, st.sa_t, st.sa_seen
        local n_sa = st.n_sa
        for i = 1, n_sa do sa_seen[i] = false end
        if raw_shadows then
            local n_rs = #raw_shadows
            for i = 1, n_rs do
                local ent = raw_shadows[i]
                local pref = H.to_str(ent.prefab, env)
                local ex = (ent.x ~= nil) and (tonumber_fn(ent.x) or 0.0) or 0.0
                local ez = (ent.z ~= nil) and (tonumber_fn(ent.z) or 0.0) or 0.0
                local dx, dz = ex - px, ez - pz
                local d_e = sqrt(dx * dx + dz * dz)
                if d_e <= C.ENTITY_OBS_RANGE then
                    if pref == "spider_dropper" then
                        n_spdr = n_spdr + 1
                        spdr_d[n_spdr] = d_e
                        spdr_ent[n_spdr] = ent
                    elseif pref == "crawlinghorror" or pref == "terrorbeak" or pref == "ruinsnightmare" then
                        local eid = H.to_str(ent.id, env)
                        local is_atk = H.py_bool(ent.atk, false)
                        local found = nil
                        for k = 1, n_sa do
                            if sa_id[k] == eid then found = k; break end
                        end
                        if is_atk then
                            if found ~= nil then
                                sa_seen[found] = true
                            else
                                n_sa = n_sa + 1
                                sa_id[n_sa] = eid
                                sa_t[n_sa] = t
                                sa_seen[n_sa] = true
                            end
                        elseif found ~= nil then
                            sa_seen[found] = false
                        end
                        n_sh = n_sh + 1
                        sh_d[n_sh] = d_e
                        sh_ent[n_sh] = ent
                    end
                end
            end
        end
        do
            local w = 0
            for i = 1, n_sa do
                if sa_seen[i] then
                    w = w + 1
                    if w ~= i then
                        sa_id[w] = sa_id[i]
                        sa_t[w] = sa_t[i]
                    end
                end
            end
            st.n_sa = w
            n_sa = w
        end
        for i = 2, n_sh do
            local kd, ke = sh_d[i], sh_ent[i]
            local j = i - 1
            while j >= 1 and sh_d[j] > kd do
                sh_d[j + 1] = sh_d[j]; sh_ent[j + 1] = sh_ent[j]; j = j - 1
            end
            sh_d[j + 1] = kd; sh_ent[j + 1] = ke
        end
        local n_sh_slot = (n_sh < 4) and n_sh or 4
        for slot = 1, n_sh_slot do
            local sd, sh = sh_d[slot], sh_ent[slot]
            local base = 95 + (slot - 1) * 9
            local pref = H.to_str(sh.prefab, env)
            local sx = (sh.x ~= nil) and (tonumber_fn(sh.x) or 0.0) or 0.0
            local sz = (sh.z ~= nil) and (tonumber_fn(sh.z) or 0.0) or 0.0
            local is_atk = H.py_bool(sh.atk, false)
            local atk_el = 0.0
            if is_atk then
                local eid = H.to_str(sh.id, env)
                for k = 1, n_sa do
                    if sa_id[k] == eid then atk_el = t - sa_t[k]; break end
                end
            end
            local can_hit = H.py_bool(sh.can_hit, true)
            if type_fn(sh.can_see) == "boolean" then
                can_hit = sh.can_see and can_hit
            end
            local el_n = atk_el / 2.0
            if el_n > 2.0 then el_n = 2.0 end
            o[base + 1] = 1.0
            o[base + 2] = (sx - px) / 25.0
            o[base + 3] = (sz - pz) / 25.0
            o[base + 4] = (pref == "terrorbeak") and 1.0 or 0.0
            o[base + 5] = (pref == "ruinsnightmare") and 1.0 or 0.0
            o[base + 6] = is_atk and 1.0 or 0.0
            o[base + 7] = el_n
            o[base + 8] = can_hit and 1.0 or 0.0
            o[base + 9] = sd / 25.0
        end

        -- 5. Tentacles K=4 * 4 (obs[132..147] == Python obs[131..146])
        local raw_tents = fr.tentacles
        local at_x, at_z = W.at_x, W.at_z
        local te_d, te_tn = W.te_d, W.te_tn
        local n_at, n_te = 0, 0
        local bf_id, bf_t, bf_seen = st.bf_id, st.bf_t, st.bf_seen
        local n_bf = st.n_bf
        for i = 1, n_bf do bf_seen[i] = false end
        if raw_tents then
            local n_rt_raw = #raw_tents
            for i = 1, n_rt_raw do
                local tn = raw_tents[i]
                local an = H.to_str(tn.anim, env)
                if an ~= "breach_pst" and an ~= "atk_pst" then
                    if H.to_str(tn.prefab, env) ~= "minotaur_blood_big" then
                        n_at = n_at + 1
                        at_x[n_at] = (tn.x ~= nil) and (tonumber_fn(tn.x) or 0.0) or 0.0
                        at_z[n_at] = (tn.z ~= nil) and (tonumber_fn(tn.z) or 0.0) or 0.0
                    end
                end
            end
            for i = 1, n_rt_raw do
                local tn = raw_tents[i]
                local an = H.to_str(tn.anim, env)
                if an ~= "breach_pst" and an ~= "atk_pst" then
                    local tx = (tn.x ~= nil) and (tonumber_fn(tn.x) or 0.0) or 0.0
                    local tz = (tn.z ~= nil) and (tonumber_fn(tn.z) or 0.0) or 0.0
                    local pref = H.to_str(tn.prefab, env)
                    local skip = false
                    if pref == "minotaur_blood_big" then
                        local tid = (tn.id ~= nil and tn.id ~= "") and H.to_str(tn.id, env) or env.sformat("%.1f,%.1f", tx, tz)
                        local found = nil
                        for k = 1, n_bf do
                            if bf_id[k] == tid then found = k; break end
                        end
                        local first_t
                        if found ~= nil then
                            bf_seen[found] = true
                            first_t = bf_t[found]
                        else
                            n_bf = n_bf + 1
                            bf_id[n_bf] = tid
                            bf_t[n_bf] = t
                            bf_seen[n_bf] = true
                            first_t = t
                        end
                        if (t - first_t) > 1.2 then
                            skip = true
                        else
                            for k = 1, n_at do
                                local dxa, dza = tx - at_x[k], tz - at_z[k]
                                if sqrt(dxa * dxa + dza * dza) <= 1.5 then skip = true; break end
                            end
                        end
                    end
                    if not skip then
                        local dx, dz = tx - px, tz - pz
                        n_te = n_te + 1
                        te_d[n_te] = sqrt(dx * dx + dz * dz)
                        te_tn[n_te] = tn
                    end
                end
            end
        end
        do
            local w = 0
            for i = 1, n_bf do
                if bf_seen[i] then
                    w = w + 1
                    if w ~= i then bf_id[w] = bf_id[i]; bf_t[w] = bf_t[i] end
                end
            end
            st.n_bf = w
        end
        for i = 2, n_te do
            local kd, ktn = te_d[i], te_tn[i]
            local j = i - 1
            while j >= 1 and te_d[j] > kd do
                te_d[j + 1] = te_d[j]; te_tn[j + 1] = te_tn[j]; j = j - 1
            end
            te_d[j + 1] = kd; te_tn[j + 1] = ktn
        end
        local n_te_slot = (n_te < 4) and n_te or 4
        for slot = 1, n_te_slot do
            local tn = te_tn[slot]
            local base = 131 + (slot - 1) * 4
            local tx = (tn.x ~= nil) and (tonumber_fn(tn.x) or 0.0) or 0.0
            local tz = (tn.z ~= nil) and (tonumber_fn(tn.z) or 0.0) or 0.0
            local t_atk = H.py_bool(tn.atk, false) or (H.to_str(tn.prefab, env) == "bigshadowtentacle")
            o[base + 1] = 1.0
            o[base + 2] = (tx - px) / 25.0
            o[base + 3] = (tz - pz) / 25.0
            o[base + 4] = t_atk and 1.0 or 0.0
        end

        -- 6. Lights (obs[148..156]): lanterns + flower_cave* + recorded ground torches
        local raw_lights = fr.lights
        local le_d, le_d6, le_x, le_z, le_r = W.le_d, W.le_d6, W.le_x, W.le_z, W.le_r
        local le_rexp, le_vis, le_idnum, le_idval, le_idstr = W.le_rexp, W.le_vis, W.le_idnum, W.le_idval, W.le_idstr
        local gll_x, gll_z, gll_r = W.gll_x, W.gll_z, W.gll_r
        local fl_d, fl_x, fl_z, fl_r = W.fl_d, W.fl_x, W.fl_z, W.fl_r
        local amb_x, amb_z, amb_r = W.amb_x, W.amb_z, W.amb_r
        local rtp, rtv = W.rt_pool, W.rt_view
        local n_le, n_gll, n_fl, n_amb, n_rt = 0, 0, 0, 0, 0
        if raw_lights then
            local n_rl = #raw_lights
            for i = 1, n_rl do
                local lt = raw_lights[i]
                local pref = H.to_str(lt.prefab, env)
                local lx = (lt.x ~= nil) and (tonumber_fn(lt.x) or 0.0) or 0.0
                local lz = (lt.z ~= nil) and (tonumber_fn(lt.z) or 0.0) or 0.0
                local raw_r = (lt.r ~= nil) and (tonumber_fn(lt.r) or 0.0) or 0.0
                if pref == "lantern" then
                    local dx, dz = lx - px, lz - pz
                    local dl = sqrt(dx * dx + dz * dz)
                    local r_exp = (lt.r ~= nil)
                    local vis_opt = nil
                    if lt.vis ~= nil then vis_opt = H.py_bool(lt.vis, false) end
                    local raw_id = H.to_str(lt.id, env)
                    local is_dig = H.is_digits(raw_id, sbyte)
                    n_le = n_le + 1
                    le_d[n_le] = dl
                    le_d6[n_le] = floor(dl * 1e6 + 0.5)
                    le_x[n_le] = lx
                    le_z[n_le] = lz
                    le_r[n_le] = raw_r
                    le_rexp[n_le] = r_exp
                    le_vis[n_le] = vis_opt
                    le_idnum[n_le] = is_dig and 0 or 1
                    le_idval[n_le] = is_dig and (tonumber_fn(raw_id) or 0) or 0
                    le_idstr[n_le] = raw_id
                    local eff_r = r_exp and raw_r
                        or ((lantern_pct > 0.0)
                            and (C.LANTERN_MIN_RADIUS + (C.LANTERN_MAX_RADIUS - C.LANTERN_MIN_RADIUS) * lantern_pct)
                            or raw_r)
                    if eff_r > 0.0 then
                        n_gll = n_gll + 1
                        gll_x[n_gll] = lx; gll_z[n_gll] = lz; gll_r[n_gll] = eff_r
                    end
                elseif H.starts_with(pref, "flower_cave", sbyte) then
                    local vis_r = raw_r * 0.75 - 0.5
                    if vis_r < 0.0 then vis_r = 0.0 end
                    local dx, dz = lx - px, lz - pz
                    local d_fl = sqrt(dx * dx + dz * dz)
                    if vis_r > 0.5 and d_fl <= C.FLOWER_OBS_RANGE then
                        n_fl = n_fl + 1
                        fl_d[n_fl] = d_fl; fl_x[n_fl] = lx; fl_z[n_fl] = lz; fl_r[n_fl] = vis_r
                    end
                    if vis_r > 0.0 then
                        n_amb = n_amb + 1
                        amb_x[n_amb] = lx; amb_z[n_amb] = lz; amb_r[n_amb] = vis_r
                    end
                elseif pref == "torch" then
                    local rad = (raw_r > 0.0) and raw_r or C.TORCH_SKILL_LIGHT_RADIUS
                    local tid = (lt.id ~= nil) and H.to_str(lt.id, env) or nil
                    local landed = H.py_bool(lt.landed, true)
                    if n_rt < MAX_RT then
                        n_rt = n_rt + 1
                        local rec = rtp[n_rt]
                        rec.id = tid; rec.x = lx; rec.z = lz; rec.r = rad; rec.landed = landed
                        rtv[n_rt] = rec
                    end
                    n_amb = n_amb + 1
                    amb_x[n_amb] = lx; amb_z[n_amb] = lz; amb_r[n_amb] = rad
                elseif raw_r > 0.0 then
                    n_amb = n_amb + 1
                    amb_x[n_amb] = lx; amb_z[n_amb] = lz; amb_r[n_amb] = raw_r
                end
            end
        end
        for i = n_rt + 1, W.prev_n_rt do rtv[i] = nil end
        W.prev_n_rt = n_rt

        -- Sort lanterns by (round(d, 6), id_key)
        for i = 2, n_le do
            local kd, kd6, kx, kz, kr = le_d[i], le_d6[i], le_x[i], le_z[i], le_r[i]
            local kre, kv, kin, kiv, kis = le_rexp[i], le_vis[i], le_idnum[i], le_idval[i], le_idstr[i]
            local j = i - 1
            while j >= 1 do
                local gt_prev = false
                if le_d6[j] ~= kd6 then
                    gt_prev = le_d6[j] > kd6
                elseif le_idnum[j] ~= kin then
                    gt_prev = le_idnum[j] > kin
                elseif le_idval[j] ~= kiv then
                    gt_prev = le_idval[j] > kiv
                else
                    gt_prev = le_idstr[j] > kis
                end
                if not gt_prev then break end
                le_d[j + 1] = le_d[j]; le_d6[j + 1] = le_d6[j]
                le_x[j + 1] = le_x[j]; le_z[j + 1] = le_z[j]; le_r[j + 1] = le_r[j]
                le_rexp[j + 1] = le_rexp[j]; le_vis[j + 1] = le_vis[j]
                le_idnum[j + 1] = le_idnum[j]; le_idval[j + 1] = le_idval[j]; le_idstr[j + 1] = le_idstr[j]
                j = j - 1
            end
            le_d[j + 1] = kd; le_d6[j + 1] = kd6
            le_x[j + 1] = kx; le_z[j + 1] = kz; le_r[j + 1] = kr
            le_rexp[j + 1] = kre; le_vis[j + 1] = kv
            le_idnum[j + 1] = kin; le_idval[j + 1] = kiv; le_idstr[j + 1] = kis
        end

        -- Bind tracked ground torches to recorded torch entity IDs (0 GC)
        do
            local gt_arr = st.gt
            local n_gt = st.n_gt
            local bound_ids = W.bound_ids
            local n_bound = 0
            for gi = 1, n_gt do
                local g = gt_arr[gi]
                if g.id ~= nil then
                    n_bound = n_bound + 1
                    bound_ids[n_bound] = g.id
                    for ri = 1, n_rt do
                        local rec = rtv[ri]
                        if rec.id == g.id then g.x = rec.x; g.z = rec.z; break end
                    end
                end
            end
            local bc_d, bc_tid, bc_gi, bc_x, bc_z = W.bc_d, W.bc_tid, W.bc_gi, W.bc_x, W.bc_z
            local n_bc = 0
            for ri = 1, n_rt do
                local rec = rtv[ri]
                local tid = rec.id
                if tid ~= nil then
                    local already = false
                    for bi = 1, n_bound do if bound_ids[bi] == tid then already = true; break end end
                    if not already then
                        local lx, lz = rec.x, rec.z
                        for gi = 1, n_gt do
                            local g = gt_arr[gi]
                            if g.id == nil and not H.in_excl(g.excl, g.n_excl, tid) then
                                local dx, dz = g.x - lx, g.z - lz
                                local d_gt = sqrt(dx * dx + dz * dz)
                                if d_gt <= 2.5 then
                                    n_bc = n_bc + 1
                                    bc_d[n_bc] = d_gt; bc_tid[n_bc] = tid; bc_gi[n_bc] = gi
                                    bc_x[n_bc] = lx; bc_z[n_bc] = lz
                                end
                            end
                        end
                    end
                end
            end
            for i = 2, n_bc do
                local kd, kt, kg, kx, kz = bc_d[i], bc_tid[i], bc_gi[i], bc_x[i], bc_z[i]
                local j = i - 1
                while j >= 1 and (
                    bc_d[j] > kd
                    or (bc_d[j] == kd and (bc_tid[j] > kt or (bc_tid[j] == kt and bc_gi[j] > kg)))
                ) do
                    bc_d[j + 1] = bc_d[j]; bc_tid[j + 1] = bc_tid[j]; bc_gi[j + 1] = bc_gi[j]
                    bc_x[j + 1] = bc_x[j]; bc_z[j + 1] = bc_z[j]
                    j = j - 1
                end
                bc_d[j + 1] = kd; bc_tid[j + 1] = kt; bc_gi[j + 1] = kg
                bc_x[j + 1] = kx; bc_z[j + 1] = kz
            end
            local used_tids, used_gis = W.used_tids, W.used_gis
            local n_ut, n_ug = 0, 0
            for i = 1, n_bc do
                local tid, gi = bc_tid[i], bc_gi[i]
                local seen_t, seen_g = false, false
                for k = 1, n_ut do if used_tids[k] == tid then seen_t = true; break end end
                if not seen_t then
                    for k = 1, n_ug do if used_gis[k] == gi then seen_g = true; break end end
                end
                if (not seen_t) and (not seen_g) then
                    n_ut = n_ut + 1; used_tids[n_ut] = tid
                    n_ug = n_ug + 1; used_gis[n_ug] = gi
                    local g = gt_arr[gi]
                    g.id = tid; g.x = bc_x[i]; g.z = bc_z[i]
                end
            end
        end

        -- Nearest 2 flower_cave* (obs[151..156] == Python obs[150..155])
        for i = 2, n_fl do
            local kd, kx, kz, kr = fl_d[i], fl_x[i], fl_z[i], fl_r[i]
            local j = i - 1
            while j >= 1 and fl_d[j] > kd do
                fl_d[j + 1] = fl_d[j]; fl_x[j + 1] = fl_x[j]
                fl_z[j + 1] = fl_z[j]; fl_r[j + 1] = fl_r[j]
                j = j - 1
            end
            fl_d[j + 1] = kd; fl_x[j + 1] = kx; fl_z[j + 1] = kz; fl_r[j + 1] = kr
        end
        local n_fl_slot = (n_fl < 2) and n_fl or 2
        for slot = 1, n_fl_slot do
            local base = 150 + (slot - 1) * 3
            o[base + 1] = (fl_x[slot] - px) / 25.0
            o[base + 2] = (fl_z[slot] - pz) / 25.0
            o[base + 3] = fl_r[slot] / 10.0
        end

        -- 7. Ground torches K=4 * 4 (obs[157..172] == Python obs[156..171])
        local ct_d, ct_x, ct_z, ct_landed = W.ct_d, W.ct_x, W.ct_z, W.ct_landed
        local n_ct = 0
        for ri = 1, n_rt do
            local rec = rtv[ri]
            local dx, dz = rec.x - px, rec.z - pz
            n_ct = n_ct + 1
            ct_d[n_ct] = sqrt(dx * dx + dz * dz)
            ct_x[n_ct] = rec.x
            ct_z[n_ct] = rec.z
            ct_landed[n_ct] = rec.landed
        end
        do
            local gt_arr = st.gt
            local n_gt = st.n_gt
            for gi = 1, n_gt do
                local g = gt_arr[gi]
                if g.rem > 0.0 then
                    local dup = false
                    for ri = 1, n_rt do
                        local rec = rtv[ri]
                        if g.id ~= nil and rec.id == g.id then
                            dup = true; break
                        elseif (g.id == nil or rec.id == nil) and not H.in_excl(g.excl, g.n_excl, rec.id) then
                            local dx, dz = rec.x - g.x, rec.z - g.z
                            if sqrt(dx * dx + dz * dz) <= 2.5 then dup = true; break end
                        end
                    end
                    if not dup then
                        local dx, dz = g.x - px, g.z - pz
                        n_ct = n_ct + 1
                        ct_d[n_ct] = sqrt(dx * dx + dz * dz)
                        ct_x[n_ct] = g.x
                        ct_z[n_ct] = g.z
                        ct_landed[n_ct] = (t >= g.land_t)
                        n_amb = n_amb + 1
                        amb_x[n_amb] = g.x; amb_z[n_amb] = g.z; amb_r[n_amb] = C.TORCH_SKILL_LIGHT_RADIUS
                    end
                end
            end
        end
        W.n_gll = n_gll
        W.n_amb = n_amb

        for i = 2, n_ct do
            local kd, kx, kz, kl = ct_d[i], ct_x[i], ct_z[i], ct_landed[i]
            local j = i - 1
            while j >= 1 and ct_d[j] > kd do
                ct_d[j + 1] = ct_d[j]; ct_x[j + 1] = ct_x[j]
                ct_z[j + 1] = ct_z[j]; ct_landed[j + 1] = ct_landed[j]
                j = j - 1
            end
            ct_d[j + 1] = kd; ct_x[j + 1] = kx; ct_z[j + 1] = kz; ct_landed[j + 1] = kl
        end
        local has_near_torch = false
        local n_ct_slot = (n_ct < 4) and n_ct or 4
        for slot = 1, n_ct_slot do
            local base = 156 + (slot - 1) * 4
            local landed = ct_landed[slot]
            if landed and ct_d[slot] <= 3.2 then has_near_torch = true end
            o[base + 1] = 1.0
            o[base + 2] = (ct_x[slot] - px) / 25.0
            o[base + 3] = (ct_z[slot] - pz) / 25.0
            o[base + 4] = landed and 1.0 or 0.0
        end

        -- 8. Spiders K=3 * 6 (obs[173..190] == Python obs[172..189])
        for i = 2, n_spdr do
            local kd, ke = spdr_d[i], spdr_ent[i]
            local j = i - 1
            while j >= 1 and spdr_d[j] > kd do
                spdr_d[j + 1] = spdr_d[j]; spdr_ent[j + 1] = spdr_ent[j]; j = j - 1
            end
            spdr_d[j + 1] = kd; spdr_ent[j + 1] = ke
        end
        local n_spdr_slot = (n_spdr < 3) and n_spdr or 3
        for slot = 1, n_spdr_slot do
            local sd, sp = spdr_d[slot], spdr_ent[slot]
            local base = 172 + (slot - 1) * 6
            local sx = (sp.x ~= nil) and (tonumber_fn(sp.x) or 0.0) or 0.0
            local sz = (sp.z ~= nil) and (tonumber_fn(sp.z) or 0.0) or 0.0
            local s_rot_deg = (sp.rot ~= nil) and (tonumber_fn(sp.rot) or 0.0) or 0.0
            local s_rot = -s_rot_deg * C.DEG2RAD
            local fdot = 0.0
            if sd > 1e-4 then
                fdot = ((px - sx) * cos(s_rot) + (pz - sz) * sin(s_rot)) / sd
                if fdot > 1.0 then fdot = 1.0 elseif fdot < -1.0 then fdot = -1.0 end
            end
            o[base + 1] = 1.0
            o[base + 2] = (sx - px) / 25.0
            o[base + 3] = (sz - pz) / 25.0
            o[base + 4] = H.py_bool(sp.atk, false) and 1.0 or 0.0
            o[base + 5] = fdot
            o[base + 6] = H.py_bool(sp.can_hit, true) and 1.0 or 0.0
        end

        -- 9. Arena objectives (obs[191..196] == Python obs[190..195]): minotaurchest + dropperweb
        local has_chest, cx, cz = false, 0.0, 0.0
        local loot_raw = fr.loot
        if loot_raw then
            local n_lt = #loot_raw
            for i = 1, n_lt do
                local lt = loot_raw[i]
                if lt.prefab == "minotaurchest" then
                    has_chest = true
                    cx = (lt.x ~= nil) and (tonumber_fn(lt.x) or 0.0) or 0.0
                    cz = (lt.z ~= nil) and (tonumber_fn(lt.z) or 0.0) or 0.0
                    break
                end
            end
        end
        local chest_clear = false
        if has_chest then
            chest_clear = true
            for i = 1, n_te do
                local tn = te_tn[i]
                local tx = (tn.x ~= nil) and (tonumber_fn(tn.x) or 0.0) or 0.0
                local tz = (tn.z ~= nil) and (tonumber_fn(tn.z) or 0.0) or 0.0
                local dx, dz = tx - cx, tz - cz
                if sqrt(dx * dx + dz * dz) <= C.CHEST_TENTACLE_CLEAR_RADIUS then
                    chest_clear = false; break
                end
            end
            o[191] = 1.0
            o[192] = (cx - px) / 25.0
            o[193] = (cz - pz) / 25.0
            o[194] = chest_clear and 1.0 or 0.0
        end
        o[195] = 1.0
        o[196] = H.nearest_dropperweb_dist(fr, px, pz, tonumber_fn, sqrt, type_fn)

        -- Ground lantern selection (obs[148..150] == Python obs[147..149])
        local vis_le = W.vis_le
        local n_vis_le = 0
        for i = 1, n_le do
            local seen_l
            if le_vis[i] ~= nil then
                seen_l = le_vis[i]
            else
                seen_l = H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, le_x[i], le_z[i], sqrt)
            end
            if seen_l then
                n_vis_le = n_vis_le + 1
                vis_le[n_vis_le] = i
            end
        end
        local rec_lantern_id = (p.lantern_id ~= nil) and H.to_str(p.lantern_id, env) or nil
        local prim_idx = nil
        local prim_is_vis = false
        if rec_lantern_id ~= nil then
            for vi = 1, n_vis_le do
                local idx = vis_le[vi]
                if le_idstr[idx] == rec_lantern_id then prim_idx = idx; prim_is_vis = true; break end
            end
            if prim_idx == nil and n_vis_le == 0 then
                for idx = 1, n_le do
                    if le_idstr[idx] == rec_lantern_id then prim_idx = idx; prim_is_vis = false; break end
                end
            end
        end
        if prim_idx == nil then
            if n_vis_le > 0 then
                prim_idx = vis_le[1]; prim_is_vis = true
            elseif n_le > 0 then
                prim_idx = 1; prim_is_vis = false
            end
        end
        if prim_idx ~= nil then
            o[148] = 1.0
            o[149] = (le_x[prim_idx] - px) / 25.0
            o[150] = (le_z[prim_idx] - pz) / 25.0
        end

        local unrecorded_light = p_lit and (not H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, px, pz, sqrt))

        -- Legal verb mask (1..18 == Python 0..17)
        local vm = W.vmask
        vm[1] = 1
        local can_attack = not p_busy
        local ag_seen
        if ag ~= empty and ag.can_see ~= nil then
            ag_seen = H.py_bool(ag.can_see, false)
        else
            ag_seen = (ag_x ~= nil and ag_z ~= nil)
                and H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, ag_x, ag_z, sqrt)
        end
        vm[2] = (can_attack and ag_visible and (not ag_dead) and ag_seen) and 1 or 0

        local has_vis_beak, has_vis_crawler = false, false
        for i = 1, n_sh do
            local sh = sh_ent[i]
            if H.py_bool(sh.can_hit, true) then
                local seen_e
                if sh.can_see ~= nil then
                    seen_e = H.py_bool(sh.can_see, false)
                else
                    local ex = (sh.x ~= nil) and (tonumber_fn(sh.x) or 0.0) or 0.0
                    local ez = (sh.z ~= nil) and (tonumber_fn(sh.z) or 0.0) or 0.0
                    seen_e = H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, ex, ez, sqrt)
                end
                if seen_e then
                    local pref = H.to_str(sh.prefab, env)
                    if pref == "terrorbeak" or pref == "ruinsnightmare" then
                        has_vis_beak = true
                    elseif pref == "crawlinghorror" then
                        has_vis_crawler = true
                    end
                end
            end
        end
        local has_vis_spider = false
        for i = 1, n_spdr do
            local sp = spdr_ent[i]
            if H.py_bool(sp.can_hit, true) then
                local seen_e
                if sp.can_see ~= nil then
                    seen_e = H.py_bool(sp.can_see, false)
                else
                    local ex = (sp.x ~= nil) and (tonumber_fn(sp.x) or 0.0) or 0.0
                    local ez = (sp.z ~= nil) and (tonumber_fn(sp.z) or 0.0) or 0.0
                    seen_e = H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, ex, ez, sqrt)
                end
                if seen_e then has_vis_spider = true; break end
            end
        end

        vm[3] = (can_attack and has_vis_beak) and 1 or 0
        vm[4] = (can_attack and has_vis_crawler) and 1 or 0
        local can_inv = not p_busy
        vm[5] = (can_inv and (not is_holding_melee) and has_melee_flag and melee_pct > 0.0) and 1 or 0
        local has_carried_lantern
        if p.has_lantern ~= nil then
            has_carried_lantern = H.py_bool(p.has_lantern, false)
        else
            has_carried_lantern = (n_le == 0) and (raw_lp ~= nil or hands == "lantern")
        end
        vm[6] = (can_inv and has_carried_lantern and lantern_pct > 0.0 and hands ~= "lantern") and 1 or 0
        vm[7] = (can_inv and torch_cnt > 0 and hands ~= "torch") and 1 or 0
        vm[8] = (can_inv and has_carried_lantern) and 1 or 0

        local near_gl = false
        for vi = 1, n_vis_le do
            if le_d[vis_le[vi]] <= 3.2 then near_gl = true; break end
        end
        local near_lit_gl_needs_fuel = false
        if prim_idx ~= nil and prim_is_vis and le_d[prim_idx] <= 3.2 then
            if le_rexp[prim_idx] then
                local gl_r = le_r[prim_idx]
                local gl_pct = (gl_r - 3.0) / 2.0
                near_lit_gl_needs_fuel = (gl_r > 0.5) and (gl_pct >= 0.015) and (gl_pct < 0.995)
            else
                near_lit_gl_needs_fuel = (lantern_pct >= 0.015) and (lantern_pct < 0.995)
            end
        end
        local carried_needs_fuel = has_carried_lantern and (lantern_pct < 0.995)
        vm[9] = (can_inv and near_gl) and 1 or 0

        local can_item = (not p_busy) and (not p_atk)
        vm[10] = (can_item and glow_cnt > 0) and 1 or 0
        vm[11] = (can_item and blue_cnt > 0) and 1 or 0
        vm[12] = (can_item and skin_cnt >= 1 and (rope_cnt >= 1 or grass_cnt >= 3)) and 1 or 0
        vm[13] = (can_item and grass_cnt >= 2 and twigs_cnt >= 2) and 1 or 0
        vm[14] = (can_item and bulb_cnt > 0 and (carried_needs_fuel or near_lit_gl_needs_fuel)) and 1 or 0
        vm[15] = (can_item and torch_cnt > 0) and 1 or 0
        vm[16] = (can_item and has_near_torch) and 1 or 0
        vm[17] = (can_attack and has_vis_spider) and 1 or 0
        local can_open_chest = false
        if can_item and chest_clear and has_chest then
            local dxc, dzc = cx - px, cz - pz
            if sqrt(dxc * dxc + dzc * dzc) <= C.CHEST_INTERACT_RANGE then
                can_open_chest = H.can_see_point(px, pz, hands, lantern_pct, torch_cnt, st.glow_rem, st.glow_max_secs, W, has_ag_fire, ag_fx, ag_fz, cx, cz, sqrt)
            end
        end
        vm[18] = can_open_chest and 1 or 0

        st.prev_px = px
        st.prev_pz = pz
        st.prev_t = t
        st.prev_glow_cnt = glow_cnt
        st.prev_torch_cnt = torch_cnt
        if ag_x ~= nil and ag_z ~= nil then
            st.prev_ag_x = ag_x
            st.prev_ag_z = ag_z
        end

        local res = W.res
        res.px = px
        res.pz = pz
        res.ag_p2 = ag_p2
        res.unrecorded_light_present = unrecorded_light
        res.n_recorded_torches = n_rt
        return res
    end

    return {
        reset = reset,
        observe_verb_intent = observe_verb_intent,
        observe_rpcs = observe_rpcs,
        extract_frame = extract_frame,
        _state = st,
        _add_ground_torch = add_ground_torch,
    }
end

function M.create_encoder(G)
    return create_encoder_impl(resolve_env(G))
end

-- ---------------------------------------------------------------------------
-- 5. Drop-In Synchronous Engine for `mod/modmain.lua` (`rl_policy` Lua backend)
--    Exact 1:1 port of `sim/train/live_policy.py::LivePolicyEngine`
-- ---------------------------------------------------------------------------

function M.create_engine(spec, G, opts)
    local env = resolve_env(G)
    local policy = M.load(spec, env.G, opts)
    local encoder = create_encoder_impl(env)

    local MAX_RT = 16
    local last_rt_pool = {}
    for i = 1, MAX_RT do
        last_rt_pool[i] = { id = nil, x = 0.0, z = 0.0, r = 0.0, landed = true }
    end

    local legal_verbs = { 0 }
    local resp = {
        ok = true,
        active = true,
        stale = nil,
        reason = nil,
        episode_id = 0,
        step = 0,
        move = 0,
        move_dx = 0.0,
        move_dz = 0.0,
        verb = 0,
        verb_name = "NONE",
        legal_verbs = legal_verbs,
        latency_ms = 0.0,
    }

    local est = {
        episode_id = 0,
        episode_steps = 0,
        total_steps = 0,
        last_session = nil,
        last_sim_t = nil,
        has_last_pos = false,
        last_px = 0.0,
        last_pz = 0.0,
        last_rt_pool = last_rt_pool,
        last_rt = {},
        prev_n_last_rt = 0,
        unconf_glow_t = nil,
        unconf_torch_active = false,
        unconf_torch_t = 0.0,
        last_move = 0,
        last_verb = 0,
        last_latency_ms = 0.0,
        prev_n_legal = 1,
        resp = resp,
        legal_verbs = legal_verbs,
    }

    -- Strictly 3 upvalues (`est`, `policy`, `encoder`)
    local function reset_inner(bump_episode)
        encoder.reset()
        policy.reset()
        if bump_episode then est.episode_id = est.episode_id + 1 end
        est.episode_steps = 0
        est.last_session = nil
        est.last_sim_t = nil
        est.has_last_pos = false
        est.last_px = 0.0
        est.last_pz = 0.0
        for i = 1, est.prev_n_last_rt do est.last_rt[i] = nil end
        est.prev_n_last_rt = 0
        est.unconf_glow_t = nil
        est.unconf_torch_active = false
        est.unconf_torch_t = 0.0
        est.last_move = 0
        est.last_verb = 0
    end

    -- Strictly 1 upvalue (`reset_inner`)
    local function reset()
        reset_inner(true)
    end

    -- Strictly 7 upvalues (`est`, `policy`, `encoder`, `reset_inner`, `C`, `H`, `env`)! Zero steady-state GC!
    local function step_frame(frame)
        local type_fn = env.type
        if type_fn(frame) ~= "table" then
            env.error("frame payload must be a table")
        end
        local walltime = env.walltime
        local t0 = walltime and walltime() or nil
        local tonumber_fn = env.tonumber
        local floor = env.floor
        local huge = env.huge
        local r = est.resp
        local lv = est.legal_verbs

        local lc_raw = frame.lc
        local lc = (lc_raw == nil or lc_raw == "") and "in_game" or H.to_str(lc_raw, env)
        if lc ~= "in_game" then
            if est.episode_steps > 0 or est.last_session ~= nil then
                reset_inner(true)
            end
            lv[1] = 0
            for i = 2, est.prev_n_legal do lv[i] = nil end
            est.prev_n_legal = 1
            r.ok = true
            r.active = false
            r.stale = nil
            r.reason = C.LC_REASONS[lc] or ("lifecycle=" .. lc)
            r.episode_id = est.episode_id
            r.step = 0
            r.move = 0
            r.move_dx = 0.0
            r.move_dz = 0.0
            r.verb = 0
            r.verb_name = C.VERB_NAMES[0]
            r.latency_ms = t0 and ((walltime() - t0) * 1000.0) or 0.0
            return r
        end

        local sess_s = (frame.session ~= nil) and H.to_str(frame.session, env) or nil
        local sim_t = (frame.sim_t ~= nil) and tonumber_fn(frame.sim_t) or nil

        local need_reset = false
        if sess_s ~= nil and est.last_session ~= nil and sess_s ~= est.last_session then
            need_reset = true
        elseif sim_t ~= nil and est.last_sim_t ~= nil then
            if sim_t < est.last_sim_t - 1.0 then
                need_reset = true
            elseif sim_t < est.last_sim_t - 1e-4 then
                -- Drop minor (<1s) out-of-order pipelined snapshot without resetting state,
                -- while observing its batched RPCs so delayed eat/toss confirmations still succeed.
                local stale_rpcs = frame.rpcs
                if stale_rpcs and #stale_rpcs > 0 then
                    local p_stale = (type_fn(frame.p) == "table") and frame.p or C.EMPTY_TBL
                    local sx = (p_stale.x ~= nil) and (tonumber_fn(p_stale.x) or 0.0) or (est.has_last_pos and est.last_px or 0.0)
                    local sz = (p_stale.z ~= nil) and (tonumber_fn(p_stale.z) or 0.0) or (est.has_last_pos and est.last_pz or 0.0)
                    encoder.observe_rpcs(stale_rpcs, sim_t, sx, sz, est.last_rt)
                    local enc_st = encoder._state
                    local nr = #stale_rpcs
                    for i = 1, nr do
                        local rpc = stale_rpcs[i]
                        local v_id = H.map_rpc_to_verb(rpc, env)
                        if v_id == C.V_EAT_GLOWBERRY
                            and est.unconf_glow_t ~= nil
                            and (sim_t - 0.1) <= est.unconf_glow_t
                            and est.unconf_glow_t <= (sim_t + 1.5) then
                            local elapsed = est.last_sim_t - est.unconf_glow_t
                            if elapsed < 0.0 then elapsed = 0.0 end
                            local item_obj = rpc.item
                            local item_pref = (type_fn(item_obj) == "table") and item_obj.prefab or nil
                            local dur = (item_pref == "wormlight") and C.WORMLIGHT_GREATER_DURATION_SECS or C.GLOWBERRY_DURATION_SECS
                            local rem = dur - elapsed
                            if rem < 0.0 then rem = 0.0 end
                            if rem >= enc_st.glow_rem then
                                enc_st.glow_rem = rem
                                enc_st.glow_max_secs = dur
                            end
                            enc_st.pending_glow_eat_until_t = -99.0
                            est.unconf_glow_t = nil
                        elseif v_id == C.V_TOSS_TORCH
                            and est.unconf_torch_active
                            and (sim_t - 0.1) <= est.unconf_torch_t
                            and est.unconf_torch_t <= (sim_t + 1.2) then
                            local drop_t = est.unconf_torch_t
                            local tx_p = (rpc.x ~= nil) and (tonumber_fn(rpc.x) or sx) or sx
                            local tz_p = (rpc.z ~= nil) and (tonumber_fn(rpc.z) or sz) or sz
                            local elapsed = est.last_sim_t - drop_t
                            if elapsed < 0.0 then elapsed = 0.0 end
                            local rem = 150.0 - elapsed
                            if rem < 0.0 then rem = 0.0 end
                            encoder._add_ground_torch(tx_p, tz_p, rem, drop_t + 0.35, nil, 0)
                            enc_st.pt_active = false
                            est.unconf_torch_active = false
                        end
                    end
                end
                lv[1] = 0
                for i = 2, est.prev_n_legal do lv[i] = nil end
                est.prev_n_legal = 1
                local lm = est.last_move
                r.ok = true
                r.active = false
                r.stale = true
                r.reason = "out_of_order_frame"
                r.episode_id = est.episode_id
                r.step = est.episode_steps
                r.move = lm
                r.move_dx = C.MOVE_DX[lm] or 0.0
                r.move_dz = C.MOVE_DZ[lm] or 0.0
                r.verb = 0
                r.verb_name = C.VERB_NAMES[0]
                r.latency_ms = t0 and ((walltime() - t0) * 1000.0) or 0.0
                return r
            end
        end
        if need_reset then reset_inner(true) end

        -- Observe batched RPCs BEFORE extracting so same-frame inventory deltas confirm immediately.
        local t_cur = sim_t or 0.0
        local p_raw = (type_fn(frame.p) == "table") and frame.p or C.EMPTY_TBL
        local prior_px = est.has_last_pos and est.last_px or ((p_raw.x ~= nil) and (tonumber_fn(p_raw.x) or 0.0) or 0.0)
        local prior_pz = est.has_last_pos and est.last_pz or ((p_raw.z ~= nil) and (tonumber_fn(p_raw.z) or 0.0) or 0.0)
        if frame.rpcs then
            encoder.observe_rpcs(frame.rpcs, t_cur, prior_px, prior_pz, est.last_rt)
        end

        local enc_st = encoder._state
        local prev_glow_before = enc_st.prev_glow_cnt
        local prev_torch_before = enc_st.prev_torch_cnt
        local glow_rem_before = enc_st.glow_rem
        local n_gt_before = enc_st.n_gt

        local res = encoder.extract_frame(frame)
        local obs = res.obs
        for i = 1, 196 do
            local v = obs[i]
            if v ~= v or v == huge or v == -huge then
                env.error("Non-finite observation produced from live arena frame")
            end
        end

        local cur_glow = (p_raw.glow_cnt ~= nil) and floor(tonumber_fn(p_raw.glow_cnt) or 0) or 0
        local cur_torch = (p_raw.torch_cnt ~= nil) and floor(tonumber_fn(p_raw.torch_cnt) or 0) or 0
        if prev_glow_before ~= nil and cur_glow < prev_glow_before and enc_st.glow_rem <= glow_rem_before then
            est.unconf_glow_t = t_cur
        elseif enc_st.glow_rem > glow_rem_before then
            est.unconf_glow_t = nil
        end
        if prev_torch_before ~= nil
            and cur_torch < prev_torch_before
            and enc_st.n_gt == n_gt_before
            and H.is_valid_torch_toss_confirm(H.py_bool(p_raw.busy, false), H.to_str(p_raw.anim, env)) then
            est.unconf_torch_active = true
            est.unconf_torch_t = t_cur
        elseif enc_st.n_gt > n_gt_before then
            est.unconf_torch_active = false
        end

        est.has_last_pos = true
        est.last_px = res.px
        est.last_pz = res.pz
        do
            local n_rt = res.n_recorded_torches
            local src_rt = res.recorded_torches
            local dst_pool = est.last_rt_pool
            local dst_view = est.last_rt
            for i = 1, n_rt do
                local s, d = src_rt[i], dst_pool[i]
                d.id = s.id; d.x = s.x; d.z = s.z; d.r = s.r; d.landed = s.landed
                dst_view[i] = d
            end
            for i = n_rt + 1, est.prev_n_last_rt do dst_view[i] = nil end
            est.prev_n_last_rt = n_rt
        end

        local move_act, verb_act = policy.step(obs, res.move_mask, res.verb_mask)

        est.last_session = sess_s
        est.last_sim_t = sim_t
        est.episode_steps = est.episode_steps + 1
        est.total_steps = est.total_steps + 1
        est.last_move = move_act
        est.last_verb = verb_act

        local vm = res.verb_mask
        local nl = 0
        for i = 1, 18 do
            if vm[i] ~= 0 then
                nl = nl + 1
                lv[nl] = i - 1
            end
        end
        for i = nl + 1, est.prev_n_legal do lv[i] = nil end
        est.prev_n_legal = nl

        local lat_ms = t0 and ((walltime() - t0) * 1000.0) or 0.0
        est.last_latency_ms = lat_ms

        r.ok = true
        r.active = true
        r.stale = nil
        r.reason = nil
        r.episode_id = est.episode_id
        r.step = est.episode_steps
        r.move = move_act
        r.move_dx = C.MOVE_DX[move_act] or 0.0
        r.move_dz = C.MOVE_DZ[move_act] or 0.0
        r.verb = verb_act
        r.verb_name = C.VERB_NAMES[verb_act] or "NONE"
        r.latency_ms = lat_ms
        return r
    end

    return {
        reset = reset,
        step_frame = step_frame,
        policy = policy,
        encoder = encoder,
        info = policy.info,
    }
end

DST_MCP_AgLua = M
return M
